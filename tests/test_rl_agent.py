import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import copy
import tempfile
import unittest
from pathlib import Path

from environment.environment import Environment
from environment.task_generator import TaskGenerator
from rl_agent.encoding import ACTIONS, action_to_dict, encode_state, valid_actions
from rl_agent.q_learning import QLearningAgent
from rl_agent.reward import RewardConfig, compute_reward, cost_unaware_reward
from rl_agent.baselines import RandomAgent, RuleBasedAgent, CostUnawareAgent
from rl_agent.train import train
from rl_agent.evaluate import generate_tasks, run_episode
from rl_agent.policy import Policy


class RLAgentTests(unittest.TestCase):
    def state(self):
        return {
            "task_id": 123,
            "task_category": "calculation",
            "task_progress": 0.0,
            "available_tools": ["calculator"],
            "previous_outcomes": [],
            "remaining_budget": 10.0,
            "uncertainty": 1.0,
        }

    def test_encoder_determinism_discreteness_and_no_leak(self):
        hint = {"input": {"expression": "2 * 3"}}
        key = encode_state(self.state(), hint, 0)
        self.assertEqual(key, encode_state(self.state(), copy.deepcopy(hint), 0))
        self.assertEqual(len(key), 6)
        leaked = copy.deepcopy(self.state())
        leaked["task_id"] = 999
        leaked["previous_outcomes"] = [{"reason": "none", "expected_tool": "calculator",
                                        "expected": 999, "output": "secret"}]
        hint2 = {"input": {"expression": "9999 * 777"}}
        self.assertEqual(encode_state(self.state(), hint, 0),
                         encode_state(leaked, hint2, 0))

    def test_multistep_order_transfers_kind_states(self):
        lookup = {"input": {"query": "capital of Egypt"}}
        train_state = self.state()
        train_state["task_category"] = "multi_step"
        train_state["task_progress"] = 2.0 / 3.0
        test_state = self.state()
        test_state["task_category"] = "information_retrieval"
        self.assertEqual(encode_state(train_state, lookup, 0),
                         encode_state(test_state, lookup, 0))
        after_success = copy.deepcopy(train_state)
        after_success["task_progress"] = 1.0
        after_success["uncertainty"] = 0.02
        after_success["previous_outcomes"] = [
            {"reason": "correct", "result": {"tool_name": "database"}}
        ]
        initial = copy.deepcopy(train_state)
        initial["task_progress"] = 0.0
        self.assertEqual(encode_state(initial, lookup, 0),
                         encode_state(after_success, lookup, 0))
        demo_lookup = {"input": {"query": "demo weather"}}
        unrelated_query = {"input": {"query": "rain clouds"}}
        self.assertEqual(encode_state(train_state, demo_lookup, 0),
                         encode_state(train_state, unrelated_query, 0))
        long_query = {"input": {"query": "a much longer query phrase"}}
        self.assertEqual(encode_state(train_state, demo_lookup, 0),
                         encode_state(train_state, long_query, 0))
        failed_state = copy.deepcopy(train_state)
        failed_state["previous_outcomes"] = [
            {"reason": "failed", "result": {"tool_name": "retriever"}},
            {"reason": "incorrect", "result": {"tool_name": "retriever"},
             "expected_tool": "web_search", "expected": "hidden"},
        ]
        failed_key = encode_state(failed_state, lookup, 0)
        self.assertEqual(failed_key[-2], "retriever")
        self.assertNotEqual(encode_state(train_state, lookup, 0), failed_key)
        failed_state["previous_outcomes"].append(
            {"reason": "correct", "result": {"tool_name": "web_search"}}
        )
        self.assertEqual(encode_state(failed_state, lookup, 0)[-2], "none")

    def test_second_failure_prompts_greedy_lookup_switch(self):
        state = self.state()
        state["previous_outcomes"] = [
            {"reason": "failed", "result": {"tool_name": "retriever"}},
            {"reason": "incorrect", "result": {"tool_name": "retriever"}},
        ]
        hint = {"input": {"query": "unrelated query contents"}}
        key = encode_state(state, hint, 0)
        agent = QLearningAgent(len(ACTIONS), epsilon_start=0.0, epsilon_min=0.0, seed=3)
        agent.q_values(key)[ACTIONS.index("tool:web_search")] = 5.0
        action, _ = Policy(agent).act(state, hint)
        self.assertEqual(action["tool_name"], "web_search")

    def test_q_table_state_coverage_statistics(self):
        agent = QLearningAgent(2, seed=1)
        agent.select_action(("one",), explore=False)
        agent.q_values(("next",))
        stats = agent.table_statistics()
        self.assertEqual(stats["visited_states"], 1)
        self.assertEqual(stats["stored_states"], 2)
        self.assertEqual(stats["state_coverage"], 0.5)
        self.assertLessEqual(stats["action_coverage"], 1.0)

    def test_q_update_and_terminal(self):
        agent = QLearningAgent(2, alpha=0.5, gamma=0.9, epsilon_start=0.0, seed=1)
        s = ("s",); ns = ("ns",)
        agent.update(s, 0, 10.0, ns, done=False)
        self.assertAlmostEqual(agent.q_values(s)[0], 5.0)
        agent.update(s, 1, 4.0, ns, done=True)
        self.assertAlmostEqual(agent.q_values(s)[1], 2.0)

    def test_epsilon_greedy_and_decay(self):
        agent = QLearningAgent(3, epsilon_start=0.0, epsilon_min=0.0, seed=2)
        agent.q_values(("s",))[0] = 5.0
        agent.q_values(("s",))[1] = 1.0
        agent.q_values(("s",))[2] = 1.0
        self.assertEqual(agent.select_action(("s",), explore=True), 0)
        exploring = QLearningAgent(3, epsilon_start=1.0, epsilon_min=1.0, seed=3)
        choices = {exploring.select_action(("e",), explore=True) for _ in range(30)}
        self.assertEqual(choices, {0, 1, 2})
        decay = QLearningAgent(2, epsilon_start=0.5, epsilon_min=0.1, decay=0.5, seed=1)
        self.assertAlmostEqual(decay.decay_epsilon(), 0.25)
        self.assertAlmostEqual(decay.decay_epsilon(), 0.125)

    def test_save_load_round_trip(self):
        agent = QLearningAgent(8, epsilon_start=0.2, seed=4)
        key = ("calculation", 0, "math", "high", "high", "none", 0)
        agent.q_values(key)[3] = 7.25
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q.json"
            agent.save(path)
            loaded = QLearningAgent(8, seed=99).load(path)
            self.assertEqual(loaded.q_values(key), agent.q_values(key))
            original = agent.select_action(key, explore=False)
            loaded.epsilon = 0.0
            self.assertEqual(loaded.select_action(key, explore=False), original)

    def test_same_seed_training_results(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            _, log1 = train(episodes=100, seed=17, out=d1, progress_every=0)
            _, log2 = train(episodes=100, seed=17, out=d2, progress_every=0)
            self.assertEqual(log1, log2)

    def test_training_mix_exposes_lookup_failures(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            train(episodes=500, seed=42, out=directory, progress_every=0)
            stats = json.loads((Path(directory) / "training_stats.json").read_text(encoding="utf-8"))
        self.assertGreater(stats["category_counts"]["information_retrieval"], 0)
        self.assertGreater(stats["lookup_failures"]["retriever"], 0)

    def test_reward_properties(self):
        complete = {"correct": True, "task_success": True, "execution_cost": 0.1,
                    "execution_time": 0.2, "reason": "correct"}
        quit_now = {"correct": False, "task_success": False, "execution_cost": 0.0,
                    "execution_time": 0.0, "reason": "premature_stop"}
        invalid = {"correct": False, "task_success": False, "invalid": True,
                   "reason": "invalid_action", "execution_cost": 0.0, "execution_time": 0.0}
        self.assertGreater(compute_reward(complete), compute_reward(quit_now))
        self.assertGreater(compute_reward({"reason": "none", "execution_cost": 0,
                                           "execution_time": 0}),
                           compute_reward(invalid))
        costly = {"correct": True, "task_success": True, "execution_cost": 5.0,
                  "execution_time": 5.0, "reason": "correct"}
        cheap = copy.deepcopy(costly)
        cheap["execution_cost"] = 0.1
        cheap["execution_time"] = 0.1
        self.assertGreater(compute_reward(cheap), compute_reward(costly))
        self.assertEqual(cost_unaware_reward(complete), cost_unaware_reward(costly))

    def test_baselines_schema_and_episode_limits(self):
        configs = {"calculator": {"success_probability": 1.0, "incomplete_probability": 0.0,
                                  "failure_probability": 0.0}}
        for cls in (RandomAgent, RuleBasedAgent, CostUnawareAgent):
            env = Environment(seed=22, tool_config=configs)
            state = env.reset(category="calculation")
            agent = cls(seed=22)
            agent.reset()
            for _ in range(env.max_steps):
                action = agent.act(state, env)
                self.assertIn(action["action_type"], ("tool", "retry", "clarify", "delegate", "stop"))
                if action["action_type"] == "tool":
                    self.assertIn(action["tool_name"], ("calculator", "retriever", "web_search", "database"))
                    self.assertIsInstance(action["input"], dict)
                state, _, done, _ = env.step(action)
                if done:
                    break
            self.assertLessEqual(env.calls, env.max_steps)

    def test_random_evaluation_episodes_use_distinct_random_streams(self):
        task = TaskGenerator(7).generate("calculation", "train")
        config = {"calculator": {"success_probability": 1.0, "failure_probability": 0.0,
                                 "incomplete_probability": 0.0}}
        first = run_episode(RandomAgent(seed=9), task, env_seed=101, tool_config=config)
        second = run_episode(RandomAgent(seed=9), task, env_seed=102, tool_config=config)
        self.assertNotEqual(first["action_trace"], second["action_trace"])

    def test_cost_unaware_switches_to_lookup_fallback(self):
        env = Environment(
            seed=8,
            tool_config={
                "retriever": {"failure_probability": 0.4, "success_probability": 0.6,
                              "incomplete_probability": 0.0},
                "web_search": {"failure_probability": 0.5, "success_probability": 0.5,
                               "incomplete_probability": 0.0},
            },
        )
        state = env.reset(category="information_retrieval")
        state["previous_outcomes"] = []
        agent = CostUnawareAgent()
        first = agent.act(state, env)
        self.assertEqual(first["tool_name"], "retriever")
        state, _, _, _ = env.step(first)
        fallback = agent.act(state, env)
        self.assertEqual(fallback["tool_name"], "web_search")

    def test_learned_agent_does_not_get_an_automatic_stop(self):
        state = self.state()
        state["task_progress"] = 1.0
        self.assertEqual(ACTIONS[valid_actions(state)[0]], "stop")
        task = TaskGenerator(7).generate("calculation", "train")
        agent = QLearningAgent(len(ACTIONS), epsilon_start=0.0, epsilon_min=0.0, seed=2)
        key = encode_state(self.state(), {"input": task["subtasks"][0]["input"]}, 0)
        agent.q_values(key)[ACTIONS.index("tool:calculator")] = 10.0
        probe = Environment(
            seed=101,
            tool_config={"calculator": {"success_probability": 1.0, "failure_probability": 0.0,
                                        "incomplete_probability": 0.0}},
        )
        probe_state = probe.reset(task=task)
        probe_state, _, _, _ = probe.step({
            "action_type": "tool", "tool_name": "calculator",
            "input": probe.current_subtask()["input"],
        })
        completion_key = encode_state(probe_state, None, 0)
        agent.q_values(completion_key)[ACTIONS.index("tool:calculator")] = 10.0
        policy_action, _ = Policy(agent).act(probe_state, None)
        self.assertEqual(policy_action["action_type"], "invalid")
        row = run_episode(
            agent,
            task,
            env_seed=101,
            tool_config={"calculator": {"success_probability": 1.0, "failure_probability": 0.0,
                                        "incomplete_probability": 0.0}},
        )
        self.assertEqual(row["action_trace"][:2], ["tool:calculator", "invalid"])
        self.assertGreaterEqual(row["invalid"], 1)

    def test_training_does_not_mask_actions_after_completion(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(QLearningAgent, "select_action",
                              return_value=ACTIONS.index("tool:calculator")):
                _, log = train(episodes=1, seed=42, out=directory, progress_every=0,
                               tool_config={"calculator": {"success_probability": 1.0,
                                                          "failure_probability": 0.0,
                                                          "incomplete_probability": 0.0}})
        self.assertEqual(log[0]["steps"], 20)
        self.assertEqual(log[0]["success"], 0.0)

    def test_small_training_beats_random_on_calculation(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            agent, _ = train(episodes=500, seed=55, out=directory,
                             tool_config={"calculator": {"success_probability": 1.0,
                                                        "incomplete_probability": 0.0,
                                                        "failure_probability": 0.0}},
                             progress_every=0)
            tasks = [TaskGenerator(7).generate("calculation", "test") for _ in range(20)]
            learned_rows = [run_episode(copy.deepcopy(agent),
                                        task, 9000 + i,
                                        {"calculator": {"success_probability": 1.0,
                                                        "incomplete_probability": 0.0,
                                                        "failure_probability": 0.0}})
                            for i, task in enumerate(tasks)]
            random_rows = [run_episode(RandomAgent(seed=55), task, 9000 + i,
                                       {"calculator": {"success_probability": 1.0,
                                                       "incomplete_probability": 0.0,
                                                       "failure_probability": 0.0}})
                           for i, task in enumerate(tasks)]
            learned_success = sum(row["success"] for row in learned_rows) / len(learned_rows)
            random_success = sum(row["success"] for row in random_rows) / len(random_rows)
            self.assertGreater(learned_success, random_success)

    def test_generated_evaluation_tasks_identical(self):
        one = generate_tasks("test", 4, 123)
        two = generate_tasks("test", 4, 123)
        self.assertEqual(one, two)
        self.assertEqual(len(one), 16)


if __name__ == "__main__":
    unittest.main()
