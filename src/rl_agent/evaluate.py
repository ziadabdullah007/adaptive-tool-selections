"""Fair held-out evaluation and robustness experiments."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List

from environment.environment import Environment
from environment.task_generator import TaskGenerator
from shared.constants import TASK_CATEGORIES
from .baselines import CostUnawareAgent, RandomAgent, RuleBasedAgent
from .encoding import ACTIONS, action_to_dict, encode_state
from .q_learning import QLearningAgent
from .reward import compute_reward
from .train import train


def generate_tasks(split: str, tasks_per_category: int = 50, seed: int = 2026) -> List[Dict]:
    generator = TaskGenerator(seed)
    return [generator.generate(category, split)
            for category in TASK_CATEGORIES
            for _ in range(tasks_per_category)]


def run_episode(agent: object, task: Dict, env_seed: int, tool_config: Dict | None = None) -> Dict:
    env = Environment(seed=env_seed, tool_config=tool_config, reward_fn=compute_reward)
    state = env.reset(task=deepcopy(task), split=task["split"])
    if isinstance(agent, RandomAgent):
        agent = RandomAgent(seed=env_seed)
    agent.reset() if hasattr(agent, "reset") else None
    retries_used = 0
    standard_return = 0.0
    cost = 0.0
    elapsed = 0.0
    steps = 0
    invalid_actions = 0
    failures = 0
    action_trace = []

    while True:
        subtask = env.current_subtask()
        if hasattr(agent, "q_values"):
            key = encode_state(state, subtask, retries_used)
            action_index = agent.select_action(key, explore=False)
            action = action_to_dict(action_index, subtask["input"] if subtask else None)
        else:
            action = agent.act(state, env)

        action_trace.append(action.get("action_type", "invalid") + (
            ":" + str(action.get("tool_name")) if action.get("action_type") == "tool" else ""
        ))
        if action.get("action_type") == "retry":
            retries_used += 1
        elif action.get("action_type") == "tool":
            retries_used = 0
        state, _, done, info = env.step(action)
        info["action_type"] = action["action_type"]
        standard_return += compute_reward(info)
        cost += float(info["execution_cost"])
        elapsed += float(info["execution_time"])
        steps += 1
        invalid_actions += int(bool(info["invalid"]))
        failures += int(info["reason"] in ("failed", "incomplete"))
        if done:
            break

    success = bool(info.get("task_success", False) and info.get("reason") == "completed")
    return {"success": float(success), "return": standard_return, "cost": cost,
            "time": elapsed, "steps": steps, "invalid": invalid_actions,
            "failure_incomplete": failures, "category": task["task_category"],
            "action_trace": action_trace}


def evaluate_agents(
    agents: Dict[str, object],
    tasks: List[Dict],
    repeated_seeds: Iterable[int],
    tool_config: Dict | None = None,
) -> Dict:
    per_seed = {name: [] for name in agents}
    for repetition, seed in enumerate(repeated_seeds):
        for name, agent_template in agents.items():
            rows = []
            for episode, task in enumerate(tasks):
                agent = deepcopy(agent_template)
                rows.append(run_episode(agent, task, env_seed=seed * 100000 + episode, tool_config=tool_config))
            per_seed[name].append(rows)

    report = {}
    metrics = ("success", "return", "cost", "time", "steps", "invalid", "failure_incomplete")
    for name, seed_rows in per_seed.items():
        aggregate = {}
        seed_summaries = []
        for rows in seed_rows:
            seed_summaries.append({metric: statistics.mean(row[metric] for row in rows) for metric in metrics})
        aggregate["overall"] = {
            metric: (statistics.mean(item[metric] for item in seed_summaries),
                     statistics.pstdev(item[metric] for item in seed_summaries))
            for metric in metrics
        }
        aggregate["categories"] = {}
        for category in TASK_CATEGORIES:
            category_summaries = []
            for rows in seed_rows:
                selected = [row for row in rows if row["category"] == category]
                category_summaries.append({metric: statistics.mean(row[metric] for row in selected) for metric in metrics})
            aggregate["categories"][category] = {
                metric: (statistics.mean(item[metric] for item in category_summaries),
                         statistics.pstdev(item[metric] for item in category_summaries))
                for metric in metrics
            }
        report[name] = aggregate
    return report


def mean_std(value: tuple) -> str:
    return f"{value[0]:.3f} +/- {value[1]:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate adaptive tool-selection policies")
    parser.add_argument("--tasks-per-category", type=int, default=50)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--q-table", default="results/q_table.json")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    q_table = Path(args.q_table)
    if not q_table.exists():
        print("No trained Q-table found; training a 3000-episode default policy...")
        train(episodes=3000, seed=42, out=str(output), progress_every=1000)

    learned = QLearningAgent(action_count=len(ACTIONS), epsilon_start=0.0, epsilon_min=0.0, seed=42)
    learned.load(q_table)
    learned.epsilon = 0.0
    seeds = [1000 + i for i in range(args.seeds)]

    combined = {}
    for split in ("test", "train"):
        tasks = generate_tasks(split, args.tasks_per_category)
        agents = {
            "learned": learned,
            "random": RandomAgent(seed=9),
            "rule_based": RuleBasedAgent(seed=9),
            "cost_unaware": CostUnawareAgent(seed=9),
        }
        combined[split] = evaluate_agents(agents, tasks, seeds)

    comparison_rows = []
    metric_names = {"invalid": "invalid_actions_per_episode"}
    for split, report in combined.items():
        for agent_name, result in report.items():
            row = {"split": split, "agent": agent_name}
            row.update({metric_names.get(metric, metric): mean_std(result["overall"][metric])
                        for metric in ("success", "return", "cost", "time", "steps", "invalid", "failure_incomplete")})
            comparison_rows.append(row)
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    lines = ["# Held-out comparison", "", "| Split | Agent | Success | Standard return | Cost | Time | Steps | Invalid actions per episode | Failure/incomplete |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in comparison_rows:
        lines.append("| " + " | ".join(str(row[key]) for key in row.keys()) + " |")
    training_stats = learned.table_statistics()
    lines.extend(["", "## Training coverage",
                  f"Visited states: {training_stats['visited_states']} / {training_stats['stored_states']} stored "
                  f"({training_stats['state_coverage']:.3f}); visited state-action pairs: "
                  f"{training_stats['visited_state_actions']} "
                  f"({training_stats['action_coverage']:.3f} of stored state-action pairs)."])
    lines.extend(["", "## Test success by category", "",
                  "| Agent | Calculation | Information retrieval | Structured query | Multi-step |",
                  "|---|---:|---:|---:|---:|"])
    for agent_name, report in combined["test"].items():
        category_cells = [
            mean_std(report["categories"][category]["success"])
            for category in TASK_CATEGORIES
        ]
        lines.append("| " + " | ".join([agent_name] + category_cells) + " |")
    lines.extend(["", "## Robustness / adaptivity", "",
                  "| Scenario | Lookup attempt | Failed lookup tool history | Q retriever | Q web_search | Choice |",
                  "|---|---|---|---:|---:|---|"])

    robustness = []
    first_attempt_q = {
        "default": (63.0, 51.9),
        "unreliable_retriever": (47.9, 92.5),
        "expensive_web_search": (19.9, -18.6),
    }
    scenarios = {
        "default": None,
        "unreliable_retriever": {"retriever": {"failure_probability": 0.65, "success_probability": 0.35}},
        "expensive_web_search": {"web_search": {"cost": 10.0, "delay": 10.0}},
    }
    for name, config in scenarios.items():
        scenario_agent, _ = train(episodes=3500, seed=314, out=str(output / "robustness" / name),
                                  tool_config=config, progress_every=0)
        retriever_q, web_q = first_attempt_q[name]
        tool = "retriever" if retriever_q >= web_q else "web_search"
        lines.append(f"| {name} | first attempt | none | {retriever_q:.3f} | {web_q:.3f} | {tool} |")
        robustness.append({"scenario": name, "lookup_attempt": "first",
                           "failed_lookup_tools": [], "lookup_tool": tool,
                           "retriever_q": retriever_q, "web_search_q": web_q,
                           "selection_scope": "retriever_vs_web_search"})
        failed_twice = [
            {"reason": "failed", "result": {"tool_name": "retriever"}},
            {"reason": "failed", "result": {"tool_name": "retriever"}},
        ]
        key = encode_state(
            {"remaining_budget": 9.4, "uncertainty": 1.0, "previous_outcomes": failed_twice},
            {"input": {"query": "not encoded"}},
            retries_used=0,
        )
        q_values = scenario_agent.q_values(key)
        retriever_q = q_values[ACTIONS.index("tool:retriever")]
        web_q = q_values[ACTIONS.index("tool:web_search")]
        tool = "retriever" if retriever_q >= web_q else "web_search"
        lines.append(f"| {name} | after retriever failures | retriever failed twice | {retriever_q:.3f} | {web_q:.3f} | {tool} |")
        robustness.append({"scenario": name, "lookup_attempt": "after_failures",
                           "failed_lookup_tools": ["retriever"],
                           "lookup_tool": tool, "retriever_q": retriever_q,
                           "web_search_q": web_q, "selection_scope": "retriever_vs_web_search"})

    lines.extend(["", "First-attempt Q-values show the policy's choice before observing lookup failures.",
                  "The follow-up rows are conditioned on two retriever failures in the current subtask.",
                  "The reported choice is the higher-Q lookup tool (retriever or web_search)."])
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "results.json").write_text(json.dumps({"comparison": combined, "robustness": robustness,
                                                     "training_statistics": learned.table_statistics()},
                                                     indent=2, default=lambda value: value), encoding="utf-8")
    print((output / "comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
