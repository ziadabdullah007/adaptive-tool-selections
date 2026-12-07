from __future__ import annotations
import json, random
from pathlib import Path
from collections import defaultdict

TOOLS = ("calculator", "llm", "csv_analysis", "document_qa", "web_search")
TASK_KINDS = ("calculation", "language", "csv", "document", "web")
CORRECT = {"calculation": "calculator", "language": "llm", "csv": "csv_analysis",
           "document": "document_qa", "web": "web_search"}
COST = {"calculator": .1, "llm": 1.0, "csv_analysis": .25, "document_qa": .4, "web_search": .8}
RELIABILITY = {"calculator": .98, "llm": .90, "csv_analysis": .96, "document_qa": .90, "web_search": .85}

class TabularAgent:
    def __init__(self, algorithm="q_learning", alpha=.2, gamma=.95, epsilon=.8, epsilon_min=.02, decay=.999, seed=42):
        if algorithm not in ("q_learning", "sarsa"): raise ValueError("Unknown RL algorithm")
        self.algorithm, self.alpha, self.gamma = algorithm, alpha, gamma
        self.epsilon, self.epsilon_min, self.decay = epsilon, epsilon_min, decay
        self.rng = random.Random(seed)
        self.q = defaultdict(lambda: [0.0] * len(TOOLS))
        self.visits = defaultdict(int)

    @staticmethod
    def state(task_kind, previous_failed="none", budget="high"):
        return (task_kind, previous_failed, budget)

    def act(self, state, explore=True):
        values = self.q[state]
        self.visits[state] += 1
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(len(TOOLS))
        best = max(values)
        return self.rng.choice([i for i, value in enumerate(values) if value == best])

    def update(self, state, action, reward, next_state, next_action=None, done=False):
        if done: target = reward
        elif self.algorithm == "sarsa":
            target = reward + self.gamma * self.q[next_state][next_action]
        else:
            target = reward + self.gamma * max(self.q[next_state])
        self.q[state][action] += self.alpha * (target - self.q[state][action])

    def train(self, episodes=12000, seed=42):
        rng = random.Random(seed)
        for _ in range(episodes):
            kind = rng.choice(TASK_KINDS)
            state = self.state(kind)
            action = self.act(state, True)
            failed = False
            for step in range(3):
                tool = TOOLS[action]
                tool_matches = tool == CORRECT[kind]
                succeeded = tool_matches and (rng.random() < RELIABILITY[tool])
                reward = (18 if succeeded else -7 if tool_matches else -12) - COST[tool] * 2
                # The next state records the failed tool so the policy can adapt or switch.
                next_state = self.state(kind, "none" if succeeded else tool, "medium" if step else "high")
                done = succeeded or step == 2
                next_action = None if done else self.act(next_state, True)
                self.update(state, action, reward, next_state, next_action, done)
                if done: break
                state, action = next_state, next_action
            self.epsilon = max(self.epsilon_min, self.epsilon * self.decay)
        return self

    def save(self, path):
        payload = {"algorithm": self.algorithm, "tools": TOOLS,
                   "q_table": {json.dumps(list(k)): v for k, v in self.q.items()},
                   "visits": {json.dumps(list(k)): v for k, v in self.visits.items()}}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        agent = cls(algorithm=data["algorithm"], epsilon=0.0, epsilon_min=0.0)
        for key, values in data["q_table"].items(): agent.q[tuple(json.loads(key))] = list(values)
        for key, count in data.get("visits", {}).items(): agent.visits[tuple(json.loads(key))] = count
        return agent

    def explain(self, state):
        values = self.q[state]
        ranked = sorted(zip(TOOLS, values), key=lambda x: x[1], reverse=True)
        return {"state": state, "q_values": dict(zip(TOOLS, values)),
                "selected_tool": ranked[0][0], "ranked_tools": ranked,
                "state_visits": self.visits.get(state, 0)}


def train_both(output_dir="artifacts", episodes=12000, seed=42):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    stats = {}
    for algo in ("q_learning", "sarsa"):
        agent = TabularAgent(algo, seed=seed).train(episodes, seed)
        agent.save(output / f"{algo}_policy.json")
        stats[algo] = {"episodes": episodes, "visited_states": len(agent.visits),
                       "training_epsilon": agent.epsilon}
    (output / "training_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
