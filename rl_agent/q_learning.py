"""Tabular Q-learning implementation."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Hashable, Iterable, List, Tuple


StateKey = Tuple[Hashable, ...]


class QLearningAgent:
    """A seeded epsilon-greedy tabular Q-learning agent."""

    def __init__(
        self,
        action_count: int,
        alpha: float = 0.2,
        gamma: float = 0.95,
        epsilon_start: float = 0.8,
        epsilon_min: float = 0.02,
        decay: float = 0.999,
        seed: int | None = None,
    ) -> None:
        self.action_count = action_count
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.decay = decay
        self.rng = random.Random(seed)
        self.q: Dict[StateKey, List[float]] = {}
        self.state_visits: Dict[StateKey, int] = {}
        self.action_visits: Dict[StateKey, List[int]] = {}

    def q_values(self, state_key: StateKey) -> List[float]:
        return self.q.setdefault(state_key, [0.0] * self.action_count)

    def select_action(self, state_key: StateKey, explore: bool = True) -> int:
        values = self.q_values(state_key)
        self.state_visits[state_key] = self.state_visits.get(state_key, 0) + 1
        action_counts = self.action_visits.setdefault(state_key, [0] * self.action_count)
        if explore and self.rng.random() < self.epsilon:
            action = self.rng.randrange(self.action_count)
        else:
            maximum = max(values)
            best = [i for i, value in enumerate(values) if value == maximum]
            action = self.rng.choice(best)
        action_counts[action] += 1
        return action

    def update(
        self,
        state_key: StateKey,
        action: int,
        reward: float,
        next_state_key: StateKey,
        done: bool,
    ) -> None:
        values = self.q_values(state_key)
        target = reward if done else reward + self.gamma * max(self.q_values(next_state_key))
        values[action] += self.alpha * (target - values[action])

    def decay_epsilon(self) -> float:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.decay)
        return self.epsilon

    @staticmethod
    def _serialize_key(key: StateKey) -> str:
        return json.dumps(list(key))

    @staticmethod
    def _deserialize_key(text: str) -> StateKey:
        return tuple(json.loads(text))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"action_count": self.action_count, "epsilon": self.epsilon,
                   "q_table": {self._serialize_key(key): values for key, values in self.q.items()},
                   "state_visits": {self._serialize_key(key): count for key, count in self.state_visits.items()},
                   "action_visits": {self._serialize_key(key): counts for key, counts in self.action_visits.items()}}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> "QLearningAgent":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.action_count = int(payload["action_count"])
        self.epsilon = float(payload.get("epsilon", self.epsilon))
        self.q = {self._deserialize_key(key): list(map(float, values))
                  for key, values in payload["q_table"].items()}
        self.state_visits = {self._deserialize_key(key): int(count)
                             for key, count in payload.get("state_visits", {}).items()}
        self.action_visits = {self._deserialize_key(key): list(map(int, counts))
                              for key, counts in payload.get("action_visits", {}).items()}
        return self

    def table_statistics(self) -> Dict[str, int | float]:
        visited_states = len(self.state_visits)
        visited_state_actions = sum(
            sum(1 for count in counts if count > 0)
            for counts in self.action_visits.values()
        )
        return {
            "visited_states": visited_states,
            "stored_states": len(self.q),
            "state_coverage": visited_states / max(1, len(self.q)),
            "visited_state_actions": visited_state_actions,
            "action_coverage": visited_state_actions / max(1, len(self.q) * self.action_count),
        }
