
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


TOOLS = (
    "calculator",
    "llm",
    "csv_analysis",
    "document_qa",
    "web_search",
)

ACTIONS = TOOLS + ("stop",)

INTENTS = (
    "calculation",
    "language",
    "csv",
    "document",
    "web",
    "general",
)

COMPLEXITIES = ("simple", "normal", "complex")

SCHEMA_VERSION = 2


class TabularRLPolicy:
    """
    Tabular Q-Learning / SARSA policy.

    The policy selects tools based on:
    - task intent
    - task complexity
    - available files
    - remaining subtasks
    - previous tool
    - verification feedback
    - retry attempt
    """

    def __init__(
        self,
        algorithm: str = "q_learning",
        alpha: float = 0.18,
        gamma: float = 0.92,
        epsilon: float = 0.9,
        epsilon_min: float = 0.03,
        decay: float = 0.9995,
        seed: int = 42,
    ):
        algorithm = algorithm.lower().strip()

        if algorithm not in ("q_learning", "sarsa"):
            raise ValueError(
                "algorithm must be 'q_learning' or 'sarsa'"
            )

        self.algorithm = algorithm
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.decay = decay

        self.rng = random.Random(seed)

        self.q_table = defaultdict(
            lambda: {action: 0.0 for action in ACTIONS}
        )

        self.visits = defaultdict(int)

    @staticmethod
    def encode(
        intent: str,
        has_csv: bool,
        has_document: bool,
        remaining: int,
        previous_tool: str = "none",
        verification: str = "pending",
        attempt: int = 0,
        complexity: str = "normal",
    ) -> tuple:
        intent = str(intent).lower().strip()
        if intent not in INTENTS:
            intent = "general"

        complexity = str(complexity).lower().strip()
        if complexity not in COMPLEXITIES:
            complexity = "normal"

        previous_tool = str(previous_tool).lower().strip()
        if previous_tool not in TOOLS:
            previous_tool = "none"

        verification = str(verification).lower().strip()

        return (
            intent,
            complexity,
            int(bool(has_csv)),
            int(bool(has_document)),
            max(0, min(int(remaining), 3)),
            previous_tool,
            verification,
            max(0, min(int(attempt), 3)),
        )

    @staticmethod
    def valid_actions(state: tuple) -> tuple[str, ...]:
        """
        Return actions that are structurally valid in this state.

        CSV and Document tools require matching uploaded files.
        STOP is the only valid action when no subtasks remain.
        """

        complexity = state[1]
        has_csv = bool(state[2])
        has_document = bool(state[3])
        remaining = state[4]

        if remaining == 0:
            return ("stop",)

        available = list(TOOLS)

        if not has_csv:
            available.remove("csv_analysis")

        if not has_document:
            available.remove("document_qa")

        # STOP remains available during execution.
        # The environment teaches the policy when stopping is appropriate.
        available.append("stop")

        return tuple(available)

    def act(
        self,
        state: tuple,
        explore: bool = False,
        allowed_actions: tuple[str, ...] | None = None,
    ) -> str:
        actions = allowed_actions or self.valid_actions(state)

        if not actions:
            raise ValueError("No valid actions available for this state")

        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(actions)

        values = self.q_table[state]
        best_value = max(values[action] for action in actions)

        best_actions = [
            action
            for action in actions
            if values[action] == best_value
        ]

        return self.rng.choice(best_actions)

    def update(
        self,
        state: tuple,
        action: str,
        reward: float,
        next_state: tuple | None,
        next_action: str | None,
        done: bool,
        next_allowed_actions: tuple[str, ...] | None = None,
    ) -> None:

        if action not in ACTIONS:
            raise ValueError(f"Unknown action: {action}")

        current_q = self.q_table[state][action]

        if done or next_state is None:
            target = reward

        elif self.algorithm == "q_learning":
            next_actions = (
                next_allowed_actions
                or self.valid_actions(next_state)
            )

            next_max = max(
                self.q_table[next_state][a]
                for a in next_actions
            )

            target = reward + self.gamma * next_max

        else:
            if next_action is None:
                raise ValueError(
                    "SARSA requires next_action when transition is not terminal"
                )

            target = (
                reward
                + self.gamma * self.q_table[next_state][next_action]
            )

        self.q_table[state][action] = (
            current_q
            + self.alpha * (target - current_q)
        )

        self.visits[state] += 1

    def decay_epsilon(self) -> None:
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.decay,
        )

    def explain(
        self,
        state: tuple,
        selected_action: str | None = None,
        allowed_actions: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:

        actions = allowed_actions or self.valid_actions(state)
        values = self.q_table[state]

        ranked = sorted(
            actions,
            key=lambda action: values[action],
            reverse=True,
        )

        if selected_action is None:
            selected_action = ranked[0]

        return {
            "algorithm": self.algorithm,
            "selected_action": selected_action,
            "q_values": {
                action: round(values[action], 5)
                for action in actions
            },
            "ranked_actions": [
                {
                    "action": action,
                    "q_value": round(values[action], 5),
                }
                for action in ranked
            ],
            "state_visits": self.visits[state],
            "valid_actions": list(actions),
            "state": {
                "intent": state[0],
                "complexity": state[1],
                "has_csv": bool(state[2]),
                "has_document": bool(state[3]),
                "remaining_subtasks": state[4],
                "previous_tool": state[5],
                "verification": state[6],
                "attempt": state[7],
            },
        }

    @staticmethod
    def _state_to_key(state: tuple) -> str:
        return json.dumps(list(state), ensure_ascii=False)

    @staticmethod
    def _key_to_state(key: str) -> tuple:
        return tuple(json.loads(key))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "schema_version": SCHEMA_VERSION,
            "algorithm": self.algorithm,
            "actions": list(ACTIONS),
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "decay": self.decay,
            "q_table": {
                self._state_to_key(state): values
                for state, values in self.q_table.items()
            },
            "visits": {
                self._state_to_key(state): count
                for state, count in self.visits.items()
            },
        }

        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "TabularRLPolicy":
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(
                f"Policy file not found: {path}"
            )

        payload = json.loads(path.read_text(encoding="utf-8"))

        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                "Incompatible policy format. "
                "Retrain the policy using the updated training code."
            )

        if tuple(payload.get("actions", [])) != ACTIONS:
            raise ValueError(
                "Saved policy actions do not match the current tool registry."
            )

        policy = cls(
            algorithm=payload["algorithm"],
            alpha=payload["alpha"],
            gamma=payload["gamma"],
            epsilon=payload["epsilon"],
            epsilon_min=payload["epsilon_min"],
            decay=payload["decay"],
        )

        for key, values in payload.get("q_table", {}).items():
            state = cls._key_to_state(key)

            policy.q_table[state] = {
                action: float(values.get(action, 0.0))
                for action in ACTIONS
            }

        for key, count in payload.get("visits", {}).items():
            policy.visits[cls._key_to_state(key)] = int(count)

        return policy
