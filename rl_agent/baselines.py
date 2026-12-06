"""Baseline policies implementing the same act/reset interface."""
import random
from typing import Dict

from shared.config import TOOL_CONFIG
from shared.constants import TOOL_NAMES
from .encoding import ACTIONS


class RandomAgent:
    """Uniformly choose among all eight fixed actions."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self.retries_used = 0

    def reset(self) -> None:
        self.retries_used = 0

    def act(self, state: Dict[str, object], env: object) -> Dict[str, object]:
        action_name = ACTIONS[self.rng.randrange(len(ACTIONS))]
        subtask = env.current_subtask()
        if action_name.startswith("tool:"):
            return {"action_type": "tool", "tool_name": action_name.split(":", 1)[1],
                    "input": subtask["input"] if subtask else {}}
        return {"action_type": action_name}


class RuleBasedAgent:
    """Calculator for math, database for structured queries, retriever for lookup."""

    def __init__(self, seed: int | None = None) -> None:
        self.retries_used = 0
        self.last_progress = -1.0

    def reset(self) -> None:
        self.retries_used = 0
        self.last_progress = -1.0

    def act(self, state: Dict[str, object], env: object) -> Dict[str, object]:
        subtask = env.current_subtask()
        if subtask is None:
            return {"action_type": "stop"}
        progress = float(state.get("task_progress", 0.0))
        if progress != self.last_progress:
            self.last_progress = progress
            self.retries_used = 0
        if float(state.get("task_progress", 0.0)) == 1.0:
            return {"action_type": "stop"}
        previous = state.get("previous_outcomes", [])
        if previous and previous[-1].get("reason") in ("failed", "incomplete", "incorrect") and self.retries_used < 1:
            self.retries_used += 1
            return {"action_type": "retry"}
        hint = subtask["input"]
        if "expression" in hint:
            tool = "calculator"
        elif "operation" in hint or "key" in hint:
            tool = "database"
        else:
            tool = "retriever"
        return {"action_type": "tool", "tool_name": tool, "input": hint}


class CostUnawareAgent:
    """Pick the highest-quality tool for the subtask kind, ignoring cost and time."""

    def __init__(self, seed: int | None = None) -> None:
        self.retries_used = 0
        self.last_progress = -1.0

    def reset(self) -> None:
        self.retries_used = 0
        self.last_progress = -1.0

    def act(self, state: Dict[str, object], env: object) -> Dict[str, object]:
        subtask = env.current_subtask()
        if subtask is None:
            return {"action_type": "stop"}
        progress = float(state.get("task_progress", 0.0))
        if progress != self.last_progress:
            self.last_progress = progress
            self.retries_used = 0
        previous = state.get("previous_outcomes", [])
        if previous and previous[-1].get("reason") in ("failed", "incomplete", "incorrect") and self.retries_used < 1:
            self.retries_used += 1
            return {"action_type": "retry"}
        hint = subtask["input"]
        if "expression" in hint:
            tool = "calculator"
        elif "operation" in hint or "key" in hint:
            tool = "database"
        else:
            candidates = ("retriever", "web_search")
            tool = max(candidates, key=lambda name: TOOL_CONFIG[name]["quality"])
        return {"action_type": "tool", "tool_name": tool, "input": hint}
