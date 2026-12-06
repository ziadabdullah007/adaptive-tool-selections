"""Baseline policies implementing the same act/reset interface."""
from __future__ import annotations

import random
from typing import Dict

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
        if env.current_subtask() is None:
            return {"action_type": "stop"}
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
    """Pick the most reliable tool, using the other lookup tool after failure."""

    def __init__(self, seed: int | None = None) -> None:
        self.retries_used = 0
        self.last_progress = -1.0
        self.fallback_used = False

    def reset(self) -> None:
        self.retries_used = 0
        self.last_progress = -1.0
        self.fallback_used = False

    def act(self, state: Dict[str, object], env: object) -> Dict[str, object]:
        subtask = env.current_subtask()
        if subtask is None:
            return {"action_type": "stop"}
        progress = float(state.get("task_progress", 0.0))
        if progress != self.last_progress:
            self.last_progress = progress
            self.retries_used = 0
            self.fallback_used = False
        previous = state.get("previous_outcomes", [])
        hint = subtask["input"]
        if "expression" in hint:
            tool = "calculator"
        elif "operation" in hint or "key" in hint:
            tool = "database"
        else:
            lookup_tools = ("retriever", "web_search")
            failure = bool(previous and previous[-1].get("reason") in ("failed", "incomplete", "incorrect"))
            previous_tool = previous[-1].get("result", {}).get("tool_name") if previous else None
            if failure and not self.fallback_used and previous_tool in lookup_tools:
                tool = "web_search" if previous_tool == "retriever" else "retriever"
                self.fallback_used = True
            elif failure and self.retries_used < 1:
                self.retries_used += 1
                return {"action_type": "retry"}
            else:
                tools = getattr(env, "tools")
                tool = max(lookup_tools, key=lambda name: tools[name].config["success_probability"])
        return {"action_type": "tool", "tool_name": tool, "input": hint}
