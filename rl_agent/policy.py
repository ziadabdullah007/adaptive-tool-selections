"""Trained-policy integration API for Team 3."""
from __future__ import annotations

from typing import Any, Dict, Tuple

from .encoding import ACTIONS, action_to_dict, encode_state
from .q_learning import QLearningAgent


class Policy:
    """Expose greedy actions and inspectable Q-values."""

    def __init__(self, agent: QLearningAgent) -> None:
        self.agent = agent

    def act(
        self,
        state: Dict[str, Any],
        current_subtask: Dict[str, Any] | None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        hint = current_subtask
        state_key = encode_state(state, hint, retries_used=state.get("_retries_used", 0))
        values = self.agent.q_values(state_key)
        if current_subtask is None:
            chosen = ACTIONS.index("stop")
        else:
            maximum = max(values)
            chosen = values.index(maximum)
        ranked = sorted(
            [{"action": ACTIONS[i], "q_value": values[i]} for i in range(len(ACTIONS))],
            key=lambda row: (-row["q_value"], row["action"]),
        )
        subtask_input = current_subtask.get("input") if current_subtask else None
        action = action_to_dict(chosen, subtask_input)
        info = {
            "encoded_state": state_key,
            "q_values": {ACTIONS[i]: values[i] for i in range(len(ACTIONS))},
            "chosen_action": ACTIONS[chosen],
            "ranked_alternatives": ranked,
        }
        return action, info


def load_policy(path: str) -> Policy:
    """Load a saved Q-table and return a greedy policy."""
    agent = QLearningAgent(action_count=len(ACTIONS)).load(path)
    return Policy(agent)
