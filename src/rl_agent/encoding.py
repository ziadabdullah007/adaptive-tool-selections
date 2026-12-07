"""Discrete state and action encoding for the tabular RL agent."""
from __future__ import annotations

from typing import Any, Dict, Hashable, Iterable, Tuple

from shared.constants import TOOL_NAMES


ACTIONS = tuple(
    [*(f"tool:{name}" for name in TOOL_NAMES)]
    + [name for name in ("retry", "clarify", "delegate", "stop")]
)


def encode_state(
    state: Dict[str, Any],
    subtask_hint: Dict[str, Any] | None,
    retries_used: int,
) -> Tuple[Hashable, ...]:
    """Encode observable subtask features, not task order or hidden labels."""
    hint = subtask_hint or {}
    hint_input = hint.get("input", hint)
    if not isinstance(hint_input, dict):
        kind = "none"
    elif "expression" in hint_input:
        kind = "math"
    elif "query" in hint_input:
        kind = "lookup"
    elif "operation" in hint_input or "key" in hint_input:
        kind = "structured"
    else:
        kind = "none"

    budget = float(state.get("remaining_budget", 0.0))
    budget_bucket = "low" if budget < 3.34 else "medium" if budget < 6.67 else "high"

    outcomes = state.get("previous_outcomes", [])
    observed_reason = str(outcomes[-1].get("reason", "none")) if outcomes else "none"
    failure_reasons = {"failed", "incomplete", "incorrect"}
    reason = observed_reason if observed_reason in failure_reasons | {"invalid", "budget"} else "none"
    uncertainty = float(state.get("uncertainty", 1.0))
    if reason in failure_reasons:
        uncertainty_bucket = "low" if uncertainty < 0.34 else "medium" if uncertainty < 0.67 else "high"
    else:
        uncertainty_bucket = "high"
    failed_lookup_tools = set()
    for outcome in reversed(outcomes):
        outcome_reason = outcome.get("reason")
        if outcome_reason == "correct":
            break
        if outcome_reason not in failure_reasons:
            continue
        result = outcome.get("result")
        if isinstance(result, dict) and result.get("tool_name") in ("retriever", "web_search"):
            failed_lookup_tools.add(str(result["tool_name"]))
    failed_lookup_tools_key = "+".join(sorted(failed_lookup_tools)) or "none"

    # Kind-centric states transfer across categories and multi-step orderings.
    return (kind, budget_bucket, uncertainty_bucket, reason, failed_lookup_tools_key,
            min(int(retries_used), 3))


def action_to_dict(action_index: int, subtask_input: Dict[str, Any] | None) -> Dict[str, Any]:
    """Convert a fixed action index to a shared environment action dictionary."""
    if action_index < 0 or action_index >= len(ACTIONS):
        raise IndexError("Unknown action index")
    action = ACTIONS[action_index]
    if action.startswith("tool:"):
        if subtask_input is None:
            return {"action_type": "invalid"}
        tool_name = action.split(":", 1)[1]
        return {"action_type": "tool", "tool_name": tool_name, "input": subtask_input}
    return {"action_type": action}


def valid_actions(state: Dict[str, Any]) -> Tuple[int, ...]:
    """Return action indices currently legal according to the environment state."""
    if float(state.get("task_progress", 0.0)) >= 1.0:
        return (ACTIONS.index("stop"),)
    available = set(state.get("available_tools", TOOL_NAMES))
    indices = [ACTIONS.index(f"tool:{name}") for name in TOOL_NAMES if name in available]
    indices.extend([ACTIONS.index(name) for name in ("retry", "clarify", "delegate", "stop")])
    return tuple(indices)
