from __future__ import annotations

import random
from typing import Any


_FIELD_ALIASES = {
    "success": ("task_success", "success"),
    "reward": ("total_reward", "reward"),
    "calls": ("tool_calls", "calls"),
}


def _value(row: dict[str, Any], field: str) -> Any:
    for candidate in _FIELD_ALIASES.get(field, (field,)):
        if candidate in row:
            return row[candidate]
    raise KeyError(f"Evaluation result is missing '{field}'")


def summarize_episode_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "episodes": 0,
            "task_success_rate": 0.0,
            "average_cumulative_reward": 0.0,
            "average_tool_calls": 0.0,
        }

    count = len(rows)
    return {
        "episodes": count,
        "task_success_rate": sum(bool(_value(row, "success")) for row in rows) / count,
        "average_cumulative_reward": sum(float(_value(row, "reward")) for row in rows) / count,
        "average_tool_calls": sum(int(_value(row, "calls")) for row in rows) / count,
    }


def paired_bootstrap_ci(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    field: str,
    samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """95% paired bootstrap CI for mean(left - right); positive favors left."""
    if len(left) != len(right) or not left:
        raise ValueError("Paired samples must have equal non-zero length")
    if samples < 1:
        raise ValueError("samples must be at least 1")

    differences = [
        float(_value(a, field)) - float(_value(b, field))
        for a, b in zip(left, right)
    ]
    rng = random.Random(seed)
    count = len(differences)
    means = [
        sum(differences[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(samples)
    ]
    means.sort()
    lower = means[max(0, int(0.025 * samples))]
    upper = means[min(samples - 1, int(0.975 * samples))]
    observed = sum(differences) / count

    return {
        "metric": field,
        "mean_difference_q_learning_minus_sarsa": observed,
        "ci_95": [lower, upper],
        "interpretation": (
            "Q-Learning higher" if lower > 0
            else "SARSA higher" if upper < 0
            else "No clear difference at 95% bootstrap interval"
        ),
    }
