from __future__ import annotations

from typing import Any

from app.rl.policy import ACTIONS, COMPLEXITIES, INTENTS, TOOLS

FEATURES = [
    "task_intent",
    "task_complexity",
    "csv_file_available",
    "document_available",
    "remaining_subtasks",
    "previous_tool",
    "verification_status",
    "attempt",
]


def explain_with_shap(
    policy: Any,
    state: tuple,
    selected_action: str | None = None,
    nsamples: int = 100,
) -> dict[str, Any]:
    """Explain the selected action's Q-value using SHAP KernelExplainer.

    The current policy state schema has eight fields. Categorical fields are
    encoded to integer indices only for the SHAP perturbation model and decoded
    back through TabularRLPolicy.encode before reading the learned Q-table.
    """
    import numpy as np
    import shap

    if len(state) != len(FEATURES):
        raise ValueError(f"Expected {len(FEATURES)} state features, received {len(state)}")

    action = selected_action or policy.act(state, explore=False)
    if action not in ACTIONS:
        raise ValueError(f"Unknown action for SHAP explanation: {action}")

    intent_map = {value: index for index, value in enumerate(INTENTS)}
    complexity_map = {value: index for index, value in enumerate(COMPLEXITIES)}
    previous_map = {"none": 0, **{tool: i + 1 for i, tool in enumerate(TOOLS)}}
    verification_values = ("pending", "verified", "failed", "uncertain")
    verification_map = {value: index for index, value in enumerate(verification_values)}

    def encode(item: tuple) -> list[float]:
        return [
            float(intent_map.get(item[0], intent_map["general"])),
            float(complexity_map.get(item[1], complexity_map["normal"])),
            float(item[2]),
            float(item[3]),
            float(item[4]),
            float(previous_map.get(item[5], 0)),
            float(verification_map.get(item[6], 0)),
            float(item[7]),
        ]

    def decode(row: np.ndarray) -> tuple:
        intent = INTENTS[int(np.clip(round(row[0]), 0, len(INTENTS) - 1))]
        complexity = COMPLEXITIES[int(np.clip(round(row[1]), 0, len(COMPLEXITIES) - 1))]
        previous_index = int(np.clip(round(row[5]), 0, len(TOOLS)))
        previous = "none" if previous_index == 0 else TOOLS[previous_index - 1]
        verification = verification_values[int(np.clip(round(row[6]), 0, 3))]
        return policy.encode(
            intent=intent,
            complexity=complexity,
            has_csv=bool(round(row[2])),
            has_document=bool(round(row[3])),
            remaining=int(round(row[4])),
            previous_tool=previous,
            verification=verification,
            attempt=int(round(row[7])),
        )

    def predict(matrix: np.ndarray) -> np.ndarray:
        values = []
        for row in np.atleast_2d(matrix):
            decoded = decode(row)
            values.append(float(policy.q_table[decoded].get(action, 0.0)))
        return np.asarray(values, dtype=float)

    current = np.asarray([encode(state)], dtype=float)
    visited_states = list(policy.q_table.keys())
    background_states = visited_states[: min(30, len(visited_states))]
    background = np.asarray([encode(item) for item in background_states], dtype=float)
    if background.size == 0:
        background = current.copy()

    explainer = shap.KernelExplainer(predict, background)
    raw_values = explainer.shap_values(current, nsamples=max(nsamples, 2))
    shap_values = np.asarray(raw_values, dtype=float)
    if shap_values.ndim == 3:
        shap_values = shap_values[0, :, 0]
    elif shap_values.ndim == 2:
        shap_values = shap_values[0]
    else:
        shap_values = shap_values.reshape(-1)

    base = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    contributions = [
        {"feature": feature, "shap_value": float(value), "absolute_impact": abs(float(value))}
        for feature, value in zip(FEATURES, shap_values)
    ]
    contributions.sort(key=lambda item: item["absolute_impact"], reverse=True)

    return {
        "available": True,
        "method": "SHAP KernelExplainer",
        "explained_action": action,
        "explained_output": "Q-value",
        "base_value": float(base[0]) if base.size else 0.0,
        "predicted_q_value": float(predict(current)[0]),
        "feature_contributions": contributions,
        "feature_count": len(FEATURES),
    }
