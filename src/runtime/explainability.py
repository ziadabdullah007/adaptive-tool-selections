from __future__ import annotations
from .rl_training import TOOLS, TASK_KINDS

FEATURE_NAMES = ("task_kind", "previous_failed_tool", "budget_level")

def explain_policy(agent, state):
    base = agent.q[state]
    base_choice = TOOLS[max(range(len(TOOLS)), key=lambda i: base[i])]
    importance = {}
    alternatives = {
        "task_kind": [kind for kind in TASK_KINDS if kind != state[0]],
        "previous_failed_tool": ["none"] + [t for t in TOOLS if t != state[1]],
        "budget_level": ["low", "medium", "high"],
    }
    for index, feature in enumerate(FEATURE_NAMES):
        changed = []
        for value in alternatives[feature]:
            candidate = list(state); candidate[index] = value; candidate = tuple(candidate)
            q = agent.q[candidate]
            changed.append(max(q) - max(base))
        importance[feature] = max((abs(v) for v in changed), default=0.0)
    ranked = sorted(importance.items(), key=lambda item: item[1], reverse=True)

    counterfactuals = []
    for kind in TASK_KINDS:
        candidate = (kind, state[1], state[2])
        values = agent.q[candidate]
        choice = TOOLS[max(range(len(TOOLS)), key=lambda i: values[i])]
        counterfactuals.append({"changed_feature": "task_kind", "value": kind,
                                "selected_tool": choice, "q_values": dict(zip(TOOLS, values))})
    return {"selected_tool": base_choice, "q_values": dict(zip(TOOLS, base)),
            "feature_importance": ranked, "counterfactuals": counterfactuals}
