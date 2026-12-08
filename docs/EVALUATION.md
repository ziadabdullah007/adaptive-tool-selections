# Evaluation Protocol

## Metrics

1. **Task Success Rate** = verified completed episodes / total episodes.
2. **Average Cumulative Reward** = mean sum of rewards per episode.

Average tool calls is retained as a supporting efficiency metric.

## Experimental setup

- Q-Learning and SARSA are trained independently using the same synthetic environment and configurable episode count.
- Evaluation uses 1,000 held-out synthetic episodes with the same task scenarios and environment seed for both policies.
- The synthetic environment models task/tool compatibility, tool reliability, and execution cost. It is not a live benchmark of external APIs or arbitrary natural-language tasks.
- Paired bootstrap confidence intervals (95%, 2,000 resamples) are used for Q-Learning minus SARSA differences.

## Reproduce locally

```powershell
python training\train_policies.py --episodes 20000 --seed 42
python training\evaluate_policies.py
```

The training command creates policy JSON files under `artifacts/models/`. The evaluation command creates comparison and significance outputs under `artifacts/metrics/`. No pre-generated policy or metric files are included in this clean project package.

Do not interpret a simulated difference as universal superiority. Report confidence intervals and the synthetic-environment limitation alongside metrics.

## Live dashboards

The FastAPI analytics endpoints expose the saved offline benchmark artifacts:

- `GET /api/analytics/evaluation` returns `evaluation_comparison.json` and (when present) `training_history.json`.
- `GET /api/analytics/explainability/rules` returns the labels and scope note for the runtime verification checks.

The React Evaluation Dashboard compares Q-Learning and SARSA from the saved held-out evaluation metrics. It does not retrain either policy. The SHAP dashboard aggregates mean absolute feature contributions from SHAP explanations produced during the current task run. The Rule-Based Verification dashboard aggregates passed and failed checks from the current execution trace.

SHAP uses the current eight-field policy state and explains the selected action's Q-value. SHAP values are local feature attributions, not proof of causal effects. Rule verification checks execution contracts and available evidence; it does not independently fact-check external web content.
