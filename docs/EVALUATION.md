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
