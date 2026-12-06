# Team 2 Results

## Commands and seeds

```powershell
python -m unittest discover -s tests -v
python -m rl_agent.train --episodes 5000 --seed 42 --alpha 0.2 --gamma 0.95 --epsilon-start 0.2 --epsilon-min 0.02 --decay 0.995 --out results --reward standard
python -m rl_agent.evaluate --tasks-per-category 50 --seeds 5 --q-table results/q_table.json --out results
```

Evaluation tasks use seed 2026; repeated environment seeds are 1000-1004. Test tasks and seeds are identical for every policy.

## Learning curve

The first 500 training episodes averaged **99.075 return** with **96.2% success**. The final 500 averaged **108.151 return** with **99.8% success**. This is measured improvement in both average return and success rate.

## Held-out comparison

| Split | Agent | Success | Standard return | Cost | Time | Steps | Invalid rate | Failure/incomplete |
|---|---|---|---|---|---|---|---|---|
| test | learned | 0.909 +/- 0.005 | 49.567 +/- 1.329 | 1.614 +/- 0.029 | 2.879 +/- 0.053 | 6.991 +/- 0.039 | 0.651 +/- 0.006 | 3.753 +/- 0.053 |
| test | random | 0.000 +/- 0.000 | -25.000 +/- 0.000 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 1.000 +/- 0.000 | 0.000 +/- 0.000 | 0.000 +/- 0.000 |
| test | rule_based | 0.630 +/- 0.000 | -23.672 +/- 0.278 | 2.402 +/- 0.007 | 4.022 +/- 0.012 | 8.719 +/- 0.020 | 0.000 +/- 0.000 | 7.459 +/- 0.020 |
| test | cost_unaware | 0.630 +/- 0.000 | -23.672 +/- 0.278 | 2.402 +/- 0.007 | 4.022 +/- 0.012 | 8.719 +/- 0.020 | 0.000 +/- 0.000 | 7.459 +/- 0.020 |
| train | learned | 1.000 +/- 0.000 | 108.831 +/- 0.452 | 0.721 +/- 0.026 | 1.274 +/- 0.048 | 3.926 +/- 0.037 | 0.742 +/- 0.008 | 0.683 +/- 0.045 |
| train | random | 0.000 +/- 0.000 | -25.000 +/- 0.000 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 1.000 +/- 0.000 | 0.000 +/- 0.000 | 0.000 +/- 0.000 |
| train | rule_based | 0.900 +/- 0.000 | 88.581 +/- 0.312 | 1.017 +/- 0.009 | 1.730 +/- 0.015 | 4.448 +/- 0.024 | 0.000 +/- 0.000 | 2.148 +/- 0.024 |
| train | cost_unaware | 0.900 +/- 0.000 | 88.581 +/- 0.312 | 1.017 +/- 0.009 | 1.730 +/- 0.015 | 4.448 +/- 0.024 | 0.000 +/- 0.000 | 2.148 +/- 0.024 |

The learned policy clearly beats random and both fixed baselines on success and standard return. The train/test success gap is 9.1 percentage points. Invalid-action rate is high because the learned policy has not been action-masked and has learned exploratory/control choices that can become invalid, rather than because the environment contract changed.

## Robustness

The robustness experiment retrains three policies with seed 314 under default, unreliable-retriever, and expensive-web-search configurations. The final lookup-tool choice is recorded in `results/comparison.md`.

## Analysis and limitations

- The task fixtures are small and subtask kinds make tool choice almost deterministic.
- The test split changes multi-step order and operands, and the tiny state space must generalize across that sequence.
- The table has no explicit subtask kind field, only Team 1's inferred hint shape.
- The policy may use an invalid action when greedy; optional action masking is implemented but remains off during training as required.
- The random baseline's deterministic stop-like behavior is seed-dependent and was not tuned.
