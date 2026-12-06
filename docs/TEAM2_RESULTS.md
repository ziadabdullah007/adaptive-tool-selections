# Team 2 Results

## Reproduction

```powershell
python -m unittest discover -s tests -v
python -m rl_agent.train --episodes 5000 --seed 42 --alpha 0.2 --gamma 0.95 --epsilon-start 0.8 --epsilon-min 0.02 --decay 0.999 --cost-penalty 10 --time-penalty 2 --out results --reward standard
python -m rl_agent.evaluate --tasks-per-category 50 --seeds 5 --q-table results/q_table.json --out results
```

Final evaluation uses 50 tasks per category, generated with task seed 2026, and five environment repetitions (seeds 1000-1004). The same tasks and environment seeds are used for each policy.

## Reward selection using validation only

Compared reward coefficients using 3,500-episode policies (seed 42, epsilon start 0.8, decay 0.999), two independent train-split task seeds (8675309 and 8675310), 25 tasks per category, and evaluation seeds 4001-4002. No test-split tasks were used to select coefficients.

| Cost penalty | Time penalty | Success | Standard return | Cost | Time | Invalid actions/episode |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.5 | 1.000 | 110.939 | 0.648 | 1.157 | 0.030 |
| 10 | 2 | 1.000 | 111.219 | 0.634 | 1.130 | 0.050 |
| 15 | 3 | 1.000 | 108.618 | 0.726 | 1.322 | 0.120 |

Selected **10/2**: it had the highest validation return, lower cost/time than 2/0.5, and substantially lower invalid-action count than 15/3. Default reward coefficients are `cost_penalty=10` and `time_penalty=2`.

The final trained policy was additionally checked on fresh train-split seeds 8675309 and 8675310: both yielded 100% task success and 100% multi-step success. The validation run is not a substitute for the held-out test result below.

## Learning curve

The first 500 final-training episodes averaged **32.649 return** and **72.4% success**. The final 500 averaged **116.226 return** and **99.8% success**.

## Final evaluation

Values are mean +/- standard deviation across five environment seeds. “Invalid actions per episode” is a count, not a rate. Success requires the environment to report a completed-task stop; merely reaching progress 1.0 does not count. The learned policy receives no automatic stop and no action mask.

| Split | Agent | Success | Standard return | Cost | Time | Steps | Invalid actions per episode | Failure/incomplete |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| test | learned | 0.630 +/- 0.000 | -27.049 +/- 0.479 | 1.599 +/- 0.013 | 2.785 +/- 0.025 | 8.366 +/- 0.029 | 0.000 +/- 0.000 | 3.760 +/- 0.020 |
| test | random | 0.393 +/- 0.027 | -25.449 +/- 2.971 | 1.232 +/- 0.090 | 2.257 +/- 0.166 | 5.169 +/- 0.357 | 0.271 +/- 0.048 | 2.201 +/- 0.221 |
| test | rule_based | 0.630 +/- 0.000 | -48.924 +/- 0.349 | 2.402 +/- 0.007 | 4.022 +/- 0.012 | 8.719 +/- 0.020 | 0.000 +/- 0.000 | 7.459 +/- 0.020 |
| test | cost_unaware | 0.971 +/- 0.011 | 99.096 +/- 5.103 | 0.980 +/- 0.056 | 1.756 +/- 0.094 | 3.511 +/- 0.154 | 0.000 +/- 0.000 | 1.109 +/- 0.204 |
| train | learned | 0.998 +/- 0.002 | 116.329 +/- 1.325 | 0.585 +/- 0.015 | 1.039 +/- 0.027 | 2.983 +/- 0.082 | 0.092 +/- 0.082 | 0.327 +/- 0.023 |
| train | random | 0.402 +/- 0.023 | -22.392 +/- 2.664 | 1.218 +/- 0.102 | 2.232 +/- 0.187 | 5.099 +/- 0.383 | 0.261 +/- 0.036 | 2.129 +/- 0.238 |
| train | rule_based | 0.900 +/- 0.000 | 77.849 +/- 0.402 | 1.017 +/- 0.009 | 1.730 +/- 0.015 | 4.448 +/- 0.024 | 0.000 +/- 0.000 | 2.148 +/- 0.024 |
| train | cost_unaware | 0.990 +/- 0.009 | 114.371 +/- 3.713 | 0.650 +/- 0.049 | 1.156 +/- 0.083 | 2.953 +/- 0.139 | 0.000 +/- 0.000 | 0.473 +/- 0.157 |

Do **not** interpret these results as learned-policy superiority over the cost-unaware baseline. On test tasks, cost-unaware has materially higher success (0.971 versus 0.630) and return (99.096 versus -27.049); the gaps exceed across-seed standard deviations. The learned policy matches the rule baseline's aggregate test success but has fewer retries/failures and higher return. Importantly, learned multi-step test success is **0%** (versus 100% on train and the fresh train validation seeds), so the policy does not generalize to Team 1's held-out multi-step ordering. The cost-unaware baseline succeeds on 92% of held-out multi-step tasks.

## Robustness Q-values

Each scenario retrains for 3,500 train-split episodes with seed 314. The query dimension is only a generic short/long word-count bucket; no query text, fixture prefix, expected answer, or expected tool is encoded. Reported choices compare the two lookup tools only.

| Scenario | Query bucket | Q retriever | Q web_search | Choice |
|---|---|---:|---:|---|
| default | short | 44.879 | 51.353 | web_search |
| default | long | 95.181 | 71.188 | retriever |
| unreliable retriever (failure 0.65) | short | 36.687 | 75.727 | web_search |
| unreliable retriever (failure 0.65) | long | 47.670 | 68.427 | web_search |
| expensive web_search (cost/time 10) | short | -28.616 | -47.052 | retriever |
| expensive web_search (cost/time 10) | long | 100.027 | 12.452 | retriever |

The long-query lookup choice switches from retriever to web_search when retriever reliability drops; the short-query choice switches from web_search to retriever when web_search becomes expensive.

## Limitations

- The encoder uses only observable structural features and last tool outcome; it deliberately does not know which tool can answer a query.
- The generic word-count bucket cannot distinguish all tool capabilities. This contributes to the held-out multi-step generalization failure; the training and test subtask sequences differ.
- The learned test multi-step policy's 0% success is a real result, not tuned away. Cost-unaware performs substantially better on that split.
- A few invalid actions remain in train evaluation; the learned policy must select `stop` itself after finishing.
- These task fixtures are small and deterministic enough that fixed baselines can be strong; the current tabular state does not fully represent subtask order/context.
