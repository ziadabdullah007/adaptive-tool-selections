# Team 2 Results

## Reproduction

```powershell
python -m unittest discover -s tests -v
python -m rl_agent.train --episodes 5000 --seed 42 --alpha 0.2 --gamma 0.95 --epsilon-start 0.8 --epsilon-min 0.02 --decay 0.999 --cost-penalty 10 --time-penalty 2 --out results --reward standard
python -m rl_agent.evaluate --tasks-per-category 50 --seeds 5 --q-table results/q_table.json --out results
```

Final evaluation uses 50 tasks per category (task seed 2026) and five environment repetitions (seeds 1000-1004). Each policy receives the same tasks and environment seeds.

## Reward selection on train validation only

Compared reward coefficients using 3,500-episode policies (seed 42, epsilon start 0.8, decay 0.999), two independent train-split task seeds (8675309 and 8675310), 25 tasks per category, and environment seeds 4001-4002. Test-split data was not used for coefficient selection. The evaluation metric was the same standard reward for each candidate.

| Cost penalty | Time penalty | Success | Standard return | Cost | Time | Invalid actions/episode |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.5 | 1.000 | 112.990 | 0.843 | 1.555 | 0.105 |
| 10 | 2 | 1.000 | 115.479 | 0.819 | 1.510 | 0.000 |
| 15 | 3 | 0.995 | 113.653 | 0.849 | 1.569 | 0.000 |

Selected **10/2**: it had the best validation return and lower cost/time than 2/0.5, with no invalid actions in these validation episodes. The selected final model was also checked on train-split seeds 8675309 and 8675310; each had 100% task success and 100% multi-step success. These are validation results, not held-out test results.

## Training exposure and coverage

Training oversampled `information_retrieval` to 40% of 5,000 episodes (2,003 episodes in the final run); the other categories had 985 calculation, 996 structured-query, and 1,016 multi-step episodes. The existing train fixtures in this category include lookup inputs answerable by only one lookup tool. No query content, expected tool, or expected answer is used in the encoded state. Observed lookup failures were 708 retriever and 1,224 web-search results; these totals include both deterministic fixture misses and stochastic tool failures.

The training run recorded **154/154 visited states (100%)** and **503 unique state-action pairs**, or **40.8%** of stored state-action pairs. The final evaluation-loaded Q-table recorded **84/84 stored states visited (100%)** and **233 visited state-action pairs**, or **34.7%** of stored state-action pairs. The counts are written to `results/training_stats.json` and `results/q_table.json`.

## Learning curve

The first 500 training episodes averaged **33.273 return** and **72.4% success**. The final 500 averaged **108.205 return** and **99.8% success**.

## Held-out evaluation

Values are mean +/- standard deviation across five environment seeds. “Invalid actions per episode” is a count, not a rate. Success requires an explicit successful stop; reaching progress 1.0 alone does not count. The learned policy receives no automatic stop and no action mask.

| Split | Agent | Success | Standard return | Cost | Time | Steps | Invalid actions per episode | Failure/incomplete |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| test | learned | 1.000 +/- 0.000 | 112.539 +/- 2.200 | 0.863 +/- 0.057 | 1.597 +/- 0.106 | 2.986 +/- 0.137 | 0.042 +/- 0.034 | 0.420 +/- 0.145 |
| test | random | 0.393 +/- 0.027 | -25.449 +/- 2.971 | 1.232 +/- 0.090 | 2.257 +/- 0.166 | 5.169 +/- 0.357 | 0.271 +/- 0.048 | 2.201 +/- 0.221 |
| test | rule_based | 0.630 +/- 0.000 | -48.924 +/- 0.349 | 2.402 +/- 0.007 | 4.022 +/- 0.012 | 8.719 +/- 0.020 | 0.000 +/- 0.000 | 7.459 +/- 0.020 |
| test | cost_unaware | 0.971 +/- 0.011 | 99.096 +/- 5.103 | 0.980 +/- 0.056 | 1.756 +/- 0.094 | 3.511 +/- 0.154 | 0.000 +/- 0.000 | 1.109 +/- 0.204 |
| train | learned | 1.000 +/- 0.000 | 114.721 +/- 0.755 | 0.815 +/- 0.019 | 1.504 +/- 0.035 | 2.887 +/- 0.053 | 0.000 +/- 0.000 | 0.331 +/- 0.042 |
| train | random | 0.402 +/- 0.023 | -22.392 +/- 2.664 | 1.218 +/- 0.102 | 2.232 +/- 0.187 | 5.099 +/- 0.383 | 0.261 +/- 0.036 | 2.129 +/- 0.238 |
| train | rule_based | 0.900 +/- 0.000 | 77.849 +/- 0.402 | 1.017 +/- 0.009 | 1.730 +/- 0.015 | 4.448 +/- 0.024 | 0.000 +/- 0.000 | 2.148 +/- 0.024 |
| train | cost_unaware | 0.990 +/- 0.009 | 114.371 +/- 3.713 | 0.650 +/- 0.049 | 1.156 +/- 0.083 | 2.953 +/- 0.139 | 0.000 +/- 0.000 | 0.473 +/- 0.157 |

### Test success by category

| Agent | Calculation | Information retrieval | Structured query | Multi-step |
|---|---:|---:|---:|---:|
| learned | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| random | 0.504 +/- 0.091 | 0.492 +/- 0.047 | 0.504 +/- 0.050 | 0.072 +/- 0.020 |
| rule_based | 1.000 +/- 0.000 | 0.520 +/- 0.000 | 1.000 +/- 0.000 | 0.000 +/- 0.000 |
| cost_unaware | 1.000 +/- 0.000 | 0.964 +/- 0.020 | 1.000 +/- 0.000 | 0.920 +/- 0.061 |

On this run, learned success exceeds cost-unaware by 0.029 and return by 13.443; both gaps exceed the combined reported across-seed standard deviations. This is a measured result for these synthetic fixtures, not a general performance guarantee.

## Failure-conditioned robustness Q-values

Each scenario retrains for 3,500 episodes (seed 314) on the train split. The report shows the first lookup attempt and the state after two retriever failures. No query text or expected fields enter the state.

| Scenario | Lookup attempt | Failed lookup tool history | Q retriever | Q web_search | Greedy lookup choice |
|---|---|---|---:|---:|---|
| default | first attempt | none | 63.000 | 51.900 | retriever |
| default | after retriever failures | retriever failed twice | 53.024 | 91.381 | web_search |
| unreliable_retriever (failure 0.65) | first attempt | none | 47.900 | 92.500 | web_search |
| unreliable_retriever (failure 0.65) | after retriever failures | retriever failed twice | 22.246 | 69.026 | web_search |
| expensive_web_search (cost/time 10) | first attempt | none | 19.900 | -18.600 | retriever |
| expensive_web_search (cost/time 10) | after retriever failures | retriever failed twice | -35.228 | -27.929 | web_search |

The first attempt is cost- and reliability-sensitive: the default and expensive-web cases choose retriever, while the unreliable retriever case chooses web_search. After two retriever failures, all scenarios switch to web_search. The negative values in the expensive-web configuration reflect the high web cost/time penalty.

## Limitations

- The encoder uses only task kind, budget/uncertainty buckets, last outcome reason, and the set of lookup tools that failed/incomplete/returned incorrect results since the last correct outcome. Query text, `expected_tool`, and expected answers are excluded.
- Repeated failures by the same tool collapse to a set membership signal, not a count; it indicates that the tool has failed on this subtask and supports switching.
- The training mix is generated from existing train fixtures and the environment's stochastic tools; lookup failure counts include stochastic failures as well as deterministic fixture misses.
- The result is specific to the small synthetic task/tool fixtures. The 100% test success should not be generalized beyond these held-out fixtures.
