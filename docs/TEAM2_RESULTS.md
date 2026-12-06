# Team 2 Results

## Commands and seeds

```powershell
python -m unittest discover -s tests -v
python -m rl_agent.train --episodes 5000 --seed 42 --alpha 0.2 --gamma 0.95 --epsilon-start 0.2 --epsilon-min 0.02 --decay 0.995 --out results --reward standard
python -m rl_agent.evaluate --tasks-per-category 50 --seeds 5 --q-table results/q_table.json --out results
```

Evaluation tasks use seed 2026; repeated environment seeds are 1000-1004. Test tasks and seeds are identical for every policy.

## Learning curve

The first 500 training episodes averaged **113.920 return** with **96.8% success**. The final 500 averaged **119.110 return** with **99.2% success**. This is measured improvement in both average return and success rate.

## Held-out comparison

| Split | Agent | Success | Standard return | Cost | Time | Steps | Invalid actions per episode | Failure/incomplete |
|---|---|---|---|---|---|---|---|---|
| test | learned | 0.993 +/- 0.004 | 111.233 +/- 1.789 | 0.875 +/- 0.037 | 1.607 +/- 0.069 | 3.619 +/- 0.102 | 0.163 +/- 0.017 | 0.955 +/- 0.114 |
| test | random | 0.394 +/- 0.028 | -12.206 +/- 2.229 | 1.232 +/- 0.090 | 2.257 +/- 0.166 | 5.169 +/- 0.357 | 0.271 +/- 0.048 | 2.201 +/- 0.221 |
| test | rule_based | 0.630 +/- 0.000 | -23.672 +/- 0.278 | 2.402 +/- 0.007 | 4.022 +/- 0.012 | 8.719 +/- 0.020 | 0.000 +/- 0.000 | 7.459 +/- 0.020 |
| test | cost_unaware | 0.971 +/- 0.011 | 109.572 +/- 4.539 | 0.980 +/- 0.056 | 1.756 +/- 0.094 | 3.511 +/- 0.154 | 0.000 +/- 0.000 | 1.109 +/- 0.204 |
| train | learned | 0.998 +/- 0.002 | 120.508 +/- 0.991 | 0.664 +/- 0.018 | 1.180 +/- 0.035 | 3.126 +/- 0.052 | 0.000 +/- 0.000 | 0.630 +/- 0.056 |
| train | random | 0.403 +/- 0.024 | -9.302 +/- 1.922 | 1.218 +/- 0.102 | 2.232 +/- 0.187 | 5.099 +/- 0.383 | 0.261 +/- 0.036 | 2.129 +/- 0.238 |
| train | rule_based | 0.900 +/- 0.000 | 88.581 +/- 0.312 | 1.017 +/- 0.009 | 1.730 +/- 0.015 | 4.448 +/- 0.024 | 0.000 +/- 0.000 | 2.148 +/- 0.024 |
| train | cost_unaware | 0.990 +/- 0.009 | 121.309 +/- 3.201 | 0.650 +/- 0.049 | 1.156 +/- 0.083 | 2.953 +/- 0.139 | 0.000 +/- 0.000 | 0.473 +/- 0.157 |

The learned policy and cost-unaware baseline both substantially outperform random and the fixed rule baseline on test success and return. Learned test success is 99.3%; the test multi-step success is 97.6%. Invalid values are **invalid actions per episode**, not a rate. Training and evaluation force a stop once progress is complete, avoiding the previous post-completion tool call.

The state now omits category/progress so subtask-kind decisions transfer between task categories and multi-step orderings. Validation used fresh train-split task seeds 8675309 and 8675310 (not test data); learned success was 100% on both 200-task sets, including 100% success on multi-step tasks for each seed.

## Robustness

The robustness experiment retrains three policies with seed 314 under default, unreliable-retriever, and expensive-web-search configurations. On the shared-lookup fixture, the selected lookup tool changes from retriever (default) to web_search when retriever reliability drops to 0.5. With expensive web search, the learned choice remains web_search; it did not adapt to that scenario. Lookup-tool comparisons rank only retriever and web_search actions.

## Analysis and limitations

- The task fixtures are small and subtask kinds make tool choice almost deterministic.
- The test split changes multi-step order and operands, and the tiny state space must generalize across that sequence.
- Lookup type is categorized from visible query shape (`web_only` versus `shared_lookup`); this categorization is based on the small synthetic fixtures.
- Some invalid actions remain during held-out evaluation, but no tool call is made after task completion.
- The cost-unaware baseline now chooses by configured success probability and tries the other lookup tool after failure; it is not the same policy as the rule baseline.
