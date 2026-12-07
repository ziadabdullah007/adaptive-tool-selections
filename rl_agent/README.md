# Team 2 - RL Agent

## Setup

Use Python 3.9+ from the repository root. No external packages are required. Matplotlib is optional; plots are skipped when it is unavailable.

```powershell
python -m unittest discover -s tests -v
python -m rl_agent.train --episodes 5000 --seed 42 --out results
python -m rl_agent.evaluate --tasks-per-category 50 --seeds 5 --q-table results/q_table.json --out results
```

The standard reward defaults to cost penalty 10 and time penalty 2. Override with `--cost-penalty` and `--time-penalty` when training.

## State encoding

`encode_state(state, subtask_hint, retries_used)` returns:
`(subtask_kind, budget_bucket, uncertainty_bucket, last_reason, failed_lookup_tools, retries_used)`.
It intentionally omits category/progress and query content so subtask decisions transfer across task categories and multi-step orderings. Hint keys map to `math`, `lookup`, `structured`, or `none`. The failed lookup-tool set is collected from outcomes since the latest correct result and resets at the next subtask. Raw task IDs, operands, query text, keys, expected tools, and expected answers are never encoded.

Training oversamples the existing information-retrieval category (40% of episodes) so web-only train fixtures produce observable retriever misses. `results/training_stats.json` records category exposure, lookup failures, and Q-table state/action coverage.

## Actions

Actions are fixed and ordered: the four `tool:*` actions, then `retry`, `clarify`, `delegate`, and `stop`. `action_to_dict()` maps an action index to the shared environment dictionary.
The learned agent is not auto-stopped at completion; it must choose `stop` itself. Training and evaluation do not use `valid_actions()` masking.

## Reward

The standard reward gives strong completion bonuses and penalizes cost, virtual time, failures, incomplete or incorrect results, invalid actions, unnecessary control actions, and premature stopping. The cost-unaware reward uses the same coefficients except cost and time. Successful completion is worth substantially more than stopping or taking fewer actions.

## Policy API

```python
policy = load_policy("results/q_table.json")
action, info = policy.act(state, current_subtask)
```

`info` contains `encoded_state`, `q_values` keyed by action name, `chosen_action`, and `ranked_alternatives`. The policy is greedy and performs no learning or exploration. Team 3 should use this API rather than implement a competing policy.

## Baselines

- **RandomAgent**: uniformly random fixed action.
- **RuleBasedAgent**: calculator for math, database for structured queries, retriever for lookup; one retry after a failed/incomplete/incorrect result; stop after the final subtask.
- **CostUnawareAgent**: chooses the lookup tool with the highest configured success probability, tries the other lookup tool after a failure, and ignores cost/time.
