# Assumptions

- `remaining_budget` is bucketed at 3.34 and 6.67 because the documented plan gives no exact encoding thresholds.
- State encoding omits task category and progress so subtask-kind decisions generalize across categories and distinct multi-step orderings.
- Lookup input strings beginning with `demo ` are categorized as `web_only`; other query-shaped hints are `shared_lookup`. This is a visible-input category, not an expected-answer/tool lookup.
- Reward coefficients are Team 2 choices; no fixed coefficients were supplied in the plan.
- A test task list is fixed with 50 tasks per category per split and seed 2026.
- Evaluation uses five repetitions with seeds 1000 through 1004.
- Retries are counted locally by the agent and reset at subtask boundaries where possible.
- `clarify` and `delegate` are treated as unnecessary control cost in the reward; the environment returns the same hint as `current_subtask()`, so neither provides extra information.
