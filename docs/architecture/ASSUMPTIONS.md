# Assumptions

- `remaining_budget` is bucketed at 3.34 and 6.67 because the documented plan gives no exact encoding thresholds.
- State encoding omits task category and progress so subtask-kind decisions generalize across categories and distinct multi-step orderings.
- Query text and word counts are not encoded.
- The set of lookup tools that failed, returned incomplete output, or returned incorrect output is derived from outcome reasons and result tool names since the latest correct outcome; it resets after a correct subtask.
- Training samples the existing information-retrieval category twice as often as any other category so the existing web-only lookup fixture is observed without reading expected tool/answer data.
- Reward coefficients are Team 2 choices; no fixed coefficients were supplied in the plan.
- A test task list is fixed with 50 tasks per category per split and seed 2026.
- Evaluation uses five repetitions with seeds 1000 through 1004.
- Retries are counted locally by the agent and reset at subtask boundaries where possible.
- `clarify` and `delegate` are treated as unnecessary control cost in the reward; the environment returns the same hint as `current_subtask()`, so neither provides extra information.
