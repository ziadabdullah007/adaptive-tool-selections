# Proposed Change Requests

These are proposals only; shared schemas are unchanged.

1. Add optional `action_type` to Team 1 `info` to make reward attribution of retry/clarify/delegate explicit.
2. Remove `expected_tool` and answer diagnostics from persisted `previous_outcomes`, or add a public list that excludes diagnostic leakage.
3. Add an explicit `subtask_kind` state field. It would be safer than inferring a kind from hint input keys.
4. Report tool selection independently from output correctness. The environment can currently mark a wrong tool correct if its output matches the expected answer.
5. Add `initial_budget` or `budget_ratio` to state for budget-encoding portability across budgets.
6. Add explicit retry metadata (`retry_attempt`, `retry_helped`) to step information.
