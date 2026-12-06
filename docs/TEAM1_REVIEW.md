# Team 1 Audit

Audit commands:

- `python -m unittest discover -s tests -v`: 10 tests passed.
- `python main.py`: ran successfully. The final multi-step call was incomplete and the stop was premature.

| Requirement | Status | Evidence |
|---|---|---|
| reset/step contract | PASS | [environment/environment.py](/D:/F%20C%20U%20L%20univeristy/University/Level%204/Reinforcement-Learning/Project/team%20Sara/adaptive-tool-selection/environment/environment.py) reset and step |
| four configurable tools | PASS | tool files plus [shared/config.py](/D:/F%20C%20U%20L%20univeristy/University/Level%204/Reinforcement-Learning/Project/team%20Sara/adaptive-tool-selection/shared/config.py) |
| four categories/train-test split | PASS | [environment/task_generator.py](/D:/F%20C%20U%20L%20univeristy/University/Level%204/Reinforcement-Learning/Project/team%20Sara/adaptive-tool-selection/environment/task_generator.py) |
| state transitions/progress | PASS | step advances index and task_progress only on correct results |
| failure/incomplete simulation | PASS | tests for failure and incomplete outputs |
| unit tests | PASS | [tests/test_environment.py](/D:/F%20C%20U%20L%20univeristy/University/Level%204/Reinforcement-Learning/Project/team%20Sara/adaptive-tool-selection/tests/test_environment.py) |
| usage example | PASS | [main.py](/D:/F%20C%20U%20L%20univeristy/University/Level%204/Reinforcement-Learning/Project/team%20Sara/adaptive-tool-selection/main.py) |
| README | PASS | [README.md](/D:/F%20C%20U%20L%20univeristy/University/Level%204/Reinforcement-Learning/Project/team%20Sara/adaptive-tool-selection/README.md) |
| invalid-action handling | PASS | invalid reason and budget handling |

## Specific findings

- **LEAK:** `info["expected_tool"]` is appended to `previous_outcomes`, so previous-outcome dictionaries expose it. Team 2 never reads it and never reads task expected fields.
- **Current subtask signal:** `current_subtask()` has only an `input` dictionary. Its expression/query/operation keys are legitimate observable input shapes and are used to infer `math`, `lookup`, or `structured`.
- **Wrong-tool correctness:** correctness is based on output and input equality, not tool name. Web search fixtures can answer capital-Egypt and water-formula queries, so a wrong tool can receive a correct result. This removes tool fit as a simple correctness signal and makes cost-aware learning potentially sensitive to reward cost.
- **Split ordering:** train multi-step order is database, calculator, retriever; test order is web_search, database, calculator. Category and progress alone are insufficient because the kind sequence differs.
- **Clarify/delegate:** both return `hint=self.current_subtask()` and cost 0.1/0.2, so they provide no additional information.
- **Edge cases:** step after done raises `RuntimeError`; retry before a previous failure becomes invalid; retry is limited per subtask; stop with all subtasks complete succeeds, otherwise is premature; remaining budget stops incomplete episodes; max_steps stops after the call; step after all subtasks reached stop; same seed/generator setup is reproducible.
- **Reward injection:** `reward_fn(info)` is active and used in `step()`, with the default reward as a placeholder.

## Verdict

**PARTIAL PASS / one integration caution.** The environment is runnable and test-covered, but `previous_outcomes` leaks expected-tool data, and tool correctness is output-based rather than tool-based. No blocking schema bug or Team 1 change was required.

## Blocking bugs fixed

None.

## Non-blocking suggestions

- Remove expected-tool diagnostics from state history or clearly mark them as Team 1-only diagnostics.
- Add explicit subtask kind and retry metadata.
- Clarify whether stop at progress=1 is automatic or requires an explicit stop action.
