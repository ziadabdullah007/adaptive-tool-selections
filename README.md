# Team 1 — Sara & Rawan
Environment & Tool Simulation for Adaptive Tool Selection.

## Setup
Python 3.9+; no external packages or APIs. From repository root run `python main.py` and `python -m unittest discover -s tests -v`.
Google Colab: upload team Sara.zip, run `!unzip -o 'team Sara.zip'`, then `%cd adaptive-tool-selection`, then the two commands above prefixed with `!`.

## Integration
Environment(seed, tool_config, budget, max_steps, max_retries, reward_fn) exposes reset(task=None, category=None, split='train') -> state and step(action) -> (next_state, reward, done, info). See shared/schemas.py. current_subtask() supplies input without revealing the expected answer. The generator produces unique IDs within one generator instance, four categories and distinct train/test fixtures. Each tool exposes execute(input_data); cost and delay are simulated, not real waiting. Incomplete outputs have success=True but incomplete=True and no usable output. Failure returns success=False. Correctness is checked against the task fixture; correct subtasks advance progress. Stop finalizes a completed task; early stop is unsuccessful. Retry repeats the last unsuccessful call, bounded per subtask. Clarify/delegate return a hint and incur a small cost; real agent coordination belongs to Team 3. The example uses known task steps solely to demonstrate the environment, not as an RL policy.

## Assumptions to confirm with all teams
The document does not specify numerical parameters, exact task inputs, or reward coefficients. shared/config.py contains editable proposed defaults; the default reward is a smoke-test placeholder, and Team 2 should inject its agreed reward via reward_fn(info). The result adds an incomplete flag and info contains diagnostic fields; approve these extensions before freezing the contract. Database is an in-memory structured dataset and web results are static synthetic fixtures, not real web data. No other team's modules are included. main.py and README.md are integration examples; coordinate shared-file changes before merging.

## GitHub handoff
Create a feature branch (suggested `feature/team1-environment`), copy the files into the existing repository preserving paths, run tests, commit and open a pull request targeting develop. Shared files require team approval; review and merge must be performed in the actual repository.

## Schema correction
Action requires action_type only at the dictionary level; tool calls require tool_name and input at runtime. ToolResult includes the required incomplete flag. These proposed shared definitions still require all-team approval. Tests cover required/optional keys and result keys for all four tools.

## Team 2

The tabular Q-learning agent, baselines, training/evaluation CLI, policy API, and measured results are documented in [rl_agent/README.md](rl_agent/README.md). Final audit and results are in [docs/TEAM1_REVIEW.md](docs/TEAM1_REVIEW.md) and [docs/TEAM2_RESULTS.md](docs/TEAM2_RESULTS.md).
