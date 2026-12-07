# Project Structure and Module Responsibilities

This document explains where code belongs and how the main execution paths fit together.

## Source code (`src/`)

- `runtime/`: code used by the interactive application: decision agent, tool registry, RL policy loader/trainer, verification agent, and XAI.
- `environment/`: original Team 1 simulation environment and task generator.
- `rl_agent/`: original Team 2 Q-Learning implementation, baselines, state/action encoding, reward function, and benchmark evaluation.
- `shared/`: data contracts, constants, and configuration shared by the original simulation modules.

## Generated outputs

- `artifacts/models/`: policy files required by the deployed application.
- `artifacts/metrics/`: training metadata and held-out evaluation comparisons.
- `reports/team2_benchmark/`: retained experiment logs, result tables, and plots from the original Team 2 work.

Do not manually edit generated JSON/CSV files unless intentionally correcting a documented experiment. Regenerate runtime policies with `python scripts/train_runtime.py` and runtime comparison metrics with `python scripts/evaluate_runtime.py`.

## Entry points

- `app.py`: launches the Streamlit demo.
- `scripts/train_runtime.py`: trains the five-tool runtime policies.
- `scripts/evaluate_runtime.py`: evaluates saved runtime policies against a random baseline.
- `scripts/team1_smoke_demo.py`: runs a small Team 1 environment example.

## Contribution convention

1. Put runtime tool implementations in `src/runtime/tool_registry.py` or split them into `src/runtime/tools/` if the registry becomes too large.
2. Keep RL learning logic separate from the UI.
3. Put new repeatable commands in `scripts/`, not at the project root.
4. Put explanatory material in `docs/`, generated metrics in `artifacts/`, and experiment reports in `reports/`.
5. Add or update tests under `tests/` whenever behavior changes.
