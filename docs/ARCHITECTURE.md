# System Architecture

## Agents (exactly three)

| Agent | Responsibility | Explicit boundary |
|---|---|---|
| Planner Agent | Extracts the goal, decomposes explicit subtasks, records constraints and completion criteria | Does not assign tools or select an execution sequence |
| Tool Selection Agent | Encodes the live task state and selects one action using the loaded Q-Learning or SARSA policy | It is the only component that selects tools |
| Verification Agent | Checks tool success, output presence and execution metadata; returns VERIFIED / FAILED / UNCERTAIN with evidence | Does not choose a replacement tool |

The Orchestrator, Shared Task State, Tool Registry, Dispatcher (registry execution), RL Environment and API are supporting components, not agents.

## Runtime flow

1. FastAPI receives the request and uploaded files.
2. Planner creates a goal-oriented plan and completion criteria.
3. Orchestrator stores the plan in TaskState.
4. Tool Selection Agent builds a state from intent, available file types, remaining subtasks, previous tool, verification state and attempt count.
5. The saved RL policy selects one of five tools or STOP.
6. Tool Registry executes only the selected tool.
7. Verification Agent independently checks the result and provides feedback.
8. On failure/uncertainty, the updated state is passed back to the RL policy for another decision, up to the configured attempt limit.
9. On verified completion, the next Planner subtask is processed; after all subtasks are verified, RL makes a terminal STOP decision.
10. The API returns the plan, execution trace, results, verification evidence and explanations to React.

## RL state and actions

State features: task intent, CSV availability, document availability, remaining subtask count, previous tool, verification status and attempt count.

Actions: `calculator`, `llm`, `csv_analysis`, `document_qa`, `web_search`, `stop`.

The Planner's intent label is a state feature, not a tool assignment. The RL policy selects the actual tool. Training uses a synthetic environment with modeled tool compatibility, reliability and cost. Policies are trained offline and loaded for online inference; the app does not train on user requests.

## XAI

- SHAP KernelExplainer explains the selected action's Q-value function using the encoded state features.
- Rule-based explanations report Planner decomposition and Verification checks/evidence.

## Web application

React + TypeScript + Vite communicates with FastAPI through REST endpoints. The API currently exposes `/health` and `/api/tasks/run`; interactive API documentation is at `/docs`.
