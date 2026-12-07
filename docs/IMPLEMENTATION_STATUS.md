# Implementation Status

## Current runtime

- FastAPI backend and React + TypeScript + Vite frontend.
- Exactly three agents: LLM-powered Planner, RL Tool Selection, and independent Verification.
- One shared LLM gateway is used by the Planner and the standalone LLM Tool.
- The Planner creates ordered goals, dependencies, and completion criteria only; it never assigns tools.
- The RL policy is the sole tool/action selector.
- Five tools: Calculator, LLM, CSV Analysis, Document Q&A, and Tavily Web Search.
- Q-Learning and SARSA policies are trained offline using `training/train_policies.py`; the API loads saved policy JSON files and does not train on user requests.
- Frontend now displays the LLM-generated execution plan and removes nonfunctional placeholder navigation items.
- API credentials are configured in `backend/.env`; `/health` exposes only configured/not-configured flags, never secret values.
- The delivered runtime is deduplicated: superseded Team 1/Team 2 snapshots, legacy runtime copies, old Streamlit prototype, and historical generated policy/result copies are excluded.
- `artifacts/` starts empty; local training and evaluation commands create the policy and metric files.

## Local API configuration

- Shared LLM: `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` (or Ollama variables).
- Tavily: `TAVILY_API_KEY`.
- Template: `backend/.env.example`; local secret file: `backend/.env`.

## Known limitations

- Planner output must be valid JSON matching its prompt schema; invalid output fails visibly.
- Document Q&A currently retrieves lexical evidence passages; vector RAG is not implemented in this runtime.
- Synthetic RL metrics do not establish real-world task success.
- Frontend production build could not be verified here because `npm install` timed out while accessing the package registry. Run `npm install` and `npm run build` locally.

## Verification performed for this revision

- Backend tests in the previous code revision: **41 passed**; rerun locally after installing dependencies.
- Python compile check: passed.
- Frontend dependency installation: timed out; production build remains unverified.
- No RL training was run while preparing this revision. Run the training commands locally to generate your policy and metric files.
