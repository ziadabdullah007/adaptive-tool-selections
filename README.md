# Adaptive Tool Selection for Intelligent AI Agents

An academic research prototype using exactly three agents, an RL-based adaptive tool selector, five tools, explainability, and a React web interface.

## Agent responsibilities

- **Planner Agent (LLM-powered):** uses the configured LLM API to understand the request and produce ordered subtasks, dependencies, and completion criteria. It does not select or recommend tools.
- **Tool Selection Agent (RL):** Q-Learning or SARSA policy is the only component that selects the next tool/action from the current execution state and feedback.
- **Verification Agent:** independently checks tool execution and evidence and returns `VERIFIED`, `FAILED`, or `UNCERTAIN`. It does not choose a replacement tool.
- **Orchestrator / Shared State / Tool Registry:** supporting runtime components, not additional agents.

The same configured LLM endpoint and model are used for both the Planner and the standalone **LLM Tool**. The RL agent may select that LLM Tool just like any of the other four tools.

## Five tools

1. Calculator
2. LLM Tool (same configured model as Planner)
3. CSV Analysis (Pandas)
4. Document Q&A (PDF, DOCX, TXT, MD lexical retrieval)
5. Web Search (Tavily API)

## Project structure

```text
backend/app/
  agents/             # Planner, RL Tool Selection, Verification
  api/routes/         # FastAPI endpoints
  core/               # configuration and shared task state
  explainability/     # SHAP + rule-based explanations
  orchestration/      # execution coordinator
  rl/                 # Q-Learning/SARSA policy and environment
  services/           # shared LLM API client
  tools/              # five tools + registry
  evaluation/         # runtime evaluation metrics
  schemas/            # API contracts
frontend/src/         # React + TypeScript interface and components
training/             # local offline policy training/evaluation scripts
artifacts/            # included trained policies + evaluation outputs; retraining is optional
docs/                 # architecture, evaluation protocol, implementation status
```

## Windows setup

### 1. Configure API keys

Copy the environment template once:

```powershell
Copy-Item backend\.env.example backend\.env
```

Open **`backend/.env`** and enter your credentials. Do not put real keys in source files or commit the `.env` file.

**LLM API — used by both Planner and LLM Tool:**

```env
LLM_PROVIDER=openai_compatible
LLM_API_KEY=YOUR_PROVIDER_API_KEY
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=YOUR_MODEL_ID_FROM_PROVIDER_CONSOLE
```

For another OpenAI-compatible provider, keep the provider's API key, base URL, and model together in these same three variables. The base URL should be the provider's API root, normally ending in `/v1` (the application adds `/chat/completions`).

**Web Search API — Tavily:**

```env
TAVILY_API_KEY=YOUR_TAVILY_API_KEY
```

**Optional local Ollama instead of an LLM API:**

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
```

Planner and LLM Tool will use the same Ollama model in this mode. Restart the backend after changing `.env`.

### 2. Install dependencies and train RL policies locally

From the project root (the folder containing `training`, `backend`, and `frontend`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The ZIP includes trained Q-Learning and SARSA policy files in `artifacts/models/`. You can use them immediately. To retrain both policies locally and overwrite the included files:

```powershell
python training\train_policies.py --episodes 20000 --seed 42
```

The training script creates/overwrites the two policy files under `artifacts/models/` and writes training history, held-out evaluation metrics, and detailed evaluation records under `artifacts/metrics/`.

To evaluate the saved policies without retraining (same held-out scenarios for both algorithms):

```powershell
python training\evaluate_policies.py --episodes 2000 --seed 2026
```

Evaluation outputs are written under `artifacts/metrics/`. These are synthetic-environment research metrics, not measured real-world task success.

### 3. Start the backend

```powershell
$env:PYTHONPATH = "$PWD\backend"
uvicorn app.main:app --reload --app-dir backend
```

- API health/config status: http://localhost:8000/health
- Interactive API docs: http://localhost:8000/docs

### 4. Start the frontend

Open a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Keep both terminals running.

## Tests

```powershell
$env:PYTHONPATH = "$PWD\backend"
pytest -q backend\tests
```

The backend test suite includes Planner, Verification, policy loading/selection, and API upload/run tests.

## Known research limitations

- The Planner is LLM-powered but depends on the configured endpoint returning schema-compliant JSON. Invalid planning output is reported as an error rather than silently replaced with heuristic planning.
- Document Q&A currently retrieves lexical evidence passages; it is not a full vector RAG implementation.
- Live Web Search requires a Tavily key; LLM planning and LLM tool execution require the configured LLM endpoint.
- RL training/evaluation uses a synthetic environment. Report its results as simulation results, not as real-world performance.
- The active application is the FastAPI + React implementation under `backend/` and `frontend/`. Superseded Team 1/Team 2 code snapshots, duplicate legacy runtimes, the old Streamlit prototype, and duplicate generated result copies are excluded from this clean package. Historical team reports and the Team 2 benchmark report are retained as research references.
- No Streamlit or Docker is used by the active application.


## Research dashboards

The React workspace now has separate navigation views for Agent Playground, Evaluation, SHAP Insights, and Rule-based Audit. Evaluation reads the saved held-out comparison and training history; it reports success rate, average cumulative reward, average episode length (tool calls per task), and convergence trends. Execution time and hardware resource utilization are marked as uncollected because the current training artifacts do not record them.

SHAP Insights displays per-decision Kernel SHAP contributions to the selected action Q-value, base and predicted Q-values, and the policy Q-value comparison. Rule-based Audit aggregates the actual verification checks from the latest task trace. Both explainability dashboards require a task run in the current browser session.
