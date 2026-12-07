# Adaptive Tool Selection for Intelligent AI Agents

Academic research demo for adaptive selection and execution of five tools using tabular Reinforcement Learning. The project includes Q-Learning and SARSA training, a two-agent runtime (Decision Agent + Verification Agent), XAI explanations, evaluation artifacts, and a Streamlit interface.

> **No Docker is used or required.** Run locally with Python, or deploy the Streamlit app to a Python application host.

## 1. Project capabilities

### Executable tools

| Tool | Implementation | Purpose |
|---|---|---|
| Calculator | Safe AST-based arithmetic | Mathematical calculations without arbitrary Python execution |
| LLM | Ollama or OpenAI-compatible API | Text generation, explanation, summarization |
| CSV Analysis | Pandas | CSV profiling and supported summary calculations |
| Document Q&A | PDF/DOCX/TXT/MD extraction + lexical retrieval | Retrieve relevant document passages for a question |
| Web Search | Tavily Search API | Search the web and return source titles, URLs, and snippets |

### Agents and learning

- **Decision Agent:** loads a trained policy and selects a tool based on the encoded task state.
- **Verification Agent:** checks tool success, output presence, and execution metadata.
- **Q-Learning and SARSA:** train offline in a controlled synthetic task/tool environment. Policies are saved and loaded for online inference.
- **XAI:** displays Q-values, feature sensitivity, and counterfactual task-kind comparisons for the selected policy state.

The earlier Team 1 simulation and Team 2 benchmark code are retained under `src/environment/`, `src/rl_agent/`, and `src/shared/`.

## 2. Folder structure

```text
adaptive-tool-selection/
├── app.py                         # Streamlit application entry point
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment-variable template (no secrets)
├── README.md                      # Setup and usage guide
│
├── src/                           # Application and research source code
│   ├── runtime/                    # Live agents, tools, RL policies, XAI, verification
│   ├── environment/                # Team 1 RL environment and task generator
│   ├── rl_agent/                   # Team 2 RL algorithms, baselines and evaluation
│   └── shared/                     # Shared schemas, constants and simulation config
│
├── scripts/                       # Repeatable command-line entry points
│   ├── train_runtime.py            # Train Q-Learning and SARSA for live demo
│   ├── evaluate_runtime.py         # Held-out evaluation and algorithm comparison
│   └── team1_smoke_demo.py         # Team 1 environment smoke example
│
├── artifacts/                     # Generated model and metric artifacts
│   ├── models/                     # Saved Q-Learning and SARSA policies
│   └── metrics/                    # Training summary and runtime comparison metrics
│
├── reports/                       # Existing Team 2 experiment outputs and plots
│   └── team2_benchmark/
│
├── docs/                           # Project documentation and team reports
│   ├── architecture/
│   └── team_reports/
│
└── tests/                          # Unit tests for environment, RL and runtime
```

## 3. Requirements

- Python 3.10+
- Windows PowerShell, macOS Terminal, or Linux shell
- Internet access for package installation, live web search, and hosted LLM APIs
- Optional: Ollama installed and running separately for local LLM inference

## 4. Setup on Windows (PowerShell)

Run commands from the project root (the folder containing `app.py`):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Train and evaluate the RL policies

Training is performed offline. It is not repeated for every user request.

```powershell
python scripts/train_runtime.py --episodes 12000 --seed 42
python scripts/evaluate_runtime.py
```

Outputs:

- `artifacts/models/q_learning_policy.json`
- `artifacts/models/sarsa_policy.json`
- `artifacts/metrics/training_summary.json`
- `artifacts/metrics/algorithm_comparison.json`
- `artifacts/metrics/algorithm_comparison.csv`

## 6. Run the application

```powershell
streamlit run app.py
```

Streamlit prints a local URL, normally `http://localhost:8501`.

## 7. Configure optional external services

### Ollama (local model)

Install and start Ollama separately, then pull a model:

```powershell
ollama pull qwen2.5:7b
$env:LLM_PROVIDER="ollama"
$env:OLLAMA_BASE_URL="http://localhost:11434"
$env:OLLAMA_MODEL="qwen2.5:7b"
streamlit run app.py
```

### OpenAI-compatible API

Set credentials in the terminal or deployment secrets. Do not commit keys or place them in frontend code:

```powershell
$env:LLM_PROVIDER="openai_compatible"
$env:LLM_API_KEY="YOUR_API_KEY"
$env:LLM_BASE_URL="https://api.openai.com/v1"
$env:LLM_MODEL="gpt-4o-mini"
streamlit run app.py
```

### Web Search

```powershell
$env:TAVILY_API_KEY="YOUR_TAVILY_API_KEY"
streamlit run app.py
```

Calculator and CSV/document tools can be used without LLM or Web Search credentials.

## 8. Run tests

```powershell
python -m unittest discover -s tests -v
```

Run the original Team 1 environment example:

```powershell
python scripts/team1_smoke_demo.py
```

Re-run the original Team 2 simulation benchmark if required:

```powershell
python -m rl_agent.train --episodes 5000 --seed 42 --out reports/team2_benchmark
python -m rl_agent.evaluate --tasks-per-category 50 --seeds 5 --q-table reports/team2_benchmark/q_table.json --out reports/team2_benchmark
```

For these module commands, set the source folder on the Python path first:

```powershell
$env:PYTHONPATH = "src"
```

## 9. Deployment (no Docker)

Deploy `app.py` as a Python/Streamlit application. Install dependencies from `requirements.txt`, include the `src/`, `artifacts/`, and `app.py` files, and configure optional API credentials through the host's secrets/environment-variable settings. The saved policies are loaded for inference; training can be run separately using `scripts/train_runtime.py`.

For a temporary academic demo, local SQLite or persistent storage is not required by the current app. If the hosting provider uses ephemeral storage, do not rely on uploaded temporary files surviving after a request or app restart.

## 10. Research limitations (report honestly)

- The runtime policy is trained on a controlled synthetic task/tool simulator. Its metrics describe that benchmark, not universal performance on arbitrary user requests.
- The current live task-kind inference is lightweight and rule-based; the RL policy selects among tools after the task state is encoded. This limitation should be stated in the report and addressed in future work if a richer state representation is implemented.
- Document Q&A currently uses lexical passage retrieval rather than a full embedding/vector RAG pipeline.
- CSV Analysis supports safe profiling and predefined summaries; it does not execute arbitrary SQL or Python supplied by users.
- Web Search requires a Tavily API key. The LLM tool requires Ollama or a compatible API.
- The app is an academic demonstration, not a commercial multi-user service.
