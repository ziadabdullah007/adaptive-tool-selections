# Adaptive Tool Selection for Intelligent AI Agents

A no-Docker academic prototype demonstrating adaptive selection among five executable tools using tabular Reinforcement Learning. The project contains an interactive Streamlit demo, offline Q-Learning and SARSA training, a verification agent, evaluation artifacts, and policy explanations.

## What is included

### Five executable tools

1. **Calculator** — safe arithmetic expression evaluation (no arbitrary Python execution).
2. **LLM** — connects to a local Ollama server or an OpenAI-compatible chat API.
3. **CSV Analysis** — reads uploaded CSV files with Pandas and returns a data profile and supported summary calculations.
4. **Document Q&A** — extracts PDF/DOCX/TXT/MD text and retrieves relevant passages using lightweight lexical retrieval. It does not invent an answer when no relevant passage is found.
5. **Web Search** — uses Tavily Search API and returns source titles, URLs, and snippets.

The Python runtime is used internally by the Calculator and tool implementations. **There is no arbitrary user-code execution or Python sandbox tool.**

### Agents and RL

- **Decision Agent:** uses a trained tabular policy to select one of the five tools.
- **Verification Agent:** checks tool success, non-empty output, and execution metadata.
- **Q-Learning and SARSA:** trained offline with the same task/tool simulator and saved as JSON policies under `artifacts/`.
- **XAI:** Q-value inspection, state-feature sensitivity, and counterfactual task-kind comparisons.

The earlier `environment/` and `rl_agent/` folders are retained as the Team 1/Team 2 simulation and benchmark implementation. The `runtime/` package powers the five-tool interactive demo.

## Requirements

- Python 3.10 or newer
- Internet connection only for installing packages, live Web Search, and hosted LLM APIs
- For local LLM inference: Ollama installed and running separately with a model pulled (e.g. `ollama pull qwen2.5:7b`)

## Setup — Windows PowerShell (no Docker)

```powershell
# 1. Open the project folder
cd adaptive-tool-selection

# 2. Create and activate a virtual environment
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Train both RL policies (offline; done once or when retraining)
python train_runtime.py --episodes 12000 --seed 42 --out artifacts

# 5. Generate held-out policy comparison metrics
python evaluate_runtime.py

# 6. Run the interactive web demo
streamlit run app.py
```

Then open the local URL printed by Streamlit (usually `http://localhost:8501`).

## Configure the LLM tool

### Option A — Ollama

Start Ollama and pull a model:

```powershell
ollama pull qwen2.5:7b
```

Set environment variables before launching Streamlit:

```powershell
$env:LLM_PROVIDER="ollama"
$env:OLLAMA_BASE_URL="http://localhost:11434"
$env:OLLAMA_MODEL="qwen2.5:7b"
streamlit run app.py
```

### Option B — OpenAI-compatible API

```powershell
$env:LLM_PROVIDER="openai_compatible"
$env:LLM_API_KEY="YOUR_API_KEY"
$env:LLM_BASE_URL="https://api.openai.com/v1"
$env:LLM_MODEL="gpt-4o-mini"
streamlit run app.py
```

Never commit API keys to Git or put them in frontend code.

## Configure Web Search

Get a Tavily API key and set it in the terminal before starting the app:

```powershell
$env:TAVILY_API_KEY="YOUR_TAVILY_API_KEY"
streamlit run app.py
```

Web Search requires this key. Other local tools work without it.

## Training and evaluation commands

```powershell
python train_runtime.py --episodes 12000 --seed 42 --out artifacts
python evaluate_runtime.py
```

Training is offline and does not run for each user request. The web app loads the saved JSON policy for inference. `artifacts/algorithm_comparison.json` and `.csv` contain held-out synthetic evaluation metrics for Q-Learning, SARSA, and a random baseline.

The original Team 2 simulation can also be reproduced separately:

```powershell
python -m unittest discover -s tests -v
python -m rl_agent.train --episodes 5000 --seed 42 --out results
python -m rl_agent.evaluate --tasks-per-category 50 --seeds 5 --q-table results/q_table.json --out results
```

## Project structure

```text
adaptive-tool-selection/
├── app.py                         # Streamlit web interface
├── train_runtime.py               # Train Q-Learning and SARSA policies
├── evaluate_runtime.py            # Held-out policy comparison
├── runtime/
│   ├── agent.py                   # Decision agent and task routing
│   ├── tool_registry.py            # Five real tool implementations
│   ├── rl_training.py              # Q-Learning and SARSA policies
│   ├── verification.py             # Verification agent
│   └── explainability.py           # Feature sensitivity and counterfactuals
├── artifacts/                      # Trained policies and evaluation outputs
├── environment/                    # Team 1 simulation environment
├── rl_agent/                       # Team 2 Q-Learning benchmark implementation
├── results/                        # Existing benchmark results and plots
├── shared/                         # Shared simulation schemas/configuration
└── tests/                          # Unit tests
```

## Important scope and limitations

- This is an academic demo, not a commercial multi-user SaaS product.
- The current interactive task parser is intentionally lightweight: file extension identifies CSV/document tasks; simple text patterns identify calculation/web tasks; other text tasks route to the LLM.
- The five-tool runtime policy is trained on a controlled synthetic task/tool environment. Report the synthetic nature of these experiments honestly; it is not evidence of universal performance on arbitrary user requests.
- Document retrieval is lightweight lexical retrieval, not a production vector database. The tool returns supporting passages and does not fabricate citations.
- CSV analysis currently provides safe profiling and supported summaries, not arbitrary SQL or Python execution.
- Web Search needs Tavily credentials; LLM needs Ollama or an API provider.
- For a hosted demo, deploy the Streamlit app on a Python app host and configure secrets/environment variables there. No Docker is required.

## Tests

```powershell
python -m unittest discover -s tests -v
```

### Current runtime evaluation snapshot

With the included 12,000-episode policies and a held-out 1,000-episode stochastic synthetic evaluation (seed 2026):

| Policy | Task success rate | Average cumulative reward | Average tool calls |
|---|---:|---:|---:|
| Q-Learning | 99.3% | 16.028 | 1.086 |
| SARSA | 99.3% | 16.028 | 1.086 |
| Random baseline | 48.0% | -17.679 | 2.482 |

These numbers are reproduced in `artifacts/algorithm_comparison.json` and `artifacts/algorithm_comparison.csv`. Q-Learning and SARSA reached the same greedy decisions on this compact task/state design; equal metrics are a valid observed outcome, not evidence that the algorithms are identical. All figures are limited to the synthetic benchmark described above.
