from __future__ import annotations
import json
import os
import tempfile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from runtime.agent import AdaptiveToolAgent
from runtime.rl_training import TabularAgent, train_both

ARTIFACTS = ROOT / "artifacts" / "models"
METRICS = ROOT / "artifacts" / "metrics"

st.set_page_config(page_title="Adaptive Tool Selection", page_icon="🧠", layout="wide")
st.title("Adaptive Tool Selection for Intelligent AI Agents")
st.caption("A research demo: an RL policy selects tools, a verification agent checks results, and XAI exposes the decision logic.")

with st.sidebar:
    st.header("Agent Configuration")
    algorithm = st.selectbox("RL Algorithm", ["q_learning", "sarsa"], format_func=lambda x: "Q-Learning" if x == "q_learning" else "SARSA")
    policy_path = ARTIFACTS / f"{algorithm}_policy.json"
    st.divider()
    st.subheader("LLM / Search configuration")
    st.caption("Set these environment variables before launching the app:")
    st.code("LLM_PROVIDER=ollama\nOLLAMA_BASE_URL=http://localhost:11434\nOLLAMA_MODEL=qwen2.5:7b\nTAVILY_API_KEY=...", language="bash")
    st.caption("For an API provider, set LLM_PROVIDER=openai_compatible, LLM_API_KEY, and optionally LLM_BASE_URL / LLM_MODEL.")

if not (ARTIFACTS / "q_learning_policy.json").exists() or not (ARTIFACTS / "sarsa_policy.json").exists():
    st.warning("Trained policies were not found. Train them once before using the demo.")
    if st.button("Train Q-Learning and SARSA policies"):
        with st.spinner("Training both policies..."):
            summary = train_both(ARTIFACTS, episodes=12000, seed=42)
            METRICS.mkdir(parents=True, exist_ok=True)
            (METRICS / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        st.success("Training completed.")
        st.json(summary)
    st.stop()

policy = TabularAgent.load(policy_path)
agent = AdaptiveToolAgent(policy)

playground, monitor, evaluation, xai = st.tabs(["Agent Playground", "Execution Monitor", "Training & Evaluation", "XAI Dashboard"])

with playground:
    st.subheader("Give the agent a task")
    task = st.text_area("Task", placeholder="Examples: Calculate 125 * 14. | Summarize the key points of this document. | Search for the latest updates about ...", height=110)
    uploaded = st.file_uploader("Optional input files (CSV / PDF / DOCX / TXT)", type=["csv", "pdf", "docx", "txt", "md"], accept_multiple_files=True)
    if st.button("Run Adaptive Agent", type="primary"):
        saved_path = None
        try:
            saved_paths = []
            for item in (uploaded or []):
                suffix = Path(item.name).suffix.lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                    temp.write(item.getvalue())
                    saved_paths.append(temp.name)
            with st.spinner("The RL agent is selecting and executing tools..."):
                run_result = agent.run_multi(task, saved_paths) if len(saved_paths) > 1 else agent.run(task, saved_paths[0] if saved_paths else None)
            st.session_state["last_run"] = run_result
            if run_result.get("multi_step"):
                st.success(f"Completed {len(run_result['steps'])} adaptive tool steps.")
                for index, step in enumerate(run_result["steps"], start=1):
                    with st.expander(f"Step {index}: {step['selected_tool']}", expanded=index == len(run_result['steps'])):
                        st.json(step["result"]["output"])
                        st.write(step["verification"]["message"])
            else:
                st.success(f"Selected tool: {run_result['selected_tool']}")
                st.subheader("Tool Output")
                st.json(run_result["result"]["output"])
                st.subheader("Verification Agent")
                st.write(run_result["verification"]["message"])
                st.json(run_result["verification"]["checks"])
        except Exception as exc:
            st.error(f"Execution failed: {exc}")
        finally:
            for path in locals().get("saved_paths", []):
                if os.path.exists(path):
                    os.unlink(path)

with monitor:
    st.subheader("Latest execution trace")
    last = st.session_state.get("last_run")
    if last:
        if last.get("multi_step"):
            for index, step in enumerate(last["steps"], start=1):
                st.write({"step": index, "task_kind": step["task_kind"], "selected_tool": step["selected_tool"],
                          "execution_time_seconds": round(step["result"].get("execution_time", 0), 4),
                          "verified": step["verification"]["verified"]})
        else:
            st.write({"inferred_task_kind": last["task_kind"], "selected_tool": last["selected_tool"],
                      "execution_time_seconds": round(last["result"].get("execution_time", 0), 4),
                      "execution_cost": last["result"].get("execution_cost", 0),
                      "verified": last["verification"]["verified"]})
            st.json(last["result"])
    else:
        st.info("Run a task in Agent Playground to populate the execution trace.")
    st.markdown("**Available tools**")
    st.write(["Calculator", "LLM", "CSV Analysis", "Document Q&A", "Web Search"])

with evaluation:
    st.subheader("Training artifacts")
    summary_file = METRICS / "training_summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        st.json(summary)
    selected_summary = summary.get(algorithm, {}) if summary_file.exists() else {}
    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithm", "Q-Learning" if algorithm == "q_learning" else "SARSA")
    c2.metric("Training episodes", selected_summary.get("episodes", "—"))
    c3.metric("Visited states", selected_summary.get("visited_states", "—"))
    comparison_file = METRICS / "algorithm_comparison.json"
    if comparison_file.exists():
        comparison = json.loads(comparison_file.read_text(encoding="utf-8"))
        st.markdown("**Held-out synthetic evaluation (1,000 episodes per policy)**")
        st.dataframe([{"Algorithm": name, **metrics} for name, metrics in comparison.items()], use_container_width=True)
    st.info("The policies are trained offline and loaded for online inference. Training is not repeated for each user request.")
    if st.button("Retrain both policies"):
        with st.spinner("Training..."):
            new_summary = train_both(ARTIFACTS, episodes=12000, seed=42)
            METRICS.mkdir(parents=True, exist_ok=True)
            (METRICS / "training_summary.json").write_text(json.dumps(new_summary, indent=2), encoding="utf-8")
        st.success("Policies retrained.")
        st.json(new_summary)

with xai:
    st.subheader("Explain the selected tool")
    last = st.session_state.get("last_run")
    if last:
        steps = last["steps"] if last.get("multi_step") else [last]
        for index, step in enumerate(steps, start=1):
            explanation = step["explanation"]
            st.markdown(f"**Decision {index}: {explanation['selected_tool']}**")
            st.markdown("Q-values")
            st.bar_chart(explanation["q_values"])
            st.markdown("Feature importance (Q-value sensitivity)")
            st.write([{"feature": name, "importance": round(value, 4)} for name, value in explanation["feature_importance"]])
            st.markdown("Counterfactual task-type changes")
            st.dataframe(explanation["counterfactuals"], use_container_width=True)
    else:
        st.info("Run a task first to inspect the policy explanation.")

st.divider()
st.caption("Research prototype only. The live task-type parser is intentionally lightweight; document retrieval is lexical, and web search requires a Tavily API key.")
