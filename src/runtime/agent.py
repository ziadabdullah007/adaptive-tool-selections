from __future__ import annotations
import re
from pathlib import Path
from .rl_training import TabularAgent
from .tool_registry import TOOL_FUNCTIONS
from .verification import VerificationAgent
from .explainability import explain_policy

class AdaptiveToolAgent:
    def __init__(self, policy: TabularAgent):
        self.policy = policy
        self.verifier = VerificationAgent()

    @staticmethod
    def infer_task_kind(task: str, uploaded_file: str | None):
        if uploaded_file:
            suffix = Path(uploaded_file).suffix.lower()
            if suffix == ".csv": return "csv"
            if suffix in (".pdf", ".docx", ".txt", ".md"): return "document"
        text = task.lower()
        if any(word in text for word in ("search", "latest", "news", "current", "find online", "ابحث", "آخر الأخبار")):
            return "web"
        if re.search(r"\d\s*[+*/%-]\s*\d", text) or any(w in text for w in ("calculate", "compute", "احسب", "نسبة", "مجموع")):
            return "calculation"
        return "language"

    @staticmethod
    def _expression(task: str):
        matches = re.findall(r"[-+]?\d+(?:\.\d+)?(?:\s*[+*/%-]\s*[-+]?\d+(?:\.\d+)?)+", task)
        if matches: return matches[0]
        raise ValueError("Could not find a basic arithmetic expression. Enter it clearly, e.g. 25 * 14.")

    def run(self, task: str, uploaded_file: str | None = None):
        if not task.strip(): raise ValueError("Please enter a task")
        kind = self.infer_task_kind(task, uploaded_file)
        state = self.policy.state(kind)
        explanation = explain_policy(self.policy, state)
        selected = explanation["selected_tool"]
        if selected == "calculator":
            result = TOOL_FUNCTIONS[selected](self._expression(task))
        elif selected == "llm":
            result = TOOL_FUNCTIONS[selected](task)
        elif selected == "csv_analysis":
            if not uploaded_file: raise ValueError("Upload a CSV file for CSV Analysis")
            result = TOOL_FUNCTIONS[selected](uploaded_file, task)
        elif selected == "document_qa":
            if not uploaded_file: raise ValueError("Upload a PDF, DOCX, TXT, or MD file for Document Q&A")
            result = TOOL_FUNCTIONS[selected](uploaded_file, task)
        elif selected == "web_search":
            result = TOOL_FUNCTIONS[selected](task)
        else:
            raise RuntimeError(f"Unknown selected tool: {selected}")
        verification = self.verifier.verify(result)
        return {"task_kind": kind, "selected_tool": selected, "result": result,
                "verification": verification, "explanation": explanation}

    def run_multi(self, task: str, uploaded_files: list[str]):
        """Run the RL-selected file tools sequentially, then ask the LLM to synthesize results."""
        if not uploaded_files:
            return self.run(task)
        steps = []
        for file_path in uploaded_files:
            steps.append(self.run(task, file_path))
        if len(steps) > 1:
            synthesis_prompt = (
                "Answer the user's request using only the tool outputs below. "
                "Clearly distinguish evidence from inference and mention any missing information.\n\n"
                f"User request: {task}\n\nTool outputs:\n"
                + "\n\n".join(str(step["result"]["output"]) for step in steps)
            )
            try:
                synthesis = self.run(synthesis_prompt)
                steps.append(synthesis)
            except Exception as exc:
                return {"multi_step": True, "steps": steps, "final": steps[-1],
                        "synthesis_unavailable": str(exc),
                        "verified": all(step["verification"]["verified"] for step in steps)}
        return {"multi_step": True, "steps": steps, "final": steps[-1],
                "verified": all(step["verification"]["verified"] for step in steps)}
