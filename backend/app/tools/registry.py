
from .calculator import calculate
from .llm_tool import run_llm
from .csv_analysis import analyze_csv
from .document_qa import answer_document
from .web_search import search_web


class ToolRegistry:
    def __init__(self):
        self._tools = {
            "calculator": calculate,
            "llm": run_llm,
            "csv_analysis": analyze_csv,
            "document_qa": answer_document,
            "web_search": search_web,
        }

    @property
    def names(self):
        return tuple(self._tools)

    def execute(self, name: str, subtask: dict, files: list[dict]):
        if name not in self._tools:
            raise ValueError(f"Unknown tool: {name}")

        goal = subtask.get("goal", "")
        tool_input = subtask.get("input") or goal

        if name == "calculator":
            if not tool_input:
                raise ValueError("Calculator requires an arithmetic expression")
            return self._tools[name](tool_input)

        if name == "csv_analysis":
            candidates = [
                f for f in files
                if f.get("category") == "csv"
            ]
            if not candidates:
                raise ValueError("CSV Analysis requires an uploaded CSV file")

            return self._tools[name](
                candidates[0]["path"],
                tool_input
            )

        if name == "document_qa":
            candidates = [
                f for f in files
                if f.get("category") == "document"
            ]
            if not candidates:
                raise ValueError("Document Q&A requires an uploaded document")

            return self._tools[name](
                candidates[0]["path"],
                tool_input
            )

        if name == "llm":
            return self._tools[name](tool_input)

        if name == "web_search":
            return self._tools[name](tool_input)

        raise ValueError(f"Unsupported tool: {name}")
