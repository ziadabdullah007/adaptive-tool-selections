from pathlib import Path
from typing import Any

from .calculator import calculate
from .csv_analysis import analyze_csv
from .document_qa import answer_document
from .llm_tool import run_llm
from .web_search import search_web


class ToolRegistry:
    """Single registry for the five tools exposed to the RL policy."""

    def __init__(self):
        self._tools = {
            "calculator": calculate,
            "llm": run_llm,
            "csv_analysis": analyze_csv,
            "document_qa": answer_document,
            "web_search": search_web,
        }

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    @staticmethod
    def _find_file(
        files: list[dict[str, Any]] | None,
        category: str,
        extensions: set[str],
    ) -> dict[str, Any] | None:
        for file_info in files or []:
            if not isinstance(file_info, dict):
                continue
            path = str(file_info.get("path") or "")
            name = str(file_info.get("name") or path)
            extension = Path(name).suffix.lower().lstrip(".")
            if file_info.get("category") == category or extension in extensions:
                if path:
                    return file_info
        return None

    def execute(
        self,
        name: str,
        subtask: dict[str, Any],
        files: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if name not in self._tools:
            raise ValueError(f"Unknown tool: {name}")
        if not isinstance(subtask, dict):
            raise ValueError("Subtask must be a dictionary")

        tool_input = subtask.get("input") or subtask.get("goal") or ""
        if not isinstance(tool_input, str):
            tool_input = str(tool_input)
        tool_input = tool_input.strip()
        if not tool_input:
            raise ValueError(f"{name} requires a non-empty input")

        if name == "calculator":
            return self._tools[name](tool_input)

        if name == "csv_analysis":
            uploaded = self._find_file(files, "csv", {"csv"})
            if uploaded is None:
                raise ValueError("CSV Analysis requires an uploaded CSV file")
            return self._tools[name](uploaded["path"], tool_input)

        if name == "document_qa":
            uploaded = self._find_file(
                files, "document", {"pdf", "docx", "txt", "md"}
            )
            if uploaded is None:
                raise ValueError("Document Q&A requires an uploaded document")
            return self._tools[name](uploaded["path"], tool_input)

        if name == "llm":
            return self._tools[name](tool_input)

        if name == "web_search":
            return self._tools[name](tool_input)

        raise ValueError(f"Unsupported tool: {name}")
