from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.services.llm_client import generate_text


VALID_INTENTS = {
    "calculation",
    "language",
    "csv",
    "document",
    "web",
    "general",
}
VALID_COMPLEXITIES = {"simple", "normal", "complex"}


class PlannerAgent:
    """LLM planner. It decomposes requests but never chooses tools."""

    SYSTEM_PROMPT = """
You are the Planner Agent in a three-agent adaptive tool-selection system.

Understand the user's request and return a structured execution plan.
Break complex requests into ordered, independently verifiable subtasks.
Preserve the user's original meaning and language. Identify dependencies.
For each subtask provide: id, goal, intent, input, complexity,
depends_on, and completion_criteria.

STRICT ROLE BOUNDARY:
- Do NOT select, recommend, rank, or name tools.
- Do NOT prescribe execution methods or tool sequences.
- The separate Reinforcement Learning agent selects all tools.
- Intent describes the nature of the task, not a tool choice.
- Never invent missing files, data, or facts.
- If the request is a single-step task, return one subtask.

Allowed intent values: calculation, language, csv, document, web, general.
Allowed complexity values: simple, normal, complex.

The input field must contain the actual information needed for the task:
- calculation: the mathematical expression
- language: text or question to process
- csv: analysis question
- document: question about the document
- web: search query
- general: task instruction
If input is absent, the application will use goal as a safe fallback.

Return valid JSON only, without Markdown fences, using this structure:
{
  "subtasks": [{
    "id": "step_1",
    "goal": "Describe what must be achieved",
    "intent": "calculation",
    "input": "5 + 5",
    "complexity": "simple",
    "depends_on": [],
    "completion_criteria": ["Return the correct numerical result"]
  }],
  "completion_criteria": ["All subtasks are completed and verified"]
}
"""

    def plan(
        self,
        request: str,
        files: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(request, str) or not request.strip():
            raise ValueError("Task description cannot be empty")

        files = files or []
        file_context = [
            {
                "name": f.get("name", Path(f.get("path", "")).name),
                "type": f.get("type", "unknown"),
                "category": f.get("category", "unknown"),
            }
            for f in files
        ]

        prompt = (
            "Create an execution plan for this user request.\n\n"
            f"USER REQUEST:\n{request.strip()}\n\n"
            "AVAILABLE INPUT FILE METADATA:\n"
            f"{json.dumps(file_context, ensure_ascii=False, indent=2)}\n\n"
            "Return JSON only. Each subtask should include goal, intent, "
            "input, complexity, depends_on, and completion_criteria. "
            "Do not select or mention tools."
        )

        raw = generate_text(
            prompt,
            system=self.SYSTEM_PROMPT,
            temperature=0.0,
        )
        data = self._parse_json(raw)
        raw_subtasks = data.get("subtasks")

        if not isinstance(raw_subtasks, list) or not raw_subtasks:
            raise RuntimeError(
                "Planner LLM response must contain a non-empty subtasks array"
            )

        subtasks: list[dict[str, Any]] = []
        known_ids: set[str] = set()

        for index, item in enumerate(raw_subtasks, start=1):
            if not isinstance(item, dict):
                raise RuntimeError(f"Invalid subtask at position {index}")

            goal = str(item.get("goal", "")).strip()
            if not goal:
                raise RuntimeError(f"Subtask {index} is missing its goal")

            intent = str(item.get("intent", "general")).lower().strip()
            if intent not in VALID_INTENTS:
                intent = "general"

            complexity = str(item.get("complexity", "normal")).lower().strip()
            if complexity not in VALID_COMPLEXITIES:
                complexity = "normal"

            tool_input = item.get("input")
            if tool_input is None or (
                isinstance(tool_input, str) and not tool_input.strip()
            ):
                tool_input = goal
            elif not isinstance(tool_input, str):
                tool_input = json.dumps(tool_input, ensure_ascii=False)
            tool_input = tool_input.strip()
            if not tool_input:
                raise RuntimeError(
                    f"Subtask {index} is missing both input and goal"
                )

            subtask_id = f"step_{index}"
            depends_on = item.get("depends_on", [])
            if not isinstance(depends_on, list):
                raise RuntimeError(
                    f"Subtask {index} has invalid dependencies"
                )

            # Dependencies must point to an earlier step; this prevents cycles.
            for dependency in depends_on:
                if dependency not in known_ids:
                    raise RuntimeError(
                        f"Unknown or forward dependency '{dependency}' "
                        f"in {subtask_id}"
                    )

            criteria = item.get("completion_criteria")
            if not isinstance(criteria, list) or not criteria:
                criteria = [
                    "The result addresses the subtask goal",
                    "The result can be independently verified",
                ]

            subtasks.append(
                {
                    "id": subtask_id,
                    "goal": goal,
                    "intent": intent,
                    "input": tool_input,
                    "complexity": complexity,
                    "depends_on": depends_on,
                    "completion_criteria": [str(value) for value in criteria],
                }
            )
            known_ids.add(subtask_id)

        criteria = data.get("completion_criteria")
        if not isinstance(criteria, list) or not criteria:
            criteria = [
                "Every planned subtask is verified or explicitly reported as incomplete"
            ]

        return {
            "goal": request.strip(),
            "subtasks": subtasks,
            "constraints": [
                "Do not fabricate missing evidence",
                "Report unavailable integrations clearly",
            ],
            "completion_criteria": [str(value) for value in criteria],
            "input_files": file_context,
            "planning_model": "configured_shared_llm",
        }

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:
        text = raw.strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end <= start:
                raise RuntimeError("Planner LLM did not return valid JSON")
            try:
                parsed = json.loads(text[start : end + 1])
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Planner returned malformed JSON: {exc}") from exc

        if not isinstance(parsed, dict):
            raise RuntimeError("Planner LLM response must be a JSON object")
        return parsed
