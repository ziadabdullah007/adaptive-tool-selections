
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

VALID_COMPLEXITIES = {
    "simple",
    "normal",
    "complex",
}


class PlannerAgent:
    """
    LLM-based Planner Agent.

    Responsibilities:
    - Understand the user's request.
    - Decompose it into ordered subtasks.
    - Define goal, intent, input, and complexity.
    - Define dependencies and completion criteria.

    The Planner MUST NEVER select or recommend tools.
    """

    SYSTEM_PROMPT = """
You are the Planner Agent in a three-agent adaptive tool-selection system.

Your responsibility is to understand the user's request and create
a structured execution plan.

You must:
1. Break complex requests into ordered, independently verifiable subtasks.
2. Preserve the user's original meaning and language.
3. Identify dependencies between subtasks.
4. Define a clear goal for every subtask.
5. Provide a separate input field containing the actual information
   needed to perform that subtask.
6. Estimate the complexity of every subtask.
7. Define measurable completion criteria.

STRICT ROLE BOUNDARY:

- You MUST NOT select, recommend, rank, or name any tools.
- You MUST NOT prescribe execution methods or tool sequences.
- A separate Reinforcement Learning agent makes all tool decisions.
- Intent describes the nature of the task, NOT a tool choice.
- Never invent missing files, data, or facts.
- If the request is a single-step task, return one subtask.
- Dependencies must refer only to earlier subtasks.

ALLOWED INTENTS:

calculation, language, csv, document, web, general

ALLOWED COMPLEXITIES:

simple, normal, complex

COMPLEXITY GUIDELINES:

- simple: A straightforward task with limited reasoning.
- normal: A task requiring multiple operations or moderate reasoning.
- complex: A task requiring substantial reasoning or several dependent steps.

INPUT FIELD RULES:

- calculation: Include the actual mathematical expression.
  Example: "5 + 5".
- language: Include the text or question to process.
- csv: Include the user's analysis question.
- document: Include the user's question about the document.
- web: Include the search query.
- general: Include the actual task instruction.

Additional rules:

- Do not put explanatory sentences in place of a mathematical
  expression when the task is a calculation.
- Do not assume a file exists unless it appears in available metadata.
- If input is absent, the application will safely use the subtask goal.
- Do not invent dependencies.

Return valid JSON only. Do not use Markdown fences.

Use exactly this structure:

{
  "subtasks": [
    {
      "id": "step_1",
      "goal": "Describe what must be achieved",
      "intent": "calculation",
      "input": "5 + 5",
      "complexity": "simple",
      "depends_on": [],
      "completion_criteria": [
        "Return the correct numerical result"
      ]
    }
  ],
  "completion_criteria": [
    "All subtasks are completed and verified"
  ]
}
"""

    def plan(
        self,
        request: str,
        files: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:

        if not isinstance(request, str) or not request.strip():
            raise ValueError("Task description cannot be empty")

        files = files or []

        file_context = []

        for file_info in files:
            if not isinstance(file_info, dict):
                continue

            path = str(file_info.get("path", ""))

            file_context.append({
                "name": file_info.get("name") or Path(path).name,
                "type": file_info.get("type", "unknown"),
                "category": file_info.get("category", "unknown"),
            })

        prompt = (
            "Create an execution plan for the following user request.\n\n"
            f"USER REQUEST:\n{request.strip()}\n\n"
            "AVAILABLE INPUT FILE METADATA:\n"
            f"{json.dumps(file_context, ensure_ascii=False, indent=2)}\n\n"
            "Return JSON only.\n"
            "Every subtask must include goal, intent, input, complexity, "
            "depends_on, and completion_criteria.\n"
            "Do not select or mention any tools."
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
                raise RuntimeError(
                    f"Invalid subtask at position {index}"
                )

            # Goal
            goal = str(item.get("goal", "")).strip()

            if not goal:
                raise RuntimeError(
                    f"Subtask {index} is missing its goal"
                )

            # Intent
            intent = str(
                item.get("intent", "general")
            ).lower().strip()

            if intent not in VALID_INTENTS:
                intent = "general"

            # Complexity
            complexity = str(
                item.get("complexity", "normal")
            ).lower().strip()

            if complexity not in VALID_COMPLEXITIES:
                complexity = "normal"

            # Input
            tool_input = item.get("input")

            if tool_input is None or (
                isinstance(tool_input, str)
                and not tool_input.strip()
            ):
                tool_input = goal

            elif not isinstance(tool_input, str):
                tool_input = json.dumps(
                    tool_input,
                    ensure_ascii=False,
                )

            tool_input = tool_input.strip()

            if not tool_input:
                raise RuntimeError(
                    f"Subtask {index} is missing both input and goal"
                )

            # Dependencies
            depends_on = item.get("depends_on", [])

            if not isinstance(depends_on, list):
                raise RuntimeError(
                    f"Subtask {index} has invalid dependencies"
                )

            subtask_id = f"step_{index}"

            for dependency in depends_on:

                if not isinstance(dependency, str):
                    raise RuntimeError(
                        f"Invalid dependency in {subtask_id}"
                    )

                if dependency not in known_ids:
                    raise RuntimeError(
                        f"Unknown or forward dependency "
                        f"'{dependency}' in {subtask_id}"
                    )

            if len(set(depends_on)) != len(depends_on):
                raise RuntimeError(
                    f"Duplicate dependencies in {subtask_id}"
                )

            # Completion criteria
            criteria = item.get("completion_criteria")

            if not isinstance(criteria, list) or not criteria:
                criteria = [
                    "The result addresses the subtask goal",
                    "The result can be independently verified",
                ]

            subtasks.append({
                "id": subtask_id,
                "goal": goal,
                "intent": intent,
                "input": tool_input,
                "complexity": complexity,
                "depends_on": depends_on,
                "completion_criteria": [
                    str(value) for value in criteria
                ],
            })

            known_ids.add(subtask_id)

        # Overall completion criteria
        criteria = data.get("completion_criteria")

        if not isinstance(criteria, list) or not criteria:
            criteria = [
                "Every planned subtask is verified "
                "or explicitly reported as incomplete"
            ]

        return {
            "goal": request.strip(),
            "subtasks": subtasks,
            "constraints": [
                "Do not fabricate missing evidence",
                "Report unavailable integrations clearly",
            ],
            "completion_criteria": [
                str(value) for value in criteria
            ],
            "input_files": file_context,
            "planning_model": "configured_shared_llm",
        }

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:

        if not isinstance(raw, str) or not raw.strip():
            raise RuntimeError(
                "Planner LLM returned an empty response"
            )

        text = raw.strip()

        text = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            text,
            flags=re.I,
        )

        try:
            parsed = json.loads(text)

        except json.JSONDecodeError:

            start = text.find("{")
            end = text.rfind("}")

            if start < 0 or end <= start:
                raise RuntimeError(
                    "Planner LLM did not return valid JSON"
                )

            try:
                parsed = json.loads(
                    text[start:end + 1]
                )

            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Planner returned malformed JSON: {exc}"
                ) from exc

        if not isinstance(parsed, dict):
            raise RuntimeError(
                "Planner LLM response must be a JSON object"
            )

        return parsed
