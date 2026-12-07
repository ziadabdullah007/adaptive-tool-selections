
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


class PlannerAgent:
    """
    LLM-based Planner Agent.

    Responsibilities:
    - Understand the user's request.
    - Decompose it into ordered subtasks.
    - Define each subtask's goal and execution input.
    - Define dependencies and completion criteria.

    The Planner MUST NEVER select, recommend, or name tools.
    Tool selection belongs exclusively to the RL agent.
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
6. Define measurable completion criteria.

IMPORTANT RULES:

- You MUST NOT select, recommend, rank, or name any tools.
- You MUST NOT prescribe execution methods or tool sequences.
- A separate Reinforcement Learning agent makes all tool decisions.
- The intent describes the nature of the task, NOT a tool choice.
- Never invent missing files, data, or facts.
- If the user request is a single-step task, return one subtask.
- If a task depends on an earlier result, represent that dependency
  using the earlier subtask ID.

Allowed intent labels:
calculation, language, csv, document, web, general

INPUT FIELD RULES:

- For calculations, input must contain the actual mathematical
  expression, for example: "5 + 5".
- For language tasks, input must contain the text or question
  that needs processing.
- For CSV tasks, input must contain the user's analysis question.
- For document tasks, input must contain the user's question
  about the document.
- For web tasks, input must contain the search query.
- For general tasks, input must contain the actual task instruction.
- Do not put explanatory sentences in place of a mathematical
  expression when the task is a calculation.
- Do not assume a file exists unless it appears in available metadata.

Return valid JSON only. Do not use Markdown fences.

Use exactly this JSON structure:

{
  "subtasks": [
    {
      "id": "step_1",
      "goal": "Describe what must be achieved",
      "intent": "calculation",
      "input": "5 + 5",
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
            "Create an execution plan for the following user request.\n\n"
            f"USER REQUEST:\n{request.strip()}\n\n"
            "AVAILABLE INPUT FILE METADATA:\n"
            f"{json.dumps(file_context, ensure_ascii=False, indent=2)}\n\n"
            "Return JSON only.\n"
            "Every subtask must include goal, intent, input, "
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

        subtasks = []
        valid_ids = set()

        for index, item in enumerate(raw_subtasks, start=1):

            if not isinstance(item, dict):
                raise RuntimeError(
                    f"Invalid subtask at position {index}"
                )

            goal = str(item.get("goal", "")).strip()
            if not goal:
                raise RuntimeError(
                    f"Subtask {index} is missing its goal"
                )

            intent = str(
                item.get("intent", "general")
            ).lower().strip()

            if intent not in VALID_INTENTS:
                intent = "general"

            tool_input = item.get("input")


            if tool_input is None or (
                isinstance(tool_input, str) and not tool_input.strip()
                ):
                    tool_input = goal

            if not isinstance(tool_input, str):
                tool_input = json.dumps(
                    tool_input,
                     ensure_ascii=False,
                    )

            tool_input = tool_input.strip()

            if not tool_input:
                raise RuntimeError(
                f"Subtask {index} is missing both input and goal"
                    )


            if tool_input is None:
                tool_input = ""

            if not isinstance(tool_input, str):
                tool_input = json.dumps(
                    tool_input,
                    ensure_ascii=False,
                )

            tool_input = tool_input.strip()

            if not tool_input:
                raise RuntimeError(
                    f"Subtask {index} is missing its input"
                )

            depends_on = item.get("depends_on", [])

            if not isinstance(depends_on, list):
                raise RuntimeError(
                    f"Subtask {index} has invalid dependencies"
                )

            criteria = item.get("completion_criteria")

            if not isinstance(criteria, list) or not criteria:
                criteria = [
                    "The result addresses the subtask goal",
                    "The result can be independently verified",
                ]

            subtask_id = f"step_{index}"

            subtasks.append(
                {
                    "id": subtask_id,
                    "goal": goal,
                    "intent": intent,
                    "input": tool_input,
                    "depends_on": depends_on,
                    "completion_criteria": [
                        str(x) for x in criteria
                    ],
                }
            )

            valid_ids.add(subtask_id)

        # Validate that dependencies reference existing subtasks
        for subtask in subtasks:
            for dependency in subtask["depends_on"]:
                if dependency not in valid_ids:
                    raise RuntimeError(
                        f"Unknown dependency '{dependency}' "
                        f"in {subtask['id']}"
                    )

                if dependency == subtask["id"]:
                    raise RuntimeError(
                        f"{subtask['id']} cannot depend on itself"
                    )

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
                str(x) for x in criteria
            ],
            "input_files": file_context,
            "planning_model": "configured_shared_llm",
        }

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:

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
