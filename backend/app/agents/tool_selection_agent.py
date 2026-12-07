
from __future__ import annotations

from typing import Any

from app.explainability.shap_explainer import explain_with_shap
from app.rl.policy import TabularRLPolicy


class ToolSelectionAgent:
    """The only RL agent; selects tools using a previously trained policy."""

    def __init__(
        self,
        policy: TabularRLPolicy,
        enable_shap: bool = True,
    ):
        if policy is None:
            raise ValueError("A trained RL policy must be provided.")

        self.policy = policy
        self.enable_shap = enable_shap

    @staticmethod
    def _detect_available_files(
        files: list[dict[str, Any]] | None,
    ) -> tuple[bool, bool]:

        has_csv = False
        has_document = False

        document_extensions = {"pdf", "docx", "txt", "md"}

        for file_info in files or []:
            if not isinstance(file_info, dict):
                continue

            category = str(
                file_info.get("category", "")
            ).lower().strip()

            filename = str(
                file_info.get("filename")
                or file_info.get("name")
                or file_info.get("path")
                or ""
            ).lower().strip()

            extension = (
                filename.rsplit(".", 1)[-1]
                if "." in filename else ""
            )

            has_csv = (
                has_csv
                or category == "csv"
                or extension == "csv"
            )

            has_document = (
                has_document
                or category in {"document", *document_extensions}
                or extension in document_extensions
            )

        return has_csv, has_document

    def build_state(
        self,
        subtask: dict[str, Any],
        files: list[dict[str, Any]] | None,
        remaining: int,
        previous_tool: str = "none",
        verification: str = "pending",
        attempt: int = 0,
    ) -> tuple:

        if not isinstance(subtask, dict):
            raise ValueError("subtask must be a dictionary.")

        has_csv, has_document = self._detect_available_files(files)

        intent = str(
            subtask.get("intent", "general")
        ).lower().strip()

        complexity = str(
            subtask.get("complexity", "normal")
        ).lower().strip()

        return self.policy.encode(
            intent=intent,
            complexity=complexity,
            has_csv=has_csv,
            has_document=has_document,
            remaining=remaining,
            previous_tool=previous_tool,
            verification=verification,
            attempt=attempt,
        )

    def _build_explanation(
        self,
        state: tuple,
        selected_action: str,
        allowed_actions: tuple[str, ...],
    ) -> dict[str, Any]:

        explanation = self.policy.explain(
            state=state,
            selected_action=selected_action,
            allowed_actions=allowed_actions,
        )

        if not isinstance(explanation, dict):
            explanation = {
                "policy_explanation": str(explanation)
            }

        explanation["decision_method"] = "Trained RL Policy"
        explanation["exploration_enabled"] = False

        if self.enable_shap:
            try:
                explanation["shap"] = explain_with_shap(
                    self.policy,
                    state,
                )
            except Exception as exc:
                explanation["shap"] = {
                    "available": False,
                    "reason": str(exc),
                }
        else:
            explanation["shap"] = {
                "available": False,
                "reason": "SHAP is disabled.",
            }

        return explanation

    def decide(
        self,
        subtask: dict[str, Any],
        files: list[dict[str, Any]] | None,
        remaining: int,
        previous_tool: str = "none",
        verification: str = "pending",
        attempt: int = 0,
    ) -> tuple[str, tuple, dict[str, Any]]:

        state = self.build_state(
            subtask=subtask,
            files=files,
            remaining=remaining,
            previous_tool=previous_tool,
            verification=verification,
            attempt=attempt,
        )

        allowed_actions = self.policy.valid_actions(state)

        if not allowed_actions:
            raise RuntimeError("The RL policy has no valid actions.")

        selected_action = self.policy.act(
            state=state,
            explore=False,
            allowed_actions=allowed_actions,
        )

        if selected_action not in allowed_actions:
            raise RuntimeError(
                f"Policy selected invalid action: {selected_action}"
            )

        explanation = self._build_explanation(
            state=state,
            selected_action=selected_action,
            allowed_actions=tuple(allowed_actions),
        )

        return selected_action, state, explanation
