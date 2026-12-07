
from __future__ import annotations

import inspect
from typing import Any

from app.rl.policy import TabularRLPolicy
from app.explainability.shap_explainer import explain_with_shap


class ToolSelectionAgent:
    """
    Tool Selection Agent.

    This is the only RL-based agent in the system.

    Responsibilities:
    - Build the RL state from the current subtask.
    - Detect available input files.
    - Use the trained RL policy to select the next tool.
    - Explain the selected action.

    The agent does NOT:
    - Create the task plan.
    - Execute tools.
    - Verify tool results.
    - Train the RL policy during inference.
    """

    def __init__(
        self,
        policy: TabularRLPolicy,
        enable_shap: bool = True,
    ):
        if policy is None:
            raise ValueError(
                "A trained RL policy must be provided."
            )

        self.policy = policy
        self.enable_shap = enable_shap

    # ========================================================
    # 1. DETECT AVAILABLE INPUT FILES
    # ========================================================

    @staticmethod
    def _detect_available_files(
        files: list[dict[str, Any]] | None,
    ) -> tuple[bool, bool]:

        has_csv = False
        has_document = False

        document_extensions = {
            "pdf",
            "docx",
            "txt",
            "md",
        }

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
                if "." in filename
                else ""
            )

            if category == "csv" or extension == "csv":
                has_csv = True

            if (
                category in {"document", "pdf", "docx", "txt", "md"}
                or extension in document_extensions
            ):
                has_document = True

        return has_csv, has_document

    # ========================================================
    # 2. BUILD RL STATE
    # ========================================================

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
            raise ValueError(
                "subtask must be a dictionary."
            )

        has_csv, has_document = (
            self._detect_available_files(files)
        )

        intent = str(
            subtask.get("intent", "general")
        ).lower().strip()

        complexity = str(
            subtask.get("complexity", "normal")
        ).lower().strip()

        # ----------------------------------------------------
        # Support both old and new policy encode signatures.
        # ----------------------------------------------------

        encode_parameters = inspect.signature(
            self.policy.encode
        ).parameters

        supports_complexity = (
            "complexity" in encode_parameters
            or any(
                parameter.kind
                == inspect.Parameter.VAR_KEYWORD
                for parameter in encode_parameters.values()
            )
        )

        encode_args = {
            "intent": intent,
            "has_csv": has_csv,
            "has_document": has_document,
            "remaining": remaining,
            "previous_tool": previous_tool,
            "verification": verification,
            "attempt": attempt,
        }

        if supports_complexity:
            encode_args["complexity"] = complexity

        state = self.policy.encode(**encode_args)

        return state

    # ========================================================
    # 3. EXPLAIN DECISION
    # ========================================================

    def _build_explanation(
        self,
        state: tuple,
        selected_action: str,
        allowed_actions: tuple[str, ...],
    ) -> dict[str, Any]:

        # ----------------------------------------------------
        # Policy explanation
        # ----------------------------------------------------

        try:
            explanation = self.policy.explain(
                state=state,
                selected_action=selected_action,
                allowed_actions=allowed_actions,
            )

        except TypeError:
            # Compatibility with older policy implementations.
            explanation = self.policy.explain(state)

        if not isinstance(explanation, dict):
            explanation = {
                "policy_explanation": str(explanation)
            }

        explanation["decision_method"] = (
            "Trained RL Policy"
        )

        explanation["exploration_enabled"] = False

        # ----------------------------------------------------
        # Optional SHAP explanation
        # ----------------------------------------------------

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

    # ========================================================
    # 4. SELECT TOOL
    # ========================================================

    def decide(
        self,
        subtask: dict[str, Any],
        files: list[dict[str, Any]] | None,
        remaining: int,
        previous_tool: str = "none",
        verification: str = "pending",
        attempt: int = 0,
    ) -> tuple[str, tuple, dict[str, Any]]:

        """
        Select a tool using the trained RL policy.

        Returns:
            selected_tool:
                Selected action, e.g. calculator or llm.

            state:
                Encoded RL state.

            explanation:
                Policy explanation and optional SHAP explanation.
        """

        # ----------------------------------------------------
        # Build state
        # ----------------------------------------------------

        state = self.build_state(
            subtask=subtask,
            files=files,
            remaining=remaining,
            previous_tool=previous_tool,
            verification=verification,
            attempt=attempt,
        )

        # ----------------------------------------------------
        # Get valid actions
        # ----------------------------------------------------

        if hasattr(self.policy, "valid_actions"):

            allowed_actions = self.policy.valid_actions(
                state
            )

        else:
            # Compatibility fallback for older test policies.
            allowed_actions = getattr(
                self.policy,
                "ACTIONS",
                (
                    "calculator",
                    "llm",
                    "csv_analysis",
                    "document_qa",
                    "web_search",
                    "stop",
                ),
            )

        if not allowed_actions:
            raise RuntimeError(
                "The RL policy has no valid actions."
            )

        # ----------------------------------------------------
        # Inference: exploration is disabled
        # ----------------------------------------------------

        try:
            selected_action = self.policy.act(
                state=state,
                explore=False,
                allowed_actions=allowed_actions,
            )

        except TypeError:
            # Compatibility with older policy act signatures.
            selected_action = self.policy.act(
                state,
                explore=False,
            )

        if selected_action not in allowed_actions:
            raise RuntimeError(
                f"Policy selected invalid action: {selected_action}"
            )

        # ----------------------------------------------------
        # Build explanation
        # ----------------------------------------------------

        explanation = self._build_explanation(
            state=state,
            selected_action=selected_action,
            allowed_actions=tuple(allowed_actions),
        )

        return (
            selected_action,
            state,
            explanation,
        )
