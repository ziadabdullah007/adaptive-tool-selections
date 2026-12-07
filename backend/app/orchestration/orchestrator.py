
from __future__ import annotations

import uuid
from typing import Any

from app.core.state import TaskState
from app.core.config import MAX_TOOL_ATTEMPTS

from app.agents.planner_agent import PlannerAgent
from app.agents.tool_selection_agent import ToolSelectionAgent
from app.agents.verification_agent import VerificationAgent

from app.explainability.rule_explanations import (
    explain_planner,
    explain_verification,
)

from app.tools.registry import ToolRegistry


class Orchestrator:
    """
    Coordinates the three agents:

    1. Planner Agent:
       Creates the task plan and subtasks.

    2. Tool Selection Agent:
       Uses the trained RL policy to select tools.

    3. Verification Agent:
       Independently verifies tool execution results.

    The Orchestrator coordinates execution but does not select tools.
    """

    def __init__(
        self,
        planner: PlannerAgent | None = None,
        selector: ToolSelectionAgent | None = None,
        verifier: VerificationAgent | None = None,
        registry: ToolRegistry | None = None,
    ):
        self.planner = planner or PlannerAgent()
        self.selector = selector
        self.verifier = verifier or VerificationAgent()
        self.registry = registry or ToolRegistry()

        if self.selector is None:
            raise ValueError(
                "ToolSelectionAgent must be configured with a trained policy."
            )

    def run(
        self,
        request: str,
        files: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:

        files = files or []

        # -------------------------------------------------
        # 1. PLANNER AGENT
        # -------------------------------------------------

        plan = self.planner.plan(request, files)

        if not isinstance(plan, dict):
            raise ValueError("Planner must return a dictionary.")

        subtasks = plan.get("subtasks", [])

        if not isinstance(subtasks, list):
            raise ValueError("Planner subtasks must be a list.")

        if not all(isinstance(task, dict) for task in subtasks):
            raise ValueError("Every planned subtask must be a dictionary.")

        # -------------------------------------------------
        # 2. INITIALIZE TASK STATE
        # -------------------------------------------------

        state = TaskState(
            task_id=str(uuid.uuid4()),
            user_request=request,
            plan=plan,
            uploaded_files=files,
        )

        trace: list[dict[str, Any]] = []

        # -------------------------------------------------
        # 3. EXECUTION LOOP
        # -------------------------------------------------

        while state.current_subtask is not None:

            subtask = state.current_subtask

            # ---------------------------------------------
            # RL TOOL SELECTION AGENT
            # ---------------------------------------------

            tool, encoded_state, explanation = self.selector.decide(
                subtask=subtask,
                files=files,
                remaining=state.remaining_subtasks,
                previous_tool=state.previous_tool,
                verification=state.verification_status,
                attempt=state.attempts_for_subtask,
            )

            # ---------------------------------------------
            # STOP ACTION
            # ---------------------------------------------

            if tool == "stop":

                stop_record = {
                    "step": state.current_subtask_index + 1,
                    "subtask": subtask,
                    "selected_tool": "stop",
                    "tool_result": {
                        "tool": None,
                        "success": False,
                        "output": None,
                        "message": "RL policy selected STOP before all subtasks were completed.",
                    },
                    "verification": {
                        "status": "UNCERTAIN",
                        "checks": {
                            "all_subtasks_completed": False,
                        },
                        "evidence": {
                            "remaining_subtasks": state.remaining_subtasks,
                        },
                        "reason": (
                            "The RL policy selected STOP while subtasks "
                            "were still remaining."
                        ),
                    },
                    "decision_explanation": explanation,
                    "verification_explanation": {
                        "method": "Orchestrator Rule",
                        "status": "UNCERTAIN",
                        "reason": "The task still has unfinished subtasks.",
                    },
                }

                trace.append(stop_record)
                state.execution_history.append(stop_record)
                break

            # ---------------------------------------------
            # TOOL EXECUTION
            # ---------------------------------------------

            try:
                result = self.registry.execute(
                    tool,
                    subtask,
                    files,
                )

                if not isinstance(result, dict):
                    raise TypeError(
                        "ToolRegistry.execute() must return a dictionary."
                    )

            except Exception as exc:

                result = {
                    "tool": tool,
                    "success": False,
                    "output": None,
                    "error": str(exc),
                    "execution_time": 0.0,
                    "execution_cost": 0.0,
                }

            # ---------------------------------------------
            # VERIFICATION AGENT
            # ---------------------------------------------

            verification = self.verifier.verify(
                result,
                subtask,
            )

            if not isinstance(verification, dict):
                verification = {
                    "status": "UNCERTAIN",
                    "checks": {},
                    "evidence": {},
                    "reason": "Verification Agent returned an invalid response.",
                }

            verification_status = str(
                verification.get("status", "UNCERTAIN")
            ).upper()

            verification["status"] = verification_status

            # ---------------------------------------------
            # RECORD EXECUTION
            # ---------------------------------------------

            execution_record = {
                "step": state.current_subtask_index + 1,
                "subtask": subtask,
                "selected_tool": tool,
                "encoded_state": list(encoded_state),
                "tool_result": result,
                "verification": verification,
                "decision_explanation": explanation,
                "verification_explanation": explain_verification(
                    verification
                ),
            }

            trace.append(execution_record)
            state.execution_history.append(execution_record)
            state.outputs.append(result)

            # ---------------------------------------------
            # UPDATE TASK STATE
            # ---------------------------------------------

            state.previous_tool = tool
            state.verification_status = verification_status
            state.attempts_for_subtask += 1

            # ---------------------------------------------
            # VERIFIED: MOVE TO NEXT SUBTASK
            # ---------------------------------------------

            if verification_status == "VERIFIED":

                state.current_subtask_index += 1

                state.previous_tool = "none"
                state.verification_status = "pending"
                state.attempts_for_subtask = 0

            # ---------------------------------------------
            # FAILED / UNCERTAIN: RETRY OR STOP
            # ---------------------------------------------

            else:

                if state.attempts_for_subtask >= MAX_TOOL_ATTEMPTS:
                    break

                # Otherwise, the loop calls the RL policy again.
                # The updated state and verification feedback are
                # passed to the Tool Selection Agent.

        # -------------------------------------------------
        # 4. TERMINAL DECISION
        # -------------------------------------------------

        terminal_action = None

        if state.current_subtask is None and subtasks:

            last_subtask = subtasks[-1]

            terminal_action, terminal_state, terminal_explanation = (
                self.selector.decide(
                    subtask=last_subtask,
                    files=files,
                    remaining=0,
                    previous_tool=state.previous_tool,
                    verification="verified",
                    attempt=0,
                )
            )

            terminal_verification = {
                "status": (
                    "VERIFIED"
                    if terminal_action == "stop"
                    else "UNCERTAIN"
                ),
                "checks": {
                    "all_subtasks_verified": True,
                    "rl_selected_stop": terminal_action == "stop",
                },
                "evidence": {
                    "remaining_subtasks": 0,
                },
                "reason": (
                    "All planned subtasks were verified and the RL "
                    "policy selected STOP."
                    if terminal_action == "stop"
                    else "All subtasks were verified, but the RL "
                    "policy did not select STOP."
                ),
            }

            terminal_record = {
                "step": "terminal",
                "subtask": {
                    "goal": "Determine whether the task is complete.",
                    "intent": last_subtask.get("intent", "general"),
                },
                "selected_tool": terminal_action,
                "encoded_state": list(terminal_state),
                "tool_result": {
                    "tool": None,
                    "success": terminal_action == "stop",
                    "output": "Terminal decision. No tool was executed.",
                },
                "verification": terminal_verification,
                "decision_explanation": terminal_explanation,
                "verification_explanation": explain_verification(
                    terminal_verification
                ),
            }

            trace.append(terminal_record)
            state.execution_history.append(terminal_record)

        # -------------------------------------------------
        # 5. FINAL TASK STATUS
        # -------------------------------------------------

        if not subtasks:
            state.completed = True
        else:
            state.completed = (
                state.current_subtask is None
                and terminal_action == "stop"
            )

        state.final_answer = self._compose_final(
            state,
            trace,
        )

        # -------------------------------------------------
        # 6. EXECUTION SUMMARY
        # -------------------------------------------------

        tool_records = [
            item
            for item in trace
            if item.get("selected_tool") not in (None, "stop")
        ]

        verified_steps = sum(
            item.get("verification", {}).get("status") == "VERIFIED"
            for item in tool_records
        )

        return {
            "task_id": state.task_id,
            "plan": plan,
            "planner_explanation": explain_planner(plan),
            "completed": state.completed,
            "final_answer": state.final_answer,
            "execution_trace": trace,
            "summary": {
                "total_steps": len(tool_records),
                "verified_steps": verified_steps,
                "failed_or_uncertain_steps": (
                    len(tool_records) - verified_steps
                ),
                "remaining_subtasks": state.remaining_subtasks,
                "terminal_action": terminal_action,
                "total_tool_calls": len(tool_records),
            },
        }

    # -----------------------------------------------------
    # FINAL RESPONSE COMPOSITION
    # -----------------------------------------------------

    @staticmethod
    def _compose_final(
        state: TaskState,
        trace: list[dict[str, Any]],
    ) -> str:

        if state.completed:

            return (
                "All planned subtasks were successfully verified. "
                "Review the execution trace for the supporting outputs."
            )

        last_record = trace[-1] if trace else None

        if last_record:
            verification = last_record.get("verification", {})
            reason = verification.get(
                "reason",
                "The task could not be fully completed.",
            )
        else:
            reason = "No execution steps were completed."

        return (
            f"Task incomplete: {state.remaining_subtasks} "
            f"subtask(s) remain. {reason}"
        )
