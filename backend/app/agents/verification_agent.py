
from typing import Any
import math


class VerificationAgent:
    """
    Independent verifier.
    Checks execution status, output contracts and available evidence.
    It does not select tools or execute alternative tools.
    """

    def verify(
        self,
        result: dict[str, Any],
        subtask: dict[str, Any]
    ) -> dict[str, Any]:

        if not isinstance(result, dict):
            result = {}

        tool = result.get("tool")
        output = result.get("output")
        execution_time = result.get("execution_time")

        checks = {
            "tool_reported_success": result.get("success") is True,
            "output_present": output not in (None, "", [], {}),
            "execution_time_recorded": (
                isinstance(execution_time, (int, float))
                and math.isfinite(execution_time)
                and execution_time >= 0
            ),
        }

        evidence = {
            "tool": tool,
            "goal": subtask.get("goal", ""),
            "output_type": type(output).__name__,
        }

        evidence_found = False

        if tool == "calculator":
            checks["tool_output_contract"] = (
                isinstance(output, (int, float))
                and not isinstance(output, bool)
                and math.isfinite(output)
            )
            evidence_found = checks["tool_output_contract"]

            if evidence_found:
                evidence["calculated_value"] = output

        elif tool == "csv_analysis":
            valid_output = isinstance(output, dict)

            rows = output.get("rows") if valid_output else None
            columns = output.get("columns") if valid_output else None

            checks["tool_output_contract"] = (
                valid_output
                and isinstance(rows, int)
                and rows > 0
                and isinstance(columns, list)
                and len(columns) > 0
            )

            evidence_found = checks["tool_output_contract"]

            if valid_output:
                evidence.update({
                    "rows": rows,
                    "columns": columns,
                    "missing_values_available": isinstance(
                        output.get("missing_values"), dict
                    ),
                    "numeric_summary_available": isinstance(
                        output.get("numeric_summary"), dict
                    ),
                })

        elif tool == "document_qa":
            valid_output = isinstance(output, dict)
            passages = (
                output.get("retrieved_passages", [])
                if valid_output else []
            )

            valid_passages = (
                isinstance(passages, list)
                and any(
                    isinstance(p, dict)
                    and isinstance(p.get("text"), str)
                    and bool(p["text"].strip())
                    for p in passages
                )
            )

            checks["tool_output_contract"] = (
                valid_output
                and isinstance(output.get("file"), str)
                and bool(output.get("file"))
                and isinstance(passages, list)
            )

            evidence_found = valid_passages

            evidence["retrieved_passages"] = (
                len(passages) if isinstance(passages, list) else 0
            )

        elif tool == "web_search":
            valid_output = isinstance(output, list)

            valid_results = (
                valid_output
                and any(
                    isinstance(item, dict)
                    and (
                        bool(item.get("content"))
                        or bool(item.get("title"))
                    )
                    for item in output
                )
            )

            checks["tool_output_contract"] = valid_output
            evidence_found = bool(valid_results)

            evidence["search_results"] = (
                len(output) if valid_output else 0
            )

        elif tool == "llm":
            checks["tool_output_contract"] = (
                isinstance(output, str)
                and bool(output.strip())
            )

            evidence_found = checks["tool_output_contract"]

            evidence["response_characters"] = (
                len(output) if isinstance(output, str) else 0
            )

        else:
            checks["tool_output_contract"] = False

        if (
            not checks["tool_reported_success"]
            or not checks["output_present"]
            or not checks["tool_output_contract"]
        ):
            status = "FAILED"

        elif not checks["execution_time_recorded"] or not evidence_found:
            status = "UNCERTAIN"

        else:
            status = "VERIFIED"

        reasons = {
            "VERIFIED": (
                "Execution contract and available tool-specific evidence "
                "checks passed."
            ),
            "FAILED": (
                "Tool execution failed or its output violated the "
                "expected contract."
            ),
            "UNCERTAIN": (
                "A result exists, but the available evidence or execution "
                "metadata is insufficient."
            ),
        }

        return {
            "status": status,
            "checks": checks,
            "evidence": evidence,
            "reason": reasons[status],
            "verification_scope": (
                "Deterministic execution and output-evidence checks. "
                "This does not establish full semantic correctness."
            ),
        }
