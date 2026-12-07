from __future__ import annotations
from typing import Any

class VerificationAgent:
    """Checks tool execution contracts and whether a usable result was returned."""
    def verify(self, result: dict[str, Any]) -> dict[str, Any]:
        checks = {
            "tool_reported_success": bool(result.get("success")),
            "output_present": result.get("output") not in (None, "", [], {}),
            "execution_time_recorded": isinstance(result.get("execution_time"), (int, float)),
        }
        passed = all(checks.values())
        return {"verified": passed, "checks": checks,
                "message": "Tool returned a usable result." if passed else
                           "Tool result failed one or more verification checks."}
