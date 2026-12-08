from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from app.core.config import METRICS

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


def _read_json(name: str) -> Any:
    path: Path = METRICS / name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Analytics artifact not found: {name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"Could not read {name}: {exc}") from exc


@router.get("/evaluation")
def evaluation_dashboard() -> dict[str, Any]:
    comparison = _read_json("evaluation_comparison.json")
    history_path = METRICS / "training_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else {}
    return {"comparison": comparison, "training_history": history}


@router.get("/explainability/rules")
def rule_explanation_guide() -> dict[str, Any]:
    """Expose definitions used by runtime rule-based checks for dashboard labels."""
    return {
        "verification_checks": [
            {"key": "tool_reported_success", "label": "Tool reported success"},
            {"key": "output_present", "label": "Output is present"},
            {"key": "execution_time_recorded", "label": "Execution time recorded"},
            {"key": "tool_output_contract", "label": "Tool output contract satisfied"},
        ],
        "note": "Counts in the dashboard are calculated from the current execution trace. VERIFIED means execution-contract checks passed, not that external facts were independently fact-checked.",
    }
