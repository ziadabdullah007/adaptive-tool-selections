from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.agents.tool_selection_agent import ToolSelectionAgent
from app.core.config import ARTIFACTS, UPLOADS
from app.orchestration.orchestrator import Orchestrator
from app.rl.policy import TabularRLPolicy


router = APIRouter(prefix="/api/tasks", tags=["tasks"])
ALLOWED_EXTENSIONS = {".csv", ".pdf", ".docx", ".txt", ".md"}
SUPPORTED_ALGORITHMS = {"q_learning", "sarsa"}
MAX_TASK_LENGTH = 10_000


def _orchestrator(algorithm: str) -> Orchestrator:
    policy_path = ARTIFACTS / f"{algorithm}_policy.json"
    try:
        policy = TabularRLPolicy.load(policy_path)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not load the {algorithm} policy: {exc}",
        ) from exc
    return Orchestrator(selector=ToolSelectionAgent(policy))


@router.post("/run")
def run_task(
    task: str = Form(...),
    algorithm: str = Form("q_learning"),
    files: list[UploadFile] = File(default=[]),
):
    if algorithm not in SUPPORTED_ALGORITHMS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported algorithm. Choose one of: {', '.join(sorted(SUPPORTED_ALGORITHMS))}",
        )

    if not task.strip():
        raise HTTPException(status_code=400, detail="Task description cannot be empty")
    if len(task) > MAX_TASK_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Task description cannot exceed {MAX_TASK_LENGTH} characters",
        )

    stored_files: list[dict[str, str]] = []
    try:
        for upload in files:
            suffix = Path(upload.filename or "").suffix.lower()
            if suffix not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {suffix or 'unknown'}",
                )

            saved_path = UPLOADS / f"{uuid4().hex}{suffix}"
            with saved_path.open("wb") as destination:
                shutil.copyfileobj(upload.file, destination)

            category = "csv" if suffix == ".csv" else "document"
            stored_files.append(
                {
                    "name": upload.filename or saved_path.name,
                    "path": str(saved_path),
                    "type": suffix.lstrip("."),
                    "category": category,
                }
            )

        result = _orchestrator(algorithm).run(task, stored_files)
        return {**result, "algorithm": algorithm}

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        # Uploaded files are temporary; tool outputs are already in the response.
        for item in stored_files:
            try:
                Path(item["path"]).unlink(missing_ok=True)
            except OSError:
                pass
