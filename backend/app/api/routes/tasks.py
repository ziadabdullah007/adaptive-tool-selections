from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pathlib import Path
from uuid import uuid4
import shutil
from app.core.config import ARTIFACTS, UPLOADS
from app.rl.policy import TabularRLPolicy
from app.agents.tool_selection_agent import ToolSelectionAgent
from app.orchestration.orchestrator import Orchestrator

router=APIRouter(prefix='/api/tasks',tags=['tasks'])
ALLOWED={'.csv','.pdf','.docx','.txt','.md'}

def _orchestrator(algorithm):
    try: policy=TabularRLPolicy.load(ARTIFACTS/f'{algorithm}_policy.json')
    except Exception as exc: raise HTTPException(status_code=503,detail=str(exc))
    return Orchestrator(selector=ToolSelectionAgent(policy))

@router.post('/run')
async def run_task(task: str=Form(...), algorithm: str=Form('q_learning'), files: list[UploadFile]=File(default=[])):
    if algorithm not in ('q_learning','sarsa'): raise HTTPException(400,'Unsupported RL algorithm')
    stored=[]
    try:
        for upload in files:
            suffix=Path(upload.filename or '').suffix.lower()
            if suffix not in ALLOWED: raise HTTPException(400,f'Unsupported file type: {suffix}')
            path=UPLOADS/f'{uuid4().hex}{suffix}'
            with path.open('wb') as target: shutil.copyfileobj(upload.file,target)
            category='csv' if suffix=='.csv' else 'document'
            stored.append({"name":upload.filename or path.name,"path":str(path),"type":suffix.lstrip('.'),"category":category})
        result=_orchestrator(algorithm).run(task,stored)
        # Remove uploaded temporary files after all tools finish; outputs are already in response.
        return {**result,"algorithm":algorithm}
    except HTTPException: raise
    except Exception as exc: raise HTTPException(500,detail=str(exc))
    finally:
        for item in stored:
            try: Path(item['path']).unlink(missing_ok=True)
            except Exception: pass
