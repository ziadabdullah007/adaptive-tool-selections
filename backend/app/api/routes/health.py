from fastapi import APIRouter
from app.core.config import LLM_PROVIDER, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, OLLAMA_BASE_URL, OLLAMA_MODEL, TAVILY_API_KEY

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    llm_ready = (
        bool(LLM_API_KEY and LLM_BASE_URL and LLM_MODEL)
        if LLM_PROVIDER in {"openai", "openai_compatible"}
        else bool(OLLAMA_BASE_URL and OLLAMA_MODEL)
    )
    return {
        "status": "ok",
        "service": "adaptive-tool-selection-api",
        "integrations": {
            "llm_provider": LLM_PROVIDER,
            "llm_configured": llm_ready,
            "web_search_configured": bool(TAVILY_API_KEY),
        },
    }
