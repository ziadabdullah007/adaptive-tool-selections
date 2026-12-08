from pathlib import Path
import os
import tempfile
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
# backend/.env takes precedence, so API credentials have one obvious home.
load_dotenv(ROOT / ".env", override=False)
load_dotenv(ROOT / "backend" / ".env", override=True)

ARTIFACTS = ROOT / "artifacts" / "models"
METRICS = ROOT / "artifacts" / "metrics"
UPLOADS = Path(os.getenv("UPLOAD_DIR", str(Path(tempfile.gettempdir()) / "adaptive_tool_selection_uploads")))
UPLOADS.mkdir(parents=True, exist_ok=True)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai_compatible")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
MAX_TOOL_ATTEMPTS = int(os.getenv("MAX_TOOL_ATTEMPTS", "3"))
