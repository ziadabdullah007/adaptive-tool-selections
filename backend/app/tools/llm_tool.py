import time
from app.services.llm_client import generate_text


def run_llm(prompt: str):
    started = time.perf_counter()
    output = generate_text(prompt, temperature=0.2)
    return {
        "tool": "llm", "success": True, "output": output,
        "execution_time": time.perf_counter() - started, "execution_cost": 0.0,
    }
