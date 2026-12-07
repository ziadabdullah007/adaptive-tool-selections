from __future__ import annotations

import os
import requests
from app.core.config import (
    LLM_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL,
    LLM_API_KEY, LLM_BASE_URL, LLM_MODEL,
)


def generate_text(prompt: str, *, system: str | None = None, temperature: float = 0.1) -> str:
    """Shared LLM gateway used by both Planner Agent and the LLM tool."""
    provider = os.getenv("LLM_PROVIDER", LLM_PROVIDER).strip().lower()
    if provider == "ollama":
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = requests.post(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
            json={"model": OLLAMA_MODEL, "messages": messages, "stream": False,
                  "options": {"temperature": temperature}},
            timeout=180,
        )
        response.raise_for_status()
        output = response.json().get("message", {}).get("content", "")
    elif provider in {"openai_compatible", "openai"}:
        if not LLM_API_KEY or not LLM_BASE_URL or not LLM_MODEL:
            raise RuntimeError(
                "Configure LLM_API_KEY, LLM_BASE_URL and LLM_MODEL in backend/.env"
            )
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = requests.post(
            f"{LLM_BASE_URL.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
            json={"model": LLM_MODEL, "messages": messages, "temperature": temperature},
            timeout=180,
        )
        response.raise_for_status()
        output = response.json()["choices"][0]["message"]["content"]
    else:
        raise RuntimeError(f"Unsupported LLM_PROVIDER: {provider}")
    if not isinstance(output, str) or not output.strip():
        raise RuntimeError("LLM returned an empty response")
    return output.strip()
