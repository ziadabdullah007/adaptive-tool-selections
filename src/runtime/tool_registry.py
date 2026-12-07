from __future__ import annotations

import ast
import math
import operator
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

TOOL_NAMES = ("calculator", "llm", "csv_analysis", "document_qa", "web_search")


def _safe_math(expression: str) -> float:
    if len(expression) > 200:
        raise ValueError("Expression is too long")
    operators = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                 ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 8:
                raise ValueError("Exponent is too large")
            return operators[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        raise ValueError("Only basic arithmetic is supported")
    result = visit(ast.parse(expression, mode="eval").body)
    if not math.isfinite(float(result)):
        raise ValueError("Result is not finite")
    return result


def calculator_tool(expression: str) -> dict[str, Any]:
    started = time.perf_counter()
    value = _safe_math(expression)
    return {"tool": "calculator", "success": True, "output": value,
            "execution_time": time.perf_counter() - started, "execution_cost": 0.0}


def llm_tool(prompt: str, system_prompt: str = "You are a helpful assistant.") -> dict[str, Any]:
    """Call Ollama or an OpenAI-compatible chat endpoint; never silently fake an LLM response."""
    started = time.perf_counter()
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    if provider == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        response = requests.post(f"{base}/api/chat", json={
            "model": model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
            "stream": False,
        }, timeout=120)
        response.raise_for_status()
        output = response.json().get("message", {}).get("content", "")
    else:
        base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        if not key:
            raise RuntimeError("Set LLM_API_KEY (or OPENAI_API_KEY), or use LLM_PROVIDER=ollama")
        response = requests.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "messages": [{"role": "system", "content": system_prompt},
                 {"role": "user", "content": prompt}]}, timeout=120)
        response.raise_for_status()
        output = response.json()["choices"][0]["message"]["content"]
    return {"tool": "llm", "success": bool(output), "output": output,
            "execution_time": time.perf_counter() - started, "execution_cost": 0.0}


def csv_analysis_tool(file_path: str | Path, question: str = "Give a concise data profile and summary.") -> dict[str, Any]:
    started = time.perf_counter()
    path = Path(file_path)
    if path.suffix.lower() != ".csv":
        raise ValueError("CSV Analysis accepts .csv files only")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("The CSV file is empty")
    numeric = frame.select_dtypes(include="number")
    profile = {"rows": int(len(frame)), "columns": list(map(str, frame.columns)),
               "missing_values": {str(k): int(v) for k, v in frame.isna().sum().items()},
               "numeric_summary": numeric.describe().round(3).to_dict() if not numeric.empty else {},
               "sample": frame.head(5).where(pd.notna(frame.head(5)), None).to_dict(orient="records")}
    q = question.lower()
    if "total" in q or "sum" in q:
        for column in numeric.columns:
            if column.lower() in q:
                profile["requested_calculation"] = {"column": str(column), "sum": float(numeric[column].sum())}
                break
    return {"tool": "csv_analysis", "success": True, "output": profile,
            "execution_time": time.perf_counter() - started, "execution_cost": 0.0}


def _extract_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        from docx import Document
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    if suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="replace")
    raise ValueError("Supported document formats: PDF, DOCX, TXT, MD")


def document_qa_tool(file_path: str | Path, question: str, top_k: int = 4) -> dict[str, Any]:
    started = time.perf_counter()
    path = Path(file_path)
    text = _extract_document(path)
    if not text.strip():
        raise ValueError("No extractable text was found in the document")
    chunks = [part.strip() for part in re.split(r"\n+", text) if part.strip()]
    if not chunks:
        chunks = [text[:12000]]
    terms = {w.lower() for w in re.findall(r"[\w'-]+", question) if len(w) > 2}
    ranked = sorted(((sum(1 for term in terms if term in chunk.lower()), i, chunk)
                     for i, chunk in enumerate(chunks)), reverse=True)
    selected = [{"page_or_section": i + 1, "text": chunk[:1600], "score": score}
                for score, i, chunk in ranked[:top_k] if score > 0]
    if not selected:
        selected = [{"page_or_section": i + 1, "text": chunk[:1600], "score": 0}
                    for i, chunk in enumerate(chunks[:min(top_k, 3)])]
    output = {"question": question, "retrieved_passages": selected,
              "note": "Lexical retrieval: use the passages as evidence; no unsupported answer is fabricated."}
    # Optional grounded answer generation when an LLM endpoint is configured and enabled.
    if os.getenv("DOCUMENT_QA_USE_LLM", "false").lower() == "true" and selected:
        context = "\n\n".join(f"Passage {i+1}: {item['text']}" for i, item in enumerate(selected))
        try:
            answer = llm_tool(
                f"Answer the question using only the supplied passages. If the passages do not answer it, say so.\n\nQuestion: {question}\n\nPassages:\n{context}",
                system_prompt="You are a document question-answering assistant. Do not use outside knowledge."
            )
            output["answer"] = answer["output"]
        except Exception as exc:
            output["answer_generation_note"] = f"LLM synthesis unavailable; retrieved evidence is shown. ({exc})"
    return {"tool": "document_qa", "success": True, "output": output,
            "execution_time": time.perf_counter() - started, "execution_cost": 0.0}


def web_search_tool(query: str, max_results: int = 5) -> dict[str, Any]:
    started = time.perf_counter()
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("Set TAVILY_API_KEY to enable live web search")
    response = requests.post("https://api.tavily.com/search", json={
        "api_key": key, "query": query, "max_results": max_results, "search_depth": "basic"
    }, timeout=45)
    response.raise_for_status()
    results = response.json().get("results", [])
    output = [{"title": item.get("title"), "url": item.get("url"),
               "content": item.get("content", "")[:1200]} for item in results]
    return {"tool": "web_search", "success": bool(output), "output": output,
            "execution_time": time.perf_counter() - started, "execution_cost": 0.0}


TOOL_FUNCTIONS = {
    "calculator": calculator_tool,
    "llm": llm_tool,
    "csv_analysis": csv_analysis_tool,
    "document_qa": document_qa_tool,
    "web_search": web_search_tool,
}
