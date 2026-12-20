"""Lazy-loading CPU GGUF inference service for the fine-tuned Qwen2.5-3B CRM model."""

from __future__ import annotations

import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from app.config import (
    HF_GGUF_FILENAME,
    HF_GGUF_REPO_ID,
    LLM_N_THREADS,
    LOCAL_GGUF_PATH,
    MODEL_CACHE_DIR,
)
from app.ml_baseline import derive_priority

TAG_REGEX = re.compile(r"\[CATEGORY:\s*([A-Z_]+)\s*\|\s*INTENT:\s*([a-z0-9_]+)\]")


def parse_crm_tag(text: str | None) -> tuple[str | None, str | None]:
    """Extract [CATEGORY: X | INTENT: y] header produced by the fine-tuned Qwen model."""
    match = TAG_REGEX.search(text or "")
    if not match:
        return None, None
    return match.group(1), match.group(2)


def strip_crm_tag(text: str) -> str:
    return TAG_REGEX.sub("", text).strip()


class QwenGGUFService:
    """Downloads (once) and runs the quantized Qwen2.5-3B CRM model via llama-cpp-python."""

    def __init__(self) -> None:
        self._llm: Any = None
        self._lock = threading.Lock()
        self.model_path: str | None = None
        self.load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None

    @property
    def is_configured(self) -> bool:
        return bool(LOCAL_GGUF_PATH or (HF_GGUF_REPO_ID and HF_GGUF_FILENAME))

    def _resolve_model_path(self) -> Path:
        if LOCAL_GGUF_PATH:
            local = Path(LOCAL_GGUF_PATH)
            if not local.exists():
                raise RuntimeError(f"LOCAL_GGUF_PATH not found: {local}")
            return local

        MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        target = MODEL_CACHE_DIR / HF_GGUF_FILENAME
        if target.exists() and target.stat().st_size > 100_000_000:
            return target

        url = f"https://huggingface.co/{HF_GGUF_REPO_ID}/resolve/main/{HF_GGUF_FILENAME}"
        part_path = target.with_suffix(".part")
        timeout = httpx.Timeout(connect=30.0, read=300.0, write=60.0, pool=30.0)
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with part_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            part_path.replace(target)
            return target
        except Exception as exc:
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            free_mb = shutil.disk_usage(MODEL_CACHE_DIR).free // (1024 * 1024)
            raise RuntimeError(
                f"Could not download GGUF model from {HF_GGUF_REPO_ID}/{HF_GGUF_FILENAME}. "
                "Verify HF_GGUF_REPO_ID / HF_GGUF_FILENAME or switch to Baseline mode. "
                f"Details: {exc} (free disk in {MODEL_CACHE_DIR}: {free_mb} MB)"
            ) from exc

    def ensure_loaded(self) -> None:
        if self._llm is not None:
            return
        with self._lock:
            if self._llm is not None:
                return
            try:
                from llama_cpp import Llama  # type: ignore
            except ImportError as exc:
                self.load_error = "llama-cpp-python not installed"
                raise RuntimeError(
                    "llama-cpp-python is not installed in this environment. "
                    "Use the Azure Docker container for Qwen2.5-3B inference, or select Baseline mode locally."
                ) from exc

            path = self._resolve_model_path()
            self._llm = Llama(
                model_path=str(path),
                n_ctx=1024,
                n_threads=LLM_N_THREADS,
                verbose=False,
            )
            self.model_path = str(path)
            self.load_error = None

    def predict(self, message: str, max_tokens: int = 160) -> dict[str, Any]:
        self.ensure_loaded()
        t0 = time.perf_counter()
        response = self._llm.create_chat_completion(
            messages=[{"role": "user", "content": message.strip()}],
            temperature=0.0,
            max_tokens=max_tokens,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raw_output = response["choices"][0]["message"]["content"].strip()
        category, intent = parse_crm_tag(raw_output)
        clean_reply = strip_crm_tag(raw_output) or raw_output

        final_cat = category or "UNKNOWN"
        final_intent = intent or "unparsed_intent"

        return {
            "model_used": "qwen25-3b-gguf",
            "category": final_cat,
            "intent": final_intent,
            "priority": derive_priority(final_cat),
            "confidence": None,
            "latency_ms": latency_ms,
            "top_keywords": [],
            "reply": clean_reply,
            "raw_output": raw_output,
            "tag_parsed": category is not None,
        }


qwen_service = QwenGGUFService()
