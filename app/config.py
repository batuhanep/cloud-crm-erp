"""Environment-driven configuration for CloudCRM-ERP."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"
TEMPLATES_DIR = BASE_DIR / "app" / "templates"


def normalize_database_url(raw_url: str) -> str:
    """Ensure Supabase/standard Postgres URLs use the psycopg v3 SQLAlchemy driver."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


DATABASE_URL: str = normalize_database_url(
    os.getenv("DATABASE_URL", "sqlite:///./local_dev.db")
)

AZURE_STORAGE_CONNECTION_STRING: str = os.getenv(
    "AZURE_STORAGE_CONNECTION_STRING", ""
).strip()
AZURE_STORAGE_CONTAINER: str = os.getenv(
    "AZURE_STORAGE_CONTAINER", "ticket-attachments"
).strip()

HF_GGUF_REPO_ID: str = os.getenv(
    "HF_GGUF_REPO_ID", "batuhan96/crm-destek-qwen25-3b-gguf"
).strip()
HF_GGUF_FILENAME: str = os.getenv(
    "HF_GGUF_FILENAME", "crm-qwen25-3b-q4_k_m.gguf"
).strip()
LOCAL_GGUF_PATH: str = os.getenv("LOCAL_GGUF_PATH", "").strip()
MODEL_CACHE_DIR: Path = Path(os.getenv("MODEL_CACHE_DIR", "/tmp/models"))
LLM_N_THREADS: int = int(os.getenv("LLM_N_THREADS", "4"))

MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024  # 5 MB safety limit
BASELINE_MODEL_PATH: Path = MODELS_DIR / "baseline_model.joblib"
