"""Central configuration: paths and constants shared across the project."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_CSV = RAW_DIR / "ai4i2020.csv"
SAMPLE_CSV = SAMPLE_DIR / "ai4i2020_sample.csv"

RANDOM_SEED = 42

DATASET_NAME = "AI4I 2020 Predictive Maintenance Dataset"
DATASET_URL = "https://archive.ics.uci.edu/dataset/601/ai4i"
DATASET_LICENSE = "CC BY 4.0"


# Phase 4: RAG Configuration

DOCUMENTS_DIR = PROJECT_ROOT / "documents"

CHROMA_DIR = PROJECT_ROOT / "chroma_db"

EMBED_MODEL = "all-MiniLM-L6-v2"

COLLECTION_NAME = "machinemind_docs"

MIN_SIMILARITY = 0.40

import os

OLLAMA_URL = os.environ.get(
    "OLLAMA_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.environ.get(
    "OLLAMA_MODEL",
    "qwen2.5:1.5b"
)

LLM_TIMEOUT_S = float(
    os.environ.get("LLM_TIMEOUT_S", "180")
)

MAX_UPLOAD_ROWS = 20_000