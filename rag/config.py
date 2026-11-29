"""Paths and pipeline constants in one place, so every stage and every eval run reads the same values."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=value lines). Real environment variables win over the file."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

DATA = Path(os.environ.get("RAG_DATA_DIR") or ROOT / "data")   # tests point this at a fixture corpus
RAW = DATA / "raw"
SOURCES = DATA / "sources.yaml"
PROCESSED = DATA / "processed"
INDEX = DATA / "index"
EVALS = Path(os.environ.get("RAG_EVALS_DIR") or ROOT / "evals")

PIPELINE_VERSION = "ingest-v1"

# Tokenizer: o200k_base (GPT-4o family). Ukrainian costs ~1.3-1.6x more tokens than English,
# so sizes below are measured in tokens of this encoding, not in characters.
TOKENIZER = "o200k_base"

# Structural chunking: whole legal points / paragraphs / tables packed up to this many tokens.
# 400 holds a typical ПКУ sub-point with its neighbours, or a whole ZIR answer; see README.
CHUNK_TOKENS = 400
# Fixed-size baseline for the comparison: same size, 15% overlap.
FIXED_TOKENS = 400
FIXED_OVERLAP = 60

NEAR_DUP_JACCARD = 0.8      # word 5-shingles; ZIR answers to reworded questions score 0.8-0.9
MIN_CHARS_PER_PAGE = 50     # PDF page with less text has no usable text layer -> OCR

# ---------------------------------------------------------------- step 2: index and retrieval
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")                       # Ollama model name
RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")    # sentence-transformers CrossEncoder
# CI has no Ollama and no reranker model: it runs on the vectors / scores cached in data/index.
CACHE_ONLY = os.environ.get("RAG_CACHE_ONLY", "") not in ("", "0", "false", "False")

CANDIDATES = 30             # per retriever (dense, BM25) before fusion; also what the reranker sees
RRF_K = 60                  # reciprocal rank fusion constant (Cormack et al. 2009)
TOP_K = 10

# ---------------------------------------------------------------- step 3: answers (OpenRouter, OpenAI-compatible API)
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
GEN_MODEL = os.environ.get("GEN_MODEL", "openai/gpt-4o-mini")        # answers: cheap and fast
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "openai/gpt-4.1-mini")   # step 4: one class stronger than the generator
PROMPT_VERSION = os.environ.get("PROMPT_VERSION", "v1")
JUDGE_PROMPT_VERSION = os.environ.get("JUDGE_PROMPT_VERSION", "v2")   # prompts/judge_<v>.md
PROMPTS = ROOT / "prompts"
LLM_BUDGET_USD = float(os.environ.get("LLM_BUDGET_USD", "1.0"))     # hard stop per process: no runaway loops

CONTEXT_TOKENS = 3000       # budget for the sources block; the rest of the window stays free for the answer
ABSTAIN_SCORE = 0.15        # top rerank score below this: nothing relevant -> «не знаю» without an LLM call
MIN_CONTEXT_SCORE = 0.05    # chunks scored below this by the reranker are noise, not context
