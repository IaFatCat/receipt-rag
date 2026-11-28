"""Paths and pipeline constants in one place, so every stage and every eval run reads the same values."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("RAG_DATA_DIR") or ROOT / "data")   # tests point this at a fixture corpus
RAW = DATA / "raw"
SOURCES = DATA / "sources.yaml"
PROCESSED = DATA / "processed"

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
