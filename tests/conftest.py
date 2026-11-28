"""Shared fixtures: the fixture corpus ingested once into a temp dir, and a retriever over it with
deterministic test models (no Ollama, no torch, no network)."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "corpus"
sys.path.insert(0, str(ROOT))

from rag.index.embeddings import CachedEmbedder, EmbeddingCache, HashEmbedder  # noqa: E402
from rag.index.rerank import OverlapScorer, RerankCache, Reranker  # noqa: E402
from rag.index.store import build_collection, embed_text, load_chunks  # noqa: E402
from rag.retrieve import Retriever  # noqa: E402

QUESTIONS = """
- id: t1
  question: Який ліміт на проживання в готелі за ніч?
  as_of: 2025-09-01
  relevant: [{doc: pol_2025, contains: "2000 грн за ніч"}]
  forbidden: [pol_2024]
- id: t2
  question: Який ліміт на проживання для директора?
  groups: [all]
  relevant: []
  forbidden: [limity]
"""


def run_main(data: Path, evals: Path, *cmd: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "RAG_DATA_DIR": str(data), "RAG_EVALS_DIR": str(evals), "RAG_FAKE_MODELS": "1",
           "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, str(ROOT / "main.py"), *cmd], env=env, cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert proc.returncode == 0, proc.stderr[-3000:]
    return proc


@pytest.fixture(scope="session")
def corpus(tmp_path_factory) -> dict:
    data = tmp_path_factory.mktemp("data")
    evals = tmp_path_factory.mktemp("evals")
    shutil.copytree(FIXTURE / "raw", data / "raw")
    shutil.copy(FIXTURE / "sources.yaml", data / "sources.yaml")
    (evals / "retrieval_questions.yaml").write_text(QUESTIONS, encoding="utf-8")
    run_main(data, evals, "ingest")
    return {"data": data, "evals": evals, "processed": data / "processed"}


@pytest.fixture(scope="session")
def retriever(corpus, tmp_path_factory) -> Retriever:
    from qdrant_client import QdrantClient
    chunks = load_chunks("structural", corpus["processed"])
    embedder = CachedEmbedder(HashEmbedder(), EmbeddingCache(tmp_path_factory.mktemp("c") / "e.npz"), cache_only=False)
    client = QdrantClient(":memory:")
    build_collection(client, "structural", chunks, asyncio.run(embedder.embed([embed_text(c) for c in chunks])))
    reranker = Reranker(OverlapScorer(), RerankCache(tmp_path_factory.mktemp("r") / "r.json"), cache_only=False)
    return Retriever("structural", client, embedder, reranker, chunks=chunks)



