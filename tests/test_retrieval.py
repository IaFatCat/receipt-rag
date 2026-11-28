"""Step 2 tests: filters, fusion, BM25, caches and the eval report, with deterministic test models
(HashEmbedder / OverlapScorer): no Ollama, no torch, same code paths as production."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "corpus"
sys.path.insert(0, str(ROOT))

from rag.evals.retrieval import Question, Relevant, aggregate, score_question  # noqa: E402
from rag.index.bm25 import BM25  # noqa: E402
from rag.index.embeddings import CacheMiss, CachedEmbedder, EmbeddingCache, HashEmbedder, text_key  # noqa: E402
from rag.index.rerank import OverlapScorer, RerankCache, Reranker  # noqa: E402
from rag.index.store import build_collection, embed_text, load_chunks  # noqa: E402
from rag.index.text import tokenize  # noqa: E402
from rag.retrieve import MODES, Hit, MetaFilter, Retriever, rrf  # noqa: E402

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


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> dict:
    data = tmp_path_factory.mktemp("data")
    evals = tmp_path_factory.mktemp("evals")
    shutil.copytree(FIXTURE / "raw", data / "raw")
    shutil.copy(FIXTURE / "sources.yaml", data / "sources.yaml")
    (evals / "retrieval_questions.yaml").write_text(QUESTIONS, encoding="utf-8")
    run_main(data, evals, "ingest")
    return {"data": data, "evals": evals, "processed": data / "processed"}


@pytest.fixture(scope="module")
def retriever(corpus, tmp_path_factory) -> Retriever:
    from qdrant_client import QdrantClient
    chunks = load_chunks("structural", corpus["processed"])
    embedder = CachedEmbedder(HashEmbedder(), EmbeddingCache(tmp_path_factory.mktemp("c") / "e.npz"), cache_only=False)
    client = QdrantClient(":memory:")
    build_collection(client, "structural", chunks, asyncio.run(embedder.embed([embed_text(c) for c in chunks])))
    reranker = Reranker(OverlapScorer(), RerankCache(tmp_path_factory.mktemp("r") / "r.json"), cache_only=False)
    return Retriever("structural", client, embedder, reranker, chunks=chunks)


def search(r: Retriever, q: str, mode: str, **f) -> list[Hit]:
    return asyncio.run(r.search(q, MetaFilter(**f), mode=mode, k=10))


# ---------------------------------------------------------------- filters: never violated, in any mode

@pytest.mark.parametrize("mode", MODES)
def test_access_group_never_leaks(retriever, mode):
    q = "ліміт проживання директор заступник директора"
    assert "limity" not in {h.doc_id for h in search(retriever, q, mode, groups=["all"])}
    assert "limity" in {h.doc_id for h in search(retriever, q, mode, groups=["all", "accounting"])}


@pytest.mark.parametrize("mode", MODES)
def test_as_of_selects_the_edition_in_force(retriever, mode):
    q = "проживання в готелі ліміт за ніч"
    docs_2024 = {h.doc_id for h in search(retriever, q, mode, as_of=date(2024, 6, 1))}
    docs_2025 = {h.doc_id for h in search(retriever, q, mode, as_of=date(2025, 9, 1))}
    assert "pol_2024" in docs_2024 and "pol_2025" not in docs_2024
    assert "pol_2025" in docs_2025 and "pol_2024" not in docs_2025


def test_default_returns_only_current_editions(retriever):
    docs = {h.doc_id for h in search(retriever, "добові відрядження харчування відсотків", "hybrid")}
    assert "kmu_98_ed2013" not in docs and "pol_2024" not in docs
    old = {h.doc_id for h in search(retriever, "добові харчування відсотків", "hybrid", as_of=date(2014, 1, 1))}
    assert "kmu_98_ed2013" in old


# ---------------------------------------------------------------- retrieval pieces

def test_rrf_rewards_agreement():
    scores = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert scores["a"] == scores["b"] > scores["c"] > 0
    assert scores["d"] == pytest.approx(1 / 63)


def test_bm25_matches_inflected_forms_and_legal_numbers():
    docs = ["Добові витрати під час відрядження", "Звіт подається до п'ятого банківського дня", "пп. 170.9.1 ПКУ"]
    bm = BM25(docs)
    assert bm.top("добових на відрядженні", 1)[0][0] == 0
    assert bm.top("170.9.1", 1)[0][0] == 2
    assert tokenize("фіскальний фіскального фіскальних") == ["фіскал"] * 3


def test_rerank_reorders_and_is_cached(retriever):
    hits = search(retriever, "слип термінала фіскальний чек", "hybrid_rerank")
    assert hits[0].rerank is not None and hits == sorted(hits, key=lambda h: -h.score)
    before = retriever.reranker.computed
    search(retriever, "слип термінала фіскальний чек", "hybrid_rerank")
    assert retriever.reranker.computed == before            # second run: all scores from cache


# ---------------------------------------------------------------- caches

def test_embedding_cache_roundtrip_prune_and_cache_only(tmp_path):
    cache = EmbeddingCache(tmp_path / "e.npz")
    emb = CachedEmbedder(HashEmbedder(), cache, cache_only=False)
    v = asyncio.run(emb.embed(["перший текст", "другий текст"]))
    cache.save(keep={text_key("hash-test", "перший текст")})
    reloaded = EmbeddingCache(tmp_path / "e.npz")
    assert len(reloaded.vectors) == 1
    assert np.allclose(reloaded.get(text_key("hash-test", "перший текст")), v[0], atol=1e-3)
    with pytest.raises(CacheMiss):
        asyncio.run(CachedEmbedder(HashEmbedder(), reloaded, cache_only=True).embed(["другий текст"]))


def test_ollama_client_batches_normalizes_retries_and_explains_missing_model(monkeypatch):
    import httpx
    import tenacity
    from rag.index.embeddings import OllamaEmbedder
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = __import__("json").loads(request.content)
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(503)                                    # transient: retried
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0]] * len(body["input"])})

    emb = OllamaEmbedder(base_url="http://ollama:11434", batch_size=2, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(OllamaEmbedder._post.retry, "wait", tenacity.wait_none())   # no real sleeping in tests
    vectors = asyncio.run(emb.embed(["a", "b", "c"]))
    assert vectors.shape == (3, 2) and np.allclose(vectors[0], [0.6, 0.8])
    assert all(c["model"] == "bge-m3" for c in calls) and max(len(c["input"]) for c in calls) == 2

    missing = OllamaEmbedder(transport=httpx.MockTransport(lambda r: httpx.Response(404, text='model "bge-m3" not found')))
    with pytest.raises(RuntimeError, match="ollama pull bge-m3"):
        asyncio.run(missing.embed(["a"]))


# ---------------------------------------------------------------- metrics and the eval command

def test_metrics():
    q = Question(id="x", question="?", relevant=[Relevant(doc="d", contains="80 євро")], forbidden=["old"])
    hits = [Hit(chunk_id="a", doc_id="old", text="t", score=1), Hit(chunk_id="b", doc_id="d", text="не вище 80 євро", score=.5)]
    row = score_question(q, hits)
    assert row["first_relevant_rank"] == 2 and row["leaked"] == ["old"]
    m = aggregate([row])
    assert m["hit@1"] == 0 and m["hit@5"] == 1 and m["mrr@10"] == 0.5 and m["leaks"] == 1


def test_eval_retrieval_command_writes_report(corpus):
    out = run_main(corpus["data"], corpus["evals"], "eval-retrieval").stdout
    report = (corpus["evals"] / "results" / "retrieval.md").read_text(encoding="utf-8")
    for config in ("structural/hybrid_rerank", "fixed/dense"):
        assert config in report
    assert "| 0 |" in report.split("\n## ")[0]            # leaks column: zero for every configuration
    assert "index:" in out
