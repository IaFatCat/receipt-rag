"""Cross-encoder reranking (bge-reranker-v2-m3, multilingual) behind a disk cache.

A cross-encoder reads query and passage together, so it catches what both retrievers miss
(«не вище 80 євро» vs «скільки добових за кордоном»), but it is ~100x slower than a vector lookup:
it only re-orders the fused top-CANDIDATES. Scores are cached by (model, query, chunk text), so the
evaluation is reproducible and CI runs it without torch or the 2 GB model.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
from typing import Protocol

from ..config import CACHE_ONLY, INDEX, RERANK_MODEL
from .embeddings import CacheMiss, text_key


class Scorer(Protocol):
    model: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderScorer:
    """sentence-transformers is imported lazily: only the machine that computes scores needs torch."""

    def __init__(self, model: str = RERANK_MODEL, max_length: int = 512) -> None:
        self.model, self.max_length = model, max_length
        self._ce = None

    def score(self, query: str, passages: list[str]) -> list[float]:
        if self._ce is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:
                raise RuntimeError("reranker needs: pip install -r requirements-models.txt") from e
            import torch
            # all cores but one by default: the reranker should not freeze the server it runs on
            torch.set_num_threads(int(os.environ.get("RERANK_THREADS") or max(1, (os.cpu_count() or 2) - 1)))
            self._ce = CrossEncoder(self.model, max_length=self.max_length, device="cpu")
        raw = [float(s) for s in self._ce.predict([(query, p) for p in passages], batch_size=8)]
        # bge-reranker gives a sigmoid probability by default; older library versions return logits
        return raw if all(0.0 <= s <= 1.0 for s in raw) else [1 / (1 + math.exp(-s)) for s in raw]


class OverlapScorer:
    """Test double: share of query stems present in the passage."""

    model = "overlap-test"

    def score(self, query: str, passages: list[str]) -> list[float]:
        from .text import tokenize
        q = set(tokenize(query))
        return [len(q & set(tokenize(p))) / max(len(q), 1) for p in passages]


class RerankCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.scores: dict[str, float] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.dirty = False

    def save(self) -> None:
        if self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.scores, sort_keys=True, indent=0), encoding="utf-8")
            self.dirty = False


class Reranker:
    def __init__(self, scorer: Scorer, cache: RerankCache, cache_only: bool = CACHE_ONLY) -> None:
        self.scorer, self.cache, self.cache_only = scorer, cache, cache_only
        self.model = scorer.model
        self.computed = 0

    async def score(self, query: str, passages: list[str]) -> list[float]:
        keys = [text_key(self.model, f"{query}\n\n{p}") for p in passages]
        missing = [(k, p) for k, p in zip(keys, passages) if k not in self.cache.scores]
        if missing and self.cache_only:
            raise CacheMiss(f"{len(missing)} query-passage pairs have no cached rerank score (RAG_CACHE_ONLY)")
        if missing:
            scores = await asyncio.to_thread(self.scorer.score, query, [p for _, p in missing])
            for (k, _), s in zip(missing, scores):
                self.cache.scores[k] = round(s, 6)
            self.cache.dirty = True
            self.computed += len(missing)
        return [self.cache.scores[k] for k in keys]


def default_reranker() -> Reranker:
    return Reranker(CrossEncoderScorer(), RerankCache(INDEX / "rerank_cache.json"))
