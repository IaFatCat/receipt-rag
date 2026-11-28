"""Hybrid retrieval: dense (Qdrant) + lexical (BM25) -> reciprocal rank fusion -> cross-encoder rerank.

Metadata filters are applied INSIDE both retrievers, before ranking, never after:
- access: a chunk the user's groups may not see is never a candidate, so no prompt can leak it;
- as_of: the edition in force on that date (the date of the receipt), the older one when the receipt is old;
- doc_type: e.g. only law + regulation for a strict legal question.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models as qm

from .config import CANDIDATES, RRF_K, TOP_K
from .index.bm25 import BM25
from .index.embeddings import CachedEmbedder
from .index.rerank import Reranker
from .index.store import FAR_FUTURE, day_ts, embed_text, load_chunks, payload

Mode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
MODES: tuple[Mode, ...] = ("dense", "bm25", "hybrid", "hybrid_rerank")


class MetaFilter(BaseModel):
    groups: list[str] = Field(default_factory=lambda: ["all"])
    as_of: date | None = None           # None: only current editions
    doc_types: list[str] | None = None

    def to_qdrant(self) -> qm.Filter:
        must: list[qm.Condition] = [qm.FieldCondition(key="access", match=qm.MatchAny(any=self.groups))]
        if self.doc_types:
            must.append(qm.FieldCondition(key="doc_type", match=qm.MatchAny(any=self.doc_types)))
        if self.as_of is None:
            must.append(qm.FieldCondition(key="is_current", match=qm.MatchValue(value=True)))
        else:
            ts = day_ts(self.as_of, 0)
            must += [qm.FieldCondition(key="valid_from_ts", range=qm.Range(lte=ts)),
                     qm.FieldCondition(key="valid_to_ts", range=qm.Range(gt=ts))]
        return qm.Filter(must=must)

    def matches(self, p: dict) -> bool:
        """The same predicate in Python, for BM25 (one rule, two retrievers: they must never disagree)."""
        if not set(p["access"]) & set(self.groups):
            return False
        if self.doc_types and p["doc_type"] not in self.doc_types:
            return False
        if self.as_of is None:
            return p["is_current"]
        ts = day_ts(self.as_of, 0)
        return p["valid_from_ts"] <= ts < p.get("valid_to_ts", FAR_FUTURE)


class Hit(BaseModel):
    chunk_id: str
    doc_id: str | None
    title: str | None = None
    section: str = ""
    text: str
    score: float                         # rrf for hybrid, cosine for dense, bm25 for bm25, rerank prob for rerank
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rerank: float | None = None


def rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """score(d) = sum over rankings of 1 / (k + rank). Rank-based, so cosine and BM25 scales never mix."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


class Retriever:
    def __init__(self, strategy: str, client: QdrantClient, embedder: CachedEmbedder,
                 reranker: Reranker | None, chunks: list[dict] | None = None) -> None:
        self.collection = strategy
        self.client, self.embedder, self.reranker = client, embedder, reranker
        self.chunks = chunks if chunks is not None else load_chunks(strategy)
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.payloads = [payload(c) for c in self.chunks]
        self.bm25 = BM25([embed_text(c) for c in self.chunks])

    async def _dense(self, query: str, f: MetaFilter, n: int) -> list[tuple[str, float]]:
        vec = (await self.embedder.embed([query]))[0]
        res = self.client.query_points(self.collection, query=vec.tolist(), query_filter=f.to_qdrant(),
                                       limit=n, with_payload=["chunk_id"])
        return [(p.payload["chunk_id"], p.score) for p in res.points]

    def _lexical(self, query: str, f: MetaFilter, n: int) -> list[tuple[str, float]]:
        top = self.bm25.top(query, n, allowed=lambda i: f.matches(self.payloads[i]))
        return [(self.chunks[i]["chunk_id"], s) for i, s in top]

    def _hit(self, cid: str, score: float, **extra) -> Hit:
        c = self.by_id[cid]
        return Hit(chunk_id=cid, doc_id=c.get("doc_id"), title=c.get("title"), section=c.get("section", ""),
                   text=c["text"], score=score, **extra)

    async def search(self, query: str, f: MetaFilter | None = None, mode: Mode = "hybrid_rerank",
                     k: int = TOP_K, candidates: int = CANDIDATES) -> list[Hit]:
        f = f or MetaFilter()
        dense = await self._dense(query, f, candidates) if mode != "bm25" else []
        lexical = self._lexical(query, f, candidates) if mode != "dense" else []
        if mode == "dense":
            return [self._hit(c, s, dense_rank=r) for r, (c, s) in enumerate(dense[:k], 1)]
        if mode == "bm25":
            return [self._hit(c, s, bm25_rank=r) for r, (c, s) in enumerate(lexical[:k], 1)]

        d_rank = {c: r for r, (c, _) in enumerate(dense, 1)}
        l_rank = {c: r for r, (c, _) in enumerate(lexical, 1)}
        fused = sorted(rrf([[c for c, _ in dense], [c for c, _ in lexical]]).items(), key=lambda x: -x[1])
        hits = [self._hit(c, s, dense_rank=d_rank.get(c), bm25_rank=l_rank.get(c)) for c, s in fused[:candidates]]
        if mode == "hybrid" or not hits:
            return hits[:k]
        assert self.reranker is not None, "hybrid_rerank needs a reranker"
        scores = await self.reranker.score(query, [embed_text(self.by_id[h.chunk_id]) for h in hits])
        for h, s in zip(hits, scores):
            h.rerank, h.score = s, s
        return sorted(hits, key=lambda h: -h.score)[:k]
