"""Chunks + vectors -> Qdrant (local mode: a folder on disk, no server) with payload indexes for filtering.

One collection per chunking strategy, so retrieval quality of 'structural' and 'fixed' is measured
with the same embeddings, the same filters and the same questions.
"""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, time, timezone
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models as qm

from ..config import INDEX, PROCESSED

STRATEGIES = {"structural": "chunks.jsonl", "fixed": "chunks_fixed.jsonl"}
FAR_FUTURE = 4_102_444_800            # 2100-01-01: an open-ended validity period
_NS = uuid.UUID("6f1c2d1e-8b8a-4c9e-9a51-0d6c7b2f4e10")


def day_ts(d: str | date | None, default: int) -> int:
    if d is None:
        return default
    if isinstance(d, str):
        d = date.fromisoformat(d)
    return int(datetime.combine(d, time(), tzinfo=timezone.utc).timestamp())


def load_chunks(strategy: str, processed: Path = PROCESSED) -> list[dict]:
    path = processed / STRATEGIES[strategy]
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def embed_text(chunk: dict) -> str:
    """Contextual header + text: '…ст. 170 › пп. 170.9.1' tells the embedding what an orphan sub-point is about."""
    header = chunk.get("context_header") or chunk.get("title") or ""
    return f"{header}\n\n{chunk['text']}" if header else chunk["text"]


def payload(chunk: dict) -> dict:
    return {"chunk_id": chunk["chunk_id"], "doc_id": chunk.get("doc_id"), "doc_type": chunk.get("doc_type"),
            "access": chunk.get("access") or ["all"], "is_current": bool(chunk.get("is_current", True)),
            "valid_from_ts": day_ts(chunk.get("valid_from"), 0),
            "valid_to_ts": day_ts(chunk.get("valid_to"), FAR_FUTURE)}


def open_client(path: Path | None = None) -> QdrantClient:
    if path is None:
        path = INDEX / "qdrant"
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def build_collection(client: QdrantClient, name: str, chunks: list[dict], vectors: np.ndarray) -> None:
    """Recreate from scratch: the collection is derived data (chunks + cached vectors), rebuilding it is
    seconds and avoids stale points of chunks that no longer exist."""
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config=qm.VectorParams(size=vectors.shape[1], distance=qm.Distance.COSINE))
    # Filters work on payload as is. A Qdrant *server* would also want payload indexes on the filtered fields
    # (access, doc_type, is_current, valid_from_ts, valid_to_ts); local mode ignores them, so none are created.
    points = [qm.PointStruct(id=str(uuid.uuid5(_NS, c["chunk_id"])), vector=v.tolist(), payload=payload(c))
              for c, v in zip(chunks, vectors)]
    for i in range(0, len(points), 256):
        client.upsert(name, points=points[i:i + 256])
