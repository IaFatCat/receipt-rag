"""python main.py index: chunks.jsonl / chunks_fixed.jsonl -> embeddings (cached) -> Qdrant collections."""

from __future__ import annotations

from qdrant_client import QdrantClient

from .embeddings import CachedEmbedder
from .store import STRATEGIES, build_collection, embed_text, load_chunks


async def build_index(client: QdrantClient, embedder: CachedEmbedder,
                      strategies: tuple[str, ...] = tuple(STRATEGIES)) -> dict[str, int]:
    sizes = {}
    for strategy in strategies:
        chunks = load_chunks(strategy)
        vectors = await embedder.embed([embed_text(c) for c in chunks])
        build_collection(client, strategy, chunks, vectors)
        sizes[strategy] = len(chunks)
    return sizes
