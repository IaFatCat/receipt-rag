"""Embeddings: Ollama (bge-m3) behind a content-addressed disk cache.

The cache key is sha256(model + text), so a vector is computed once per distinct text and model:
re-indexing after a chunking change only embeds the chunks that changed, and CI (no Ollama there)
runs entirely from data/index/embeddings.npz committed to the repository.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from ..config import CACHE_ONLY, EMBED_MODEL, INDEX, OLLAMA_BASE_URL


class CacheMiss(RuntimeError):
    """Raised in cache-only mode (CI) when a text has no cached vector / score."""


def text_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


class EmbeddingCache:
    """{key: vector} in one .npz file (float16: half the size, no measurable effect on cosine ranking)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.vectors: dict[str, np.ndarray] = {}
        if path.exists():
            data = np.load(path, allow_pickle=False)
            self.vectors = dict(zip(data["keys"].tolist(), data["vectors"].astype(np.float32)))
        self.dirty = False

    def get(self, key: str) -> np.ndarray | None:
        return self.vectors.get(key)

    def put(self, key: str, vector: np.ndarray) -> None:
        self.vectors[key] = vector
        self.dirty = True

    def save(self, keep: set[str] | None = None) -> None:
        """keep: drop vectors of texts that no longer exist, so the committed file does not grow forever."""
        if keep is not None:
            stale = set(self.vectors) - keep
            for k in stale:
                del self.vectors[k]
            self.dirty = self.dirty or bool(stale)
        if not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self.vectors)
        np.savez_compressed(self.path, keys=np.array(keys),
                            vectors=np.stack([self.vectors[k] for k in keys]).astype(np.float16))
        self.dirty = False


class Embedder(Protocol):
    model: str

    async def embed(self, texts: list[str]) -> np.ndarray: ...


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (408, 429, 500, 502, 503, 504)
    return isinstance(exc, (httpx.TransportError, httpx.TimeoutException))


class OllamaEmbedder:
    """POST /api/embed with a batch of inputs. Ollama on a CPU server: small batches, low concurrency."""

    def __init__(self, model: str = EMBED_MODEL, base_url: str = OLLAMA_BASE_URL,
                 batch_size: int = 16, concurrency: int = 2, timeout: float = 300,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.model, self.base_url, self.batch_size = model, base_url, batch_size
        self._concurrency = concurrency
        self._timeout = timeout
        self._transport = transport          # tests inject httpx.MockTransport

    @retry(retry=retry_if_exception(_transient), wait=wait_exponential(min=2, max=60),
           stop=stop_after_attempt(5), reraise=True)
    async def _post(self, client: httpx.AsyncClient, batch: list[str]) -> list[list[float]]:
        resp = await client.post(f"{self.base_url}/api/embed", json={"model": self.model, "input": batch})
        if resp.status_code == 404 and "not found" in resp.text:
            raise RuntimeError(f"Ollama has no model '{self.model}': run `ollama pull {self.model}` on the server")
        resp.raise_for_status()
        return resp.json()["embeddings"]

    async def embed(self, texts: list[str]) -> np.ndarray:
        sem = asyncio.Semaphore(self._concurrency)        # created inside the running loop
        async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
            async def one(batch: list[str]) -> list[list[float]]:
                async with sem:
                    return await self._post(client, batch)
            batches = [texts[i:i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
            results = await asyncio.gather(*(one(b) for b in batches))
        vectors = np.array([v for r in results for v in r], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)


class HashEmbedder:
    """Deterministic bag-of-stems vectors for tests: no model, no network, still 'semantic enough'
    for word-overlap queries, so filters and fusion can be tested end to end."""

    model = "hash-test"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    async def embed(self, texts: list[str]) -> np.ndarray:
        from .text import tokenize
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        return out / np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-12)


class CachedEmbedder:
    SAVE_EVERY = 64

    def __init__(self, inner: Embedder, cache: EmbeddingCache, cache_only: bool = CACHE_ONLY) -> None:
        self.inner, self.cache, self.cache_only = inner, cache, cache_only
        self.model = inner.model
        self.computed = 0

    async def embed(self, texts: list[str]) -> np.ndarray:
        keys = [text_key(self.model, t) for t in texts]
        missing = sorted({k: t for k, t in zip(keys, texts) if self.cache.get(k) is None}.items())
        if missing and self.cache_only:
            raise CacheMiss(f"{len(missing)} texts have no cached embedding (RAG_CACHE_ONLY is set): "
                            f"run `python main.py index` where Ollama is reachable and commit data/index/")
        # In portions of SAVE_EVERY texts, saving the cache after each: an interrupted run (Ctrl+C, a dropped
        # connection to Ollama) keeps what it computed, and the next run continues from there.
        for start in range(0, len(missing), self.SAVE_EVERY):
            part = missing[start:start + self.SAVE_EVERY]
            vectors = await self.inner.embed([t for _, t in part])
            for (k, _), v in zip(part, vectors):
                self.cache.put(k, v)
            self.computed += len(part)
            self.cache.save()
            if len(missing) > self.SAVE_EVERY:
                print(f"  embeddings: {start + len(part)}/{len(missing)}", flush=True)
        return np.stack([self.cache.get(k) for k in keys])


def default_embedder() -> CachedEmbedder:
    return CachedEmbedder(OllamaEmbedder(), EmbeddingCache(INDEX / "embeddings.npz"))
