"""receipt-rag: RAG over travel-expense and fiscal-receipt regulations (course project, block 2).

    python main.py                     # everything: fetch -> ingest -> index -> eval-retrieval
    python main.py fetch [--force]     # download the public corpus listed in data/sources.yaml
    python main.py ingest [--full]     # raw -> clean -> chunks.jsonl + manifest + chunking report
    python main.py index               # chunks -> embeddings (Ollama bge-m3, cached) -> Qdrant
    python main.py search "питання" [--as-of 2025-08-01] [--groups all accounting] [--mode hybrid_rerank]
    python main.py eval-retrieval      # hit@k / recall@k / MRR for structural & fixed × 4 retrieval modes
    python main.py ask "питання" [--as-of 2025-08-01] [--groups all accounting]   # answer with citations
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import sys
from datetime import date

if sys.version_info < (3, 10):
    sys.exit("Python 3.10+ is required")

# Windows uses the ANSI code page (cp1251) when output goes to a pipe, not a console, and
# characters like '→' in the report crash print(). Always write UTF-8.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


def models():
    """Real models, or deterministic test doubles when RAG_FAKE_MODELS is set (tests, no Ollama / torch)."""
    from rag.config import INDEX
    from rag.index.embeddings import CachedEmbedder, EmbeddingCache, HashEmbedder, default_embedder
    from rag.index.rerank import OverlapScorer, RerankCache, Reranker, default_reranker
    if os.environ.get("RAG_FAKE_MODELS"):
        return (CachedEmbedder(HashEmbedder(), EmbeddingCache(INDEX / "embeddings.npz"), cache_only=False),
                Reranker(OverlapScorer(), RerankCache(INDEX / "rerank_cache.json"), cache_only=False))
    return default_embedder(), default_reranker()


async def cmd_index(embedder, client) -> None:
    from rag.evals.retrieval import load_questions
    from rag.index.build import build_index
    from rag.index.embeddings import text_key
    from rag.index.store import STRATEGIES, embed_text, load_chunks
    sizes = await build_index(client, embedder)
    keep = {text_key(embedder.model, embed_text(c)) for s in STRATEGIES for c in load_chunks(s)}
    keep |= {text_key(embedder.model, q.question) for q in load_questions()}
    embedder.cache.save(keep=keep)
    print(f"index: {sizes} | embedded now: {embedder.computed} | model: {embedder.model}")


async def cmd_eval(embedder, reranker, client) -> None:
    from rag.evals.retrieval import evaluate, load_questions, write_results
    from rag.retrieve import MODES, Retriever
    questions = load_questions()
    modes = MODES
    needs_model = not reranker.cache_only and reranker.model != "overlap-test"
    if needs_model and importlib.util.find_spec("sentence_transformers") is None:
        # no torch on this machine: skip the mode instead of crashing (CI uses cached scores instead)
        print("reranker unavailable (pip install -r requirements-models.txt); evaluating without hybrid_rerank")
        modes = tuple(m for m in MODES if m != "hybrid_rerank")
    retrievers = {s: Retriever(s, client, embedder, reranker) for s in ("structural", "fixed")}
    results = await evaluate(retrievers, questions, modes)
    embedder.cache.save()
    reranker.cache.save()
    md = write_results(results, questions)
    print(md.read_text(encoding="utf-8").split("\n## ")[0])
    print(f"full report: {md} | rerank pairs computed now: {reranker.computed}")


async def cmd_search(embedder, reranker, client, args) -> None:
    from rag.retrieve import MetaFilter, Retriever
    retriever = Retriever(args.strategy, client, embedder, reranker)
    f = MetaFilter(groups=args.groups, as_of=args.as_of)
    for rank, h in enumerate(await retriever.search(args.query, f, mode=args.mode, k=args.k), 1):
        print(f"{rank:>2}. {h.score:.3f}  {h.chunk_id}  [{h.section[-80:]}]")
        print("    " + h.text[:220].replace("\n", " "))
    embedder.cache.save()
    reranker.cache.save()


async def cmd_ask(embedder, reranker, client, args) -> None:
    from rag.answer import answer
    from rag.llm import OpenRouterClient
    from rag.retrieve import MetaFilter, Retriever
    llm = OpenRouterClient()
    retriever = Retriever("structural", client, embedder, reranker)
    result = await answer(args.query, retriever, llm, MetaFilter(groups=args.groups, as_of=args.as_of))
    embedder.cache.save()
    reranker.cache.save()
    print(result.render())
    print(f"\n[{result.model} · prompt {result.prompt_version} · gate: {result.gate or '—'} · "
          f"top rerank {result.top_score if result.top_score is None else round(result.top_score, 3)} · "
          f"context {result.context_tokens} tok · {result.cost_usd:.5f} USD · {result.latency_s} s]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    f = sub.add_parser("fetch", help="download the public corpus")
    f.add_argument("--force", action="store_true", help="download again even if the file exists")
    i = sub.add_parser("ingest", help="build chunks from data/raw")
    i.add_argument("--full", action="store_true", help="ignore the extraction cache")
    sub.add_parser("index", help="embed chunks and build Qdrant collections")
    s = sub.add_parser("search", help="hybrid search from the command line")
    s.add_argument("query")
    s.add_argument("--as-of", type=date.fromisoformat, default=None, help="date of the receipt, YYYY-MM-DD")
    s.add_argument("--groups", nargs="+", default=["all"])
    s.add_argument("--mode", default="hybrid_rerank", choices=["dense", "bm25", "hybrid", "hybrid_rerank"])
    s.add_argument("--strategy", default="structural", choices=["structural", "fixed"])
    s.add_argument("-k", type=int, default=5)
    sub.add_parser("eval-retrieval", help="retrieval metrics for all configurations")
    a = sub.add_parser("ask", help="answer a question with citations (OpenRouter)")
    a.add_argument("query")
    a.add_argument("--as-of", type=date.fromisoformat, default=None, help="date of the receipt, YYYY-MM-DD")
    a.add_argument("--groups", nargs="+", default=["all"])
    args = ap.parse_args()

    if args.cmd in (None, "fetch"):
        from rag.fetch import fetch, print_fetch_report
        print_fetch_report(fetch(force=getattr(args, "force", False)))
        print()
    if args.cmd in (None, "ingest"):
        from rag.ingest.pipeline import print_report, run
        print_report(run(full=getattr(args, "full", False)))
        print()
    if args.cmd in (None, "index", "search", "eval-retrieval", "ask"):
        from rag.index.store import open_client
        embedder, reranker = models()
        client = open_client()
        try:
            if args.cmd in (None, "index", "eval-retrieval"):
                asyncio.run(cmd_index(embedder, client))    # rebuild is seconds when vectors are cached
            if args.cmd in (None, "eval-retrieval"):
                asyncio.run(cmd_eval(embedder, reranker, client))
            if args.cmd == "search":
                asyncio.run(cmd_search(embedder, reranker, client, args))
            if args.cmd == "ask":
                asyncio.run(cmd_ask(embedder, reranker, client, args))
        finally:
            client.close()


if __name__ == "__main__":
    main()
