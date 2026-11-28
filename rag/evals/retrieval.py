"""Retrieval quality: every question × chunking strategy × retrieval mode.

hit@k       share of questions with at least one relevant chunk in the top k (what the course calls recall@k:
            "is the right chunk there at all")
recall@k    share of all relevant (document, fragment) pairs found in the top k (stricter: multi-source questions)
MRR@10      mean of 1 / rank of the first relevant chunk (0 if none in top 10): "how high is it"
leaks       questions whose top 10 contains a forbidden document (outdated edition / another access group)
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from ..config import EVALS, TOP_K
from ..retrieve import MODES, Hit, MetaFilter, Retriever

# The configuration the RAG answers will use (step 3): structural chunks carry the section / point a citation
# needs, and hybrid + rerank has the best recall@10. The table still shows every configuration.
PRIMARY = "structural/hybrid_rerank"


class Relevant(BaseModel):
    doc: str
    contains: str


class Question(BaseModel):
    id: str
    question: str
    as_of: date | None = None
    groups: list[str] = Field(default_factory=lambda: ["all"])
    relevant: list[Relevant] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    note: str = ""

    @property
    def filter(self) -> MetaFilter:
        return MetaFilter(groups=self.groups, as_of=self.as_of)


def load_questions(path: Path | None = None) -> list[Question]:
    path = path or EVALS / "retrieval_questions.yaml"
    return [Question(**q) for q in yaml.safe_load(path.read_text(encoding="utf-8"))]


def is_relevant(hit: Hit, rel: Relevant) -> bool:
    return hit.doc_id == rel.doc and rel.contains in hit.text


def score_question(q: Question, hits: list[Hit]) -> dict:
    first = next((rank for rank, h in enumerate(hits, 1) if any(is_relevant(h, r) for r in q.relevant)), None)

    def covered(k: int) -> int:
        return sum(1 for r in q.relevant if any(is_relevant(h, r) for h in hits[:k]))

    return {"id": q.id, "first_relevant_rank": first,
            "covered@5": covered(5), "covered@10": covered(10), "n_relevant": len(q.relevant),
            "leaked": sorted({h.doc_id for h in hits if h.doc_id in q.forbidden}),
            "top3": [f"{h.chunk_id} ({h.section[-60:]})" for h in hits[:3]]}


def aggregate(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["n_relevant"]]
    n = max(len(answerable), 1)

    def hit_at(k: int) -> float:
        return sum(1 for r in answerable if r["first_relevant_rank"] and r["first_relevant_rank"] <= k) / n

    return {"questions": len(answerable),
            "hit@1": round(hit_at(1), 3), "hit@5": round(hit_at(5), 3), "hit@10": round(hit_at(10), 3),
            "recall@5": round(sum(r["covered@5"] for r in answerable) / max(sum(r["n_relevant"] for r in answerable), 1), 3),
            "recall@10": round(sum(r["covered@10"] for r in answerable) / max(sum(r["n_relevant"] for r in answerable), 1), 3),
            "mrr@10": round(sum(1 / r["first_relevant_rank"] for r in answerable if r["first_relevant_rank"]) / n, 3),
            "leaks": sum(1 for r in rows if r["leaked"])}


async def evaluate(retrievers: dict[str, Retriever], questions: list[Question],
                   modes: tuple[str, ...] = MODES) -> dict:
    results: dict = {"configs": {}, "per_question": {}}
    for strategy, retriever in retrievers.items():
        for mode in modes:
            name = f"{strategy}/{mode}"
            print(f"  eval {name} ({len(questions)} questions)", flush=True)
            rows = [score_question(q, await retriever.search(q.question, q.filter, mode=mode, k=TOP_K))
                    for q in questions]
            if retriever.reranker is not None:
                retriever.reranker.cache.save()          # keep computed rerank scores even if a later config fails
            results["configs"][name] = aggregate(rows)
            results["per_question"][name] = rows
    return results


def report_markdown(results: dict, questions: list[Question]) -> str:
    lines = ["# Retrieval evaluation", "",
             f"{len([q for q in questions if q.relevant])} питань з відомою відповіддю + "
             f"{len([q for q in questions if not q.relevant])} лише на витік доступу; top-{TOP_K}.", "",
             "| Конфігурація | hit@1 | hit@5 | hit@10 | recall@5 | recall@10 | MRR@10 | витоки |",
             "|---|---|---|---|---|---|---|---|"]
    best = max(results["configs"].items(), key=lambda kv: (kv[1]["mrr@10"], kv[1]["hit@5"]))[0]
    primary = PRIMARY if PRIMARY in results["configs"] else best
    lines[2] += f" **Жирним** — робоча конфігурація ({primary}); ↑ — найвищий MRR@10 ({best})."
    for name, m in results["configs"].items():
        label = (f"**{name}**" if name == primary else name) + (" ↑" if name == best else "")
        lines.append(f"| {label} | {m['hit@1']} | {m['hit@5']} | {m['hit@10']} | {m['recall@5']} | "
                     f"{m['recall@10']} | {m['mrr@10']} | {m['leaks']} |")
    lines += ["", f"## По питаннях: {primary}", "", "| id | питання | ранг першого релевантного | витік | top-1 |",
              "|---|---|---|---|---|"]
    by_id = {q.id: q for q in questions}
    for r in results["per_question"][primary]:
        q = by_id[r["id"]]
        rank = r["first_relevant_rank"] if q.relevant else "—"
        lines.append(f"| {r['id']} | {q.question[:70]}{' (as_of ' + str(q.as_of) + ')' if q.as_of else ''}"
                     f"{' (groups ' + ','.join(q.groups) + ')' if q.groups != ['all'] else ''} | "
                     f"{rank if rank is not None else 'не знайдено'} | {', '.join(r['leaked']) or '—'} | "
                     f"{r['top3'][0] if r['top3'] else '—'} |")
    return "\n".join(lines) + "\n"


def write_results(results: dict, questions: list[Question], out_dir: Path | None = None) -> Path:
    out_dir = out_dir or EVALS / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retrieval.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    md = out_dir / "retrieval.md"
    md.write_text(report_markdown(results, questions), encoding="utf-8")
    return md
