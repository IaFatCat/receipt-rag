"""Step 3: RAG answer with citations.

question ─► hybrid+rerank (filters: groups, as_of) ─► gate №1: top rerank score < ABSTAIN_SCORE → «не знаю», no LLM call
         ─► context packing into CONTEXT_TOKENS (whole chunks by rerank order, noise below MIN_CONTEXT_SCORE dropped)
         ─► prompt (versioned file) with sources as <source id="S1" …> data blocks
         ─► structured output: every claim cites S-ids that were actually in the context (validated; one self-repair)
         ─► gate №2: the model itself returns not_in_corpus when the sources do not contain the answer
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from .config import ABSTAIN_SCORE, CONTEXT_TOKENS, GEN_MODEL, MIN_CONTEXT_SCORE, PROMPT_VERSION, PROMPTS
from .ingest.chunking import n_tokens
from .llm import ContextOverflow, OpenRouterClient
from .retrieve import Hit, MetaFilter, Retriever

NOT_IN_CORPUS = "У документах цього немає."


# ---------------------------------------------------------------- structured output

class Claim(BaseModel):
    text: str = Field(min_length=3, description="One statement in Ukrainian, numbers exactly as in the source")
    sources: list[str] = Field(min_length=1, description="Ids of sources that directly support it, e.g. ['S2']")

    @field_validator("sources")
    @classmethod
    def only_known_sources(cls, v: list[str], info: ValidationInfo) -> list[str]:
        allowed = (info.context or {}).get("allowed")
        if allowed is not None and (unknown := [s for s in v if s not in allowed]):
            raise ValueError(f"unknown source ids {unknown}; allowed: {sorted(allowed)}")
        return v


class RAGAnswer(BaseModel):
    status: Literal["answered", "not_in_corpus"]
    claims: list[Claim] = Field(description="Empty when status is not_in_corpus")
    missing: str = Field(description="What the sources do not cover; empty string if nothing is missing")

    @model_validator(mode="after")
    def consistent(self) -> "RAGAnswer":
        if self.status == "answered" and not self.claims:
            raise ValueError("status 'answered' needs at least one claim")
        if self.status == "not_in_corpus" and self.claims:
            raise ValueError("status 'not_in_corpus' must have no claims")
        return self


# ---------------------------------------------------------------- context

@dataclass
class Source:
    sid: str
    hit: Hit
    block: str


@dataclass
class PackedContext:
    sources: list[Source]
    tokens: int

    @property
    def ids(self) -> set[str]:
        return {s.sid for s in self.sources}

    def text(self) -> str:
        return "\n\n".join(s.block for s in self.sources)

    def shrink(self, ratio: float = 0.6) -> "PackedContext":
        keep = self.sources[: max(1, int(len(self.sources) * ratio))]
        return PackedContext(keep, sum(n_tokens(s.block) for s in keep))


def _attr(v: str) -> str:
    return v.replace('"', "'").replace("<", "‹").replace(">", "›")


def source_block(sid: str, hit: Hit) -> str:
    """The chunk as a data block. A '<source' / '</source' inside the text is defused, so a document cannot
    close its block early and pose as an instruction."""
    body = re.sub(r"</?\s*source", lambda m: m.group(0).replace("<", "‹"), hit.text, flags=re.I)
    return f'<source id="{sid}" doc="{_attr(hit.title or hit.doc_id or "")}" section="{_attr(hit.section)}">\n{body}\n</source>'


def pack_context(hits: list[Hit], budget: int = CONTEXT_TOKENS) -> PackedContext:
    """Whole chunks in rerank order until the token budget is spent; a chunk that does not fit is skipped
    (a smaller one further down may still fit). Chunks are never truncated: half a legal point is worse than none."""
    sources, used = [], 0
    for hit in hits:
        if hit.rerank is not None and hit.rerank < MIN_CONTEXT_SCORE:
            continue
        block = source_block(f"S{len(sources) + 1}", hit)
        size = n_tokens(block)
        if used + size > budget:
            continue
        sources.append(Source(f"S{len(sources) + 1}", hit, block))
        used += size
    return PackedContext(sources, used)


# ---------------------------------------------------------------- prompts

def load_prompt(version: str = PROMPT_VERSION) -> dict[str, str]:
    """prompts/answer_<version>.md with '## system' and '## user' sections."""
    return load_prompt_file(f"answer_{version}")


def load_prompt_file(name: str) -> dict[str, str]:
    text = (PROMPTS / f"{name}.md").read_text(encoding="utf-8")
    parts = dict(re.findall(r"^## (system|user)\s*\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S))
    return {k: v.strip() for k, v in parts.items()}


def build_messages(question: str, ctx: PackedContext, version: str = PROMPT_VERSION) -> list[dict]:
    p = load_prompt(version)
    # the system prompt is static and goes first: providers with prompt caching reuse it across questions
    return [{"role": "system", "content": p["system"]},
            {"role": "user", "content": p["user"].format(sources=ctx.text(), question=question)}]


# ---------------------------------------------------------------- answer

@dataclass
class Citation:
    sid: str
    chunk_id: str
    doc_id: str | None
    title: str | None
    section: str


@dataclass
class AnswerResult:
    question: str
    status: str                                  # answered | not_in_corpus
    claims: list[Claim] = field(default_factory=list)
    missing: str = ""
    citations: dict[str, Citation] = field(default_factory=dict)
    context: list[dict] = field(default_factory=list)   # what the model saw: for faithfulness checks (step 4)
    gate: str = ""                               # retrieval | model | ""
    top_score: float | None = None
    model: str = ""
    prompt_version: str = ""
    context_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0

    def render(self) -> str:
        if self.status != "answered":
            return NOT_IN_CORPUS + (f" ({self.missing.strip().rstrip('.')})" if self.missing.strip() else "")
        used = [sid for c in self.claims for sid in c.sources]
        order = list(dict.fromkeys(used))
        num = {sid: i for i, sid in enumerate(order, 1)}
        lines = [f"{c.text} " + "".join(f"[{num[s]}]" for s in c.sources) for c in self.claims]
        if self.missing:
            lines.append(f"Не знайдено в документах: {self.missing}")
        lines.append("")
        lines.append("Джерела:")
        for sid in order:
            c = self.citations[sid]
            lines.append(f"[{num[sid]}] {c.title} — {short_section(c.section)} ({c.chunk_id})")
        return "\n".join(lines)


def short_section(section: str) -> str:
    """The first path element is the document's own heading, already shown as the title: drop it."""
    parts = section.split(" › ")
    return " › ".join(parts[1:]) if len(parts) > 1 else (section or "весь документ")


async def answer(question: str, retriever: Retriever, client: OpenRouterClient, f: MetaFilter | None = None,
                 model: str = GEN_MODEL, prompt_version: str = PROMPT_VERSION) -> AnswerResult:
    started, spent_before = time.perf_counter(), client.meter.list_cost_usd
    f = f or MetaFilter()
    hits = await retriever.search(question, f, mode="hybrid_rerank", k=10)
    top = hits[0].score if hits else None
    result = AnswerResult(question=question, status="not_in_corpus", top_score=top, model=model,
                          prompt_version=prompt_version)

    def done(r: AnswerResult) -> AnswerResult:
        r.cost_usd = client.meter.list_cost_usd - spent_before     # real price of this answer, cached or not
        r.latency_s = round(time.perf_counter() - started, 2)
        return r

    if top is None or top < ABSTAIN_SCORE:                          # gate №1: nothing relevant was found
        result.gate, result.missing = "retrieval", "релевантних фрагментів не знайдено"
        return done(result)
    ctx = pack_context(hits)
    if not ctx.sources:
        result.gate, result.missing = "retrieval", "релевантних фрагментів не знайдено"
        return done(result)

    for attempt in range(2):
        try:
            parsed = await client.structured(model, build_messages(question, ctx, prompt_version), RAGAnswer,
                                              validation_context={"allowed": ctx.ids})
            break
        except ContextOverflow:
            if attempt == 1 or len(ctx.sources) == 1:
                raise
            ctx = ctx.shrink(0.6)                                   # fewer sources, keep the best-ranked ones

    result.status, result.claims, result.missing = parsed.status, parsed.claims, parsed.missing
    result.gate = "model" if parsed.status == "not_in_corpus" else ""
    result.context_tokens = ctx.tokens
    result.citations = {s.sid: Citation(s.sid, s.hit.chunk_id, s.hit.doc_id, s.hit.title, s.hit.section)
                        for s in ctx.sources}
    result.context = [{"sid": s.sid, "chunk_id": s.hit.chunk_id, "doc_id": s.hit.doc_id,
                       "section": s.hit.section, "text": s.hit.text, "rerank": s.hit.rerank} for s in ctx.sources]
    return done(result)
