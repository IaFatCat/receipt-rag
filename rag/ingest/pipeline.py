"""Ingestion pipeline: data/raw (bronze) -> data/processed/clean (silver) -> chunks.jsonl (gold).

    python main.py ingest           # incremental: re-extract only files whose bytes changed
    python main.py ingest --full    # ignore the cache and re-extract everything

Extraction is the slow, format-specific part, so its result is cached per file by raw_hash.
Everything after it (site boilerplate, dedup, editions, chunking) is cross-document and cheap,
so it always runs on the whole corpus: the output depends only on inputs + code, never on run order.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from ..config import (CHUNK_TOKENS, FIXED_OVERLAP, FIXED_TOKENS, NEAR_DUP_JACCARD, PIPELINE_VERSION, PROCESSED,
                      RAW, SOURCES, TOKENIZER)
from ..sources import Source, load_sources
from .chunking import chunk_fixed, chunk_stats, chunk_structural, n_tokens, unit_texts
from .extract import extract
from .normalize import find_edition, normalize, strip_site_boilerplate

CLEAN = PROCESSED / "clean"
LEGAL_TYPES = {"law", "regulation", "order"}
_HERE = Path(__file__).resolve().parent
# The extraction cache is valid only for the same file bytes AND the same extract/normalize code:
# editing a cleaning rule invalidates the cache automatically instead of silently serving stale text.
EXTRACT_CODE = hashlib.sha256(b"".join((_HERE / f).read_bytes() for f in ("extract.py", "normalize.py"))).hexdigest()[:12]
# dataset_version also covers the chunker: different chunking rules = a different dataset, even from the same files
CHUNK_CODE = hashlib.sha256((_HERE / "chunking.py").read_bytes()).hexdigest()[:12]


@dataclass
class Doc:
    src: Source
    raw_hash: str = ""
    text: str = ""
    title_in_file: str = ""
    meta: dict = field(default_factory=dict)
    status: str = "ok"          # ok | missing | ocr_required | error | exact_duplicate | near_duplicate
    note: str = ""
    doc_hash: str = ""
    valid_from: date | None = None
    valid_to: date | None = None
    is_current: bool = True
    cached: bool = False

    @property
    def host(self) -> str:
        return urlsplit(self.src.url).netloc if self.src.url else ""


# ---------------------------------------------------------------- helpers

def sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def content_hash(text: str) -> str:
    return sha256(re.sub(r"\s+", " ", text).strip().casefold())


def shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.casefold())
    return {tuple(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


class Audit:
    def __init__(self) -> None:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        self.path = PROCESSED / "audit.jsonl"

    def __call__(self, event: str, doc_id: str, **extra) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event,
               "doc_id": doc_id, "pipeline_version": PIPELINE_VERSION, **extra}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


# ---------------------------------------------------------------- stages

def load_and_extract(sources: list[Source], full: bool, audit: Audit) -> list[Doc]:
    CLEAN.mkdir(parents=True, exist_ok=True)
    docs = []
    for src in sources:
        doc = Doc(src)
        docs.append(doc)
        path = RAW / src.file
        if not path.exists():
            doc.status, doc.note = "missing", "file not in data/raw: run `python main.py fetch`"
            audit("missing", src.id, file=src.file)
            continue
        doc.raw_hash = sha256(path.read_bytes())
        cache = CLEAN / f"{src.id}.json"
        if not full and cache.exists():
            c = json.loads(cache.read_text(encoding="utf-8"))
            if c.get("raw_hash") == doc.raw_hash and c.get("extract_code") == EXTRACT_CODE:
                doc.text, doc.title_in_file, doc.meta = c["text"], c["title_in_file"], c["meta"]
                doc.status, doc.note, doc.cached = c["status"], c.get("note", ""), True
                continue
        try:
            res = extract(path, doc.host)
        except Exception as e:  # one broken file must not stop the batch (dead-letter: see audit)
            doc.status, doc.note = "error", f"{type(e).__name__}: {e}"
            audit("error", src.id, error=doc.note)
            continue
        doc.title_in_file = res.title
        if res.needs_ocr:
            doc.status, doc.note = "ocr_required", "no text layer: send to OCR, not to the index"
            audit("ocr_required", src.id)
        else:
            doc.text, doc.meta = normalize(res.text)
            doc.meta["edition_in_text"] = str(find_edition(res.title, res.text[:3000]) or "")
            audit("extracted", src.id, chars=len(doc.text), raw_hash=doc.raw_hash[:12])
        cache.write_text(json.dumps({"raw_hash": doc.raw_hash, "extract_code": EXTRACT_CODE,
                                     "status": doc.status, "note": doc.note, "title_in_file": doc.title_in_file,
                                     "meta": doc.meta, "text": doc.text}, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    return docs


def remove_site_chrome(docs: list[Doc], audit: Audit) -> dict[str, list[str]]:
    ok = [d for d in docs if d.status == "ok"]
    texts, removed = strip_site_boilerplate({d.src.id: d.text for d in ok}, {d.src.id: d.host for d in ok})
    for d in ok:
        d.text = texts[d.src.id]
    for host, lines in removed.items():
        audit("site_boilerplate_removed", host, lines=lines)
    return removed


def assign_editions(docs: list[Doc], audit: Audit) -> None:
    """valid_from: sources.yaml, else 'редакція від ДД.ММ.РРРР' in the file. Within one work the older
    edition gets valid_to = valid_from of the next one. Old editions stay in the index on purpose:
    retrieval filters by date (as_of = date of the receipt), it does not forget history."""
    for d in docs:
        edition = d.meta.get("edition_in_text") or None
        d.valid_from = d.src.valid_from or (date.fromisoformat(edition) if edition else None)
    works: dict[str, list[Doc]] = {}
    for d in docs:
        if d.status == "ok":
            works.setdefault(d.src.work, []).append(d)
    for work, versions in works.items():
        versions.sort(key=lambda d: d.valid_from or date.min)
        for older, newer in zip(versions, versions[1:]):
            older.valid_to = older.src.valid_to or newer.valid_from
            audit("superseded", older.src.id, by=newer.src.id, valid_to=str(older.valid_to))
    for d in docs:
        d.valid_to = d.valid_to or d.src.valid_to
        d.is_current = d.src.is_current if d.src.is_current is not None else d.valid_to is None


def deduplicate(docs: list[Doc], audit: Audit) -> None:
    seen: dict[str, Doc] = {}
    for d in docs:
        if d.status != "ok":
            continue
        d.doc_hash = content_hash(d.text)
        if d.doc_hash in seen:
            d.status, d.note = "exact_duplicate", f"same content as {seen[d.doc_hash].src.id}"
            audit("exact_duplicate", d.src.id, of=seen[d.doc_hash].src.id)
        else:
            seen[d.doc_hash] = d
    ok = [d for d in docs if d.status == "ok"]
    sh = {d.src.id: shingles(d.text) for d in ok}
    for i, a in enumerate(ok):
        for b in ok[i + 1:]:
            if a.status != "ok" or b.status != "ok":
                continue
            score = jaccard(sh[a.src.id], sh[b.src.id])
            if score < NEAR_DUP_JACCARD:
                continue
            if a.src.work == b.src.work:       # editions of one act: both kept, dates decide (assign_editions)
                audit("edition_pair", a.src.id, other=b.src.id, jaccard=round(score, 2))
                continue
            older, newer = sorted([a, b], key=lambda d: (d.valid_from or date.min, len(d.text)))
            older.status, older.note = "near_duplicate", f"near copy of {newer.src.id} (jaccard {score:.2f})"
            audit("near_duplicate", older.src.id, kept=newer.src.id, jaccard=round(score, 2))


def section_label(path: list[str], points: list[str]) -> str:
    label = " › ".join(path)
    if points:
        span = points[0] if len(points) == 1 else f"{points[0]}–{points[-1].split(' ', 1)[-1]}"
        label = f"{label} › {span}" if label else span
    return label


def build_chunks(docs: list[Doc], now: str, audit: Audit) -> tuple[list[dict], list[dict], dict]:
    structural, fixed = [], []
    all_units: list[str] = []
    seen_chunk: dict[tuple, str] = {}
    for d in docs:
        if d.status != "ok":
            continue
        legal = d.src.doc_type in LEGAL_TYPES
        all_units += unit_texts(d.text, legal)
        # the baseline gets the same document metadata: retrieval is compared under the same filters
        for j, c in enumerate(chunk_fixed(d.text)):
            fixed.append({**c, "chunk_id": f"{d.src.id}#f{j:04d}", "doc_id": d.src.id, "title": d.src.title,
                          "source": d.src.file, "doc_type": d.src.doc_type, "section": "",
                          "context_header": d.src.title, "access": d.src.access,
                          "valid_from": str(d.valid_from) if d.valid_from else None,
                          "valid_to": str(d.valid_to) if d.valid_to else None, "is_current": d.is_current,
                          "chunk_index": j, "strategy": "fixed"})
        kept = 0
        for i, c in enumerate(chunk_structural(d.text, legal=legal)):
            h = sha256(c["text"])[:16]
            # The same text in two documents is dropped only if every field retrieval filters on is equal.
            # An unchanged section of a new edition must stay: with as_of filtering the old edition's copy
            # disappears from the results, and the new edition would have a hole exactly there.
            key = (h, tuple(d.src.access), str(d.valid_from), str(d.valid_to))
            if key in seen_chunk:
                audit("duplicate_chunk", d.src.id, chunk_index=i, of=seen_chunk[key])
                continue
            seen_chunk[key] = f"{d.src.id}#{i:04d}"
            section = section_label(c["section_path"], c["points"])
            structural.append({
                "chunk_id": f"{d.src.id}#{i:04d}",     # stable: a re-run upserts, never duplicates
                "doc_id": d.src.id,
                "title": d.src.title,
                "source": d.src.file,
                "url": d.src.url,
                "doc_type": d.src.doc_type,
                "work": d.src.work,
                "section": section,
                "section_path": c["section_path"],
                "points": c["points"],
                "context_header": f"{d.src.title} › {section}" if section else d.src.title,
                "access": d.src.access,
                "valid_from": str(d.valid_from) if d.valid_from else None,
                "valid_to": str(d.valid_to) if d.valid_to else None,
                "is_current": d.is_current,
                "doc_hash": d.doc_hash,
                "chunk_hash": h,
                "chunk_index": i,
                "n_tokens": n_tokens(c["text"]),
                "text": c["text"],
                "strategy": "structural",
                "pipeline_version": PIPELINE_VERSION,
                "ingested_at": now,
            })
            kept += 1
        audit("chunked", d.src.id, chunks=kept)
    stats = {"structural": chunk_stats(structural, all_units), "fixed": chunk_stats(fixed, all_units)}
    return structural, fixed, stats


def dataset_version(docs: list[Doc]) -> str:
    payload = {"pipeline": PIPELINE_VERSION, "extract_code": EXTRACT_CODE, "chunk_code": CHUNK_CODE, "tokenizer": TOKENIZER,
               "chunking": [CHUNK_TOKENS, FIXED_TOKENS, FIXED_OVERLAP, NEAR_DUP_JACCARD],
               "sources_yaml": sha256(SOURCES.read_bytes()),
               "files": sorted((d.src.file, d.raw_hash) for d in docs)}
    return sha256(json.dumps(payload, sort_keys=True))[:16]


# ---------------------------------------------------------------- run

def run(full: bool = False) -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    audit = Audit()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    docs = load_and_extract(load_sources(), full, audit)
    chrome = remove_site_chrome(docs, audit)
    assign_editions(docs, audit)
    deduplicate(docs, audit)
    structural, fixed, stats = build_chunks(docs, now, audit)

    version = dataset_version(docs)
    for name, rows in (("chunks.jsonl", structural), ("chunks_fixed.jsonl", fixed)):
        with (PROCESSED / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    per_doc = {d.src.id: {"file": d.src.file, "status": d.status, "note": d.note,
                          "chunks": sum(1 for c in structural if c["doc_id"] == d.src.id),
                          "raw_hash": d.raw_hash, "doc_hash": d.doc_hash, "work": d.src.work,
                          "valid_from": str(d.valid_from) if d.valid_from else None,
                          "valid_to": str(d.valid_to) if d.valid_to else None, "is_current": d.is_current,
                          "amendment_notes": len(d.meta.get("amendments", [])), "cached": d.cached}
               for d in docs}
    manifest = {"dataset_version": version, "pipeline_version": PIPELINE_VERSION, "created_at": now,
                "tokenizer": TOKENIZER, "chunk_tokens": CHUNK_TOKENS, "documents": per_doc}
    (PROCESSED / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {"dataset_version": version, "documents": per_doc, "chunking": stats,
              "site_boilerplate_lines": {h: len(v) for h, v in chrome.items()},
              "formats": sorted({d.src.file.rsplit(".", 1)[-1] for d in docs if d.status == "ok"})}
    (PROCESSED / "chunking_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    (PROCESSED / "chunking_report.md").write_text(report_markdown(report), encoding="utf-8")
    return report


def report_markdown(report: dict) -> str:
    """The comparison table README links to: regenerated on every run, so it never goes stale."""
    s, f = report["chunking"]["structural"], report["chunking"]["fixed"]
    docs = report["documents"].values()
    lines = [f"# Chunking report — dataset `{report['dataset_version']}`", "",
             f"Документів у sources.yaml: {len(report['documents'])}, проіндексовано: "
             f"{sum(d['status'] == 'ok' for d in docs)}, формати: {', '.join(report['formats'])}.", "",
             "| Стратегія | Чанків | Сер. токенів | Макс. токенів | Початок посеред речення | "
             "Розрізані рядки таблиць | Розрізані одиниці (пункти, абзаци, таблиці) |",
             "|---|---|---|---|---|---|---|"]
    for name, st in ((f"structural {CHUNK_TOKENS}", s), (f"fixed {FIXED_TOKENS}/{FIXED_OVERLAP}", f)):
        lines.append(f"| {name} | {st['chunks']} | {st['avg_tokens']} | {st['max_tokens']} | {st['starts_mid_sentence']} | "
                     f"{st['cut_table_rows']} | {st.get('units_split', 0)} з {st.get('units_total', 0)} |")
    lines += ["", "| Документ | Статус | Чанків | Діє з → до |", "|---|---|---|---|"]
    for doc_id, d in report["documents"].items():
        lines.append(f"| {doc_id} | {d['status']} | {d['chunks']} | {d['valid_from'] or '?'} → {d['valid_to'] or 'now'} |")
    return "\n".join(lines) + "\n"


def print_report(report: dict) -> None:
    print(f"{'document':<36} {'status':<15} {'chunks':>6}  valid_from → valid_to   note")
    for doc_id, d in report["documents"].items():
        period = f"{d['valid_from'] or '?'} → {d['valid_to'] or 'now'}"
        print(f"{doc_id:<36} {d['status']:<15} {d['chunks']:>6}  {period:<23} {d['note']}")
    s, f = report["chunking"]["structural"], report["chunking"]["fixed"]
    print(f"\nchunking ({CHUNK_TOKENS} tok)    chunks  avg tok  max tok  mid-sentence  cut table rows  units split")
    for name, st in (("structural", s), (f"fixed {FIXED_TOKENS}/{FIXED_OVERLAP}", f)):
        print(f"{name:<22} {st['chunks']:>7} {st['avg_tokens']:>8} {st['max_tokens']:>8} {st['starts_mid_sentence']:>13} "
              f"{st['cut_table_rows']:>15} {st.get('units_split', 0):>6}/{st.get('units_total', 0)}")
    docs = report["documents"].values()
    ok = sum(1 for d in docs if d["status"] == "ok")
    print(f"\ndocuments {len(report['documents'])} | indexed {ok} | formats {', '.join(report['formats'])} | "
          f"chunks {s['chunks']} | dataset {report['dataset_version']}")
