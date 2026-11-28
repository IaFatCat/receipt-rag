"""Stage 2: one canonical text form, so hashing, dedup and chunking all see the same thing."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from datetime import date, datetime

INVISIBLE = re.compile("[​‌‍⁠﻿­]")      # zero-width, word joiner, BOM, soft hyphen
APOSTROPHES = re.compile("[’ʼ‘`´]")                 # ’ ʼ ‘ ` ´ -> ' : one form for BM25 and dedup
PAGE_NUMBER = re.compile(r"^\s*((page|стор\.?|сторінка)\s+)?\d+\s*((of|/|з|із)\s*\d+)?\s*$", re.I)
NUMBERED_TITLE = re.compile(r"^\d+\.\s+[A-ZА-ЯІЇЄҐ]")
AMENDMENT = re.compile(r"\{[^{}]{3,2000}\}")    # zakon.rada / kodeksy notes: {Із змінами, внесеними згідно з ...}
EDITION = re.compile(r"(?:збережена\s+)?редакц(?:ія|ії)\s+(?:від|станом на)\s+(\d{2})\.(\d{2})\.(\d{4})", re.I)
EDGE_LINES = 6              # running headers / footers / e-signature stamps live in the first / last lines of a page
REPEAT_SHARE = 0.6          # a line on >= 60% of the pages is a header or footer


KEEP_NFKC = {"№": "\ue000"}  # NFKC would turn '№' into 'No': protect the characters Ukrainian documents need


def nfkc(text: str) -> str:
    for ch, placeholder in KEEP_NFKC.items():
        text = text.replace(ch, placeholder)
    text = unicodedata.normalize("NFKC", text)
    for ch, placeholder in KEEP_NFKC.items():
        text = text.replace(placeholder, ch)
    return text


def strip_running_lines(pages: list[str]) -> list[str]:
    """Remove lines repeated at the top or bottom of most pages. Needs >= 2 pages:
    on a single page a header cannot be told apart from content."""
    if len(pages) < 2:
        return pages

    def edge_idx(lines: list[str]) -> set[int]:
        idx = [i for i, ln in enumerate(lines) if ln.strip()]
        return set(idx[:EDGE_LINES] + idx[-EDGE_LINES:])

    split = [p.split("\n") for p in pages]
    counts = Counter(ln.strip() for lines in split for ln in {lines[i].strip() for i in edge_idx(lines)})
    need = max(2, math.ceil(len(pages) * REPEAT_SHARE))
    running = {ln for ln, n in counts.items() if n >= need and ln}
    return ["\n".join(ln for i, ln in enumerate(lines) if not (i in edge_idx(lines) and ln.strip() in running))
            for lines in split]


def dehyphenate(text: str) -> str:
    """'секре-\\nтар' -> 'секретар' only when the next line starts lowercase: 'Івано-\\nФранківськ' stays."""
    return re.sub(r"([^\W\d_])-\n[ \t]*([^\W\d_])",
                  lambda m: m.group(1) + m.group(2) if m.group(2).islower() else m.group(0), text)


def unwrap(text: str) -> str:
    """Join lines a PDF broke inside a sentence; keep headings, list items, table rows and legal points."""
    out: list[str] = []
    for line in text.split("\n"):
        prev = out[-1] if out else ""
        joinable = (prev and line and len(prev) >= 60
                    and not prev.lstrip().startswith(("#", "|")) and not line.lstrip().startswith(("#", "|", "- "))
                    and not re.match(r"^(\d+(\.\d+)*[.)]|[а-яєіїґ]\))\s", line)
                    and not re.match(r"^(Стаття|Розділ|РОЗДІЛ|Глава|Додаток|ДОДАТОК)\b", line)
                    and not prev.rstrip().endswith((".", ":", ";", "!", "?")))
        if joinable:
            out[-1] = f"{prev.rstrip()} {line.lstrip()}"
        else:
            out.append(line)
    return "\n".join(out)


def find_edition(*texts: str) -> date | None:
    """'Збережена редакція від 28.02.2013' -> date(2013, 2, 28)."""
    for t in texts:
        if t and (m := EDITION.search(t)):
            try:
                return datetime.strptime(".".join(m.groups()), "%d.%m.%Y").date()
            except ValueError:
                continue
    return None


def normalize(text: str) -> tuple[str, dict]:
    """Returns (clean text, meta). Amendment notes are moved to meta instead of being thrown away:
    they are history of the act, useful for lineage, but noise for retrieval."""
    meta: dict = {}
    # 1. Unicode: NFKC (NBSP -> space, ligatures), line endings, invisible characters, one apostrophe form
    text = nfkc(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = INVISIBLE.sub("", text)
    text = APOSTROPHES.sub("'", text)
    # 2. running headers / footers (multi-page PDFs), page numbers
    pages = strip_running_lines(text.split("\f"))
    pages = ["\n".join(ln for ln in p.split("\n") if not PAGE_NUMBER.match(ln)) for p in pages]
    text = "\n".join(pages)
    # 3. amendment notes of legal acts
    if notes := [re.sub(r"\s+", " ", n.strip("{} \n")) for n in AMENDMENT.findall(text)]:
        meta["amendments"] = notes
        text = AMENDMENT.sub("", text)
    # 4. hyphenation, whitespace, wrapped lines, blank lines
    text = dehyphenate(text)
    text = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n"))
    text = unwrap(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), meta


def strip_site_boilerplate(texts: dict[str, str], hosts: dict[str, str], min_docs: int = 3,
                           share: float = 0.5) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Lines that repeat in most documents from the same site are site chrome ('Поставити питання
    юристу', 'Ця копія може бути застаріла...'), not content. Same idea as PDF running headers,
    applied across documents of one host instead of across pages of one document."""
    by_host: dict[str, list[str]] = {}
    for doc_id, host in hosts.items():
        if host:
            by_host.setdefault(host, []).append(doc_id)
    removed: dict[str, list[str]] = {}
    out = dict(texts)
    for host, ids in by_host.items():
        if len(ids) < min_docs:
            continue
        # markdown headings are structure, not chrome, even when every page has them ('## Повна відповідь')
        counts = Counter(ln for i in ids for ln in {l.strip() for l in texts[i].split("\n")
                                                    if len(l.strip()) > 3 and not l.lstrip().startswith("#")})
        need = max(min_docs, math.ceil(share * len(ids)))
        chrome = {ln for ln, n in counts.items() if n >= need}
        if not chrome:
            continue
        removed[host] = sorted(chrome)
        for i in ids:
            kept = [ln for ln in texts[i].split("\n") if ln.strip() not in chrome]
            out[i] = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return out, removed


def is_numbered_title(line: str) -> bool:
    """'2. Порядок відрядження' is a title; '2. Установити, що ...' is a legal point (a sentence)."""
    line = line.strip()
    return bool(NUMBERED_TITLE.match(line)) and len(line) < 60 and not line.endswith((".", ":", ";", ","))
