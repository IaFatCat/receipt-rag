"""Stage 4: chunking.

structural (main)  - boundaries follow the document: headings (#, Розділ, Глава, Стаття, Додаток) open a
                     section; a legal point ('2.', '170.9.1.') opens a unit that owns everything up to the
                     next point. Whole units (point / paragraph / list / table) are packed up to the token
                     limit and never cut, and a chunk never crosses a section boundary.
fixed (baseline)   - a sliding token window with overlap. Used only to measure what structure buys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import tiktoken

from ..config import CHUNK_TOKENS, FIXED_OVERLAP, FIXED_TOKENS, TOKENIZER
from .normalize import is_numbered_title


@lru_cache(maxsize=1)
def encoder():
    return tiktoken.get_encoding(TOKENIZER)


def n_tokens(text: str) -> int:
    return len(encoder().encode(text))


# ---------------------------------------------------------------- line classification

MD_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
LEGAL_HEADINGS = [   # (regex, level): level decides what a new heading closes
    (re.compile(r"^(?:Розділ|РОЗДІЛ)\s+[IVXLCDM\d]+\b"), 2),
    (re.compile(r"^(?:Глава|ГЛАВА)\s+\d+"), 3),
    (re.compile(r"^Стаття\s+\d+(?:[.-]\d+)*"), 4),
    (re.compile(r"^(?:Додаток|ДОДАТОК)(?:\s+\d+)?\s*$"), 2),
    # 'III. Порядок відрядження за кордон' (Інструкція № 59): without it points 1-4 of sections II and III
    # share one path, and «в межах України» / «за кордон» cannot be told apart by retrieval or citation
    (re.compile(r"^[IVX]{1,5}\.\s+[А-ЯІЇЄҐA-Z][^.]{2,120}$"), 2),
]
POINT = re.compile(r"^(\d+(?:\.\d+)*)\.\s+\S")          # '2. Установити...', '170.9.1. витрати...'
PAREN_POINT = re.compile(r"^(\d+)\)\s+\S")              # '1) проводити розрахункові операції ...'


BOLD_LINE = re.compile(r"^\*\*([^*]{3,200})\*\*$")       # '**Що робити, якщо чек загублено?**' in FAQ


def heading_of(line: str) -> tuple[int, str] | None:
    s = line.strip()
    if m := MD_HEADING.match(s):
        return len(m.group(1)), m.group(2).strip()
    if m := BOLD_LINE.match(s):
        # a line that is bold as a whole is a question / sub-title: one Q&A pair = one section, so a FAQ chunk
        # does not mix three different answers (diluted embeddings, wrong citation)
        return 5, m.group(1).strip()
    for rx, level in LEGAL_HEADINGS:
        if rx.match(s) and len(s) < 250:
            return level, s
    if is_numbered_title(s):                             # short numbered title, e.g. in internal policies
        depth = s.split(" ", 1)[0].rstrip(".").count(".")
        return 4 + depth, s
    return None


def point_label(line: str) -> str | None:
    """'170.9.1. ...' -> 'пп. 170.9.1'; '2.1. ...' -> 'п. 2.1'; '3. ...' -> 'п. 3'."""
    s = line.strip()
    if is_numbered_title(s) or not (m := POINT.match(s)):
        return None
    num = m.group(1)
    return f"пп. {num}" if num.count(".") >= 2 else f"п. {num}"


def unit_kind(line: str) -> str:
    s = line.strip()
    if s.startswith("|") and s.endswith("|"):
        return "table"
    if re.match(r"^([-*•]\s|\d+[.)]\s|[а-яєіїґ]\)\s)", s):
        return "list"
    return "para"


# ---------------------------------------------------------------- units

@dataclass
class Unit:
    kind: str                       # para | list | table | point
    lines: list[str]
    label: str | None = None        # legal point label for kind == "point"

    @property
    def text(self) -> str:
        # paragraphs inside a point are separated by a blank line; list items / table rows by a newline
        out: list[str] = []
        for i, ln in enumerate(self.lines):
            if i:
                same_block = unit_kind(ln) in ("list", "table") and unit_kind(self.lines[i - 1]) == unit_kind(ln)
                out.append("\n" if same_block else "\n\n")
            out.append(ln)
        return "".join(out)


@dataclass
class Section:
    path: list[str]
    units: list[Unit] = field(default_factory=list)


def parse_sections(text: str, legal: bool = True) -> list[Section]:
    """legal=False (FAQ, ZIR answers, internal memos): '1. ...' is an ordinary list item, not a legal point."""
    sections = [Section([])]
    stack: list[tuple[int, str]] = []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if h := heading_of(line):
            level, title = h
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title[:120]))
            sections.append(Section([t for _, t in stack]))
            continue
        units = sections[-1].units
        last = units[-1] if units else None
        if not units and stack and line[:1].islower() and len(line) < 100:
            # 'Додаток 1' / 'до постанови Кабінету Міністрів України': the heading continues on the next line
            level, title = stack[-1]
            stack[-1] = (level, f"{title} {line}"[:160])
            sections[-1].path = [t for _, t in stack]
            continue
        if legal and (label := point_label(line)):
            units.append(Unit("point", [line], label))
            continue
        # '1) ...' is a point of its own in acts numbered that way (Закон про РРО, ст. 3),
        # but a sub-item when it follows a dotted point ('170.9.1. ... 1) ...').
        if legal and (m := PAREN_POINT.match(line)) and not (last is not None and last.kind == "point"
                                                              and not last.label.endswith(")")):
            units.append(Unit("point", [line], f"п. {m.group(1)})"))
            continue
        kind = unit_kind(line)
        if last is not None and line[:1].islower() and last.kind != "table":
            last.lines.append(line)                 # 'нерезидентів, ...;' continues the enumeration above it
            continue
        if last is not None and last.kind == "point":
            last.lines.append(line)                 # everything up to the next point belongs to the point
        elif last is not None and kind in ("table", "list") and last.kind == kind:
            last.lines.append(line)                 # the same table / list stays one unit
        else:
            units.append(Unit(kind, [line]))
    return [s for s in sections if s.units]


# ---------------------------------------------------------------- oversized units

def _split_long(text: str, max_tokens: int) -> list[str]:
    """Sentences first; a 'sentence' that is a ';'-separated enumeration is split on ';' as well."""
    out: list[str] = []
    for sent in re.split(r"(?<=[.!?;])\s+(?=[A-ZА-ЯІЇЄҐ0-9«\"(])", text):
        out.extend([sent] if n_tokens(sent) <= max_tokens else re.split(r"(?<=;)\s+", sent))
    return out


LEAD_TOKENS = 40


def split_unit(unit: Unit, max_tokens: int) -> list[str]:
    """A unit above the limit is split on its own boundaries only: a table by rows with the header
    repeated; a point or paragraph group by its inner paragraphs / items, then by sentences.
    Every continuation piece starts with the unit's lead-in line (shortened), like a repeated table
    header: '170.2.2. ... у разі: […]' — so a piece never starts mid-enumeration without context."""
    text = unit.text
    if n_tokens(text) <= max_tokens:
        return [text]
    if unit.kind == "table":
        header = unit.lines[:2] if len(unit.lines) > 1 and set(unit.lines[1].replace("|", "").strip()) <= set("-: ") else unit.lines[:1]
        if n_tokens("\n".join(header)) > max_tokens // 4:      # a 'header' that long is not a header: no repeat
            return _pack(unit.lines, max_tokens, "\n")
        return _pack(unit.lines[len(header):], max_tokens, "\n", prefix=header)
    first_tokens = encoder().encode(unit.lines[0])
    lead = unit.lines[0] if len(first_tokens) <= LEAD_TOKENS else encoder().decode(first_tokens[:LEAD_TOKENS]).rstrip()
    lead += " […]"
    budget = max_tokens - n_tokens(lead) - 2
    pieces: list[str] = []
    for line in unit.lines:
        pieces.extend([line] if n_tokens(line) <= budget else _split_long(line, budget))
    sep = "\n" if unit.kind == "list" else "\n\n"
    parts = _pack(pieces, budget, sep)
    return parts[:1] + [f"{lead}\n\n{p}" for p in parts[1:]]


def _pack(items: list[str], max_tokens: int, sep: str, prefix: list[str] | None = None) -> list[str]:
    prefix = prefix or []
    parts, cur = [], []
    for item in items:
        if cur and n_tokens(sep.join(prefix + cur + [item])) > max_tokens:
            parts.append(sep.join(prefix + cur))
            cur = []
        cur.append(item)
    if cur:
        parts.append(sep.join(prefix + cur))
    return parts


# ---------------------------------------------------------------- strategies

def chunk_structural(text: str, max_tokens: int = CHUNK_TOKENS, legal: bool = True) -> list[dict]:
    chunks: list[dict] = []
    for sec in parse_sections(text, legal):
        buf: list[str] = []
        labels: list[str] = []

        def emit() -> None:
            if buf:
                chunks.append({"text": "\n\n".join(buf), "section_path": sec.path, "points": list(labels)})
                buf.clear()
                labels.clear()

        for unit in sec.units:
            for piece in split_unit(unit, max_tokens):
                if buf and n_tokens("\n\n".join(buf + [piece])) > max_tokens:
                    emit()
                buf.append(piece)
                if unit.label and unit.label not in labels:
                    labels.append(unit.label)
        emit()
    return chunks


def chunk_fixed(text: str, size: int = FIXED_TOKENS, overlap: int = FIXED_OVERLAP) -> list[dict]:
    tokens = encoder().encode(text)
    chunks, start = [], 0
    while start < len(tokens):
        chunks.append({"text": encoder().decode(tokens[start:start + size]), "section_path": [], "points": []})
        if start + size >= len(tokens):
            break
        start += size - overlap
    return chunks


# ---------------------------------------------------------------- comparison metrics

def chunk_stats(chunks: list[dict], units: list[str] | None = None) -> dict:
    """What naive chunking costs: chunks that start mid-sentence, table rows cut in half and
    (given the structural units of the same documents) legal points that do not fit in one chunk."""
    texts = [c["text"] for c in chunks]
    mid = sum(1 for t in texts if t[:1].islower() or t[:1] in ",.;:)]»")
    cut_tables = sum(1 for t in texts if any(ln.count("|") >= 2 and ln.startswith("|") != ln.endswith("|")
                                             for ln in (x.strip() for x in t.split("\n"))))
    sizes = [n_tokens(t) for t in texts] or [0]
    stats = {"chunks": len(texts), "starts_mid_sentence": mid, "cut_table_rows": cut_tables,
             "avg_tokens": round(sum(sizes) / len(sizes)), "max_tokens": max(sizes)}
    if units is not None:
        split = sum(1 for u in units if not any(u in t for t in texts))
        stats["units_split"] = split
        stats["units_total"] = len(units)
    return stats


def unit_texts(text: str, legal: bool = True) -> list[str]:
    """Every legal point / paragraph / table as one string: the things a chunk should not cut."""
    return [u.text for s in parse_sections(text, legal) for u in s.units]
