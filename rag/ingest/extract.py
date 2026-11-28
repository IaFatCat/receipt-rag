"""Stage 1: file -> text that keeps the structure (headings as #, lists, tables as | a | b | rows).

Every extractor returns ExtractResult; format-specific problems are handled here, everything
format-independent (Unicode, whitespace, boilerplate) is in normalize.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from charset_normalizer import from_bytes

from ..config import MIN_CHARS_PER_PAGE


@dataclass
class ExtractResult:
    text: str
    needs_ocr: bool = False
    title: str = ""                       # title found in the file itself (<title>, PDF metadata, DOCX Title)
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------- text files

def decode_bytes(data: bytes) -> str:
    """Strict UTF-8 first (never wrong when it succeeds), detection only as a fallback:
    on short Cyrillic texts a detector alone can confuse cp1251 with other code pages."""
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        best = from_bytes(data).best()
        text = str(best) if best is not None else data.decode("cp1251", errors="replace")
    return text.lstrip("﻿")


def extract_text_file(path: Path) -> ExtractResult:
    return ExtractResult(decode_bytes(path.read_bytes()))


# ---------------------------------------------------------------- HTML

HTML_DROP = ["script", "style", "noscript", "template", "nav", "header", "footer", "aside",
             "form", "iframe", "button", "select", "input", "svg", "img", "video", "audio"]
BOILERPLATE_ATTR = re.compile(r"cookie|consent|banner|breadcrumb|menu|navbar|sidebar|footer|header|share|"
                              r"social|advert|promo|subscribe|comment|rating|related|popup|modal", re.I)
INLINE = {"a", "abbr", "b", "bdi", "bdo", "cite", "code", "em", "font", "i", "kbd", "mark", "q", "s",
          "small", "span", "strong", "sub", "sup", "u", "var", "time", "label", "nobr", "wbr"}
BLOCK_TEXT = {"p", "pre", "blockquote", "dd", "dt", "figcaption", "address", "center"}
DOMINANT_SHARE = 0.8        # descend into a child that holds >= 80% of the text: strips page chrome

# Site adapters: where the content is and how its labels map to structure. Generic heuristics
# (main_content) fail on pages where the content is split into sibling blocks: on ZIR the question
# and the answer are two <fieldset>s, and "descend into the biggest block" kept only the answer.
SITE_RULES: dict[str, dict] = {
    "zir.tax.gov.ua": {
        "root": "#bz_hide_window_content",
        "title": "fieldset.ques",                     # the question becomes the document heading
        "labels": {"Коротка:": "## Коротка відповідь", "Повна:": "## Повна відповідь"},
        "drop_lines": {"Детальніше в повній відповіді."},
    },
}


def _attr_text(el: Tag) -> str:
    return " ".join([el.get("id") or "", *(el.get("class") or [])])


def _visible_len(el: Tag) -> int:
    return len(re.sub(r"\s+", "", el.get_text()))


def main_content(soup: BeautifulSoup) -> Tag:
    """<main>/<article> if the page has one; otherwise walk down from <body> while a single child
    holds most of the text (a cheap readability heuristic: menus and footers are thin)."""
    for name in ("main", "article"):
        if (el := soup.find(name)) is not None and _visible_len(el) > 200:
            return el
    node: Tag = soup.body or soup
    while True:
        total = _visible_len(node)
        children = [c for c in node.find_all(recursive=False) if isinstance(c, Tag)]
        best = max(children, key=_visible_len, default=None)
        if best is None or total == 0 or _visible_len(best) < DOMINANT_SHARE * total:
            return node
        node = best


def _table_rows(table: Tag) -> list[str]:
    rows = []
    for tr in table.find_all("tr"):
        cells = [re.sub(r"\s+", " ", c.get_text(" ")).strip().replace("|", "/") for c in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
            if len(rows) == 1:
                rows.append("|" + "---|" * len(cells))
    return rows


def extract_html(path: Path, host: str = "") -> ExtractResult:
    rule = SITE_RULES.get(host, {})
    soup = BeautifulSoup(decode_bytes(path.read_bytes()), "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    for el in soup(HTML_DROP):
        el.decompose()
    for el in soup.find_all(True):
        if el.parent is not None and el.name not in ("html", "body", "main", "article") and BOILERPLATE_ATTR.search(_attr_text(el)):
            el.decompose()
    root = (soup.select_one(rule["root"]) if rule.get("root") else None) or main_content(soup)
    if rule.get("title") and (q := root.select_one(rule["title"])) is not None:
        for legend in q.find_all("legend"):
            legend.decompose()
        heading = soup.new_tag("h1")
        heading.string = re.sub(r"\s+", " ", q.get_text(" ")).strip()
        q.replace_with(heading)
        title = heading.string or title
    for legend in root.find_all("legend"):          # «Питання» / «Відповідь» captions
        legend.decompose()

    blocks: list[tuple[str, str]] = []      # (kind, text): kind decides the separator
    buf: list[str] = []                     # inline text collected until the next block boundary

    def flush() -> None:
        text = "".join(buf)
        buf.clear()
        for line in text.split("\n"):               # <br> inside a paragraph -> separate lines
            if line := re.sub(r"[ \t\r\f\v]+", " ", line).strip():
                blocks.append(("p", line))

    def walk(node: Tag) -> None:
        for el in node.children:
            if isinstance(el, NavigableString):
                buf.append(re.sub(r"\s+", " ", str(el)))
                continue
            if not isinstance(el, Tag):
                continue
            name = el.name
            if name == "br":
                buf.append("\n")
            elif name in INLINE:
                walk(el)
            elif re.fullmatch(r"h[1-6]", name):
                flush()
                for br in el.find_all("br"):        # kodeksy: <h1>Кодекс<br/>Стаття 170. ...</h1>
                    br.replace_with("\n")
                lines = [re.sub(r"\s+", " ", ln).strip() for ln in el.get_text().split("\n")]
                for depth, text in enumerate(t for t in lines if t):
                    blocks.append(("h", "#" * min(int(name[1]) + depth, 6) + " " + text))
            elif name == "li":
                flush()
                if text := re.sub(r"\s+", " ", el.get_text(" ")).strip():
                    blocks.append(("li", "- " + text))
            elif name == "table":
                flush()
                blocks.extend(("tr", row) for row in _table_rows(el))
            elif name in BLOCK_TEXT:
                flush()
                walk(el)
                flush()
            else:                                   # div, section, ul, ol, td outside tables ...
                flush()
                walk(el)
                flush()

    walk(root)
    flush()
    labels, drop = rule.get("labels", {}), rule.get("drop_lines", set())
    blocks = [("h", labels[t]) if t in labels else (k, t) for k, t in blocks if t not in drop]
    out: list[str] = []
    for i, (kind, text) in enumerate(blocks):
        if i:   # list items and table rows stay on consecutive lines, everything else gets a blank line
            out.append("\n" if kind == blocks[i - 1][0] and kind in ("li", "tr") else "\n\n")
        out.append(text)
    return ExtractResult("".join(out), title=title)


# ---------------------------------------------------------------- PDF

def _is_real_table(table, page) -> bool:
    """pdfplumber also reports page frames and signature boxes as 'tables': a whole page of text then
    becomes one cell. A real table has >= 2 rows and >= 2 columns, short cells and does not cover the page."""
    rows = [r for r in table.extract() if any(c for c in r)]
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return False
    x0, top, x1, bottom = table.bbox
    if (x1 - x0) * (bottom - top) > 0.8 * float(page.width) * float(page.height):
        return False
    cells = [c for r in rows for c in r if c]
    filled = len(cells) / sum(len(r) for r in rows)          # text lines in a frame: 1 filled cell of 27
    per_row = len(cells) / len(rows)
    return filled >= 0.4 and per_row >= 2 and sum(len(c) for c in cells) / max(len(cells), 1) < 200


def extract_pdf(path: Path) -> ExtractResult:
    """Text per page (pages separated by \\f); tables become markdown rows and are removed
    from the running text, so a table is not read twice and its cells do not get scrambled."""
    import pdfplumber

    pages: list[str] = []
    with pdfplumber.open(path) as pdf:
        meta_title = (pdf.metadata or {}).get("Title", "") or ""
        for page in pdf.pages:
            page = page.dedupe_chars()          # 'bold' faked by printing every glyph twice -> doubled text
            tables = [t for t in page.find_tables() if _is_real_table(t, page)]
            boxes = [t.bbox for t in tables]

            def outside(obj, boxes=boxes) -> bool:
                x0, top, x1, bottom = obj.get("x0", 0), obj.get("top", 0), obj.get("x1", 0), obj.get("bottom", 0)
                return not any(b[0] <= x0 and x1 <= b[2] and b[1] <= top and bottom <= b[3] for b in boxes)

            text = (page.filter(outside) if boxes else page).extract_text() or ""
            md_tables = []
            for t in tables:
                rows = [[re.sub(r"\s+", " ", c or "").strip().replace("|", "/") for c in row] for row in t.extract()]
                rows = [r for r in rows if any(r)]
                if rows:
                    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
                    md += ["| " + " | ".join(r) + " |" for r in rows[1:]]
                    md_tables.append("\n".join(md))
            pages.append("\n\n".join([text, *md_tables]).strip())
    chars = sum(len(p.strip()) for p in pages)
    needs_ocr = bool(pages) and chars < MIN_CHARS_PER_PAGE * len(pages)
    return ExtractResult("\f".join(pages), needs_ocr=needs_ocr, title=str(meta_title).strip())


# ---------------------------------------------------------------- DOCX

def extract_docx(path: Path) -> ExtractResult:
    """Walk the body in document order: doc.paragraphs and doc.tables separately lose the order."""
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(path)
    out: list[str] = []
    prev_kind = ""
    counter = 0                     # numbering of the current "List Number" run
    title = ""

    def add(kind: str, text: str) -> None:
        nonlocal prev_kind
        if out:
            out.append("\n" if kind == prev_kind and kind in ("li", "tr") else "\n\n")
        out.append(text)
        prev_kind = kind

    for el in doc.element.body.iterchildren():
        if isinstance(el, CT_Tbl):
            counter = 0
            for r, row in enumerate(Table(el, doc).rows):
                cells, last = [], None
                for cell in row.cells:              # a merged cell is returned once per grid column
                    if cell._tc is not last:
                        cells.append(re.sub(r"\s+", " ", cell.text).strip().replace("|", "/"))
                    last = cell._tc
                add("tr", "| " + " | ".join(cells) + " |")
                if r == 0:
                    add("tr", "|" + "---|" * len(cells))
            continue
        if not isinstance(el, CT_P):
            continue
        p = Paragraph(el, doc)
        text = p.text.strip()
        if not text:
            continue
        style = (p.style.name if p.style is not None else "") or ""
        numbered = p._p.pPr is not None and p._p.pPr.numPr is not None
        if style == "Title":
            counter = 0
            title = title or text
            add("h", "# " + text)
        elif m := re.fullmatch(r"Heading (\d)", style):
            counter = 0
            add("h", "#" * min(int(m.group(1)) + 1, 6) + " " + text)
        elif style.startswith("List Number"):
            counter += 1
            add("li", f"{counter}. {text}")
        elif style.startswith("List Bullet") or numbered:
            add("li", "- " + text)
        else:
            counter = 0
            add("p", text)
    return ExtractResult("".join(out), title=title)


# ---------------------------------------------------------------- dispatch

def extract(path: Path, host: str = "") -> ExtractResult:
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return extract_text_file(path)
    if suffix in (".html", ".htm"):
        return extract_html(path, host)
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix == ".docx":
        return extract_docx(path)
    raise ValueError(f"unsupported file type: {suffix}")
