"""Download the public part of the corpus listed in data/sources.yaml into data/raw.

    python main.py fetch            # download what is missing
    python main.py fetch --force    # download everything again

Idempotent: a file that is already on disk is skipped, so a re-run only fetches what failed.
Raw files are never edited afterwards (bronze layer): cleaning happens in ingestion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import requests
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .config import RAW
from .sources import Source, load_sources

USER_AGENT = "receipt-rag/0.1 (AI Engineering course project; public documents for RAG)"
TIMEOUT = 120               # kodeksy.com.ua can take a minute per page
PAUSE_BETWEEN = 2.0         # be polite to small public sites


class TransientHTTPError(Exception):
    pass


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, (TransientHTTPError, requests.ConnectionError, requests.Timeout))


@dataclass
class FetchResult:
    source: Source
    status: str             # ok | skipped | failed
    detail: str = ""


def _encode_url(url: str) -> str:
    """Cyrillic path segments (…/source-КМУ/type-Постанова/…) must be percent-encoded."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, quote(parts.path, safe="/%()"),
                       parts.query, parts.fragment))


@retry(retry=retry_if_exception(_is_transient), wait=wait_exponential(min=2, max=30),
       stop=stop_after_attempt(4), reraise=True)
def _download(session: requests.Session, url: str) -> bytes:
    resp = session.get(_encode_url(url), timeout=TIMEOUT)
    if resp.status_code in (429, 500, 502, 503, 504):
        raise TransientHTTPError(f"HTTP {resp.status_code}")
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}")
    return resp.content


def _looks_blocked(src: Source, data: bytes) -> str:
    """Anti-bot pages come back as HTTP 200 with a tiny HTML body instead of the document."""
    if src.file.endswith(".pdf"):
        return "" if data[:5] == b"%PDF-" else "expected a PDF, got something else"
    head = data[:20000].decode("utf-8", errors="ignore").lower()
    if len(data) < 3000 or any(m in head for m in ("access denied", "доступ заборонено", "captcha")):
        return "looks like an anti-bot / error page, not the document"
    return ""


def fetch(force: bool = False) -> list[FetchResult]:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "uk,en;q=0.5"})
    results: list[FetchResult] = []
    for src in load_sources():
        target: Path = RAW / src.file
        if not src.url:
            ok = target.exists()
            results.append(FetchResult(src, "skipped" if ok else "failed",
                                       "local file" if ok else "no url and file is missing"))
            continue
        if target.exists() and not force:
            results.append(FetchResult(src, "skipped", "already on disk"))
            continue
        try:
            data = _download(session, src.url)
            if problem := _looks_blocked(src, data):
                raise RuntimeError(problem)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            results.append(FetchResult(src, "ok", f"{len(data) // 1024} KB"))
        except Exception as e:  # one failed source must not stop the rest
            results.append(FetchResult(src, "failed", f"{type(e).__name__}: {e}"))
        time.sleep(PAUSE_BETWEEN)
    return results


def print_fetch_report(results: list[FetchResult]) -> None:
    for r in results:
        detail = r.detail if len(r.detail) <= 140 else r.detail[:137] + "..."
        print(f"{r.status:<8} {r.source.file:<55} {detail}")
    failed = [r for r in results if r.status == "failed"]
    print(f"\n{sum(r.status == 'ok' for r in results)} downloaded, "
          f"{sum(r.status == 'skipped' for r in results)} skipped, {len(failed)} failed")
    if failed:
        print("\nFailed sources: open the url in a browser and save the page (Ctrl+S, 'HTML only' / PDF)")
        print("to the path shown, then run `python main.py ingest`:")
        for r in failed:
            if r.source.url:
                print(f"  {r.source.url}\n    -> data/raw/{r.source.file}")
