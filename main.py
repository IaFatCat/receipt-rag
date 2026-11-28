"""receipt-rag: RAG over travel-expense and fiscal-receipt regulations (course project, block 2).

    python main.py                 # fetch what is missing + ingest (the default one-command run)
    python main.py fetch [--force] # download the public corpus listed in data/sources.yaml
    python main.py ingest [--full] # raw -> clean -> chunks.jsonl + manifest + chunking report
"""

from __future__ import annotations

import argparse
import sys

if sys.version_info < (3, 10):
    sys.exit("Python 3.10+ is required")

# Windows uses the ANSI code page (cp1251) when output goes to a pipe, not a console, and
# characters like '→' in the report crash print(). Always write UTF-8.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    f = sub.add_parser("fetch", help="download the public corpus")
    f.add_argument("--force", action="store_true", help="download again even if the file exists")
    i = sub.add_parser("ingest", help="build chunks from data/raw")
    i.add_argument("--full", action="store_true", help="ignore the extraction cache")
    args = ap.parse_args()

    from rag.fetch import fetch, print_fetch_report
    from rag.ingest.pipeline import print_report, run

    if args.cmd in (None, "fetch"):
        print_fetch_report(fetch(force=getattr(args, "force", False)))
        print()
    if args.cmd in (None, "ingest"):
        print_report(run(full=getattr(args, "full", False)))


if __name__ == "__main__":
    main()
