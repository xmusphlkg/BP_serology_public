#!/usr/bin/env python3
"""
fetch_cli.py
============
Isolated network retrieval step that caches raw API/portal responses under
`data/serology/literature_search/raw_cache/`. Separating network retrieval from
local parsing, deduplication, screening, and Excel generation ensures all data
processing runs deterministically offline.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.literature_search.fetchers import (  # noqa: E402
    fetch_all_online_sources,
    fetch_pubscholar_portal,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO_ROOT / "data/serology/literature_search/raw_cache",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force fresh HTTP requests instead of reading existing raw_cache files.",
    )
    parser.add_argument(
        "--pubscholar-only",
        action="store_true",
        help="Only run/refresh PubScholar (via local headless Chromium CDP on 127.0.0.1:9222).",
    )
    args = parser.parse_args()

    if args.pubscholar_only:
        ps_recs, ps_logs = fetch_pubscholar_portal(
            args.cache_dir, refresh=args.refresh, offline=False
        )
        print(
            f"[fetch_cli] Completed PubScholar retrieval: {len(ps_recs)} records across {len(ps_logs)} queries."
        )
        for lg in ps_logs:
            print("  ", lg)
        return 0

    records, logs = fetch_all_online_sources(args.cache_dir, refresh=args.refresh)
    out_log = args.cache_dir.parent / "online_fetch_runs.csv"
    out_log.parent.mkdir(parents=True, exist_ok=True)
    if logs:
        with out_log.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(logs[0].keys()))
            writer.writeheader()
            writer.writerows(logs)
    print(
        f"[fetch_cli] Completed online retrieval: {len(records)} raw records across {len(logs)} queries."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
