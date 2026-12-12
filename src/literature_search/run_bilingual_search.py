#!/usr/bin/env python3
"""
run_bilingual_search.py
=======================
End-to-end bilingual (Chinese & English) literature search, local export
ingestion, cross-database deduplication, PRISMA rule-based screening, and
workbook generation pipeline for pertussis population serosurveys.

Usage:
  # Step 1 (requires internet access if raw_cache is empty or --refresh is passed):
  python3 src/literature_search/fetch_cli.py [--refresh]

  # Step 2 (runs 100% offline from raw_cache + local workbooks/manual_exports):
  python3 src/literature_search/run_bilingual_search.py

  # Or run both together when internet is available:
  python3 src/literature_search/run_bilingual_search.py --live
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.literature_search.dedup_and_screen import run_dedup_and_screening  # noqa: E402
from src.literature_search.export_viewer_datasets import (  # noqa: E402
    build_all_viewer_datasets,
)
from src.literature_search.export_workbooks import export_all_outputs  # noqa: E402
from src.literature_search.fetchers import fetch_all_online_sources  # noqa: E402
from src.literature_search.importers import ingest_all_local_sources  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data/serology/literature_search",
        help="Directory for raw_cache, PRISMA CSV ledgers, and search strategy markdown.",
    )
    parser.add_argument(
        "--workbooks-dir",
        type=Path,
        default=REPO_ROOT / "data/serology/workbooks",
        help="Directory containing legacy search.xlsx, Wanfang exports, and output search_updated.xlsx.",
    )
    parser.add_argument(
        "--output-xlsx",
        type=Path,
        default=REPO_ROOT / "data/serology/workbooks/search_updated.xlsx",
        help="Output path for the refreshed multi-sheet Excel search workbook.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force live network re-fetching of all online databases instead of reading raw_cache.",
    )
    args = parser.parse_args()

    cache_dir = args.out_dir / "raw_cache"
    manual_exports_dir = args.out_dir / "manual_exports"
    denovo_dir = REPO_ROOT / "data/serology/denovo_review"

    print("=== Phase 1: Online / Cached Bilingual Database Retrieval ===", flush=True)
    online_records, online_logs = fetch_all_online_sources(
        cache_dir=cache_dir, refresh=args.refresh, offline=not args.refresh
    )

    print("\n=== Phase 2: Local Workbook & Batch Export Ingestion ===", flush=True)
    local_records, local_logs = ingest_all_local_sources(
        workbooks_dir=args.workbooks_dir,
        manual_exports_dir=manual_exports_dir,
        denovo_dir=denovo_dir,
        include_legacy_search_xlsx=True,
        include_citation_chasing=True,
    )

    all_raw = online_records + local_records
    all_logs = online_logs + local_logs

    print(
        f"\n=== Phase 3: Cross-Database Deduplication & Bilingual PRISMA Screening ({len(all_raw)} raw records) ===",
        flush=True,
    )
    ledger = run_dedup_and_screening(all_raw, repo_root=REPO_ROOT)

    print("\n=== Phase 4: Exporting Updated Workbook & PRISMA Ledgers ===", flush=True)
    summary = export_all_outputs(
        raw_records=all_raw,
        run_logs=all_logs,
        ledger=ledger,
        out_dir=args.out_dir,
        updated_xlsx_path=args.output_xlsx,
    )
    viewer_stats = build_all_viewer_datasets(args.out_dir)
    summary["viewer_datasets"] = viewer_stats

    print("\n[SUCCESS] Bilingual literature search & PRISMA screening summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
