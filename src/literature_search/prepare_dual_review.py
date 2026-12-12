#!/usr/bin/env python3
"""
prepare_dual_review.py
======================
Creates blinded candidate batches for two independent PRISMA Reviewer Subagents
(Author 1 and Author 2), stripping all automated `prisma_decision` and
`exclusion_code` fields so both reviewers make independent, unbiassed decisions:
  1. `blinded_priority_modern.csv`:
       - All newly recovered China (Mainland + HK/TW/MO) records (2015–2026) not in
         legacy `search.xlsx`, PLUS all 2023–2026 excluded China records whose title
         mentions `抗体|血清|免疫水平|IgG` (to catch any false exclusions!).
       - All newly discovered Global (Non-China) candidate records from 2020–2027
         (pandemic-to-resurgence cycle) not in `denovo_20261125`.
  2. `blinded_historical_china_pre2015.csv`:
       - All newly recovered pre-2015 historical China candidate records not in
         legacy `search.xlsx`.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
BLINDED_FIELDS = [
    "batch_id",
    "study_uid",
    "geographic_track",
    "location_hint",
    "year",
    "doc_category",
    "title",
    "alt_title",
    "authors",
    "journal",
    "doi",
    "pmid",
    "pmcid",
    "sinomed_id",
    "databases_found",
    "url",
    "abstract",
]


def write_blinded_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=BLINDED_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    lit_dir = REPO_ROOT / "data/serology/literature_search"
    dual_dir = lit_dir / "dual_review"
    dual_dir.mkdir(parents=True, exist_ok=True)

    with (lit_dir / "master_deduplicated_ledger.csv").open(encoding="utf-8") as fh:
        ledger = list(csv.DictReader(fh))

    modern_rows: List[Dict[str, str]] = []
    hist_cn_rows: List[Dict[str, str]] = []

    for r in ledger:
        geo = r["geographic_track"]
        in_old = r["in_old_search_xlsx"] == "yes"
        in_denovo = r["in_denovo_20261125"] == "yes"
        dec = r["prisma_decision"]
        yr = int(r["year"]) if r["year"].isdigit() else 0
        t_both = f"{r['title']} {r['alt_title']}".lower()

        if geo in ("China_Mainland", "China_HK_TW_MO") and not in_old:
            if dec != "exclude":
                if yr >= 2015:
                    row = {k: r.get(k, "") for k in BLINDED_FIELDS}
                    row["batch_id"] = "CN_MODERN_2015_2026"
                    modern_rows.append(row)
                else:
                    row = {k: r.get(k, "") for k in BLINDED_FIELDS}
                    row["batch_id"] = "CN_HISTORICAL_PRE2015"
                    hist_cn_rows.append(row)
            elif yr >= 2023 and re.search(r"抗体|血清|免疫水平|igg|pt-igg|sero", t_both):
                # Include borderline excluded 2023-2026 Chinese serology titles for blinded double-check!
                row = {k: r.get(k, "") for k in BLINDED_FIELDS}
                row["batch_id"] = "CN_BORDERLINE_AUDIT_2023_2026"
                modern_rows.append(row)

        elif geo == "Global_NonChina" and not in_denovo and dec != "exclude" and yr >= 2020:
            row = {k: r.get(k, "") for k in BLINDED_FIELDS}
            row["batch_id"] = "GLOBAL_POST2020_NEW"
            modern_rows.append(row)

    write_blinded_csv(dual_dir / "blinded_priority_modern.csv", modern_rows)
    write_blinded_csv(dual_dir / "blinded_historical_china_pre2015.csv", hist_cn_rows)

    summary = {
        "modern_priority_blinded_count": len(modern_rows),
        "historical_china_pre2015_blinded_count": len(hist_cn_rows),
        "total_blinded_for_dual_review": len(modern_rows) + len(hist_cn_rows),
    }
    print("[prepare_dual_review]", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
