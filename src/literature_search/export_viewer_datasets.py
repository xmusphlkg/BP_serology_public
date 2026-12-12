#!/usr/bin/env python3
"""
export_viewer_datasets.py
=========================
Exports the deduplicated and screened bilingual pertussis serosurvey ledgers
into structured JSON files with `provenance` (`table_locator` pointing to
`data/serology/workbooks/search_updated.xlsx` + verbatim abstract evidence)
for interactive exploration, filtering, sorting, and `.xlsx`/`.csv` download
in the Scientific Literature Curated Dataset Viewer side pane.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]


def _csv_to_viewer_json(
    csv_path: Path,
    sheet_name: str,
    out_json_path: Path,
) -> int:
    if not csv_path.exists():
        return 0
    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    records: List[Dict[str, Any]] = []
    for excel_row, r in enumerate(rows, start=2):
        study_uid = r.get("study_uid", "")
        paper_id = (
            (r.get("pmcid") or "").split(" | ")[0]
            or (r.get("pmid") or "").split(" | ")[0]
            or (r.get("doi") or "").split(" | ")[0]
            or study_uid
        )
        abs_quote = (r.get("abstract") or "").strip()[:500] or (
            r.get("screening_reason") or ""
        )
        rec = {
            "Study_UID": study_uid,
            "Year": int(r["year"]) if (r.get("year") or "").isdigit() else r.get("year", ""),
            "Location": r.get("location_hint", ""),
            "PRISMA_Status": r.get("prisma_decision", ""),
            "Gap_vs_Old_Search": r.get("gap_vs_search_xlsx", ""),
            "Title": r.get("title", ""),
            "Alt_Title": r.get("alt_title", ""),
            "Journal": r.get("journal", ""),
            "Sampling_Frame": r.get("sampling_frame", ""),
            "Antigen_Target": r.get("assay_antigen_hint", ""),
            "Cutoff_Hint": r.get("cutoff_unit_hint", ""),
            "Sampling_Period": r.get("sampling_period_hint", ""),
            "Databases": r.get("databases_found", ""),
            "DOI": r.get("doi", ""),
            "PMID": r.get("pmid", ""),
            "SinoMed_ID": r.get("sinomed_id", ""),
            "Legacy_ID": r.get("legacy_search_xlsx_ids", ""),
            "NC14_Calibration": r.get("in_nc_14_fulltext_calibration", ""),
            "URL": r.get("url", ""),
            "provenance": {
                "source_type": "table",
                "type": "table",
                "paper_id": paper_id,
                "file_path": "data/serology/workbooks/search_updated.xlsx",
                "target_text": abs_quote,
                "comment": r.get("screening_reason", ""),
                "table_locator": {
                    "sheet_name": sheet_name,
                    "row_index": excel_row,
                },
            },
        }
        records.append(rec)

    payload = {"status": "completed", "answer": records}
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return len(records)


def build_all_viewer_datasets(lit_dir: Path) -> Dict[str, int]:
    c1 = _csv_to_viewer_json(
        lit_dir / "recovered_missed_china_studies.csv",
        "Recovered_Missed_China",
        lit_dir / "viewer_recovered_china.json",
    )
    c2 = _csv_to_viewer_json(
        lit_dir / "china_eligible_serosurveys_all.csv",
        "China_Serosurveys_All",
        lit_dir / "viewer_china_all.json",
    )
    c3 = _csv_to_viewer_json(
        lit_dir / "global_eligible_serosurveys_all.csv",
        "Global_Serosurveys_All",
        lit_dir / "viewer_global_all.json",
    )

    # Also write paper_ids.txt for the viewer's Papers / Pipeline summary
    ids: List[str] = []
    seen = set()
    for csv_name in (
        "recovered_missed_china_studies.csv",
        "china_eligible_serosurveys_all.csv",
        "global_eligible_serosurveys_all.csv",
    ):
        p = lit_dir / csv_name
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                pid = (
                    (r.get("pmcid") or "").split(" | ")[0]
                    or (r.get("pmid") or "").split(" | ")[0]
                    or (r.get("doi") or "").split(" | ")[0]
                ).strip()
                if pid and pid not in seen:
                    seen.add(pid)
                    ids.append(pid)
    (lit_dir / "paper_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    return {
        "viewer_recovered_china": c1,
        "viewer_china_all": c2,
        "viewer_global_all": c3,
        "paper_ids_count": len(ids),
    }


if __name__ == "__main__":
    stats = build_all_viewer_datasets(REPO_ROOT / "data/serology/literature_search")
    print("[export_viewer_datasets]", stats)
