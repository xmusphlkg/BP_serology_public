#!/usr/bin/env python3
"""Cross-check explicit positive counts in ``data/serology/workbooks/search.xlsx`` against ``data/serology/workbooks/data.xlsx``.

This is a conservative provenance audit.  It records only numerator/denominator
pairs explicitly printed in a search-catalog abstract and checks whether the
same pair is represented by the workbook's strata.  It never derives a
numerator from ``PostiveRate`` and never promotes a row to a formal model input.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_SEARCH = ROOT / "data/serology/workbooks/search.xlsx"
DEFAULT_DATA = ROOT / "data/serology/workbooks/data.xlsx"
DEFAULT_OUTPUT = ROOT / "docs/audit_notes/user_serology_exact_count_crosswalk_20261025.json"
DEFAULT_CSV_OUTPUT = ROOT / "data/tables/ch4_user_serology_exact_count_crosswalk.csv"
DEFAULT_SOURCE_CSV_OUTPUT = ROOT / "data/serology/workbooks/ch4_user_serology_exact_count_crosswalk.csv"
SOURCE_ID = "S61"
CSV_FIELDS = (
    "source_id", "data_id", "search_id", "title", "positive", "tested",
    "threshold_iu_ml", "threshold_status", "scope", "abstract_literal_present",
    "data_age_row_count", "data_total_row_count", "tested_in_total_size",
    "tested_in_age_size_sum", "age_size_sum", "rate_compatible_total_rows",
    "malformed_age_intervals", "formal_model_input", "promotion_status", "blockers",
)

# These are literal numerator/denominator pairs printed in the CNKI abstracts
# in search.xlsx.  Threshold wording is deliberately conservative where the
# abstract does not identify the exact threshold.
EXPLICIT_PAIRS = [
    {
        "data_id": "CNKI-16", "search_id": 16, "positive": 351, "tested": 1486,
        "threshold_iu_ml": "30", "threshold_status": "explicit",
        "evidence": "总体阳性率为23.62%(351/1 486)",
        "scope": "overall",
        "notes": "The abstract also prints 331/1300 for the >=3-dose subset; that subset is not an age stratum.",
    },
    {
        "data_id": "CNKI-16", "search_id": 16, "positive": 29, "tested": 118,
        "threshold_iu_ml": "30", "threshold_status": "explicit",
        "evidence": "最高, 分别为24.58%(29/118)",
        "scope": "age_0_3y", "age_start": 0, "age_end": 3.9,
        "notes": "The abstract's 0–3-year denominator 118 conflicts with the workbook Size=1188 for the same age band; retain as a source-table review trigger.",
    },
    {
        "data_id": "CNKI-22", "search_id": 22, "positive": 47, "tested": 2719,
        "threshold_iu_ml": "100", "threshold_status": "requires_fulltext_verification",
        "evidence": "共收集2 719份血清样本中，百日咳PT-IgG抗体阳性47份",
        "scope": "overall",
        "notes": "The workbook has both 40 and 100 IU/mL outcomes; the abstract does not state which threshold the 47/2719 pair uses.",
    },
    {
        "data_id": "CNKI-27", "search_id": 27, "positive": 96, "tested": 932,
        "threshold_iu_ml": "20", "threshold_status": "requires_fulltext_verification",
        "evidence": "PT抗体阳性率为10.3%（96/932）",
        "scope": "overall",
        "notes": "The abstract also prints the age-specific pair 21/62 for the 2-year group; the remaining age strata are rate-only.",
    },
    {
        "data_id": "CNKI-27", "search_id": 27, "positive": 21, "tested": 62,
        "threshold_iu_ml": "20", "threshold_status": "requires_fulltext_verification",
        "evidence": "2岁组人群最高（33.9%,21/62",
        "scope": "age_2y", "age_start": 2, "age_end": 2.9,
        "notes": "This is the only age-stratum numerator/denominator pair printed in the matched abstract; all other age strata are rate-only.",
    },
    {
        "data_id": "CNKI-58", "search_id": 58, "positive": 11, "tested": 944,
        "threshold_iu_ml": "100", "threshold_status": "requires_fulltext_verification",
        "evidence": "PT-IgG阳性率为1.17%(11/944)",
        "scope": "overall",
        "notes": "The workbook has both 40 and 100 IU/mL outcomes; the abstract wording requires threshold confirmation against the full text.",
    },
    {
        "data_id": "CNKI-61", "search_id": 61, "positive": 95, "tested": 357,
        "threshold_iu_ml": "", "threshold_status": "unit_conflict_workbook_method",
        "evidence": "血清样本357份，百日咳PT-IgG抗体水平阳性95份",
        "scope": "overall",
        "notes": "The workbook places 95 in total-row Size while age sizes sum to 357. Its Criterion says 30 IU/ml but Method says >30 FDA-U/ml; retain unit conflict, not an IU threshold.",
    },
    {
        "data_id": "CNKI-66", "search_id": 66, "positive": 120, "tested": 150,
        "threshold_iu_ml": "30", "threshold_status": "requires_fulltext_verification",
        "evidence": "120/150",
        "scope": "overall",
        "notes": "The abstract reports the pair but the workbook target is Missing; analyte and threshold need source-table confirmation.",
    },
    {
        "data_id": "CNKI-86", "search_id": 86, "positive": 265, "tested": 2147,
        "threshold_iu_ml": "28", "threshold_status": "explicit_in_workbook_only",
        "evidence": "百日咳抗体阳性率为12.34%(265/2147)",
        "scope": "overall",
        "notes": "The workbook has no age-row denominators for this study, so it cannot supply age-stratified likelihood cells.",
    },
]


def clean(value: Any) -> Any:
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def load_search(path: Path) -> dict[int, dict[str, Any]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    ws = workbook["CNKI"]
    rows = ws.iter_rows(values_only=True)
    headers = [str(clean(value) or "") for value in next(rows)]
    out: dict[int, dict[str, Any]] = {}
    for values in rows:
        row = {headers[i]: clean(values[i]) if i < len(values) else None for i in range(len(headers))}
        if not any(value is not None for value in row.values()):
            continue
        try:
            key = int(row.get("ID"))
        except (TypeError, ValueError):
            continue
        out[key] = row
    return out


def load_data(path: Path) -> dict[str, list[dict[str, Any]]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    ws = workbook.active
    rows = ws.iter_rows(values_only=True)
    headers = [str(clean(value) or "") for value in next(rows)]
    records: list[dict[str, Any]] = []
    last: dict[str, Any] = {}
    block = 0
    for values in rows:
        row = {headers[i]: clean(values[i]) if i < len(values) else None for i in range(len(headers))}
        if not any(value is not None for value in row.values()):
            continue
        if row.get("ID") is not None:
            last = {}
            block += 1
        for field in headers[:7]:
            if row.get(field) is None:
                row[field] = last.get(field)
            else:
                last[field] = row[field]
        row["__block__"] = block
        records.append(row)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[str(row.get("ID"))].append(row)
    return grouped


def normalise_text(text: str) -> str:
    return re.sub(r"\s+", "", text.replace("，", ",").replace("（", "(").replace("）", ")"))


def is_integer(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and float(value).is_integer()


def rate_compatible(rate: float, positive: int, tested: int) -> bool:
    """Compatibility with reported rounding, not a reconstruction of counts."""
    if not math.isfinite(rate) or not 0 <= rate <= 1 or tested <= 0:
        return False
    if rate in (0, 1):
        return positive == rate * tested
    step = Decimal(10) ** Decimal(str(rate)).as_tuple().exponent
    return abs(Decimal(str(rate)) - Decimal(positive) / Decimal(tested)) <= step / 2 + Decimal("1e-12")


def crosswalk(search_rows: dict[int, dict[str, Any]], data_rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for item in EXPLICIT_PAIRS:
        search = search_rows.get(item["search_id"], {})
        abstract = str(search.get("Summary-摘要") or "")
        literal_present = normalise_text(item["evidence"]) in normalise_text(abstract)
        rows = data_rows.get(item["data_id"], [])
        totals = [row for row in rows if str(row.get("Group") or "").lower() == "total"]
        ages = [row for row in rows if str(row.get("Group") or "").lower() == "age"]
        total_size_matches = [
            row for row in totals if is_integer(row.get("Size")) and int(row["Size"]) == item["tested"]
        ]
        age_blocks = defaultdict(list)
        for row in ages:
            age_blocks[row.get("__block__", (row.get("Location"), row.get("Criterion")))].append(row)
        block_sums = [sum(int(r["Size"]) for r in block_rows)
                      for block_rows in age_blocks.values()
                      if all(is_integer(r.get("Size")) and r["Size"] > 0 for r in block_rows)]
        # A study can repeat the same sample at multiple thresholds or sites.
        # There is no valid cross-block total in that case.
        age_sum = block_sums[0] if len(age_blocks) == 1 and len(block_sums) == 1 else None
        age_sum_matches = item["tested"] in block_sums if item["scope"] == "overall" else False
        target_age_rows = [
            row for row in ages
            if item.get("scope", "").startswith("age_")
            and row.get("StartAge") == item.get("age_start")
            and row.get("EndAge") == item.get("age_end")
        ]
        target_age_size_matches = [
            row for row in target_age_rows
            if is_integer(row.get("Size")) and int(row["Size"]) == item["tested"]
        ]
        rate_matches: list[dict[str, Any]] = []
        candidate_rows = target_age_rows if item.get("scope", "").startswith("age_") else totals
        for row in candidate_rows:
            p, n = row.get("PostiveRate"), row.get("Size")
            if not isinstance(p, (int, float)) or not isinstance(n, (int, float)) or n <= 0:
                continue
            denominator_options = (("target_age_size", n),) if item.get("scope", "").startswith("age_") else (("total_size", n), ("single_block_age_size_sum", age_sum))
            for denominator_label, denominator in denominator_options:
                if denominator == item["tested"] and rate_compatible(float(p), item["positive"], int(denominator)):
                    rate_matches.append({
                        "criterion": str(row.get("Criterion") or ""),
                        "target": str(row.get("Target") or ""),
                        "denominator_source": denominator_label,
                    })
        malformed_age_intervals = [
            {"start_age": row.get("StartAge"), "end_age": row.get("EndAge")}
            for row in ages
            if isinstance(row.get("StartAge"), (int, float))
            and isinstance(row.get("EndAge"), (int, float))
            and row["EndAge"] < row["StartAge"]
        ]
        output.append({
            **item,
            "title": search.get("Title-题名") or "",
            "doi": search.get("DOI-DOI") or search.get("DOI") or "",
            "abstract_literal_present": literal_present,
            "data_row_count": len(rows),
            "data_age_row_count": len(ages),
            "data_total_row_count": len(totals),
            "tested_in_total_size": bool(total_size_matches),
            "tested_in_total_size_rows": len(total_size_matches),
            "age_size_sum": age_sum,
            "age_block_sums": block_sums,
            "tested_in_age_size_sum": age_sum_matches,
            "tested_in_target_age_cell": bool(target_age_size_matches),
            "rate_compatible_total_rows": rate_matches,
            "malformed_age_intervals": malformed_age_intervals,
            "formal_model_input": False,
            "promotion_status": "blocked_external_only",
            "blockers": [
                "explicit abstract pair is overall or incomplete age-stratum evidence",
                "no source-level age-year integer table with canonical age_id",
                "no population denominator or report-process metadata",
                "threshold/analyte mapping requires full-text verification for this pair; workbook unit conflicts are unresolved",
            ],
        })
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", type=Path, default=DEFAULT_SEARCH)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--csv-output", type=Path, default=DEFAULT_CSV_OUTPUT)
    parser.add_argument("--source-csv-output", type=Path, default=DEFAULT_SOURCE_CSV_OUTPUT)
    args = parser.parse_args(argv)
    search_rows = load_search(args.search)
    data_rows = load_data(args.data)
    rows = crosswalk(search_rows, data_rows)
    if not all(row["abstract_literal_present"] for row in rows):
        missing = [row["data_id"] for row in rows if not row["abstract_literal_present"]]
        raise RuntimeError(f"literal evidence not found in data/serology/workbooks/search.xlsx abstracts: {missing}")
    payload = {
        "schema_version": "user-serology-exact-count-crosswalk-v1",
        "source_id": "S61",
        "status": "blocked_external_only",
        "formal_model_input": False,
        "policy": "Only explicit numerator/denominator pairs printed in data/serology/workbooks/search.xlsx abstracts are recorded; no numerator is reconstructed from PostiveRate.",
        "summary": {
            "candidate_pairs": len(rows),
            "tested_in_total_size": sum(row["tested_in_total_size"] for row in rows),
            "tested_in_age_size_sum": sum(row["tested_in_age_size_sum"] for row in rows),
            "tested_in_target_age_cell": sum(row["tested_in_target_age_cell"] for row in rows),
            "rate_compatible_candidates": sum(bool(row["rate_compatible_total_rows"]) for row in rows),
            "candidate_pairs_with_malformed_age_intervals": sum(bool(row["malformed_age_intervals"]) for row in rows),
        },
        "candidates": rows,
        "formal_blockers": [
            "Overall abstract counts do not supply complete canonical age-year cells.",
            "Search-catalog abstracts are not a substitute for source-table verification of threshold, assay, and sampling frame.",
            "At least one study (CNKI-61) stores the explicit numerator in the workbook Size field, showing that Size is not a stable denominator field.",
            "No candidate supplies a national population denominator or reporting/diagnostic observation process.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    import csv
    for csv_path in (args.csv_output, args.source_csv_output):
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    "source_id": SOURCE_ID,
                    "data_id": row["data_id"],
                    "search_id": row["search_id"],
                    "title": row["title"],
                    "positive": row["positive"],
                    "tested": row["tested"],
                    "threshold_iu_ml": row["threshold_iu_ml"],
                    "threshold_status": row["threshold_status"],
                    "scope": row["scope"],
                    "abstract_literal_present": row["abstract_literal_present"],
                    "data_age_row_count": row["data_age_row_count"],
                    "data_total_row_count": row["data_total_row_count"],
                    "tested_in_total_size": row["tested_in_total_size"],
                    "tested_in_age_size_sum": row["tested_in_age_size_sum"],
                    "age_size_sum": row["age_size_sum"] if row["age_size_sum"] is not None else "",
                    "rate_compatible_total_rows": json.dumps(row["rate_compatible_total_rows"], ensure_ascii=False),
                    "malformed_age_intervals": json.dumps(row["malformed_age_intervals"], ensure_ascii=False),
                    "formal_model_input": row["formal_model_input"],
                    "promotion_status": row["promotion_status"],
                    "blockers": " | ".join(row["blockers"]),
                })
    print(json.dumps(payload["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
