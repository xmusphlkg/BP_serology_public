#!/usr/bin/env python3
"""Audit the user-provided serology workbooks without promoting them to model inputs.

``data/serology/workbooks/data.xlsx`` contains study-level age/total strata and reported rates.  It does
not contain a verified integer-positive field.  This script therefore produces
only a study-level audit and a search-catalog summary.  It never reconstructs
positive counts from ``PostiveRate`` and never copies the raw workbooks into the
thesis repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_SEARCH = ROOT / "data/serology/workbooks/search.xlsx"
DEFAULT_DATA = ROOT / "data/serology/workbooks/data.xlsx"
DEFAULT_AUDIT = ROOT / "docs/audit_notes/user_serology_workbook_audit_20261025.json"
DEFAULT_STUDY_AUDIT = ROOT / "data/tables/ch4_user_serology_workbook_audit.csv"
DEFAULT_SOURCE_STUDY_AUDIT = ROOT / "data/serology/workbooks/ch4_user_serology_workbook_audit.csv"
DEFAULT_SEARCH_AUDIT = ROOT / "docs/audit_notes/user_search_catalog_audit_20261025.csv"
SOURCE_ID = "S61"

DATA_HEADERS = [
    "ID", "Location", "Criterion", "Target", "Method", "StartDate", "EndDate",
    "Group", "StartAge", "EndAge", "Size", "GMC", "PostiveRate",
]
STUDY_FIELDS = [
    "source_id", "study_id", "location", "start_date", "end_date", "criterion",
    "target", "method_present", "strata_rows", "age_rows", "total_rows",
    "size_value_rows", "size_sum_age_rows", "total_row_size_values",
    "gmc_value_rows", "positive_rate_rows", "missing_size_rows",
    "missing_gmc_rows", "missing_positive_rate_rows", "formal_model_input",
    "status", "reason",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def iso_date(value: Any) -> str:
    value = clean(value)
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def load_sheet(path: Path, sheet_name: str | None = None) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheets = workbook.sheetnames
    if sheet_name is None:
        sheet_name = sheets[0]
    worksheet = workbook[sheet_name]
    rows = worksheet.iter_rows(values_only=True)
    try:
        raw_headers = next(rows)
    except StopIteration as exc:
        raise ValueError(f"empty worksheet: {path}:{sheet_name}") from exc
    headers = [str(clean(value) or "") for value in raw_headers]
    records = []
    for values in rows:
        record = {headers[i]: clean(values[i]) if i < len(values) else None for i in range(len(headers))}
        if any(value is not None for value in record.values()):
            records.append(record)
    return headers, records, {"sheet": sheet_name, "sheet_names": sheets, "rows": len(records), "columns": len(headers)}


def fill_down(records: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    current: dict[str, Any] = {}
    output = []
    for record in records:
        row = dict(record)
        if record.get("ID") is not None:
            current = {}
        for field in fields:
            if row.get(field) is None and field in current:
                row[field] = current[field]
            elif row.get(field) is not None:
                current[field] = row[field]
        output.append(row)
    return output


def study_audit(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    required = set(DATA_HEADERS)
    if not required.issubset(records[0].keys() if records else set()):
        raise ValueError(f"data/serology/workbooks/data.xlsx headers missing: {sorted(required - set(records[0].keys() if records else set()))}")
    annotated = []
    block = 0
    for record in records:
        if record.get("ID") is not None:
            block += 1
        annotated.append({**record, "__block__": block})
    records = fill_down(annotated, ["ID", "Location", "Criterion", "Target", "Method", "StartDate", "EndDate"])
    by_id: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        study_id = str(record.get("ID") or "").strip()
        if not study_id:
            raise ValueError("a non-empty study ID is required after fill-down")
        by_id.setdefault(study_id, []).append(record)

    audited = []
    for study_id in sorted(by_id):
        rows = by_id[study_id]
        groups = [str(row.get("Group") or "").strip().lower() for row in rows]
        age_rows = [row for row, group in zip(rows, groups) if group == "age"]
        total_rows = [row for row, group in zip(rows, groups) if group == "total"]
        size_values = [row.get("Size") for row in rows if numeric(row.get("Size"))]
        age_sizes = [row.get("Size") for row in age_rows if numeric(row.get("Size"))]
        total_sizes = [row.get("Size") for row in total_rows if numeric(row.get("Size"))]
        gmc_values = [row for row in rows if numeric(row.get("GMC"))]
        rate_values = [row for row in rows if numeric(row.get("PostiveRate"))]
        first = rows[0]
        audited.append({
            "source_id": SOURCE_ID,
            "study_id": study_id,
            "location": first.get("Location") or "",
            "start_date": iso_date(first.get("StartDate")),
            "end_date": iso_date(first.get("EndDate")),
            "criterion": first.get("Criterion") or "",
            "target": first.get("Target") or "",
            "method_present": bool(first.get("Method")),
            "strata_rows": len(rows),
            "age_rows": len(age_rows),
            "total_rows": len(total_rows),
            "size_value_rows": len(size_values),
            "size_sum_age_rows": sum(float(value) for value in age_sizes) if age_rows and len({r["__block__"] for r in age_rows}) == 1 and len(age_sizes) == len(age_rows) and all(v > 0 and float(v).is_integer() for v in age_sizes) else "",
            "total_row_size_values": ";".join(str(value) for value in total_sizes),
            "gmc_value_rows": len(gmc_values),
            "positive_rate_rows": len(rate_values),
            "missing_size_rows": len(rows) - len(size_values),
            "missing_gmc_rows": len(rows) - len(gmc_values),
            "missing_positive_rate_rows": len(rows) - len(rate_values),
            "formal_model_input": "false",
            "status": "blocked_rate_only_or_metadata_review",
            "reason": "user workbook has study strata and reported rates but no independently verified integer-positive field, sampling-frame metadata, or observation-process denominator; no positive count is reconstructed from PostiveRate",
        })
    return audited


def search_audit(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    rows_out: list[dict[str, Any]] = []
    sheet_summaries: list[dict[str, Any]] = []
    for name in workbook.sheetnames:
        worksheet = workbook[name]
        iterator = worksheet.iter_rows(values_only=True)
        try:
            raw_headers = next(iterator)
        except StopIteration:
            continue
        headers = [str(clean(value) or "") for value in raw_headers]
        records = []
        for values in iterator:
            record = {headers[i]: clean(values[i]) if i < len(values) else None for i in range(len(headers))}
            if any(value is not None for value in record.values()):
                records.append(record)
        doi_field = next((h for h in headers if "DOI" in h.upper()), None)
        pmid_field = next((h for h in headers if "PMID" in h.upper()), None)
        pmcid_field = next((h for h in headers if "PMCID" in h.upper()), None)
        fulltext_field = next((h for h in headers if "全文" in h or "FULL" in h.upper()), None)
        first_screen_field = next((h for h in headers if "初筛" in h or "SCREEN" in h.upper()), None)
        def nonempty(field: str | None) -> int:
            return sum(1 for record in records if field and record.get(field) not in (None, ""))
        def yes(field: str | None) -> int:
            return sum(1 for record in records if field and str(record.get(field) or "").strip().lower() in {"yes", "y", "是"})
        row = {
            "workbook": path.name,
            "sheet": name,
            "record_rows": len(records),
            "column_count": len(headers),
            "doi_rows": nonempty(doi_field),
            "pmid_rows": nonempty(pmid_field),
            "pmcid_rows": nonempty(pmcid_field),
            "fulltext_yes_rows": yes(fulltext_field),
            "screen_yes_rows": yes(first_screen_field),
            "fulltext_field": fulltext_field or "",
            "screen_field": first_screen_field or "",
        }
        rows_out.append(row)
        sheet_summaries.append(row)
    return rows_out, {"sheets": sheet_summaries, "total_records": sum(row["record_rows"] for row in rows_out)}


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", type=Path, default=DEFAULT_SEARCH)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--study-audit", type=Path, default=DEFAULT_STUDY_AUDIT)
    parser.add_argument("--source-study-audit", type=Path, default=DEFAULT_SOURCE_STUDY_AUDIT)
    parser.add_argument("--search-audit", type=Path, default=DEFAULT_SEARCH_AUDIT)
    args = parser.parse_args()
    # Resolve command-line paths before writing provenance.  Without this,
    # relative output paths fail at ``relative_to(ROOT)`` even though the
    # files themselves are valid repository targets.
    for name in ("search", "data", "audit", "study_audit", "source_study_audit", "search_audit"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    for path in (args.search, args.data):
        if not path.exists():
            raise FileNotFoundError(path)

    data_headers, data_records, data_meta = load_sheet(args.data)
    if data_headers != DATA_HEADERS:
        raise ValueError(f"unexpected data/serology/workbooks/data.xlsx headers: {data_headers}")
    studies = study_audit(data_records)
    search_rows, search_meta = search_audit(args.search)
    if len(data_records) != 898 or len(studies) != 65:
        raise ValueError(f"expected 898 data rows and 65 studies, got {len(data_records)} and {len(studies)}")
    if any(row["formal_model_input"] != "false" for row in studies):
        raise ValueError("user workbook records must remain external-only")

    write_csv(args.study_audit, studies, STUDY_FIELDS)
    write_csv(args.source_study_audit, studies, STUDY_FIELDS)
    write_csv(args.search_audit, search_rows, list(search_rows[0].keys()))
    payload = {
        "schema_version": "user-serology-workbook-audit-v1",
        "source_id": SOURCE_ID,
        "status": "blocked_external_only",
        "formal_model_input": False,
        "raw_files_retained_outside_repository": all(not p.is_relative_to(ROOT) for p in (args.search, args.data)),
        "raw_files_policy": "Author-supplied workbooks are read in place; original files are not modified or copied by this script.",
        "files": {
            "search.xlsx": {"path": str(args.search), "sha256": sha256(args.search), "bytes": args.search.stat().st_size},
            "data.xlsx": {"path": str(args.data), "sha256": sha256(args.data), "bytes": args.data.stat().st_size},
        },
        "data_workbook": {**data_meta, "header_exact": data_headers == DATA_HEADERS, "records": len(data_records), "unique_studies": len(studies)},
        "search_workbook": {**search_meta, "sha256": sha256(args.search)},
        "study_audit_path": str(args.study_audit.relative_to(ROOT)),
        "source_study_audit_path": str(args.source_study_audit.relative_to(ROOT)),
        "search_audit_path": str(args.search_audit.relative_to(ROOT)),
        "positive_count_policy": "positive counts are never reconstructed from PostiveRate; exact counts require independent source-table verification",
        "formal_blockers": [
            "no independently verified integer-positive field",
            "sampling frame and age-year population denominators are incomplete",
            "assay threshold and antibody persistence/boosting metadata are heterogeneous",
            "study rows may contain both age strata and total rows, so size values are not pooled into a single sample size",
        ],
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({"source_id": SOURCE_ID, "data_rows": len(data_records), "studies": len(studies), "search_records": search_meta["total_records"], "formal_model_input": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
