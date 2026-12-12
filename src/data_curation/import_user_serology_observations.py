#!/usr/bin/env python3
"""Import author-extracted study aggregates, preserving workbook coordinates.

This is a descriptive analysis input, not a verified binomial-likelihood input.
No percentages are rescaled, counts reconstructed, ages split, or rows pooled.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

from openpyxl import load_workbook

from ch4_serology_fulltext_queue import load_search_index

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
SOURCE = ROOT / "data/serology/workbooks"
META = ("ID", "Location", "Criterion", "Target", "Method", "StartDate", "EndDate")
HEADERS = (*META, "Group", "StartAge", "EndAge", "Size", "GMC", "PostiveRate")
FIELDS = (
    "source_id", "observation_id", "study_id", "data_sheet", "data_row",
    "search_sheet", "search_row", "title", "doi", "pmid", "pmcid",
    "location", "criterion_raw", "target_raw", "start_date", "end_date",
    "group_raw", "age_start_raw", "age_end_raw", "sample_size_raw", "gmc_raw",
    "positive_rate_raw", "cohort_key", "stratum_key", "qc_flags",
    "descriptive_status", "formal_model_input", "sample_size_formula_raw",
    "gmc_formula_raw", "positive_rate_formula_raw",
    "extraction_block_id", "formulas_raw",
)
ISSUE_FIELDS = ("observation_id", "study_id", "data_sheet", "data_row", "issue")


def value(raw):
    if raw is None:
        return ""
    if isinstance(raw, (date, datetime)):
        return raw.isoformat()[:10]
    return raw.strip() if isinstance(raw, str) else raw


def numeric(raw):
    return isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw)


def key(parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, default=str).encode()).hexdigest()[:20]


def read_records(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    formulas = load_workbook(path, read_only=True, data_only=False)
    try:
        sheet = workbook["Sheet1"]
        iterator = sheet.iter_rows(values_only=True)
        headers = tuple(next(iterator))
        if headers != HEADERS:
            raise ValueError(f"Unexpected workbook schema: {headers}")
        formula_rows = formulas["Sheet1"].iter_rows(min_row=2, values_only=True)
        records = []
        for i, (cells, expressions) in enumerate(zip(iterator, formula_rows), 2):
            if not any(cell is not None for cell in expressions):
                continue
            row = dict(zip(headers, cells))
            row["__formulas__"] = {name: expression for name, expression in zip(headers, expressions)
                                   if isinstance(expression, str) and expression.startswith("=")}
            records.append((i, row))
        return records
    finally:
        workbook.close()
        formulas.close()


def normalise(records, search):
    output, current = [], {}
    block_start = None
    for excel_row, raw in records:
        # An explicit ID starts a metadata block, even when the ID repeats.
        # A missing field in a new block must not inherit another cohort's value.
        if value(raw.get("ID")):
            current = {}
            block_start = excel_row
        row = dict(raw)
        for field in META:
            if value(raw.get(field)) != "":
                current[field] = raw[field]
            row[field] = current.get(field)
        study = str(value(row.get("ID")))
        if not study:
            raise ValueError(f"Missing study ID at Excel row {excel_row}")
        prefix, _, number = study.partition("-")
        match = search.get((prefix, int(number))) if number.isdigit() else None
        match = match or {}
        flags = []
        expressions = raw.get("__formulas__", {})
        if "Size" in expressions:
            flags.append("denominator_formula_requires_verification")
        if not match:
            flags.append("search_id_unmatched")
        for field in META[1:]:
            if str(value(row.get(field))).lower() in ("", "missing"):
                flags.append("missing_" + field.lower())
        rate, size = row.get("PostiveRate"), row.get("Size")
        if not numeric(rate):
            flags.append("rate_missing_or_nonnumeric")
        elif not 0 <= rate <= 1:
            flags.append("rate_outside_0_1")
        if not numeric(size) or size <= 0 or not float(size).is_integer():
            flags.append("denominator_missing_or_invalid")
        lo, hi = row.get("StartAge"), row.get("EndAge")
        if not numeric(lo) or not numeric(hi):
            flags.append("age_bound_missing_or_nonnumeric")
        elif lo < 0 or hi < lo:
            flags.append("age_bounds_invalid")
        group = str(value(row.get("Group"))).lower()
        if group not in ("age", "total"):
            flags.append("group_unknown")
        start, end = value(row.get("StartDate")), value(row.get("EndDate"))
        parsed_dates = []
        for raw_date in (start, end):
            if raw_date:
                try:
                    parsed_dates.append(datetime.strptime(str(raw_date).replace("/", "-"), "%Y-%m-%d").date())
                except ValueError:
                    flags.append("date_format_or_value_requires_review")
        if len(parsed_dates) == 2 and parsed_dates[1] < parsed_dates[0]:
            flags.append("date_order_invalid")
        cohort = key([study, value(row.get("Location")), start, end, value(row.get("Target")), value(row.get("Method"))])
        stratum = key([cohort, group, value(lo), value(hi)])
        output.append(dict(zip(FIELDS, (
            "S61", f"S61:Sheet1:{excel_row}", study, "Sheet1", excel_row,
            match.get("search_source_sheet", ""), match.get("search_source_row", ""),
            match.get("title", ""), match.get("doi", ""), match.get("pmid", ""), match.get("pmcid", ""),
            value(row.get("Location")), value(row.get("Criterion")), value(row.get("Target")), start, end,
            value(row.get("Group")), value(lo), value(hi), value(size), value(row.get("GMC")), value(rate),
            cohort, stratum, flags, "", "false", expressions.get("Size", ""),
            expressions.get("GMC", ""), expressions.get("PostiveRate", ""),
            f"S61:Sheet1:block:{block_start}", json.dumps(expressions, ensure_ascii=False, sort_keys=True),
        ))))
    # Same cohort/age/criterion with conflicting values must not be silently
    # averaged or mistaken for independent observations.
    duplicates = defaultdict(list)
    for row in output:
        criterion = str(row["criterion_raw"]).lower().replace(" ", "")
        duplicates[(row["stratum_key"], criterion)].append(row)
    for rows in duplicates.values():
        if len(rows) > 1:
            signatures = {(r["sample_size_raw"], r["positive_rate_raw"], r["gmc_raw"]) for r in rows}
            flag = "duplicate_stratum_conflicting_values" if len(signatures) > 1 else "duplicate_stratum_identical_values"
            for row in rows:
                row["qc_flags"].append(flag)
    for row in output:
        row["descriptive_status"] = "needs_review" if row["qc_flags"] else "structurally_complete_unverified"
        row["qc_flags"] = "|".join(sorted(set(row["qc_flags"])))
    return output


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/serology/workbooks/data.xlsx")
    parser.add_argument("--search", type=Path, default=ROOT / "data/serology/workbooks/search.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "data/tables/ch4_user_serology_observations.csv")
    parser.add_argument("--issues", type=Path, default=ROOT / "docs/audit_notes/user_serology_row_issues.csv")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/audit_notes/user_serology_import.json")
    args = parser.parse_args(argv)
    rows = normalise(read_records(args.data), load_search_index(args.search))
    if not rows:
        raise ValueError("No aggregate observations in workbook")
    issues = [dict(zip(ISSUE_FIELDS, (r["observation_id"], r["study_id"], r["data_sheet"], r["data_row"], flag)))
              for r in rows for flag in r["qc_flags"].split("|") if flag]
    doi_ids = defaultdict(set)
    for row in rows:
        if row["doi"]:
            doi_ids[row["doi"].lower()].add(row["study_id"])
    report = {
        "schema_version": "user-serology-observations-v1", "source_id": "S61",
        "files": {p.name: {"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in (args.data, args.search)},
        "code": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 (Path(__file__), Path(__file__).with_name("ch4_serology_fulltext_queue.py"))},
        "rows": len(rows), "study_ids": len({r["study_id"] for r in rows}),
        "search_matched_rows": sum(bool(r["search_row"]) for r in rows),
        "descriptive_status_counts": dict(Counter(r["descriptive_status"] for r in rows)),
        "issue_counts": dict(Counter(r["issue"] for r in issues)),
        "shared_catalog_doi_candidates": {doi: sorted(ids) for doi, ids in doi_ids.items() if len(ids) > 1},
        "policy": "Author-extracted aggregates; preserve raw values, source coordinates and overlapping strata. No rate rescaling, integer-count reconstruction, pooling, or model promotion. Structural completeness is not source verification.",
        "overlap_policy": "cohort_key and stratum_key mark within-study overlap only; cross-database aliases and shared samples still require source verification.",
        "output": str(args.output), "issues": str(args.issues),
    }
    write_csv(args.output, rows, FIELDS)
    write_csv(args.issues, issues, ISSUE_FIELDS)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k in ("rows", "study_ids", "search_matched_rows", "descriptive_status_counts", "issue_counts")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
