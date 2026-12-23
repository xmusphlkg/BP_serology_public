#!/usr/bin/env python3
"""Summarise the user-provided serology workbook as a descriptive evidence map.

The workbook contains reported positive rates but no independently verified
positive-count column.  This script therefore reports row/study coverage and
the raw rate range by nominal assay threshold.  It never converts rates to
counts, rescales percentages, pools studies, or creates a formal model input.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_INPUT = ROOT / "data/serology/workbooks/data.xlsx"
DEFAULT_OUTPUT = ROOT / "data/tables/ch4_user_serology_observation_summary.csv"
DEFAULT_SOURCE_OUTPUT = ROOT / "data/serology/workbooks/ch4_user_serology_observation_summary.csv"
SOURCE_ID = "S61"
FIELDS = (
    "source_id", "criterion_raw_group", "n_studies", "n_rows", "n_age_rows",
    "n_total_rows", "n_rate_rows", "n_rate_gt_one", "n_rate_equal_one",
    "rate_min_raw", "rate_median_raw", "rate_max_raw", "rate_scale_status",
    "formal_model_input", "notes",
)


def _load_module():
    import importlib.util

    path = Path(__file__).resolve().parent / "audit_user_serology_workbooks.py"
    spec = importlib.util.spec_from_file_location("audit_user_serology_workbooks", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load workbook audit helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_criterion(raw: Any) -> str:
    text = str(raw or "").strip()
    compact = text.lower().replace("μ", "u").replace("µ", "u")
    match = re.search(r"(\d+(?:\.\d+)?)\s*iu\s*/?\s*ml", compact)
    return f"{match.group(1)} IU/mL" if match else text or "missing"


def summarise(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not records:
        raise ValueError("data/serology/workbooks/data.xlsx contains no records")
    module = _load_module()
    records = module.fill_down(records, ["ID", "Location", "Criterion", "Target", "Method", "StartDate", "EndDate"])
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[canonical_criterion(record.get("Criterion"))].append(record)

    def sort_key(value: str) -> tuple[int, float | str]:
        match = re.match(r"^(\d+(?:\.\d+)?)", value)
        return (0, float(match.group(1))) if match else (1, value)

    output: list[dict[str, str]] = []
    for criterion in sorted(groups, key=sort_key):
        rows = groups[criterion]
        rates = [float(row["PostiveRate"]) for row in rows if isinstance(row.get("PostiveRate"), (int, float)) and math.isfinite(float(row["PostiveRate"]))]
        gt_one = sum(value > 1 for value in rates)
        equal_one = sum(value == 1 for value in rates)
        if gt_one:
            scale_status = "mixed_or_unresolved"
        elif rates and max(rates) <= 1:
            scale_status = "within_0_1_raw_scale"
        else:
            scale_status = "unresolved"
        output.append({
            "source_id": SOURCE_ID,
            "criterion_raw_group": criterion,
            "n_studies": str(len({str(row.get("ID") or "") for row in rows})),
            "n_rows": str(len(rows)),
            "n_age_rows": str(sum(str(row.get("Group") or "").strip().lower() == "age" for row in rows)),
            "n_total_rows": str(sum(str(row.get("Group") or "").strip().lower() == "total" for row in rows)),
            "n_rate_rows": str(len(rates)),
            "n_rate_gt_one": str(gt_one),
            "n_rate_equal_one": str(equal_one),
            "rate_min_raw": f"{min(rates):.8g}" if rates else "",
            "rate_median_raw": f"{median(rates):.8g}" if rates else "",
            "rate_max_raw": f"{max(rates):.8g}" if rates else "",
            "rate_scale_status": scale_status,
            "formal_model_input": "false",
            "notes": "Raw PostiveRate summary only; no rate rescaling, positive-count reconstruction, study pooling, or model promotion.",
        })
    return output


def write_csv(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate(rows: Sequence[Mapping[str, str]]) -> dict[str, object]:
    if len(rows) < 11:
        raise ValueError(f"expected at least 11 nominal criterion groups, found {len(rows)}")
    if any(row.get("source_id") != SOURCE_ID or row.get("formal_model_input") != "false" for row in rows):
        raise ValueError("summary rows must remain S61 external-only")
    if sum(int(row["n_rate_gt_one"]) for row in rows) != 0:
        raise ValueError("expected zero raw rate values above one after full-text workbook verification")
    if sum(int(row["n_rows"]) for row in rows) != 898:
        raise ValueError(f"expected 898 total rows, found {sum(int(row['n_rows']) for row in rows)}")
    return {
        "status": "validated_descriptive_external_summary",
        "source_id": SOURCE_ID,
        "criterion_groups": len(rows),
        "n_rows": sum(int(row["n_rows"]) for row in rows),
        "n_rate_rows": sum(int(row["n_rate_rows"]) for row in rows),
        "n_rate_gt_one": sum(int(row["n_rate_gt_one"]) for row in rows),
        "formal_model_input": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-output", type=Path, default=DEFAULT_SOURCE_OUTPUT)
    args = parser.parse_args(argv)
    try:
        module = _load_module()
        headers, records, _ = module.load_sheet(args.input.resolve())
        if headers != module.DATA_HEADERS:
            raise ValueError("data/serology/workbooks/data.xlsx headers do not match the audited schema")
        rows = summarise(records)
        result = validate(rows)
        write_csv(args.output.resolve(), rows)
        write_csv(args.source_output.resolve(), rows)
        print(result)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
