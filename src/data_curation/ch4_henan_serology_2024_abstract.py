#!/usr/bin/env python3
"""Register abstract-level 2024 Henan population serology aggregates."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_OUTPUT = ROOT / "data/tables/ch4_henan_serology_2024_abstract.csv"
SOURCE_OUTPUT = ROOT / "data/serology/raw_provenance/shared_web/henan_serology_2024/aggregate/ch4_henan_serology_2024_abstract.csv"
SOURCE_ID = "S57"
FIELDS = [
    "source_id", "study_id", "sample_window", "geography", "measure", "subgroup",
    "numerator", "denominator", "estimate_operator", "estimate", "ci_low", "ci_high",
    "unit", "sample_n", "data_status", "formal_model_input", "notes",
]


def rows() -> list[dict[str, object]]:
    common = {
        "source_id": SOURCE_ID,
        "study_id": "liu2026henan_serology",
        "sample_window": "2024",
        "geography": "Henan Province, China; 16 prefecture-level cities and 31 townships/communities",
        "numerator": "",
        "denominator": "",
        "estimate_operator": "=",
        "ci_low": "",
        "ci_high": "",
        "sample_n": 9233,
        "data_status": "abstract_only",
        "formal_model_input": "false",
        "notes": "Public abstract aggregate; age-stratum integer denominators and uncertainty intervals are not reported.",
    }
    values = [
        ("PT-IgG positivity", "all participants", 18.61, "percent", common["notes"]),
        ("FHA-IgG positivity", "all participants", 45.42, "percent", common["notes"]),
        ("joint PT-IgG and FHA-IgG protection", "all participants", 14.52, "percent", common["notes"]),
        ("reported incidence", "all ages", 23.09, "per_100k", "Reported 2024 Henan incidence; population denominator is not reproduced in the abstract table."),
        ("estimated infection rate based on PT-IgG >=40 IU/mL", ">=3 years", 9705.47, "per_100k", "Serology-derived estimate; not a directly observed incidence rate."),
        ("estimated infection rate based on PT-IgG >=40 IU/mL", "5-<6 years", 11000, "per_100k", "Abstract reports a rate greater than 11,000/100,000; stored as a lower bound."),
        ("estimated infection rate based on PT-IgG >=40 IU/mL", "6-<7 years", 11000, "per_100k", "Abstract reports a rate greater than 11,000/100,000; stored as a lower bound."),
        ("estimated infection rate based on PT-IgG >=40 IU/mL", "7-<10 years", 11000, "per_100k", "Abstract reports a rate greater than 11,000/100,000; stored as a lower bound."),
        ("estimated infection rate based on PT-IgG >=40 IU/mL", "15-<20 years", 10351.27, "per_100k", "Serology-derived estimate; not a directly observed incidence rate."),
        ("estimated infection rate based on PT-IgG >=40 IU/mL", ">=20 years", 8672.82, "per_100k", "Serology-derived estimate; not a directly observed incidence rate."),
    ]
    return [
        {**common, "measure": measure, "subgroup": subgroup, "estimate": estimate,
         "unit": unit, "estimate_operator": ">" if "lower bound" in notes else "=", "notes": notes}
        for measure, subgroup, estimate, unit, notes in values
    ]


def validate(data: list[dict[str, object]]) -> None:
    if len(data) != 10:
        raise ValueError(f"expected 10 rows, got {len(data)}")
    for row in data:
        if row["source_id"] != SOURCE_ID or row["formal_model_input"] != "false":
            raise ValueError(f"invalid source or promotion flag: {row}")
        if row["estimate_operator"] not in {"=", ">"}:
            raise ValueError(f"invalid estimate operator: {row}")
        if float(row["estimate"]) < 0:
            raise ValueError(f"negative estimate: {row}")
        if row["sample_n"] != 9233:
            raise ValueError(f"sample size not preserved: {row}")
    lower_bound_rows = [row for row in data if row["estimate_operator"] == ">"]
    if len(lower_bound_rows) != 3:
        raise ValueError("expected three reported >11,000 lower bounds")


def write_csv(path: Path, data: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(data)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-output", type=Path, default=SOURCE_OUTPUT)
    args = parser.parse_args()
    data = rows()
    validate(data)
    write_csv(args.output, data)
    write_csv(args.source_output, data)
    print({"source_id": SOURCE_ID, "rows": len(data), "sample_n": 9233, "formal_model_input": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
