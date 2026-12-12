#!/usr/bin/env python3
"""Register abstract-level aggregate results from a Shandong serology study.

The public abstract reports overall and selected age-specific recent-infection
rates with confidence intervals, but does not report age-stratum integer
denominators.  The adapter therefore keeps the total sample size, leaves
stratum denominators explicitly unavailable, and never promotes the table to
the formal Bayesian or S7 input.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_OUTPUT = ROOT / "data/tables/ch4_shandong_serology_2024_abstract.csv"
SOURCE_OUTPUT = ROOT / "data/serology/raw_provenance/ch03_web/shandong_serology_2024/aggregate/ch4_shandong_serology_2024_abstract.csv"
SOURCE_ID = "S54"
FIELDS = [
    "source_id",
    "study_id",
    "sample_window",
    "geography",
    "age_group",
    "measure",
    "sample_n_total",
    "sample_n_stratum",
    "estimate",
    "ci_low",
    "ci_high",
    "unit",
    "data_status",
    "formal_model_input",
    "notes",
]


def rows() -> list[dict[str, object]]:
    common = {
        "source_id": SOURCE_ID,
        "study_id": "zhang2026shandong_serology",
        "sample_window": "2024-11 to 2024-12",
        "geography": "Shandong: six cities across eastern, central and western regions",
        "measure": "recent infection rate based on PT-IgG",
        "sample_n_total": 1882,
        "sample_n_stratum": "",
        "unit": "percent",
        "data_status": "abstract_only",
        "formal_model_input": "false",
        "notes": "Age-stratum integer denominators are not reported in the public abstract; retained for external calibration only.",
    }
    values = [
        ("all", 4.41, 3.48, 5.34),
        ("6-12 years", 7.21, 4.43, 9.98),
        ("17-19 years", 1.31, 0.03, 2.58),
    ]
    return [
        {**common, "age_group": age_group, "estimate": estimate, "ci_low": ci_low, "ci_high": ci_high}
        for age_group, estimate, ci_low, ci_high in values
    ]


def validate(data: list[dict[str, object]]) -> None:
    if len(data) != 3:
        raise ValueError(f"expected three abstract-level rows, got {len(data)}")
    for row in data:
        if row["source_id"] != SOURCE_ID or row["formal_model_input"] != "false":
            raise ValueError(f"invalid source or promotion flag: {row}")
        estimate = float(row["estimate"])
        low = float(row["ci_low"])
        high = float(row["ci_high"])
        if not (0 <= low <= estimate <= high <= 100):
            raise ValueError(f"invalid percentage interval: {row}")
        if int(row["sample_n_total"]) != 1882:
            raise ValueError(f"unexpected total sample size: {row}")
        if row["sample_n_stratum"] != "":
            raise ValueError("stratum sample sizes must remain explicitly unavailable")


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
    print({"source_id": SOURCE_ID, "rows": len(data), "sample_n_total": 1882, "formal_model_input": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
