#!/usr/bin/env python3
"""Register the published Hangzhou age-stratified pertussis serology table.

Zhuo et al. report a four-year, multi-stage cross-sectional survey of healthy
people in Hangzhou.  Table 1 gives exact positive/tested pairs for year, age,
sex, district, immunisation-history and dose-interval strata.  The extractor
keeps the published subgroup boundaries and does not combine them into a
national estimate or infer age-by-year cells.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_OUTPUT = ROOT / "data/tables/ch4_hangzhou_serology_2021_2024.csv"
DEFAULT_SOURCE_OUTPUT = ROOT / "data/serology/raw_provenance/ch03_web/hangzhou_serology_2021_2024/aggregate/ch4_hangzhou_serology_2021_2024.csv"
SOURCE_ID = "S79"
STUDY_ID = "zhuo2026hangzhou_serology"
SOURCE_URL = "https://doi.org/10.3389/fpubh.2026.1780333"
LICENSE = "CC BY 4.0"
FIELDS = (
    "source_id", "study_id", "geography", "sampling_years", "stratum_type",
    "stratum", "positive", "tested", "positive_rate_percent", "analyte",
    "threshold", "table_ref", "subset_status", "formal_model_input",
    "data_status", "source_url", "license", "notes",
)

# Table 1 values.  The age labels are retained as published; no mapping to
# the S7 canonical age bins is performed here.
PARTITIONS = {
    "year": (
        ("2021", 131, 357), ("2022", 125, 330),
        ("2023", 179, 335), ("2024", 72, 330),
    ),
    "gender": (("Male", 259, 654), ("Female", 248, 698)),
    "age": (
        ("<1", 51, 122), ("1~", 62, 123), ("2~", 76, 124),
        ("3~", 55, 122), ("5~", 52, 120), ("7~", 44, 122),
        ("10~", 40, 135), ("15~", 27, 120), ("20~", 26, 120),
        ("30~", 25, 124), ("≥40", 49, 120),
    ),
    "district": (("Urban", 251, 665), ("Rural", 256, 687)),
    "immunization_history": (
        ("Unvaccinated", 6, 37), ("1 dose", 1, 10),
        ("2 dose", 1, 8), ("3 dose", 210, 505),
        ("4 dose", 169, 357), ("Unknown", 120, 435),
    ),
}
DOSE_INTERVAL = (
    ("<1", 79, 165), ("1~", 294, 681), ("2~", 5, 16),
    ("≥3", 2, 8), ("Unvaccinated", 6, 37),
)


def _row(stratum_type: str, stratum: str, positive: int, tested: int, subset_status: str, notes: str) -> dict[str, object]:
    return {
        "source_id": SOURCE_ID,
        "study_id": STUDY_ID,
        "geography": "Hangzhou, Zhejiang, China",
        "sampling_years": "2021-2024",
        "stratum_type": stratum_type,
        "stratum": stratum,
        "positive": positive,
        "tested": tested,
        "positive_rate_percent": round(100 * positive / tested, 2),
        "analyte": "pertussis IgG",
        "threshold": "IgG above 50 U/mL positive; 40-50 U/mL borderline grouped negative; exact endpoint assignment not specified",
        "table_ref": "Table 1",
        "subset_status": subset_status,
        "formal_model_input": "false",
        "data_status": "external_only",
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "notes": notes,
    }


def build_rows() -> list[dict[str, object]]:
    rows = [_row("overall", "Total", 507, 1352, "published_total", "Total sample size and percentage are reported in the abstract; 507 positives are summed from Table 1 mutually exclusive subgroups, not inferred from the rounded percentage.")]
    for stratum_type, entries in PARTITIONS.items():
        for label, positive, tested in entries:
            notes = "Published Table 1 subgroup; subgroup labels are not remapped to model age bins."
            if stratum_type == "year":
                notes += " Different district or county each year; the source does not provide year-to-district mapping, so year and site cannot be separated."
            rows.append(_row(stratum_type, label, positive, tested, "partition_total", notes))
    for label, positive, tested in DOSE_INTERVAL:
        rows.append(_row("dose_interval", label, positive, tested, "known_interval_subset", "Published Table 1 interval subgroup; not all participants have a resolvable interval, so this subset is not forced to sum to the full cohort."))
    return rows


def validate(rows: list[dict[str, object]]) -> None:
    expected_n = 1 + sum(len(x) for x in PARTITIONS.values()) + len(DOSE_INTERVAL)
    if len(rows) != expected_n:
        raise ValueError(f"expected {expected_n} rows, got {len(rows)}")
    total = rows[0]
    if (int(total["positive"]), int(total["tested"])) != (507, 1352):
        raise ValueError("published total changed")
    for row in rows:
        positive, tested = int(row["positive"]), int(row["tested"])
        if positive < 0 or tested <= 0 or positive > tested:
            raise ValueError(f"invalid count pair: {row}")
        expected_rate = round(100 * positive / tested, 2)
        if abs(float(row["positive_rate_percent"]) - expected_rate) > 0.01:
            raise ValueError(f"rate does not reproduce count pair: {row}")
        if row["source_id"] != SOURCE_ID or row["formal_model_input"] != "false":
            raise ValueError("source/formal flag violation")
    for stratum_type, entries in PARTITIONS.items():
        subset = [r for r in rows if r["stratum_type"] == stratum_type]
        if sum(int(r["positive"]) for r in subset) != 507 or sum(int(r["tested"]) for r in subset) != 1352:
            raise ValueError(f"{stratum_type} partition does not reproduce total")
    interval = [r for r in rows if r["stratum_type"] == "dose_interval"]
    if (sum(int(r["positive"]) for r in interval), sum(int(r["tested"]) for r in interval)) != (386, 907):
        raise ValueError("dose interval subset changed")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-output", type=Path, default=DEFAULT_SOURCE_OUTPUT)
    args = parser.parse_args(argv)
    data = build_rows()
    validate(data)
    write_csv(args.output, data)
    write_csv(args.source_output, data)
    print({"source_id": SOURCE_ID, "rows": len(data), "total_tested": 1352, "total_positive": 507, "formal_model_input": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
