#!/usr/bin/env python3
"""Validate the published Jiangsu age-stratified anti-PT IgG >=80 aggregate."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
SOURCE = ROOT / "data/serology/raw_provenance/shared_web/jiangsu_serology_ge80_2019_2022/aggregate/ch4_jiangsu_serology_ge80_2019_2022.csv"
TARGET = ROOT / "data/tables/ch4_jiangsu_serology_ge80_2019_2022.csv"
SOURCE_ID = "S51"
FIELDS = (
    "source_id", "geography", "sample_window", "age_group", "sample_n",
    "anti_pt_threshold_iu_ml", "anti_pt_positive_n", "estimated_rate_percent",
    "reported_notification_rate_per_100k", "excess_incidence_metric",
    "assay", "notes",
)


def read_rows(path: Path = SOURCE) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("S51 columns do not match the registered schema")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def validate(rows: list[dict[str, str]]) -> None:
    if {row["age_group"] for row in rows} != {"3-4", "5-6", "7-9", "10-14", "15+"}:
        raise ValueError("S51 age strata changed")
    if len(rows) != 5 or any(row["source_id"] != SOURCE_ID for row in rows):
        raise ValueError("S51 row count or source_id mismatch")
    if {row["anti_pt_threshold_iu_ml"] for row in rows} != {"80"}:
        raise ValueError("S51 threshold is not uniformly 80 IU/mL")
    for row in rows:
        n = int(row["sample_n"])
        positive = int(row["anti_pt_positive_n"])
        rate = float(row["estimated_rate_percent"])
        if n <= 0 or positive < 0 or positive > n or not 0 <= rate <= 100:
            raise ValueError(f"invalid S51 row for {row['age_group']}")
    if sum(int(row["sample_n"]) for row in rows) != 1394:
        raise ValueError("S51 published analysis denominator changed")
    if sum(int(row["anti_pt_positive_n"]) for row in rows) != 73:
        raise ValueError("S51 published numerator total changed")


def main() -> int:
    rows = read_rows()
    validate(rows)
    if TARGET.read_text(encoding="utf-8") != SOURCE.read_text(encoding="utf-8"):
        raise ValueError("thesis table is not synchronized with the registered source")
    print({"source_id": SOURCE_ID, "rows": len(rows), "sample_n": sum(int(r["sample_n"]) for r in rows), "positive_n": sum(int(r["anti_pt_positive_n"]) for r in rows), "formal_model_input": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
