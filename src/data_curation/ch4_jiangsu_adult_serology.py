#!/usr/bin/env python3
"""Validate the published Jiangsu adolescent/adult pertussis serology aggregate.

Counts and percentages are transcribed from the open article; Wilson 95%
intervals are derived from the published counts, not reported by the article.
The source reports age-stratified anti-PT IgG results for healthy people aged >=15 years
sampled during 2018--2021.  The data are an external calibration candidate, not
a national infection estimate and not an individual-level dataset.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import NormalDist

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
SOURCE = ROOT / "data/serology/raw_provenance/shared_web/jiangsu_adult_serology_2018_2021/aggregate/ch4_jiangsu_adult_serology_2018_2021.csv"
TARGET = ROOT / "data/tables/ch4_jiangsu_adult_serology_2018_2021.csv"
SOURCE_ID = "S50"
FIELDS = (
    "source_id", "geography", "sample_window", "age_group", "sample_n",
    "anti_pt_ge40_n", "anti_pt_ge40_rate", "anti_pt_ge100_n",
    "anti_pt_ge100_rate", "ge40_lower_95ci", "ge40_upper_95ci",
    "ge100_lower_95ci", "ge100_upper_95ci", "assay", "threshold_unit",
    "notes", "interval_method",
)


def read_rows(path: Path = SOURCE) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("S50 columns do not match the registered schema")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def validate(rows: list[dict[str, str]]) -> None:
    expected = {"15-19", "20-29", "30-39", "40+"}
    if {row["age_group"] for row in rows} != expected:
        raise ValueError("S50 age strata changed")
    if len(rows) != 4:
        raise ValueError("S50 must contain four published age strata")
    if any(row["source_id"] != SOURCE_ID for row in rows):
        raise ValueError("S50 source_id mismatch")
    for row in rows:
        n = int(row["sample_n"])
        ge40 = int(row["anti_pt_ge40_n"])
        ge100 = int(row["anti_pt_ge100_n"])
        if n <= 0 or not (0 <= ge100 <= ge40 <= n):
            raise ValueError(f"invalid nested counts for {row['age_group']}")
        for field in ("anti_pt_ge40_rate", "anti_pt_ge100_rate"):
            rate = float(row[field])
            if not 0 <= rate <= 100:
                raise ValueError(f"invalid percentage in {field}")
        for field in ("ge40_lower_95ci", "ge40_upper_95ci", "ge100_lower_95ci", "ge100_upper_95ci"):
            bound = float(row[field])
            if not 0 <= bound <= 100:
                raise ValueError(f"invalid interval bound in {field}")
        if row["interval_method"] != "Wilson 95% derived from Table 1 counts; not reported by source":
            raise ValueError("interval provenance missing")
        z = NormalDist().inv_cdf(0.975)
        for prefix, k in (("ge40", ge40), ("ge100", ge100)):
            p = k / n
            denominator = 1 + z*z/n
            center = (p + z*z/(2*n)) / denominator
            radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
            for suffix, expected in (("lower_95ci", 100*(center-radius)),
                                     ("upper_95ci", 100*(center+radius))):
                if row[f"{prefix}_{suffix}"] != f"{expected:.2f}":
                    raise ValueError(f"incorrect Wilson interval for {row['age_group']}")
    if sum(int(row["sample_n"]) for row in rows) != 1000:
        raise ValueError("published age-stratum denominators must sum to 1000")
    if sum(int(row["anti_pt_ge40_n"]) for row in rows) != 114:
        raise ValueError("published >=40 IU/mL numerator total changed")
    if sum(int(row["anti_pt_ge100_n"]) for row in rows) != 29:
        raise ValueError("published >=100 IU/mL numerator total changed")


def main() -> int:
    rows = read_rows()
    validate(rows)
    if TARGET.read_text(encoding="utf-8") != SOURCE.read_text(encoding="utf-8"):
        raise ValueError("thesis table is not synchronized with the registered source table")
    print({"source_id": SOURCE_ID, "rows": len(rows), "sample_n": sum(int(r["sample_n"]) for r in rows), "formal_model_input": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
