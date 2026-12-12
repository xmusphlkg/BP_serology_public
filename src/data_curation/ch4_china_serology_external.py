#!/usr/bin/env python3
"""Document the approved aggregate extraction for the five-province serology table.

The repository stores only values published in the open article; no individual
records or assay-level data are read by this script.
"""
from pathlib import Path
import csv

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
SOURCE = ROOT / "data/serology/raw_provenance/shared_web/china_five_province_serology_2024/aggregate/ch4_china_serology_2017_2018.csv"
TARGET = ROOT / "data/tables/ch4_china_serology_2017_2018.csv"

def validate() -> None:
    with SOURCE.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    assert {r["age_group"] for r in rows} == {"0-6 years", ">6 years"}
    assert all(r["total_sample_n"] == "6060" for r in rows)
    infection = [r for r in rows if r["measure"] == "sero-estimated recent infection"]
    assert len(infection) == 1
    assert infection[0]["threshold_or_definition"] == (
        "anti-PT IgG >=100 IU/mL without recent vaccination, or "
        "anti-PT IgG 40-100 IU/mL and anti-PT IgA >=12 IU/mL"
    )
    assert "second branch" in infection[0]["notes"]
    assert ">15 years" in infection[0]["notes"]
    assert TARGET.read_text(encoding="utf-8") == SOURCE.read_text(encoding="utf-8")

if __name__ == "__main__":
    validate()
    print(f"validated {SOURCE.relative_to(ROOT)} -> {TARGET.relative_to(ROOT)}")
