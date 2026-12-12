#!/usr/bin/env python3
"""Materialize Zhang et al. Shaanxi adult anti-PT-IgG Table 1 counts.

The table is a regional adult serology cross-section.  It remains an external
calibration aggregate and is never promoted to the Chapter 3 formal likelihood.
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
SOURCE_ID = "S86"
DEFAULT_OUTPUT = ROOT / "data/tables/ch4_shaanxi_serology_2017.csv"
URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC9746365/"
FIELDS = ["source_id","study_id","location","sample_start_date","sample_end_date","age_group_raw","age_start_years","age_end_years","tested","anti_pt_lt40_n","anti_pt_40_100_n","anti_pt_ge100_n","anti_pt_ge40_positive_n","anti_pt_positive_rate_percent","threshold_definition","assay","source_url","formal_model_input","data_status","notes"]
AGE_ROWS = [
    ("18–29", 18, 29, 1548, 1404, 121, 23, 144, 9.3),
    ("30–39", 30, 39, 755, 671, 77, 7, 84, 11.1),
    ("40–49", 40, 49, 1018, 894, 112, 12, 124, 12.2),
    ("50–59", 50, 59, 986, 864, 111, 11, 122, 12.4),
    ("Total", 18, 59, 4307, 3833, 421, 53, 474, 11.0),
]

def rows() -> list[dict[str, object]]:
    out = []
    for label, lo, hi, n, lt40, mid, ge100, ge40, rate in AGE_ROWS:
        out.append({
            "source_id": SOURCE_ID,
            "study_id": "zhang2022_shaanxi_adult_serology",
            "location": "Shaanxi Province, China; 30 disease-monitoring sites",
            "sample_start_date": "2017-10-01",
            "sample_end_date": "2017-12-31",
            "age_group_raw": label,
            "age_start_years": lo,
            "age_end_years": hi,
            "tested": n,
            "anti_pt_lt40_n": lt40,
            "anti_pt_40_100_n": mid,
            "anti_pt_ge100_n": ge100,
            "anti_pt_ge40_positive_n": ge40,
            "anti_pt_positive_rate_percent": rate,
            "threshold_definition": "<40 IU/mL negative; 40–100 IU/mL prior infection; ≥100 IU/mL recent exposure; ≥40 IU/mL positive",
            "assay": "Serion ELISA anti-PT-IgG; IU/mL",
            "source_url": URL,
            "formal_model_input": "false",
            "data_status": "external_only",
            "notes": "Published Table 1 age rows; healthy asymptomatic adults with no pertussis vaccination within one year. Counts are aggregated; no individual records retained.",
        })
    return out

def validate(data: list[dict[str, object]]) -> None:
    if len(data) != 5:
        raise ValueError("expected four age rows plus total")
    by = {str(r["age_group_raw"]): r for r in data}
    for r in data:
        n = int(r["tested"])
        lt40, mid, ge100, ge40 = (int(r[k]) for k in ("anti_pt_lt40_n", "anti_pt_40_100_n", "anti_pt_ge100_n", "anti_pt_ge40_positive_n"))
        if lt40 + mid + ge100 != n or mid + ge100 != ge40 or not (0 <= ge100 <= mid + ge100 <= n):
            raise ValueError(f"inconsistent mutually exclusive counts for {r['age_group_raw']}")
        if r["formal_model_input"] != "false":
            raise ValueError("formal_model_input must remain false")
    if (int(by["Total"]["tested"]), int(by["Total"]["anti_pt_ge40_positive_n"])) != (4307, 474):
        raise ValueError("published total changed")
    if sum(int(by[a]["tested"]) for a in ("18–29", "30–39", "40–49", "50–59")) != 4307:
        raise ValueError("age rows do not sum to total")

def write(path: Path) -> list[dict[str, object]]:
    data = rows(); validate(data); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS); writer.writeheader(); writer.writerows(data)
    return data

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT); args = parser.parse_args(argv)
    data = write(args.output)
    print({"source_id": SOURCE_ID, "rows": len(data), "tested": 4307, "ge40_positive": 474, "ge100_recent": 53, "formal_model_input": False})
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
