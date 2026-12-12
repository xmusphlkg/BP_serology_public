#!/usr/bin/env python3
"""Extract the published age-stratified serology counts from Yao et al. 2015.

The open full text reports six age groups in Chongqing and three mutually
exclusive anti-PT-IgG categories among 944 participants who had not received
a pertussis-containing vaccine during the preceding year.  This is a
literature-level aggregate, not an individual record and not a national
population observation layer.  The script preserves the ordered antibody
categories and checks that their counts sum to the published denominators.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_OUTPUT = ROOT / "data/tables/ch4_chongqing_serology_2015_fulltext.csv"
SOURCE_ID = "S76"
DOI_URL = "https://doi.org/10.3784/j.issn.1003-9961.2017.06.012"
OPEN_PDF_URL = (
    "https://csmedlab.com/wp-content/uploads/2021/03/"
    "2015%E5%B9%B4%E9%87%8D%E5%BA%86%E5%B8%82%E5%81%A5%E5%BA%B7%E4%BA%BA%E7%BE%A4%E7%99%BE%E6%97%A5%E5%92%B3%E6%8A%97%E4%BD%93%E6%B0%B4%E5%B9%B3%E7%89%B9%E5%BE%81%E5%88%86%E6%9E%90_%E5%A7%9A%E5%AE%81.pdf"
)
FIELDS = [
    "source_id", "study_id", "location", "sample_start_date", "sample_end_date",
    "age_group_raw", "age_start_years", "age_end_years", "tested",
    "antibody_category", "positive", "threshold_definition", "assay",
    "source_url", "formal_model_input", "data_status", "notes",
]

# Table 1 in the published article. The method defines the first group as
# 1--2 years; OCR in some mirrors renders that label incompletely.
AGE_ROWS = [
    ("1–2", 1, 2, 55, (55, 0, 0)),
    ("3–4", 3, 4, 170, (166, 3, 1)),
    ("5–6", 5, 6, 177, (171, 4, 2)),
    ("7–14", 7, 14, 187, (178, 6, 3)),
    ("15–19", 15, 19, 176, (167, 8, 1)),
    ("≥20", 20, None, 179, (166, 9, 4)),
]
CATEGORIES = (
    ("<40 IU/mL", "anti-PT-IgG <40 IU/mL; classified as negative", "negative"),
    ("40–100 IU/mL", "anti-PT-IgG 40–100 IU/mL; classified as intermediate", "intermediate"),
    (">100 IU/mL", "anti-PT-IgG >100 IU/mL; classified as recent pertussis infection", "recent_infection"),
)


def rows() -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for age_label, age_start, age_end, tested, counts in AGE_ROWS:
        for (label, threshold_definition, category_code), positive in zip(CATEGORIES, counts):
            output.append(
                {
                    "source_id": SOURCE_ID,
                    "study_id": "yao2017_chongqing_serology",
                    "location": "Chongqing, China; six districts/counties",
                    "sample_start_date": "2015-01-01",
                    "sample_end_date": "2015-12-31",
                    "age_group_raw": age_label,
                    "age_start_years": age_start,
                    "age_end_years": age_end,
                    "tested": tested,
                    "antibody_category": category_code,
                    "positive": positive,
                    "threshold_definition": threshold_definition,
                    "assay": "ELISA anti-PT-IgG; Virion/Serion",
                    "source_url": DOI_URL,
                    "formal_model_input": "false",
                    "data_status": "external_only",
                    "notes": (
                        "Published Table 1 aggregate; analyzed participants had no pertussis-containing "
                        "vaccine in the preceding year. The age group ≥20 has no reported upper age; "
                        ">100 IU/mL is the authors' classification for recent infection, not a confirmed infection. "
                        "Open PDF mirror: " + OPEN_PDF_URL
                    ),
                }
            )
    return output


def validate(data: list[dict[str, object]]) -> None:
    if len(data) != len(AGE_ROWS) * len(CATEGORIES):
        raise ValueError(f"expected {len(AGE_ROWS) * len(CATEGORIES)} rows, got {len(data)}")
    for row in data:
        positive = int(row["positive"])
        tested = int(row["tested"])
        if not 0 <= positive <= tested:
            raise ValueError(f"invalid count pair: {row}")
        if row["source_id"] != SOURCE_ID or row["formal_model_input"] != "false":
            raise ValueError("source/formal flag violation")
    for age_label, _, _, tested, counts in AGE_ROWS:
        subset = [r for r in data if r["age_group_raw"] == age_label]
        if sum(int(r["positive"]) for r in subset) != tested:
            raise ValueError(f"category counts do not sum to tested for {age_label}")
    total_tested = sum(row[3] for row in AGE_ROWS)
    if total_tested != 944:
        raise ValueError(f"age strata do not sum to published 944, got {total_tested}")
    totals = {
        category: sum(int(r["positive"]) for r in data if r["antibody_category"] == category)
        for category in {r["antibody_category"] for r in data}
    }
    if totals != {"negative": 903, "intermediate": 30, "recent_infection": 11}:
        raise ValueError(f"published totals not reproduced: {totals}")


def write_csv(path: Path) -> list[dict[str, object]]:
    data = rows()
    validate(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(data)
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    data = write_csv(args.output)
    print({"source_id": SOURCE_ID, "rows": len(data), "tested": 944, "recent_infection_positive": 11, "formal_model_input": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
