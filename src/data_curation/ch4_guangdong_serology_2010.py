#!/usr/bin/env python3
"""Extract age-stratified aggregate anti-PT-IgG counts from PM-32.

The source table is Table 1 of PMC3447642, a September 2010 Guangdong
population cross-sectional survey.  The published table has three count
columns (<30, a column labelled >=30, and >=100 IU/mL). The >=30 age-row
sum disagrees with the printed total, so the extractor preserves those columns
as published without assuming they are mutually exclusive or inclusive.
Table 1 labels the final age group >51, while Methods says >=51; the recorded
table label does not resolve this conflict or adjudicate age 51.
"""
from __future__ import annotations

import argparse
import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_INPUT = Path("/tmp/PMC3447642.xml")
DEFAULT_OUTPUT = ROOT / "data/tables/ch4_guangdong_serology_2010.csv"
DEFAULT_SOURCE_OUTPUT = ROOT / "data/serology/raw_provenance/ch03_web/guangdong_serology_2010/aggregate/ch4_guangdong_serology_2010.csv"
SOURCE_ID = "S65"
FIELDS = (
    "source_id", "study_id", "geography", "sample_window", "table_ref",
    "age_group", "average_age_years", "sample_n", "numerator", "denominator",
    "published_percent", "published_band_label", "measure", "threshold_unit",
    "antibody_mean_ci", "formal_model_input", "notes",
)
AGE_GROUPS = ("0-2y", "3-4y", "5-6y", "7-12y", "13-19y", "20-30y", "31-40y", "41-50y", "gt51y")
LABELS = {
    "0-2(1.94)": ("0-2y", "1.94"), "3-4(4.2)": ("3-4y", "4.2"),
    "5-6(5.8)": ("5-6y", "5.8"), "7-12(9.4)": ("7-12y", "9.4"),
    "13-19(17.4)": ("13-19y", "17.4"), "20-30(23.8)": ("20-30y", "23.8"),
    "31-40(35.7)": ("31-40y", "35.7"), "41-50(46.0)": ("41-50y", "46.0"),
    ">51(64.5)": ("gt51y", "64.5"),
}
EXPECTED_TOTALS = {"sample_n": 1313, "lt30": 1196, "ge30_column": 93, "ge100": 24}


def clean(value: str) -> str:
    return "".join(value.replace("\xa0", " ").split())


def cell_text(cell: ET.Element) -> str:
    return clean("".join(cell.itertext()))


def parse_count_percent(value: str) -> tuple[int, str]:
    value = value.replace("%", "")
    m = re.fullmatch(r"(\d+)\(([-0-9.]+)\)", value)
    if not m:
        raise ValueError(f"cannot parse count/percent cell: {value!r}")
    return int(m.group(1)), m.group(2)


def table_xml(path: Path) -> ET.Element:
    root = ET.parse(path).getroot()
    for passage in root.findall(".//passage"):
        infons = {n.attrib.get("key"): (n.text or "") for n in passage.findall("infon")}
        if infons.get("type") == "table" and infons.get("id") == "T1":
            return ET.fromstring(infons["xml"])
    raise ValueError("Table T1 not found")


def extract_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for tr in table_xml(path).findall(".//tr"):
        cells = [cell_text(c) for c in tr]
        if len(cells) < 7:
            continue
        label = cells[0]
        if label == "Total":
            age, avg = "Total", ""
        elif label in LABELS:
            age, avg = LABELS[label]
        else:
            continue
        n = int(cells[1])
        bands = (
            ("lt30", cells[4], "<30 IU/mL"),
            ("ge30_column", cells[5], "published >=30 IU/mL column"),
            ("ge100", cells[6], ">=100 IU/mL"),
        )
        for measure, value, band in bands:
            count, pct = parse_count_percent(value)
            rows.append({
                "source_id": SOURCE_ID,
                "study_id": "guangdong_population_2010",
                "geography": "Guangdong Province, China",
                "sample_window": "2010-09",
                "table_ref": "Table 1",
                "age_group": age,
                "average_age_years": avg,
                "sample_n": str(n),
                "numerator": str(count),
                "denominator": str(n),
                "published_percent": pct,
                "published_band_label": band,
                "measure": measure,
                "threshold_unit": "anti-PT-IgG IU/mL",
                "antibody_mean_ci": cells[2],
                "formal_model_input": "false",
                "notes": ("Published count; age >51 label follows Table 1 while Methods says >=51; "
                          "endpoint membership unresolved. Interpretation of >=100 as recent/active "
                          "infection requires no booster within previous year; not confirmed infection."
                          if age == "gt51y" else
                          "Published count; interpretation of >=100 as recent/active infection "
                          "requires no booster within previous year; not confirmed infection."),
            })
    return rows


def validate(rows: list[dict[str, str]]) -> None:
    if [r["age_group"] for r in rows if r["measure"] == "lt30"] != ["Total", *AGE_GROUPS]:
        raise ValueError("Table 1 age rows or order changed")
    for measure, expected in (("lt30", 1196), ("ge30_column", 93), ("ge100", 24)):
        subset = [r for r in rows if r["measure"] == measure]
        total = next(r for r in subset if r["age_group"] == "Total")
        age_rows = [r for r in subset if r["age_group"] != "Total"]
        age_sum = sum(int(r["numerator"]) for r in age_rows)
        total_n = int(total["numerator"])
        if measure == "ge30_column":
            # The article is internally inconsistent: age rows and abstract
            # imply 117, whereas the printed total cell is 93 (=117-24).
            if age_sum != 117 or total_n != 93:
                raise ValueError("published >=30 column mismatch changed")
        elif age_sum != expected or total_n != expected:
            raise ValueError(f"{measure} count total mismatch")
        if sum(int(r["sample_n"]) for r in age_rows) != 1313 or int(total["sample_n"]) != 1313:
            raise ValueError(f"{measure} sample total mismatch")
        for row in subset:
            if not 0 <= int(row["numerator"]) <= int(row["sample_n"]):
                raise ValueError("numerator outside denominator")
    # The two low/high bands (<30 and >=100) are internally coherent. The
    # printed >=30 column is retained as published but is not combined with
    # them because its age-row sum (117) differs from its printed total (93).
    for age in [*AGE_GROUPS, "Total"]:
        vals = [int(r["numerator"]) for r in rows if r["age_group"] == age and r["measure"] in ("lt30", "ge100")]
        n = int(next(r["sample_n"] for r in rows if r["age_group"] == age))
        if sum(vals) > n:
            raise ValueError(f"published low/high counts exceed n for {age}")
    if any(r["formal_model_input"] != "false" for r in rows):
        raise ValueError("S65 must remain external-only")


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-output", type=Path, default=DEFAULT_SOURCE_OUTPUT)
    args = parser.parse_args()
    rows = extract_rows(args.input)
    validate(rows)
    write_csv(args.output, rows)
    write_csv(args.source_output, rows)
    print({"source_id": SOURCE_ID, "rows": len(rows), "age_groups": 10, "formal_model_input": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
