#!/usr/bin/env python3
"""Extract the published Huzhou 2023 age-stratified serology table.

The input is the public BioC XML downloaded for PMCID ``PMC11104605``.  Only
Table 1 age rows and its published total are retained as aggregate counts.
The script does not infer any missing value, convert a rate to a count, or
promote the table to a national model input.
"""

from __future__ import annotations

import argparse
import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_INPUT = Path("/tmp/huzhou.xml")
DEFAULT_OUTPUT = ROOT / "data/tables/ch4_huzhou_serology_2024.csv"
DEFAULT_SOURCE_OUTPUT = ROOT / "data/serology/raw_provenance/shared_web/huzhou_serology_2024/aggregate/ch4_huzhou_serology_2024.csv"
SOURCE_ID = "S63"
FIELDS = (
    "source_id", "study_id", "geography", "sample_window", "age_group",
    "sample_n", "anti_pt_lt5_n", "anti_pt_lt5_percent",
    "anti_pt_ge40_n", "anti_pt_ge40_percent", "anti_pt_ge100_n",
    "anti_pt_ge100_percent", "assay", "threshold_unit", "table_ref",
    "formal_model_input", "notes",
)
AGE_GROUPS = ("0-3M", "4-23M", "3-4Y", "5-9Y", "10-19Y", "20-29Y", "30-39Y", "40-49Y", "≥50Y")
EXPECTED_TOTAL = {"sample_n": 1015, "anti_pt_lt5_n": 411, "anti_pt_ge40_n": 116, "anti_pt_ge100_n": 16}


def cell_text(cell: ET.Element) -> str:
    return "".join(cell.itertext()).strip()


def parse_count_percent(value: str) -> tuple[int, str]:
    match = re.fullmatch(r"\s*(\d+)\s*\(\s*([0-9.]+)\s*\)\s*", value)
    if not match:
        raise ValueError(f"cannot parse published count/percent cell: {value!r}")
    return int(match.group(1)), match.group(2)


def extract_table_xml(path: Path) -> ET.Element:
    root = ET.parse(path).getroot()
    for passage in root.findall(".//passage"):
        infons = {node.attrib.get("key"): (node.text or "") for node in passage.findall("infon")}
        if infons.get("type") == "table" and infons.get("id") == "pone.0303508.t001":
            # ElementTree has already decoded the outer BioC ``infon`` text;
            # retain entities such as ``&lt;`` for the nested table XML.
            raw = infons.get("xml", "")
            if not raw:
                raise ValueError("Table 1 XML payload is empty")
            return ET.fromstring(raw)
    raise ValueError("Table 1 (pone.0303508.t001) not found")


def extract_rows(path: Path) -> list[dict[str, str]]:
    table = extract_table_xml(path)
    rows: list[dict[str, str]] = []
    wanted = set(AGE_GROUPS) | {"Total"}
    for tr in table.findall(".//tr"):
        cells = [cell_text(cell) for cell in list(tr)]
        if not cells or cells[0] not in wanted or len(cells) < 14:
            continue
        age_group = cells[0]
        sample_n = int(cells[1])
        lt5_n, lt5_pct = parse_count_percent(cells[5])
        ge40_n, ge40_pct = parse_count_percent(cells[8])
        ge100_n, ge100_pct = parse_count_percent(cells[11])
        rows.append({
            "source_id": SOURCE_ID,
            "study_id": "huzhou_2023_general_population",
            "geography": "Huzhou City, Zhejiang, China",
            "sample_window": "2023-09-01 to 2023-10-01",
            "age_group": age_group,
            "sample_n": str(sample_n),
            "anti_pt_lt5_n": str(lt5_n),
            "anti_pt_lt5_percent": lt5_pct,
            "anti_pt_ge40_n": str(ge40_n),
            "anti_pt_ge40_percent": ge40_pct,
            "anti_pt_ge100_n": str(ge100_n),
            "anti_pt_ge100_percent": ge100_pct,
            "assay": "EUROIMMUN quantitative ELISA anti-PT-IgG",
            "threshold_unit": "IU/mL",
            "table_ref": "Table 1",
            "formal_model_input": "false",
            "notes": "Published age-stratum count and denominator; external calibration candidate only",
        })
    return rows


def validate(rows: list[dict[str, str]]) -> None:
    if [row["age_group"] for row in rows] != [*AGE_GROUPS, "Total"]:
        raise ValueError("Table 1 age rows or order changed")
    for row in rows:
        n = int(row["sample_n"])
        for field in ("anti_pt_lt5_n", "anti_pt_ge40_n", "anti_pt_ge100_n"):
            count = int(row[field])
            if not 0 <= count <= n:
                raise ValueError(f"invalid count for {row['age_group']}: {field}={count}, n={n}")
        if int(row["anti_pt_ge100_n"]) > int(row["anti_pt_ge40_n"]):
            raise ValueError(">=100 IU/mL count cannot exceed >=40 IU/mL count")
        for field in ("anti_pt_lt5_percent", "anti_pt_ge40_percent", "anti_pt_ge100_percent"):
            if not 0 <= float(row[field]) <= 100:
                raise ValueError(f"invalid published percentage {field}={row[field]}")
    age_rows = rows[:-1]
    total = rows[-1]
    for field, expected in EXPECTED_TOTAL.items():
        summed = sum(int(row[field]) for row in age_rows)
        if summed != expected or int(total[field]) != expected:
            raise ValueError(f"Table 1 total check failed for {field}: age sum={summed}, total={total[field]}, expected={expected}")
    if sum(int(row["sample_n"]) for row in age_rows) != int(total["sample_n"]):
        raise ValueError("age-stratum denominators do not sum to Table 1 total")
    if any(row["formal_model_input"] != "false" for row in rows):
        raise ValueError("S63 rows must remain external-only")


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
    print({"source_id": SOURCE_ID, "rows": len(rows), "age_rows": len(rows) - 1, "sample_n": int(rows[-1]["sample_n"]), "formal_model_input": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
