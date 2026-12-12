#!/usr/bin/env python3
"""Extract the age-stratified published rates from the Beijing 2012 study.

The English full text of Li et al. (PMCID: PMC4635875) exposes Table 1 with
age-group denominators and anti-PT-IgG positivity percentages.  It does not
print the age-group positive integers.  This extractor therefore preserves the
published percentages and denominators, leaves the numerator explicitly
unreported, and never reconstructs a count by multiplying a rate by ``n``.
The Table 1 infant rate is 22.33%, while the abstract and Results report
22.23%; the Results report a minimum age of three months. Both details are
retained as provenance notes rather than silently adjudicated.
"""
from __future__ import annotations

import argparse
import csv
import html
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_INPUT = Path("/tmp/PMC4635875.html")
DEFAULT_OUTPUT = ROOT / "data/tables/ch4_beijing_serology_2012_fulltext.csv"
DEFAULT_SOURCE_OUTPUT = ROOT / "data/serology/raw_provenance/ch03_web/beijing_serology_2012_fulltext/aggregate/ch4_beijing_serology_2012_fulltext.csv"
SOURCE_ID = "S78"
FIELDS = (
    "source_id", "study_id", "geography", "sample_window", "table_ref",
    "age_group", "sample_n", "positive_rate_percent", "positive_rate_ci",
    "threshold_unit", "analyte", "antibody_mean_ci", "numerator",
    "numerator_status", "formal_model_input", "notes",
)
AGE_GROUPS = ("0-<1y", "1-4y", "5-9y", "10-14y", "15-19y", "20-24y",
              "25-29y", "30-34y", "35-39y", "ge40y", "Total")
AGE_LABELS = {
    "0": "0-<1y", "1–4": "1-4y", "1-4": "1-4y", "5–9": "5-9y",
    "5-9": "5-9y", "10–14": "10-14y", "10-14": "10-14y",
    "15–19": "15-19y", "15-19": "15-19y", "20–24": "20-24y",
    "20-24": "20-24y", "25–29": "25-29y", "25-29": "25-29y",
    "30–34": "30-34y", "30-34": "30-34y", "35–39": "35-39y",
    "35-39": "35-39y", "≥40": "ge40y", ">=40": "ge40y", "Total": "Total",
}


class _TableParser(HTMLParser):
    """Collect rows from the first table containing ``Anti-PT antibodies``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._candidate = False
        self._in_row = False
        self._in_cell = False
        self._row: list[str] = []
        self._cell: list[str] = []
        self._table: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table" and not self._in_table:
            self._in_table = True
            self._candidate = False
            self._table = []
        elif self._in_table and tag == "tr":
            self._in_row = True
            self._row = []
        elif self._in_row and tag in {"td", "th"}:
            self._in_cell = True
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self._in_cell:
            text = "".join(self._cell).replace("\xa0", " ").strip()
            self._row.append(re.sub(r"\s+", " ", text))
            self._in_cell = False
        elif tag == "tr" and self._in_row:
            if self._row:
                self._table.append(self._row)
            self._in_row = False
        elif tag == "table" and self._in_table:
            if any("Anti-PT antibodies" in " ".join(row) for row in self._table):
                self._candidate = True
                self.tables.append(self._table)
            self._in_table = False

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell.append(data)


def clean_rate(value: str) -> tuple[str, str]:
    value = html.unescape(value).replace("%", "").strip()
    match = re.fullmatch(r"([0-9.]+)(?:\[([^]]+)\])?", value)
    if not match:
        raise ValueError(f"cannot parse published rate: {value!r}")
    return match.group(1), (match.group(2) or "")


def extract_rows(path: Path) -> list[dict[str, str]]:
    parser = _TableParser()
    parser.feed(path.read_text(encoding="utf-8"))
    if not parser.tables:
        raise ValueError("Table 1 with Anti-PT antibodies was not found")
    table = parser.tables[0]
    rows: list[dict[str, str]] = []
    for cells in table:
        if len(cells) < 6 or cells[0] not in AGE_LABELS:
            continue
        age = AGE_LABELS[cells[0]]
        sample_n = cells[1]
        if not sample_n.isdigit():
            continue
        rate, ci = clean_rate(cells[4])
        rows.append({
            "source_id": SOURCE_ID,
            "study_id": "beijing_resident_population_2012",
            "geography": "Beijing, China",
            "sample_window": "2012",
            "table_ref": "Table 1",
            "age_group": age,
            "sample_n": sample_n,
            "positive_rate_percent": rate,
            "positive_rate_ci": ci,
            "threshold_unit": "anti-PT-IgG >=28 IU/mL",
            "analyte": "PT-IgG",
            "antibody_mean_ci": cells[5],
            "numerator": "",
            "numerator_status": "not_reported_in_age_table",
            "formal_model_input": "false",
            "notes": ("Published Table 1 age denominator and rate; no age positive integer printed; numerator intentionally not reconstructed"
                      + ("; Table 1 infant rate 22.33% conflicts with abstract and Results 22.23%; source reports minimum sampled age 3 months" if age == "0-<1y" else "")),
        })
    return rows


def validate(rows: list[dict[str, str]]) -> None:
    if [row["age_group"] for row in rows] != list(AGE_GROUPS):
        raise ValueError("Table 1 age rows or order changed")
    if [int(row["sample_n"]) for row in rows] != [206, 211, 226, 216, 220, 222, 204, 222, 206, 214, 2147]:
        raise ValueError("Table 1 age denominators changed")
    total = next(row for row in rows if row["age_group"] == "Total")
    if total["positive_rate_percent"] != "12.34" or total["sample_n"] != "2147":
        raise ValueError("published total did not match the source")
    for row in rows:
        if row["numerator"] != "" or row["numerator_status"] != "not_reported_in_age_table":
            raise ValueError("age positive counts must remain unreported")
        if row["formal_model_input"] != "false":
            raise ValueError("S78 is external-only")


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
    print({"source_id": SOURCE_ID, "rows": len(rows), "age_groups": 11, "formal_model_input": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
