#!/usr/bin/env python3
"""Build a metadata-only full-text verification queue from two workbooks.

The user-provided ``data/serology/workbooks/data.xlsx`` contains strata records, while ``data/serology/workbooks/search.xlsx``
contains literature-search metadata.  This script aligns the explicit study
ID prefixes (CNKI, WF, VP and PM) to the corresponding search-sheet row.  It
emits one row per study ID and deliberately excludes every measurement field
from ``data/serology/workbooks/data.xlsx`` (for example Size, GMC and PostiveRate).  The output is an
audit queue only and is never a formal model input.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_SEARCH = ROOT / "data/serology/workbooks/search.xlsx"
DEFAULT_DATA = ROOT / "data/serology/workbooks/data.xlsx"
DEFAULT_QUEUE = ROOT / "notes/ch4_serology_fulltext_review_queue_20261025.csv"
DEFAULT_NOTES = ROOT / "notes/ch4_serology_fulltext_review_queue_20261025.md"

# The source workbook's sheet prefixes are part of the study-ID contract.
PREFIX_SPECS = {
    "CNKI": {"sheet": "CNKI", "id": "ID", "title": "Title-题名", "doi": "DOI-DOI", "initial": "Check1-初筛", "full": "Check2-全文"},
    "WF": {"sheet": "Wanfang", "id": "序号", "title": "题名", "doi": "DOI", "initial": "Check2-初筛", "full": "Check3-全文"},
    "VP": {"sheet": "Weipu", "id": "序  号", "title": "题　名", "doi": None, "initial": "Check2-初筛", "full": "Check3-全文"},
    "PM": {"sheet": "Pubmed", "id": "id", "title": "Title", "doi": "DOI", "pmid": "PMID", "pmcid": "PMCID", "initial": "Check2-初筛", "full": "Check3-全文"},
}

QUEUE_FIELDS = [
    "study_id",
    "alignment_status",
    "data_source_sheet",
    "data_source_row_start",
    "data_source_row_end",
    "data_stratum_rows",
    "search_source_sheet",
    "search_source_row",
    "search_record_id",
    "title",
    "doi",
    "pmid",
    "pmcid",
    "initial_screen_status",
    "full_text_status",
    "queue_status",
    "formal_input_status",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean(value: Any) -> str:
    if value is None:
        return ""
    # openpyxl reads empty numeric cells as None; avoid emitting ``1.0`` for
    # integer search IDs and PMIDs.
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def normalise_identifier(value: Any) -> str:
    text = clean(value)
    if not text:
        return ""
    text = re.sub(r"^\s*doi\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text, flags=re.I)
    return text.strip().rstrip(".")


def normalise_status(value: Any) -> str:
    return clean(value) or "not_recorded"


def read_sheet(path: Path, sheet_name: str) -> tuple[list[str], list[dict[str, Any]]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    if sheet_name not in workbook.sheetnames:
        raise ValueError(f"missing worksheet {sheet_name!r} in {path}")
    worksheet = workbook[sheet_name]
    iterator = worksheet.iter_rows(values_only=True)
    try:
        raw_headers = next(iterator)
    except StopIteration as exc:
        raise ValueError(f"empty worksheet: {path}:{sheet_name}") from exc
    headers = [clean(value) for value in raw_headers]
    records: list[dict[str, Any]] = []
    for excel_row, values in enumerate(iterator, start=2):
        record = {headers[i]: values[i] if i < len(values) else None for i in range(len(headers))}
        if any(value is not None and clean(value) for value in record.values()):
            record["__excel_row__"] = excel_row
            records.append(record)
    return headers, records


def load_data_index(path: Path) -> dict[str, dict[str, Any]]:
    headers, records = read_sheet(path, "Sheet1")
    required = {"ID"}
    if not required.issubset(headers):
        raise ValueError(f"data/serology/workbooks/data.xlsx must contain ID; found {headers}")
    by_id: dict[str, dict[str, Any]] = {}
    current_id = ""
    for record in records:
        raw_id = clean(record.get("ID"))
        if raw_id:
            current_id = raw_id
        if not current_id:
            raise ValueError(f"blank ID before first study at row {record['__excel_row__']}")
        summary = by_id.setdefault(current_id, {"rows": [], "sheet": "Sheet1"})
        summary["rows"].append(record["__excel_row__"])
    result: dict[str, dict[str, Any]] = {}
    for study_id, summary in by_id.items():
        rows = summary["rows"]
        result[study_id] = {
            "sheet": summary["sheet"],
            "row_start": min(rows),
            "row_end": max(rows),
            "stratum_rows": len(rows),
        }
    return result


def load_search_index(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    index: dict[tuple[str, int], dict[str, Any]] = {}
    for prefix, spec in PREFIX_SPECS.items():
        headers, records = read_sheet(path, spec["sheet"])
        for field in (spec["id"], spec["title"], spec["initial"], spec["full"]):
            if field and field not in headers:
                raise ValueError(f"{spec['sheet']} missing {field!r}; found {headers}")
        for record in records:
            record_id = clean(record.get(spec["id"]))
            if not record_id:
                continue
            try:
                numeric_id = int(record_id)
            except ValueError as exc:
                raise ValueError(f"non-numeric search ID {record_id!r} in {spec['sheet']}") from exc
            key = (prefix, numeric_id)
            if key in index:
                raise ValueError(f"duplicate search key {prefix}-{numeric_id}")
            index[key] = {
                "search_source_sheet": spec["sheet"],
                "search_source_row": record["__excel_row__"],
                "search_record_id": numeric_id,
                "title": clean(record.get(spec["title"])),
                "doi": normalise_identifier(record.get(spec.get("doi"))) if spec.get("doi") else "",
                "pmid": normalise_identifier(record.get(spec.get("pmid"))) if spec.get("pmid") else "",
                "pmcid": normalise_identifier(record.get(spec.get("pmcid"))) if spec.get("pmcid") else "",
                "initial_screen_status": normalise_status(record.get(spec["initial"])),
                "full_text_status": normalise_status(record.get(spec["full"])),
            }
    return index


def build_queue(data_index: dict[str, dict[str, Any]], search_index: dict[tuple[str, int], dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for study_id in sorted(data_index, key=lambda value: (value.split("-", 1)[0], int(value.split("-", 1)[1]))):
        prefix, number_text = study_id.split("-", 1) if "-" in study_id else ("", "")
        match = None
        if prefix in PREFIX_SPECS and number_text.isdigit():
            match = search_index.get((prefix, int(number_text)))
        data = data_index[study_id]
        row = {
            "study_id": study_id,
            "alignment_status": "matched" if match else "data_only_unmatched",
            "data_source_sheet": data["sheet"],
            "data_source_row_start": data["row_start"],
            "data_source_row_end": data["row_end"],
            "data_stratum_rows": data["stratum_rows"],
            "search_source_sheet": match["search_source_sheet"] if match else "",
            "search_source_row": match["search_source_row"] if match else "",
            "search_record_id": match["search_record_id"] if match else "",
            "title": match["title"] if match else "",
            "doi": match["doi"] if match else "",
            "pmid": match["pmid"] if match else "",
            "pmcid": match["pmcid"] if match else "",
            "initial_screen_status": match["initial_screen_status"] if match else "not_recorded",
            "full_text_status": match["full_text_status"] if match else "not_recorded",
            "queue_status": "needs_full_text_verification",
            "formal_input_status": "blocked_review_only",
        }
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUEUE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_notes(path: Path, search: Path, data: Path, rows: list[dict[str, Any]]) -> None:
    counts = Counter(row["alignment_status"] for row in rows)
    full = Counter(row["full_text_status"] for row in rows)
    initial = Counter(row["initial_screen_status"] for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 血清学全文核验候选队列（元数据）",
        "",
        "本队列按 `data/serology/workbooks/data.xlsx` 的研究 ID 与 `data/serology/workbooks/search.xlsx` 对应工作表行号对齐，每个研究 ID 一行。输出只保留文献元数据、来源行号、原始初筛/全文状态和 `data/serology/workbooks/data.xlsx` 分层行数；未复制测量值、阳性数、摘要或个体记录，也未从阳性率推导阳性数。所有记录的 `formal_input_status` 固定为 `blocked_review_only`。",
        "",
        f"- `data/serology/workbooks/search.xlsx` SHA-256：`{sha256(search)}`",
        f"- `data/serology/workbooks/data.xlsx` SHA-256：`{sha256(data)}`",
        f"- 队列行数：{len(rows)}；对齐状态：{dict(counts)}",
        f"- 全文状态：{dict(full)}",
        f"- 初筛状态：{dict(initial)}",
        "- 正式输入边界：需逐篇核验全文表格、检测分母和阳性整数；本队列不构成第3章后验或S7输入。",
        "",
        "## 对齐规则",
        "",
        "`CNKI-*`、`WF-*`、`VP-*` 和 `PM-*` 中的数字部分分别对应 `CNKI`、`Wanfang`、`Weipu` 和 `Pubmed` 工作表的记录号。`data_source_row_*` 与 `search_source_row` 均为含表头的 Excel 行号。",
        "",
        "## 审核边界",
        "",
        "题名、DOI、PMID、PMCID 与筛选状态仅用于定位全文和记录检索流程。任何正式建模前仍需获得可核验的检测分母、阳性整数、年龄定义和检测阈值，并保留独立来源登记。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", type=Path, default=DEFAULT_SEARCH)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--notes", type=Path, default=DEFAULT_NOTES)
    args = parser.parse_args()
    if not args.search.exists() or not args.data.exists():
        missing = [str(path) for path in (args.search, args.data) if not path.exists()]
        raise FileNotFoundError(", ".join(missing))
    data_index = load_data_index(args.data)
    search_index = load_search_index(args.search)
    rows = build_queue(data_index, search_index)
    write_csv(args.queue, rows)
    write_notes(args.notes, args.search, args.data, rows)
    print({"rows": len(rows), "matched": sum(row["alignment_status"] == "matched" for row in rows), "formal_input_status": "blocked_review_only"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
