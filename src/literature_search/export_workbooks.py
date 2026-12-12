#!/usr/bin/env python3
"""
export_workbooks.py
===================
Builds formatted Excel workbooks and version-controlled CSV/Markdown PRISMA
reports from the deduplicated and screened bilingual literature catalog:
  1. `data/serology/workbooks/search_updated.xlsx` (sits alongside legacy
     `search.xlsx` without mutating legacy CNKI-*/WF-*/VP-*/PM-* row indices)
  2. `data/serology/literature_search/prisma_flow_summary.csv`
  3. `data/serology/literature_search/master_deduplicated_ledger.csv`
  4. `data/serology/literature_search/recovered_missed_china_studies.csv`
  5. `data/serology/literature_search/recovered_missed_global_studies.csv`
  6. `data/serology/literature_search/search_strategies_bilingual.md`
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .queries import MANUAL_PORTAL_STRATEGIES

ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]")


def _clean_xlsx_val(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, (int, float)):
        return val
    s = ILLEGAL_XLSX_RE.sub("", str(val))
    # Guard against accidental Excel formula injection on titles starting with =/+/-
    if s.startswith(("=", "+", "@")):
        s = "'" + s
    return s


def write_csv(path: Path, rows: List[Dict[str, Any]], fields: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fields:
        path.write_text("", encoding="utf-8")
        return
    cols = fields or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


from typing import Optional  # noqa: E402


def build_prisma_flow_rows(
    raw_records: List[Dict[str, str]],
    run_logs: List[Dict[str, Any]],
    ledger: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    flow: List[Dict[str, Any]] = []

    # Stage 1: Raw database & export retrieval
    by_db = Counter(r["source_db"] for r in raw_records)
    for db_name, cnt in sorted(by_db.items()):
        flow.append(
            {
                "stage": "1_identification_raw_records",
                "track": "Chinese_Sources"
                if any(
                    k in db_name
                    for k in ("SinoMed", "Wanfang", "CNKI", "VIP", "NSTL", "CMA")
                )
                else "English_or_Multilingual_Sources",
                "category": db_name,
                "count": cnt,
                "notes": "Raw records retrieved/imported prior to cross-database deduplication",
            }
        )
    flow.append(
        {
            "stage": "1_identification_total",
            "track": "All_Bilingual",
            "category": "total_raw_records_combined",
            "count": len(raw_records),
            "notes": f"Across {len(run_logs)} search queries and imported workbooks",
        }
    )

    # Stage 2: Deduplication
    flow.append(
        {
            "stage": "2_deduplication",
            "track": "All_Bilingual",
            "category": "duplicates_removed",
            "count": len(raw_records) - len(ledger),
            "notes": "Merged by PMID, PMCID, DOI, SinoMed UI, and normalized bilingual title/cohort keys",
        }
    )
    flow.append(
        {
            "stage": "2_deduplication",
            "track": "All_Bilingual",
            "category": "unique_studies_screened",
            "count": len(ledger),
            "notes": "Unique deduplicated study clusters entering PRISMA screening",
        }
    )

    # Stage 3: Screening outcomes by geographic track
    for gtrack in ("China_Mainland", "China_HK_TW_MO", "Global_NonChina"):
        sub = [r for r in ledger if r["geographic_track"] == gtrack]
        by_dec = Counter(r["prisma_decision"] for r in sub)
        for dec, cnt in sorted(by_dec.items()):
            flow.append(
                {
                    "stage": "3_screening_decisions_by_geography",
                    "track": gtrack,
                    "category": dec,
                    "count": cnt,
                    "notes": "PRISMA eligibility status",
                }
            )

    # Stage 4: Exclusion reasons breakdown
    excl = [r for r in ledger if r["prisma_decision"] == "exclude"]
    for code, cnt in sorted(Counter(r["exclusion_code"] for r in excl).items()):
        flow.append(
            {
                "stage": "4_exclusion_reasons",
                "track": "All_Bilingual",
                "category": code or "EX_UNSPECIFIED",
                "count": cnt,
                "notes": "Standardized PRISMA exclusion code",
            }
        )

    # Stage 5: Gap recovery vs legacy search.xlsx
    cn_eligible = [
        r
        for r in ledger
        if r["geographic_track"] == "China_Mainland"
        and r["prisma_decision"]
        in ("include_population_serosurvey", "include_candidate_fulltext_needed")
    ]
    for gap_cat, cnt in sorted(Counter(
        "already_in_search.xlsx"
        if r["in_old_search_xlsx"] == "yes"
        else r["gap_vs_search_xlsx"]
        for r in cn_eligible
    ).items()):
        flow.append(
            {
                "stage": "5_recovery_audit_china_vs_search_xlsx",
                "track": "China_Mainland",
                "category": gap_cat,
                "count": cnt,
                "notes": "Comparison of eligible/candidate Mainland China serosurveys against legacy search.xlsx",
            }
        )

    gl_eligible = [
        r
        for r in ledger
        if r["geographic_track"] == "Global_NonChina"
        and r["prisma_decision"]
        in ("include_population_serosurvey", "include_candidate_fulltext_needed")
    ]
    flow.append(
        {
            "stage": "5_recovery_audit_global_vs_search_xlsx",
            "track": "Global_NonChina",
            "category": "newly_recovered_global_serosurveys",
            "count": sum(1 for r in gl_eligible if r["in_old_search_xlsx"] == "no"),
            "notes": "Legacy search.xlsx contained 0 non-China global serosurveys",
        }
    )

    return flow


def _populate_sheet(
    wb: Workbook,
    title: str,
    rows: List[Dict[str, Any]],
    columns: Optional[List[str]] = None,
    header_hex: str = "1F4E78",
) -> None:
    ws = wb.create_sheet(title=title[:31])
    if not rows and not columns:
        ws.append(["No records"])
        return
    cols = columns or list(rows[0].keys())
    ws.append(cols)
    for r in rows:
        ws.append([_clean_xlsx_val(r.get(c, "")) for c in cols])

    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    header_fill = PatternFill("solid", fgColor=header_hex)
    header_font = Font(bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(vertical="center", wrap_text=False)
        sample_vals = [
            str(ws.cell(r_i, cell.column).value or "")
            for r_i in range(2, min(ws.max_row, 100) + 1)
        ]
        max_len = max([len(str(cell.value or "")), *(len(v) for v in sample_vals)])
        ws.column_dimensions[get_column_letter(cell.column)].width = max(
            12, min(58, max_len + 3)
        )


def write_strategy_markdown(out_md: Path, run_logs: List[Dict[str, Any]]) -> None:
    lines = [
        "# 百日咳人群血清流行病学双语系统检索策略与补检说明 (Bilingual Literature Search Protocol)",
        "",
        "本检索流水线用于全面补齐原 `data/serology/workbooks/search.xlsx` 在检索时间（原表截至 2024 年 10–11 月）、中文检索词（补充「人群」「自然人群」「全人群」「居民」「儿童」「学生」「产妇」「脐带血」「母传/胎传抗体」「百白破」等）以及英文国际数据库（PubMed、Europe PMC、OpenAlex 中英文、Crossref）上的缺漏。",
        "",
        "## 一、各数据库标准检索式与导入说明",
        "",
    ]
    for idx, st in enumerate(MANUAL_PORTAL_STRATEGIES, start=1):
        lines.extend(
            [
                f"### {idx}. {st['database']} ({st['language']} · {st['scope']})",
                "",
                "```text",
                st["query"],
                "```",
                "",
                f"- **执行/导入方式**：{st['export_instruction']}",
                "",
            ]
        )

    if run_logs:
        lines.extend(
            [
                "## 二、本次检索执行日志汇总",
                "",
                "| 数据库 | Query ID | 命中数 (Stated) | 实际拉取/解析条数 | 页数 | 状态 |",
                "| --- | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for lg in run_logs:
            lines.append(
                f"| {lg.get('database','')} | `{lg.get('query_id','')}` | {lg.get('stated_hits',0)} | "
                f"{lg.get('retrieved_records',0)} | {lg.get('pages',0)} | `{lg.get('status','')}` |"
            )
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def export_all_outputs(
    raw_records: List[Dict[str, str]],
    run_logs: List[Dict[str, Any]],
    ledger: List[Dict[str, Any]],
    out_dir: Path,
    updated_xlsx_path: Path,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prisma_flow = build_prisma_flow_rows(raw_records, run_logs, ledger)

    # Subset views
    recovered_china = [
        r
        for r in ledger
        if r["geographic_track"] == "China_Mainland"
        and r["in_old_search_xlsx"] == "no"
        and r["prisma_decision"]
        in ("include_population_serosurvey", "include_candidate_fulltext_needed")
    ]
    china_all_eligible = [
        r
        for r in ledger
        if r["geographic_track"] in ("China_Mainland", "China_HK_TW_MO")
        and r["prisma_decision"]
        in (
            "include_population_serosurvey",
            "include_candidate_fulltext_needed",
            "include_hk_tw_mo_separate",
        )
    ]
    global_all_eligible = [
        r
        for r in ledger
        if r["geographic_track"] == "Global_NonChina"
        and r["prisma_decision"]
        in ("include_population_serosurvey", "include_candidate_fulltext_needed")
    ]

    raw_zh = [
        r
        for r in raw_records
        if not r["source_db"].startswith("Legacy_")
        and (
            r["source_db"]
            in (
                "SinoMed",
                "Wanfang_Export",
                "CNKI_Export",
                "VIP_Export",
                "CMA_Journal_TOC",
            )
            or (
                r["source_db"] in ("PubScholar", "PubScholar_Export")
                and r.get("language_raw", "zh") == "zh"
            )
            or r["query_id"].startswith(("OA4_", "OA5_", "CR1_", "CR2_", "CR3_"))
        )
    ]
    raw_en = [
        r
        for r in raw_records
        if not r["source_db"].startswith("Legacy_")
        and (
            (
                r["source_db"] in ("PubMed", "Europe PMC", "OpenAlex", "Crossref")
                and not r["query_id"].startswith(("OA4_", "OA5_", "CR1_", "CR2_", "CR3_"))
            )
            or (
                r["source_db"] in ("PubScholar", "PubScholar_Export")
                and r.get("language_raw", "") != "zh"
            )
        )
    ]

    # Write CSVs for reproducible git auditing
    write_csv(out_dir / "prisma_flow_summary.csv", prisma_flow)
    write_csv(out_dir / "search_runs_log.csv", run_logs)
    write_csv(out_dir / "master_deduplicated_ledger.csv", ledger)
    write_csv(out_dir / "recovered_missed_china_studies.csv", recovered_china)
    write_csv(out_dir / "china_eligible_serosurveys_all.csv", china_all_eligible)
    write_csv(out_dir / "global_eligible_serosurveys_all.csv", global_all_eligible)
    write_strategy_markdown(out_dir / "search_strategies_bilingual.md", run_logs)

    # Build formatted multi-sheet Excel workbook `search_updated.xlsx`
    summary_cols = [
        "study_uid",
        "prisma_decision",
        "gap_vs_search_xlsx",
        "in_denovo_20261125",
        "year",
        "location_hint",
        "title",
        "alt_title",
        "journal",
        "authors",
        "sampling_frame",
        "assay_antigen_hint",
        "cutoff_unit_hint",
        "sampling_period_hint",
        "doi",
        "pmid",
        "sinomed_id",
        "legacy_search_xlsx_ids",
        "in_nc_14_fulltext_calibration",
        "databases_found",
        "doc_category",
        "screening_reason",
        "url",
        "abstract",
    ]

    wb = Workbook()
    wb.remove(wb.active)

    _populate_sheet(wb, "PRISMA_Summary", prisma_flow, header_hex="1B365D")
    _populate_sheet(
        wb,
        "Recovered_Missed_China",
        recovered_china,
        columns=summary_cols,
        header_hex="8B263E",
    )
    _populate_sheet(
        wb,
        "China_Serosurveys_All",
        china_all_eligible,
        columns=summary_cols,
        header_hex="1F5A3E",
    )
    _populate_sheet(
        wb,
        "Global_Serosurveys_All",
        global_all_eligible,
        columns=summary_cols,
        header_hex="245267",
    )
    _populate_sheet(wb, "Master_Deduplicated_Ledger", ledger, header_hex="3B4954")
    _populate_sheet(wb, "Search_Runs_Log", run_logs, header_hex="4A4A4A")
    _populate_sheet(
        wb,
        "Search_Strategies",
        MANUAL_PORTAL_STRATEGIES,
        header_hex="4A4A4A",
    )
    _populate_sheet(wb, "Raw_Chinese_Hits", raw_zh, header_hex="5C4033")
    _populate_sheet(wb, "Raw_English_Hits", raw_en, header_hex="2E4A62")

    updated_xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(updated_xlsx_path)

    return {
        "raw_total": len(raw_records),
        "deduplicated_total": len(ledger),
        "china_all_eligible": len(china_all_eligible),
        "recovered_missed_china": len(recovered_china),
        "recovered_2025_2026_china": sum(
            1
            for r in recovered_china
            if r["gap_vs_search_xlsx"].startswith("NEWLY_RECOVERED_2025_2026")
        ),
        "global_all_eligible": len(global_all_eligible),
        "updated_xlsx": str(updated_xlsx_path),
    }
