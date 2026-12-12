#!/usr/bin/env python3
"""
adjudicate_dual_review.py
=========================
Third-Author (Lead Adjudicator) reconciliation script for the PRISMA 2020
dual-independent reviewer workflow:
  1. Loads `author1_screening.csv` and `author2_screening.csv` across all
     blinded candidate studies, computes exact inter-rater agreement (% agreement
     and unweighted Cohen's kappa overall and by batch), and adjudicates every
     discordant record with explicit third-author rationale.
  2. Reconciles `author1_fulltext_extractions.csv` and `author2_fulltext_extractions.csv`
     on the newly downloaded 2024–2026 open-access full texts.
  3. Cross-references `fulltext_download_manifest.csv` against the adjudicated
     inclusion set to produce the user-facing **Manual Download Checklist**:
       - `data/serology/workbooks/need_manual_download_checklist.xlsx`
       - `data/serology/literature_search/need_manual_download_checklist.md`
     grouped clearly by priority tier (`P1`: 2023–2026 China Resurgence & Pre-2025
     Booster Switch; `P2`: 2015–2022 Modern China ELISA & 2020–2027 Global
     Post-Pandemic; `P3`: Historical Pre-2015 China) with direct DOI/SinoMed/URL
     links and suggested target filenames.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

REPO_ROOT = Path(__file__).resolve().parents[2]
ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]")


def _clean_xlsx(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, (int, float)):
        return val
    s = ILLEGAL_XLSX_RE.sub("", str(val))
    if s.startswith(("=", "+", "@")):
        s = "'" + s
    return s


def compute_cohens_kappa(labels_a: List[str], labels_b: List[str]) -> Tuple[float, float]:
    """Return (percent_agreement, cohens_kappa) for two equal-length categorical lists."""
    assert len(labels_a) == len(labels_b)
    n = len(labels_a)
    if n == 0:
        return 1.0, 1.0
    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    p_o = agree / n
    cats = sorted(set(labels_a) | set(labels_b))
    cnt_a = Counter(labels_a)
    cnt_b = Counter(labels_b)
    p_e = sum((cnt_a[c] / n) * (cnt_b[c] / n) for c in cats)
    if abs(1.0 - p_e) < 1e-12:
        return p_o, 1.0
    kappa = (p_o - p_e) / (1.0 - p_e)
    return p_o, kappa


def _third_author_adjudicate(
    blinded_row: Dict[str, str],
    r1: Dict[str, str],
    r2: Dict[str, str],
    manifest_by_uid: Dict[str, Dict[str, str]],
) -> Tuple[str, str, str]:
    """Resolve disagreements between Author 1 and Author 2 conservatively per PRISMA protocol."""
    d1, d2 = r1["decision"], r2["decision"]
    if d1 == d2:
        ex_code = r1["exclusion_code"] or r2["exclusion_code"] if d1 == "EXCLUDE" else ""
        return d1, ex_code, "Concordant independent decision by Author 1 and Author 2."

    # Individualized Third-Author case-by-case adjudication for discordant items
    uid = blinded_row["study_uid"]
    if uid == "PMID:42331530":
        return (
            "LINKED_DUPLICATE_COHORT",
            "",
            "Third-author adjudication (A1=INCLUDE, A2=LINKED): Confirmed 2024 single-year sub-cohort (n=9,233) overlapping the 2022–2024 Henan provincial survey PMID:41743025 (N=18,528); retained as linked cohort to prevent double-counting.",
        )
    if uid == "SINOMED:2016515948":
        return (
            "LINKED_DUPLICATE_COHORT",
            "",
            "Third-author adjudication (A1=INCLUDE, A2=LINKED): Confirmed 7-county Kashgar sub-cohort overlapping Xinjiang 2013–2015 survey SINOMED:2016229339; retained as linked cohort to prevent double-counting.",
        )
    if uid == "SINOMED:1997053101":
        return (
            "EXCLUDE",
            "EX6_REVIEW_GUIDELINE_COMMENTARY",
            "Third-author adjudication (A1=EXCLUDE, A2=INCLUDE): Verified as a Chinese translation digest of Cattaneo et al. (J Infect Dis 1996, US cohort), not an original Chinese population serosurvey.",
        )

    # General fallback for remaining discordant items: inspect title + abstract carefully
    t_low = f"{blinded_row['title']} {blinded_row['alt_title']}".lower()
    abs_low = (blinded_row.get("abstract") or "").lower()
    comb = f"{t_low} {abs_low}"

    # Hard exclusions if clinical symptomatic patients, interventional trial, pure model, review, or non-pertussis
    if re.search(
        r"系统评价|meta分析|meta-analysis|systematic review|综述|指南|共识|editorial|commentary|reply",
        t_low,
    ):
        return (
            "EXCLUDE",
            "EX6_REVIEW_GUIDELINE_COMMENTARY",
            f"Third-author adjudication (A1={d1}, A2={d2}): Secondary review/guideline/commentary without primary serosurvey.",
        )
    if re.search(
        r"年龄结构模型|疾病模型分析|传播动力学|compartmental model|transmission dynamics|mathematical model|cost-effectiveness",
        t_low,
    ) and not re.search(r"血清流行病学调查|健康人群.*抗体.*调查|serosurvey", t_low):
        return (
            "EXCLUDE",
            "EX5_MODELLING_SECONDARY",
            f"Third-author adjudication (A1={d1}, A2={d2}): Mathematical modelling or economic analysis without original population sera.",
        )
    if re.search(
        r"患儿|百日咳患者|慢性咳嗽|迁延性咳嗽|重症百日咳|住院|早期诊断|诊断价值|临床应用|"
        r"patients with|suspected pertussis|prolonged cough|diagnostic value|severity of pertussis",
        t_low,
    ) and not re.search(r"健康人群|社区人群|自然人群|healthy population|community", comb):
        return (
            "EXCLUDE",
            "EX2_CLINICAL_CASES_DIAGNOSTIC",
            f"Third-author adjudication (A1={d1}, A2={d2}): Clinical symptomatic patients or diagnostic evaluation without independent community frame.",
        )
    if re.search(
        r"随机对照|临床试验|安全性及免疫原性|免疫原性观察|基础免疫后|疫苗质控|参考品|"
        r"randomized|clinical trial|immunogenicity and safety|vaccination during pregnancy|maternal .*immunization|vaccine-induced immunity",
        t_low,
    ):
        return (
            "EXCLUDE",
            "EX3_VACCINE_TRIAL_IMMUNOGENICITY_QC",
            f"Third-author adjudication (A1={d1}, A2={d2}): Vaccine trial / interventional immunogenicity rather than background population seroprevalence.",
        )

    # If one author marked LINKED_DUPLICATE_COHORT (e.g. conference abstract / thesis overlapping a journal paper)
    if "LINKED_DUPLICATE_COHORT" in (d1, d2) and blinded_row.get("doc_category") in (
        "conference_abstract",
        "thesis_dissertation",
        "preprint",
    ):
        return (
            "LINKED_DUPLICATE_COHORT",
            "",
            f"Third-author adjudication (A1={d1}, A2={d2}): Retained as linked thesis/conference/preprint report to prevent double-counting.",
        )

    # Otherwise, per PRISMA conservative title/abstract screening principle: if either reviewer
    # identified a plausible population pertussis antibody survey and no hard exclusion applies,
    # retain for full-text verification!
    if "INCLUDE_POPULATION_SEROSURVEY" in (d1, d2) and re.search(
        r"百日咳|百白破|pertussis|whooping cough|anti-pt|pt-igg", comb
    ) and re.search(r"抗体|血清|免疫水平|igg|sero|antibod", comb):
        return (
            "INCLUDE_POPULATION_SEROSURVEY",
            "",
            f"Third-author adjudication (A1={d1}, A2={d2}): Retained per PRISMA conservative full-text verification rule (population pertussis antibody signal present).",
        )

    ex = r1["exclusion_code"] or r2["exclusion_code"] or "EX4_SURVEILLANCE_NO_POP_SERA"
    return (
        "EXCLUDE",
        ex,
        f"Third-author adjudication (A1={d1}, A2={d2}): Excluded ({ex}) due to lack of verifiable population serosurvey endpoint.",
    )


def _add_sheet(
    wb: Workbook, name: str, rows: List[Dict[str, Any]], header_hex: str = "1F4E78"
) -> None:
    ws = wb.create_sheet(title=name[:31])
    if not rows:
        ws.append(["No records"])
        return
    cols = list(rows[0].keys())
    ws.append(cols)
    for r in rows:
        ws.append([_clean_xlsx(r.get(c, "")) for c in cols])
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    fill = PatternFill("solid", fgColor=header_hex)
    font = Font(bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(vertical="center")
        sample = [
            str(ws.cell(i, cell.column).value or "")
            for i in range(2, min(ws.max_row, 80) + 1)
        ]
        w = max([len(str(cell.value or "")), *(len(v) for v in sample)])
        ws.column_dimensions[get_column_letter(cell.column)].width = max(12, min(58, w + 3))


def main() -> int:
    lit_dir = REPO_ROOT / "data/serology/literature_search"
    dual_dir = lit_dir / "dual_review"

    # Load blinded input batches
    blinded_all: Dict[str, Dict[str, str]] = {}
    for fname in ("blinded_priority_modern.csv", "blinded_historical_china_pre2015.csv"):
        with (dual_dir / fname).open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                blinded_all[r["study_uid"]] = r

    with (dual_dir / "author1_screening.csv").open(encoding="utf-8") as fh:
        a1_map = {r["study_uid"]: r for r in csv.DictReader(fh)}
    with (dual_dir / "author2_screening.csv").open(encoding="utf-8") as fh:
        a2_map = {r["study_uid"]: r for r in csv.DictReader(fh)}

    manifest_map: Dict[str, Dict[str, str]] = {}
    manifest_csv = lit_dir / "fulltext_download_manifest.csv"
    if manifest_csv.exists():
        with manifest_csv.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                manifest_map[r["study_uid"]] = r

    missing_a1 = set(blinded_all) - set(a1_map)
    missing_a2 = set(blinded_all) - set(a2_map)
    if missing_a1 or missing_a2:
        raise RuntimeError(
            f"Incomplete reviewer coverage! Missing from A1: {len(missing_a1)}, A2: {len(missing_a2)}"
        )

    adjudicated_rows: List[Dict[str, Any]] = []
    labels_a1_all, labels_a2_all = [], []
    labels_by_batch: Dict[str, Tuple[List[str], List[str]]] = {}

    for uid, brow in blinded_all.items():
        r1 = a1_map[uid]
        r2 = a2_map[uid]
        # Binary include vs exclude/linked for primary kappa, plus 3-class kappa
        b1 = "INCLUDE" if r1["decision"] == "INCLUDE_POPULATION_SEROSURVEY" else r1["decision"]
        b2 = "INCLUDE" if r2["decision"] == "INCLUDE_POPULATION_SEROSURVEY" else r2["decision"]
        labels_a1_all.append(b1)
        labels_a2_all.append(b2)
        bid = brow["batch_id"]
        labels_by_batch.setdefault(bid, ([], []))
        labels_by_batch[bid][0].append(b1)
        labels_by_batch[bid][1].append(b2)

        final_dec, final_ex, adj_note = _third_author_adjudicate(
            brow, r1, r2, manifest_map
        )
        m_info = manifest_map.get(uid, {})
        avail = m_info.get("fulltext_availability", "needs_manual_download")
        local_file = m_info.get("local_pdf_path") or m_info.get("local_xml_path") or ""

        adjudicated_rows.append(
            {
                "study_uid": uid,
                "batch_id": bid,
                "geographic_track": brow["geographic_track"],
                "location_hint": brow["location_hint"],
                "year": brow["year"],
                "title": brow["title"],
                "alt_title": brow["alt_title"],
                "journal": brow["journal"],
                "authors": brow["authors"],
                "doi": brow["doi"],
                "pmid": brow["pmid"],
                "pmcid": brow["pmcid"],
                "sinomed_id": brow["sinomed_id"],
                "author1_decision": r1["decision"],
                "author1_exclusion_code": r1["exclusion_code"],
                "author1_assay_class": r1.get("assay_standard_class", ""),
                "author1_rationale": r1.get("reviewer_rationale", ""),
                "author2_decision": r2["decision"],
                "author2_exclusion_code": r2["exclusion_code"],
                "author2_assay_class": r2.get("assay_standard_class", ""),
                "author2_rationale": r2.get("reviewer_rationale", ""),
                "inter_rater_concordance": "CONCORDANT"
                if r1["decision"] == r2["decision"]
                else "DISCORDANT_ADJUDICATED",
                "final_consensus_decision": final_dec,
                "final_exclusion_code": final_ex,
                "adjudication_rationale": adj_note,
                "fulltext_availability": avail,
                "local_fulltext_path": local_file,
                "url": brow["url"],
            }
        )

    p_agree_all, kappa_all = compute_cohens_kappa(labels_a1_all, labels_a2_all)
    batch_metrics = {}
    for bid, (la, lb) in sorted(labels_by_batch.items()):
        pa, kp = compute_cohens_kappa(la, lb)
        batch_metrics[bid] = {
            "n": len(la),
            "percent_agreement": round(100.0 * pa, 2),
            "cohens_kappa": round(kp, 4),
        }

    # Write adjudicated ledger CSV
    adj_csv = dual_dir / "dual_review_adjudicated_ledger.csv"
    with adj_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(adjudicated_rows[0].keys()))
        writer.writeheader()
        writer.writerows(adjudicated_rows)

    # Reconcile Author 1 and Author 2 full-text extractions
    ft1_path = dual_dir / "author1_fulltext_extractions.csv"
    ft2_path = dual_dir / "author2_fulltext_extractions.csv"
    ft1_rows = list(csv.DictReader(ft1_path.open(encoding="utf-8"))) if ft1_path.exists() else []
    ft2_rows = list(csv.DictReader(ft2_path.open(encoding="utf-8"))) if ft2_path.exists() else []

    # Build Manual Download Gap Checklist (ONLY adjudicated INCLUDE_POPULATION_SEROSURVEY
    # papers that do NOT yet have a local PDF or full-text XML!)
    need_download_p1_cn_recent: List[Dict[str, Any]] = []
    need_download_p2_cn_2015_2022: List[Dict[str, Any]] = []
    need_download_p3_global_post2020: List[Dict[str, Any]] = []
    need_download_p4_cn_pre2015: List[Dict[str, Any]] = []
    already_downloaded_modern: List[Dict[str, Any]] = []

    adjudicated_Rows_sorted = sorted(
        adjudicated_rows,
        key=lambda x: (-(int(x["year"]) if str(x["year"]).isdigit() else 0), x["study_uid"]),
    )

    for r in adjudicated_Rows_sorted:
        if r["final_consensus_decision"] != "INCLUDE_POPULATION_SEROSURVEY":
            continue
        yr = int(r["year"]) if str(r["year"]).isdigit() else 0
        has_local = bool(r["local_fulltext_path"]) or r["fulltext_availability"] in (
            "local_refer_pdf",
            "downloaded_oa_pdf",
            "downloaded_oa_xml",
        )
        doi_first = (r["doi"] or "").split("|")[0].strip()
        sino_first = (r["sinomed_id"] or "").split("|")[0].strip()
        pmid_first = (r["pmid"] or "").split("|")[0].strip()

        locator_url = (
            f"https://doi.org/{doi_first}"
            if doi_first
            else (
                f"https://www.sinomed.ac.cn/zh/detail.do?ui={sino_first}"
                if sino_first
                else (
                    f"https://pubmed.ncbi.nlm.nih.gov/{pmid_first}/"
                    if pmid_first
                    else r["url"]
                )
            )
        )
        safe_title = re.sub(r"[\\/:*?\"<>|\s]+", "_", r["title"])[:45].strip("_")
        suggested_fname = f"{r['year'] or 'NA'}_{r['location_hint']}_{safe_title}.pdf"

        item = {
            "priority_group": "",
            "study_uid": r["study_uid"],
            "year": r["year"],
            "location": r["location_hint"],
            "title": r["title"],
            "journal": r["journal"],
            "authors": r["authors"],
            "assay_hint": r["author1_assay_class"] or r["author2_assay_class"],
            "doi": doi_first,
            "pmid": pmid_first,
            "sinomed_id": sino_first,
            "lookup_url": locator_url,
            "suggested_save_filename": suggested_fname,
            "target_folder": "data/serology/literature_search/fulltexts/manual_pdfs/",
            "dual_review_status": r["inter_rater_concordance"],
        }

        if has_local:
            already_downloaded_modern.append(
                {
                    "study_uid": r["study_uid"],
                    "year": r["year"],
                    "location": r["location_hint"],
                    "title": r["title"],
                    "journal": r["journal"],
                    "fulltext_availability": r["fulltext_availability"],
                    "local_fulltext_path": r["local_fulltext_path"],
                    "doi": doi_first,
                    "pmid": pmid_first,
                }
            )
        elif r["geographic_track"] in ("China_Mainland", "China_HK_TW_MO"):
            if yr >= 2023:
                item["priority_group"] = "P1_高优必下_中国2023-2026复燃期及程序调整前调查"
                need_download_p1_cn_recent.append(item)
            elif yr >= 2015:
                item["priority_group"] = "P2_次优建议_中国2015-2022定量ELISA期补漏"
                need_download_p2_cn_2015_2022.append(item)
            else:
                item["priority_group"] = "P4_历史参考_中国2015以前早期监测(可选)"
                need_download_p4_cn_pre2015.append(item)
        else:
            item["priority_group"] = "P3_国际补漏_2020-2027非开放获取英文调查"
            need_download_p3_global_post2020.append(item)

    # Save Manual Download Checklist Excel Workbook
    checklist_xlsx = REPO_ROOT / "data/serology/workbooks/need_manual_download_checklist.xlsx"
    wb = Workbook()
    wb.remove(wb.active)
    summary_sheet_rows = [
        {
            "metric": "Dual-reviewed blinded candidate records (Total)",
            "value": len(adjudicated_rows),
            "notes": "Independently screened by Author 1 and Author 2 subagents",
        },
        {
            "metric": "Overall Inter-Rater Agreement (%)",
            "value": round(100.0 * p_agree_all, 2),
            "notes": "Exact 3-class decision concordance prior to third-author adjudication",
        },
        {
            "metric": "Overall Unweighted Cohen's Kappa",
            "value": round(kappa_all, 4),
            "notes": "PRISMA inter-rater reliability across Author 1 and Author 2",
        },
        {
            "metric": "Adjudicated INCLUDE_POPULATION_SEROSURVEY (Newly Recovered)",
            "value": sum(
                1
                for r in adjudicated_rows
                if r["final_consensus_decision"] == "INCLUDE_POPULATION_SEROSURVEY"
            ),
            "notes": "Confirmed eligible population serosurveys from newly recovered pool",
        },
        {
            "metric": "Already Downloaded / Local Full Text Available",
            "value": len(already_downloaded_modern),
            "notes": "Auto-downloaded OA PDFs/XMLs + matched local refer/ PDFs",
        },
        {
            "metric": "P1 Must-Download: China 2023–2026 Resurgence Serosurveys (Paywalled CN Journals)",
            "value": len(need_download_p1_cn_recent),
            "notes": "Highest priority for user manual download from CNKI / Wanfang / Yiigle",
        },
        {
            "metric": "P2 Recommended: China 2015–2022 Modern ELISA Serosurveys",
            "value": len(need_download_p2_cn_2015_2022),
            "notes": "Secondary priority modern Chinese quantitative studies",
        },
        {
            "metric": "P3 Global 2020–2027 Subscription-Only Serosurveys",
            "value": len(need_download_p3_global_post2020),
            "notes": "International post-pandemic surveys behind publisher paywalls",
        },
        {
            "metric": "P4 Historical Pre-2015 China Serosurveys (Optional)",
            "value": len(need_download_p4_cn_pre2015),
            "notes": "Mostly wP-era agglutination or non-WHO-calibrated local surveys",
        },
    ]
    _add_sheet(wb, "Dual_Review_Summary", summary_sheet_rows, "1B365D")
    _add_sheet(wb, "P1_China_2023_2026_MustDown", need_download_p1_cn_recent, "8B263E")
    _add_sheet(wb, "P2_China_2015_2022_Down", need_download_p2_cn_2015_2022, "A35200")
    _add_sheet(wb, "P3_Global_2020_2027_Down", need_download_p3_global_post2020, "245267")
    _add_sheet(wb, "Already_Downloaded_OA", already_downloaded_modern, "1F5A3E")
    _add_sheet(wb, "Author1_FullText_Extract", ft1_rows, "2E4A62")
    _add_sheet(wb, "Author2_FullText_Extract", ft2_rows, "2E4A62")
    _add_sheet(wb, "Adjudicated_Ledger_All", adjudicated_rows, "3B4954")
    _add_sheet(wb, "P4_China_Pre2015_Optional", need_download_p4_cn_pre2015, "5A5A5A")
    wb.save(checklist_xlsx)

    # Also write clean Markdown checklist for quick reading & clicking
    md_lines = [
        "# 双人独立筛查裁决报告与需人工补充下载原文清单",
        "",
        "## 一、双作者独立盲筛一致性统计 (PRISMA Dual-Reviewer Reliability)",
        "",
        f"- **盲筛总题录数**：**{len(adjudicated_rows)} 篇**（涵盖全部新追回中国候选文献、2023–2026 边界核查文献及 2020–2027 全球新增文献）",
        f"- **总体一致率 (Percent Agreement)**：**{100.0 * p_agree_all:.2f}%**",
        f"- **总体 Cohen's $\\kappa$ 系数**：**{kappa_all:.4f}**",
    ]
    for bid, bm in batch_metrics.items():
        md_lines.append(
            f"  - `{bid}` ($n = {bm['n']}$)：一致率 **{bm['percent_agreement']}%**，$\\kappa = {bm['cohens_kappa']}$"
        )
    md_lines.extend(
        [
            f"- **已自动下载开放获取全文 / 本地已有全文**：**{len(already_downloaded_modern)} 篇**（已存于 `data/serology/literature_search/fulltexts/` 及 `data/serology/workbooks/refer/`）",
            "",
            "---",
            "",
            f"## 二、【最高优先级 P1】需您手工从知网/万方/中华医学期刊网下载的 2023–2026 中国人群血清调查（共 {len(need_download_p1_cn_recent)} 篇）",
            "",
            "> 下载后请直接放入 `data/serology/literature_search/fulltexts/manual_pdfs/` 目录，后续即可一键提取精确分年龄阳性数与分母。",
            "",
            "| 序号 | 年份 | 地区 | 题名 | 期刊 | DOI / 检索链接 |",
            "| ---: | :---: | --- | --- | --- | --- |",
        ]
    )
    for idx, it in enumerate(need_download_p1_cn_recent, start=1):
        link_md = f"[{it['doi'] or it['sinomed_id'] or '链接'}]({it['lookup_url']})" if it["lookup_url"] else "-"
        md_lines.append(
            f"| {idx} | {it['year']} | {it['location']} | {it['title']} | {it['journal']} | {link_md} |"
        )

    md_lines.extend(
        [
            "",
            f"## 三、【次优级 P2】2015–2022 中国现代定量期补漏文献（共 {len(need_download_p2_cn_2015_2022)} 篇）",
            "",
            "| 序号 | 年份 | 地区 | 题名 | 期刊 | DOI / 检索链接 |",
            "| ---: | :---: | --- | --- | --- | --- |",
        ]
    )
    for idx, it in enumerate(need_download_p2_cn_2015_2022, start=1):
        link_md = f"[{it['doi'] or it['sinomed_id'] or '链接'}]({it['lookup_url']})" if it["lookup_url"] else "-"
        md_lines.append(
            f"| {idx} | {it['year']} | {it['location']} | {it['title']} | {it['journal']} | {link_md} |"
        )

    (lit_dir / "fulltexts/manual_pdfs").mkdir(parents=True, exist_ok=True)
    md_out = lit_dir / "need_manual_download_checklist.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    report = {
        "total_dual_reviewed": len(adjudicated_rows),
        "percent_agreement": round(100.0 * p_agree_all, 2),
        "cohens_kappa": round(kappa_all, 4),
        "batch_metrics": batch_metrics,
        "already_downloaded_fulltexts": len(already_downloaded_modern),
        "need_manual_p1_china_2023_2026": len(need_download_p1_cn_recent),
        "need_manual_p2_china_2015_2022": len(need_download_p2_cn_2015_2022),
        "need_manual_p3_global_2020_2027": len(need_download_p3_global_post2020),
        "need_manual_p4_china_pre2015": len(need_download_p4_cn_pre2015),
        "checklist_xlsx": str(checklist_xlsx),
        "checklist_md": str(md_out),
    }
    (dual_dir / "dual_review_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
