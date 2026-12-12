#!/usr/bin/env python3
"""Build a conservative, thesis-side review queue for upstream serology rows.

The upstream workbook is an author-maintained extraction and currently has no
accepted rows.  This script reads only the upstream *aggregate* extraction and
emits study-level audit metadata.  It intentionally omits tested counts,
positive rates, assay text, and derived positive counts from the output.  The
queue is therefore useful for locating the publication and checking its
metadata, but it cannot be used as a model input.

The publication mappings below record the currently verified source scope.
A match does not promote a row: exact positive counts in the source do not
establish the PT-IgG analyte, canonical age mapping, or model eligibility.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Iterable


ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
DEFAULT_INPUT = ROOT / "data/tables/ch4_user_serology_observations.csv"
DEFAULT_OUTPUT = ROOT / "docs/audit_notes/ch4_serology_review_queue_20261025.csv"

# These links are public metadata records.  They do not imply that the
# corresponding workbook row contains a model-ready exact numerator.
PUBLIC_MATCHES = {
    "CNKI-1": {
        "publication_status": "metadata_verified",
        "publication_title": "2014－2023年重庆市沙坪坝区百日咳流行特征及1~<5岁人群抗体水平监测研究",
        "publication_url": "https://www.jbjc.org/article/doi/10.3784/jbjc.202405280308",
        "doi_or_pmid": "10.3784/jbjc.202405280308",
        "metadata_match": "location, 2022 sampling window, age range and published rates are consistent",
        "analyte_status": "needs_fulltext_verification",
        "next_action": "核对全文表格的逐年龄阳性整数；确认工作簿两段1岁年龄带的合并规则和PT-IgG字段",
    },
    "CNKI-2": {
        "publication_status": "metadata_verified",
        "publication_title": "2021—2022年安阳市1～79岁健康人群百日咳、白喉和破伤风抗体水平分析",
        "publication_url": "https://www.syyfyx.com/CN/PDF/10.3969/j.issn.1006-3110.2024.10.012",
        "doi_or_pmid": "10.3969/j.issn.1006-3110.2024.10.012",
        "metadata_match": "Full text Table 2 confirms all eight age denominators, exact positives and rates; Methods 1.3 confirms pertussis IgG >=20 IU/mL; antigen identity remains unresolved",
        "analyte_status": "pertussis_IgG_fulltext_antigen_unresolved",
        "next_action": "原文表2八个年龄层整数与≥20 IU/mL阈值已核；须确认试剂抗原组成后才能判断能否作为anti-PT-IgG输入，原工作簿不在本仓库改写",
    },
    "CNKI-3": {
        "publication_status": "metadata_verified",
        "publication_title": "河南省百日咳血清流行病学研究及感染率评估",
        "publication_url": "https://www.sinomed.ac.cn/article.do?ui=2024407213",
        "doi_or_pmid": "Sinomed UI 2024407213",
        "metadata_match": "Henan, 2022–2023 cross-sectional PT-IgG study and 20/40/100 IU/mL thresholds are consistent",
        "analyte_status": "PT-IgG_confirmed_in_public_abstract",
        "next_action": "取得正文表格或作者确认的逐年龄阳性整数；当前工作簿阳性数均为比例反推",
    },
    "PM-1": {
        "publication_status": "metadata_verified",
        "publication_title": "Seroepidemiology of pertussis immunity in five provinces of China: A population-based, cross-sectional study",
        "publication_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11572084/",
        "doi_or_pmid": "10.1080/21645515.2024.2417532; PMID 39544177",
        "metadata_match": "five provinces, 2017–2018 window and total N=6060 are consistent",
        "analyte_status": "PT-IgG_confirmed_in_public_fulltext",
        "next_action": "仅可复用公开聚合结果；若用于S7，需逐年龄、逐阈值整数阳性数及样本嵌套键",
    },
    "PM-8": {
        "publication_status": "metadata_verified",
        "publication_title": "The seroepidemiology of immunoglobulin G antibodies against pertussis toxin and filamentous hemagglutinin in the east of China during the COVID-19 pandemic",
        "publication_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10962620/",
        "doi_or_pmid": "10.1080/21645515.2024.2331438; PMID 38517269",
        "metadata_match": "Jiangsu, June 2019–December 2022 window and total N=1909 are consistent",
        "analyte_status": "PT-IgG_confirmed_in_public_fulltext",
        "next_action": "公开全文给出部分阈值计数，但缺少可直接对应工作簿全部年龄层的20 IU/mL阳性整数；需逐表核对",
    },
}


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _reason_counter(rows: Iterable[dict[str, str]]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for row in rows:
        for reason in _text(row.get("review_reason")).split(";"):
            if reason:
                counter[reason] += 1
    return counter


def build_queue(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Summarise one queue row per study without copying measurement values."""

    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        study_id = _text(row.get("study_id")) or "unresolved"
        grouped.setdefault(study_id, []).append(row)

    queue: list[dict[str, str]] = []
    for study_id in sorted(grouped):
        study_rows = grouped[study_id]
        match = PUBLIC_MATCHES.get(study_id, {})
        reasons = _reason_counter(study_rows)
        threshold_values = sorted(
            {_text(row.get("threshold_iu_ml")) for row in study_rows if _text(row.get("threshold_iu_ml"))},
            key=lambda value: float(value),
        )
        analytes = sorted({_text(row.get("analyte")) for row in study_rows if _text(row.get("analyte"))})
        locations = sorted({_text(row.get("location_raw")) for row in study_rows if _text(row.get("location_raw"))})
        provinces = sorted({_text(row.get("province")) for row in study_rows if _text(row.get("province"))})
        dates_start = sorted({_text(row.get("sample_start_date")) for row in study_rows if _text(row.get("sample_start_date"))})
        dates_end = sorted({_text(row.get("sample_end_date")) for row in study_rows if _text(row.get("sample_end_date"))})
        canonical_age_rows = sum(_text(row.get("age_id")) not in {"", "unresolved"} for row in study_rows)
        confirmed_pt_igg_rows = sum(_text(row.get("analyte")) == "PT-IgG" for row in study_rows)
        positive_derived_rows = sum(_text(row.get("positive_is_derived")).lower() == "true" for row in study_rows)
        exact_positive_rows = sum(
            bool(_text(row.get("positive")))
            and _text(row.get("positive_is_derived")).lower() == "false"
            for row in study_rows
        )
        complete_date_rows = sum(
            bool(_text(row.get("sample_start_date"))) and bool(_text(row.get("sample_end_date")))
            for row in study_rows
        )
        complete_tested_rows = sum(bool(_text(row.get("tested"))) for row in study_rows)
        if study_id in PUBLIC_MATCHES:
            priority = "high"
            publication_status = match["publication_status"]
            title = match["publication_title"]
            url = match["publication_url"]
            doi = match["doi_or_pmid"]
            metadata_match = match["metadata_match"]
            analyte_status = match["analyte_status"]
            next_action = match["next_action"]
        else:
            priority = "standard"
            publication_status = "unmapped_identifier"
            title = ""
            url = ""
            doi = ""
            metadata_match = "no public publication mapping recorded in this pass"
            analyte_status = "not_verified"
            next_action = "根据ID、地区、采样时间和方法检索原文；不得用阳性率反推数提升为正式输入"
        queue.append(
            {
                "study_id": study_id,
                "review_priority": priority,
                "source_row_count": str(len(study_rows)),
                "canonical_age_rows": str(canonical_age_rows),
                "confirmed_pt_igg_rows": str(confirmed_pt_igg_rows),
                "complete_date_rows": str(complete_date_rows),
                "complete_tested_rows": str(complete_tested_rows),
                "exact_positive_rows": str(exact_positive_rows),
                "positive_derived_rows": str(positive_derived_rows),
                "location_labels": " | ".join(locations),
                "province_labels": " | ".join(provinces),
                "sample_start_dates": " | ".join(dates_start),
                "sample_end_dates": " | ".join(dates_end),
                "threshold_values_iu_ml": " | ".join(threshold_values),
                "normalised_analytes": " | ".join(analytes),
                "dominant_review_reasons": " | ".join(
                    f"{reason}:{count}" for reason, count in reasons.most_common()
                ),
                "publication_status": publication_status,
                "publication_title": title,
                "publication_url": url,
                "doi_or_pmid": doi,
                "metadata_match": metadata_match,
                "analyte_status": analyte_status,
                "exact_count_status": (
                    "source_exact_counts_verified_extraction_derived"
                    if study_id == "CNKI-2" and exact_positive_rows == 0
                    else "missing_exact_positive_count" if exact_positive_rows == 0
                    else "review_required"
                ),
                "model_input_status": "blocked_review_only",
                "next_action": next_action,
            }
        )
    return queue


QUEUE_COLUMNS = [
    "study_id", "review_priority", "source_row_count", "canonical_age_rows",
    "confirmed_pt_igg_rows", "complete_date_rows", "complete_tested_rows",
    "exact_positive_rows", "positive_derived_rows", "location_labels",
    "province_labels", "sample_start_dates", "sample_end_dates",
    "threshold_values_iu_ml", "normalised_analytes", "dominant_review_reasons",
    "publication_status", "publication_title", "publication_url", "doi_or_pmid",
    "metadata_match", "analyte_status", "exact_count_status", "model_input_status",
    "next_action",
]


def write_queue(queue: Iterable[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUEUE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(queue)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    queue = build_queue(read_rows(args.input))
    write_queue(queue, args.output)
    print(f"wrote {len(queue)} study-level review rows to {args.output}")
    print("model_input_status=blocked_review_only for every row")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
