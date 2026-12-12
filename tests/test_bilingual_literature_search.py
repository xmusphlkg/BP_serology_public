#!/usr/bin/env python3
"""Unit and integrity tests for the bilingual literature search & PRISMA screening pipeline."""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

from openpyxl import load_workbook

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestBilingualLiteratureSearch(unittest.TestCase):
    def test_legacy_search_xlsx_preserved(self) -> None:
        legacy = REPO_ROOT / "data/serology/workbooks/search.xlsx"
        legacy_data = REPO_ROOT / "data/serology/workbooks/data.xlsx"
        self.assertTrue(legacy.is_file(), "Legacy search.xlsx must remain intact")
        self.assertTrue(legacy_data.is_file(), "Legacy data.xlsx must remain intact")
        wb = load_workbook(legacy, read_only=True, data_only=True)
        try:
            self.assertEqual(
                wb.sheetnames, ["CNKI", "Wanfang", "Weipu", "NSTL", "Pubmed"]
            )
        finally:
            wb.close()

    def test_dual_author_prisma_screening_and_fulltext_reconciliation(self) -> None:
        dual_dir = REPO_ROOT / "data/serology/literature_search/dual_review"
        lit_dir = REPO_ROOT / "data/serology/literature_search"
        recon_json = dual_dir / "dual_extraction_reconciliation_report.json"
        if not recon_json.is_file():
            self.skipTest("dual_extraction_reconciliation_report.json not yet generated")

        # 1. Dual-author PRISMA screening agreement check
        screen_summary = json.loads((dual_dir / "dual_review_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(screen_summary["total_dual_reviewed"], 324)
        self.assertGreaterEqual(screen_summary["percent_agreement"], 98.0)
        self.assertGreaterEqual(screen_summary["cohens_kappa"], 0.95)

        # 2. Dual-author full-text extraction Zero-Mock & 74-study coverage check
        rep = json.loads(recon_json.read_text(encoding="utf-8"))
        self.assertEqual(rep["n_fulltext_studies_dual_extracted"], 74)
        self.assertGreaterEqual(rep["study_level_who_eligibility_agreement_pct"], 98.0)
        self.assertGreaterEqual(rep["study_level_who_eligibility_cohens_kappa"], 0.95)
        self.assertEqual(rep["modern_included_total"], 76)
        self.assertEqual(rep["modern_obtained_or_curated"], 73)
        self.assertEqual(
            sorted(rep["modern_unobtained_uids"]),
            ["SERO-2475", "SERO-2835", "SERO-2842"],
        )
        self.assertGreaterEqual(rep["newly_unlocked_who_primary_cohorts_count"], 11)

        for fname in (
            "author1_all_fulltext_extractions.csv",
            "author2_all_fulltext_extractions.csv",
            "consensus_all_fulltext_extractions.csv",
        ):
            with (dual_dir / fname).open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            uids = {r["study_uid"] for r in rows}
            self.assertEqual(len(uids), 74, f"Expected 74 distinct studies in {fname}")
            for r in rows:
                k = r["k_positive"].strip()
                self.assertTrue(
                    k == "" or k.isdigit(),
                    f"Zero-Mock violation in {fname} ({r['study_uid']}): k_positive={k!r}",
                )

        # 3. PRISMA unobtained audit & dual-review workbook integrity
        self.assertTrue((lit_dir / "unobtained_fulltexts_prisma_audit.csv").is_file())
        self.assertTrue((lit_dir / "unobtained_fulltexts_prisma_audit.md").is_file())
        dual_wb_path = REPO_ROOT / "data/serology/workbooks/dual_review_and_fulltext_extractions.xlsx"
        self.assertTrue(dual_wb_path.is_file())
        wb = load_workbook(dual_wb_path, read_only=True, data_only=True)
        try:
            for s in (
                "Overview_Summary",
                "Study_Level_74_FullTexts",
                "New_WHO_PT_IgG_Strata",
                "Consensus_Extractions_All",
                "Dual_Screening_324",
                "Unobtained_PRISMA_Audit",
            ):
                self.assertIn(s, wb.sheetnames)
        finally:
            wb.close()

    def test_updated_workbook_and_ledgers(self) -> None:
        updated_xlsx = REPO_ROOT / "data/serology/workbooks/search_updated.xlsx"
        out_dir = REPO_ROOT / "data/serology/literature_search"
        if not updated_xlsx.is_file():
            self.skipTest("search_updated.xlsx not yet generated")

        wb = load_workbook(updated_xlsx, read_only=True, data_only=True)
        try:
            expected_sheets = [
                "PRISMA_Summary",
                "Recovered_Missed_China",
                "China_Serosurveys_All",
                "Global_Serosurveys_All",
                "Master_Deduplicated_Ledger",
                "Search_Runs_Log",
                "Search_Strategies",
                "Raw_Chinese_Hits",
                "Raw_English_Hits",
            ]
            for s in expected_sheets:
                self.assertIn(s, wb.sheetnames, f"Missing worksheet {s}")
        finally:
            wb.close()

        # Verify PubScholar is included in Search_Strategies and Search_Runs_Log
        with (out_dir / "search_runs_log.csv").open(encoding="utf-8") as fh:
            run_dbs = {r["database"] for r in csv.DictReader(fh)}
        for required_db in ("PubMed", "Europe PMC", "OpenAlex", "SinoMed", "PubScholar", "Wanfang_Export"):
            self.assertIn(required_db, run_dbs)

        # Verify missing Chinese & Global serosurveys were recovered
        with (out_dir / "recovered_missed_china_studies.csv").open(encoding="utf-8") as fh:
            rec_cn = list(csv.DictReader(fh))
        self.assertGreaterEqual(
            len(rec_cn),
            80,
            f"Expected >=80 newly recovered Chinese serosurveys missing from search.xlsx, got {len(rec_cn)}",
        )
        post_2024 = [r for r in rec_cn if r["year"].isdigit() and int(r["year"]) >= 2025]
        self.assertGreaterEqual(
            len(post_2024),
            10,
            f"Expected >=10 newly recovered 2025-2026 Chinese serosurveys, got {len(post_2024)}",
        )

        with (out_dir / "global_eligible_serosurveys_all.csv").open(encoding="utf-8") as fh:
            gl = list(csv.DictReader(fh))
        self.assertGreaterEqual(
            len(gl),
            200,
            f"Expected >=200 global non-China serosurveys, got {len(gl)}",
        )


if __name__ == "__main__":
    unittest.main()
