#!/usr/bin/env python3
"""Comprehensive standalone verification test suite for BP_serology."""
from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(
    (p for p in [THIS_DIR, *THIS_DIR.parents] if (p / ".bp_serology_root").is_file()),
    THIS_DIR.parent,
)
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "src/data_curation") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src/data_curation"))

import paths  # noqa: E402
import ch4_ecdc_pertussis_kernel as ecdc_kernel  # noqa: E402


class TestRepositoryStructureAndPaths(unittest.TestCase):
    """Verify repository root anchoring and zero legacy thesis-repo path couplings."""

    def test_paths_helper_constants(self) -> None:
        self.assertEqual(paths.ROOT, REPO_ROOT)
        self.assertTrue((paths.ROOT / ".bp_serology_root").is_file())
        expected_dirs = [
            paths.DATA_DIR,
            paths.TABLES_DIR,
            paths.SEROLOGY_DIR,
            paths.SURVEILLANCE_DIR,
            paths.DEMOGRAPHY_DIR,
            paths.RESULTS_DIR,
            paths.FIGURES_DIR,
            paths.REFERENCES_DIR,
        ]
        for directory in expected_dirs:
            with self.subTest(directory=str(directory)):
                self.assertTrue(directory.is_dir(), f"Missing directory: {directory}")
        req_file = paths.ROOT / "requirements.txt"
        self.assertTrue(req_file.is_file())
        self.assertGreater(req_file.stat().st_size, 100)

    def test_zero_legacy_couplings_in_src(self) -> None:
        forbidden = (
            "PROJECT_STRUCTURE.md",
            "PhD_degree",
            "analysis/chapters/",
            "analysis_layout",
        )
        scan_dirs = [
            paths.ROOT / "src/core",
            paths.ROOT / "src/validation_r",
            paths.ROOT / "src/figures_r",
            paths.ROOT / "src/data_curation",
        ]
        violations: list[str] = []
        for scan_dir in scan_dirs:
            self.assertTrue(scan_dir.is_dir(), f"Missing source dir: {scan_dir}")
            for path in sorted(scan_dir.iterdir()):
                if path.suffix not in {".py", ".R", ".stan"} or not path.is_file():
                    continue
                text = path.read_text(encoding="utf-8")
                for token in forbidden:
                    if token in text:
                        violations.append(f"{path.relative_to(paths.ROOT)} contains {token!r}")
        self.assertEqual(violations, [], f"Legacy path couplings detected: {violations}")


class TestCoreDatasetsPresenceAndIntegrity(unittest.TestCase):
    """Verify presence and non-emptiness of all required serology, surveillance, and demography inputs."""

    def test_tables_directory_populated(self) -> None:
        csv_files = sorted(paths.TABLES_DIR.glob("*.csv"))
        self.assertGreaterEqual(len(csv_files), 50)
        required_tables = [
            "ch4_ecdc_model4_response_categories.csv",
            "ch4_user_serology_observations.csv",
            "ch7_dai2024_yiwu_active_surveillance.csv",
            "ch1_denovo_china.csv",
        ]
        for name in required_tables:
            p = paths.TABLES_DIR / name
            with self.subTest(table=name):
                self.assertTrue(p.is_file(), f"Missing table: {p}")
                self.assertGreater(p.stat().st_size, 100)

    def test_denovo_review_estimates(self) -> None:
        for rel in (
            "denovo_review/global/estimates.csv",
            "denovo_review/china/estimates.csv",
        ):
            p = paths.SEROLOGY_DIR / rel
            with self.subTest(dataset=rel):
                self.assertTrue(p.is_file(), f"Missing dataset: {p}")
                with p.open("r", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                self.assertGreater(len(rows), 10, f"Unexpectedly few rows in {rel}")

    def test_serology_workbooks(self) -> None:
        data_xlsx = paths.SEROLOGY_DIR / "workbooks/data.xlsx"
        search_xlsx = paths.SEROLOGY_DIR / "workbooks/search.xlsx"
        for p in (data_xlsx, search_xlsx):
            self.assertTrue(p.is_file(), f"Missing workbook: {p}")
            self.assertGreater(p.stat().st_size, 10_000)

        wb = load_workbook(data_xlsx, read_only=True, data_only=True)
        try:
            self.assertIn("Sheet1", wb.sheetnames)
            n_rows = sum(1 for row in wb["Sheet1"].iter_rows(values_only=True) if any(v is not None for v in row))
            # Header + 898 study-age rows
            self.assertEqual(n_rows, 899)
        finally:
            wb.close()

    def test_unified_surveillance_and_demography_contact(self) -> None:
        unified_dir = paths.SURVEILLANCE_DIR / "unified"
        self.assertTrue(unified_dir.is_dir())
        for name in (
            "china_pertussis_monthly_2010_2025_unified.csv",
            "china_pertussis_age_year_2010_2024_8groups.csv",
            "china_pertussis_age_year_2010_2024_5bands.csv",
            "china_pertussis_age_year_2004_2025_19groups.csv",
            "china_pertussis_age_year_2004_2024_26groups.csv",
            "audit_summary.json",
        ):
            p = unified_dir / name
            with self.subTest(surveillance_file=name):
                self.assertTrue(p.is_file(), f"Missing unified surveillance file: {p}")
                self.assertGreater(p.stat().st_size, 100)

        for name in (
            "ch7_wpp2024_single_age_population_2010_2025.csv",
            "ch7_prem2021_china_contact_matrix.csv",
            "ch5_s17_contact_matrix_cn.csv",
            "pertussis_selected_single_age_cohorts.csv",
            "country_profiles.yaml",
        ):
            p = paths.DEMOGRAPHY_DIR / name
            with self.subTest(demography_file=name):
                self.assertTrue(p.is_file(), f"Missing demography/contact file: {p}")
                self.assertGreater(p.stat().st_size, 100)


class TestEcdcModel4KernelMathematics(unittest.TestCase):
    """Verify mathematical identities of ECDC Model-4 concentration & stationary exceedance."""

    def setUp(self) -> None:
        y0 = np.array([2.0, 5.0, 12.0], dtype=float)
        y1 = np.array([250.0, 90.0, 35.0], dtype=float)
        mu1 = np.array([0.35, 0.25, 0.20], dtype=float)
        t1 = np.log(y1 / y0) / mu1
        self.params = {
            "y0": y0,
            "y1": y1,
            "mu1": mu1,
            "t1": t1,
            "alpha": np.array([0.008, 0.012, 0.020], dtype=float),
            "r": np.array([1.35, 1.50, 1.80], dtype=float),
            "yb": np.zeros(3, dtype=float),
        }

    def test_parameter_validation_guards(self) -> None:
        validated = ecdc_kernel.validate_parameters(self.params)
        self.assertEqual(set(validated.keys()), set(ecdc_kernel.FIELDS))

        bad_yb = {**self.params, "yb": np.array([0.0, 1.0, 0.0])}
        with self.assertRaises(ValueError):
            ecdc_kernel.validate_parameters(bad_yb)

        bad_r = {**self.params, "r": np.array([1.0, 1.5, 1.8])}
        with self.assertRaises(ValueError):
            ecdc_kernel.validate_parameters(bad_r)

        bad_t1 = {**self.params, "t1": self.params["t1"] + 0.1}
        with self.assertRaises(ValueError):
            ecdc_kernel.validate_parameters(bad_t1)

    def test_concentration_continuity_and_piecewise_monotonicity(self) -> None:
        # At t = 0, C(0) == y0
        c0 = ecdc_kernel.concentration(self.params, [0.0])[0]
        np.testing.assert_allclose(c0, self.params["y0"], rtol=1e-12, atol=1e-12)

        # At t = t1_j for each draw j, C_j(t1_j) == y1_j and matches right-hand decay limit
        for j in range(3):
            t_peak = float(self.params["t1"][j])
            grid = np.array([0.0, 0.5 * t_peak, t_peak, t_peak + 1e-7, t_peak + 30.0, t_peak + 3650.0])
            c_j = ecdc_kernel.concentration(self.params, grid)[:, j]
            self.assertAlmostEqual(c_j[2], float(self.params["y1"][j]), places=10)
            self.assertAlmostEqual(c_j[3], float(self.params["y1"][j]), places=4)
            # Strictly rising before peak and strictly decaying after peak
            self.assertLess(c_j[0], c_j[1])
            self.assertLess(c_j[1], c_j[2])
            self.assertGreater(c_j[2], c_j[4])
            self.assertGreater(c_j[4], c_j[5])

    def test_threshold_crossings_exact_roots(self) -> None:
        threshold = 80.0
        active, rise, decay = ecdc_kernel.threshold_crossings(self.params, threshold)
        # Draw 0 (y1=250) and Draw 1 (y1=90) exceed 80; Draw 2 (y1=35) does not
        np.testing.assert_array_equal(active, np.array([True, True, False]))
        self.assertEqual(rise[2], 0.0)
        self.assertEqual(decay[2], 0.0)

        for j in (0, 1):
            self.assertGreater(rise[j], 0.0)
            self.assertLess(rise[j], self.params["t1"][j])
            self.assertGreater(decay[j], self.params["t1"][j])
            c_cross = ecdc_kernel.concentration(self.params, [rise[j], decay[j]])[:, j]
            np.testing.assert_allclose(c_cross, [threshold, threshold], rtol=1e-11, atol=1e-11)

    def test_stationary_exceedance_bounds_monotonicity_and_quadrature(self) -> None:
        # Zero rate -> zero exceedance
        p_zero = ecdc_kernel.stationary_exceedance(self.params, 100.0, 0.0)
        np.testing.assert_array_equal(p_zero, np.zeros(3))

        # Monotonicity in annual_rate and threshold
        rates = [0.02, 0.10, 0.50, 2.00]
        p_by_rate = np.vstack([ecdc_kernel.stationary_exceedance(self.params, 40.0, r) for r in rates])
        self.assertTrue(np.all((p_by_rate >= 0.0) & (p_by_rate <= 1.0)))
        self.assertTrue(np.all(np.diff(p_by_rate, axis=0) >= -1e-15))

        thresholds = [20.0, 40.0, 80.0, 100.0, 300.0]
        p_by_q = np.vstack([ecdc_kernel.stationary_exceedance(self.params, q, 0.25) for q in thresholds])
        self.assertTrue(np.all(np.diff(p_by_q, axis=0) <= 1e-15))
        np.testing.assert_array_equal(p_by_q[-1], np.zeros(3))  # 300 > max(y1)=250

        # Analytic stationary Poisson integral matches direct quadrature of waiting-time density
        lam_yr = 0.30
        lam_day = lam_yr / ecdc_kernel.DAYS_PER_YEAR
        active, rise, decay = ecdc_kernel.threshold_crossings(self.params, 80.0)
        p_analytic = ecdc_kernel.stationary_exceedance(self.params, 80.0, lam_yr)
        for j in range(3):
            if not active[j]:
                self.assertEqual(p_analytic[j], 0.0)
            else:
                t_grid = np.linspace(rise[j], decay[j], 20_001)
                p_quad = float(np.trapezoid(lam_day * np.exp(-lam_day * t_grid), t_grid))
                self.assertAlmostEqual(float(p_analytic[j]), p_quad, places=10)

    def test_exported_ecdc_response_category_conservation(self) -> None:
        cat_csv = paths.TABLES_DIR / "ch4_ecdc_model4_response_categories.csv"
        with cat_csv.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertGreaterEqual(len(rows), 15)
        for r in rows:
            probs = [float(r[k]) for k in ("p_le40", "p_gt40_le80", "p_gt80_le100", "p_gt100")]
            self.assertTrue(all(0.0 <= v <= 1.0 for v in probs))
            self.assertAlmostEqual(sum(probs), 1.0, places=10)


class TestDualEngineVerificationAndFigures(unittest.TestCase):
    """Verify 100% Python-vs-R dual-engine cross-verification pass status and generated figures."""

    def test_fusion_dual_engine_verification_100pct_pass(self) -> None:
        ver_csv = paths.RESULTS_DIR / "fusion/ch4_fusion_dual_engine_verification.csv"
        self.assertTrue(ver_csv.is_file(), f"Missing fusion dual-engine CSV: {ver_csv}")
        with ver_csv.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 79)
        failed = [r for r in rows if r.get("status") != "PASS"]
        self.assertEqual(failed, [], f"Fusion dual-engine failures: {failed}")
        for r in rows:
            self.assertLessEqual(float(r["abs_diff"]), float(r["tolerance"]))

    def test_m4_dynamic_burden_dual_engine_verification_100pct_pass(self) -> None:
        ver_csv = paths.RESULTS_DIR / "dynamic_burden/ch4_m4_dual_engine_verification.csv"
        self.assertTrue(ver_csv.is_file(), f"Missing M4 dual-engine CSV: {ver_csv}")
        with ver_csv.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 88)
        failed = [r for r in rows if str(r.get("pass", "")).strip().upper() != "TRUE"]
        self.assertEqual(failed, [], f"M4 dual-engine failures: {failed}")
        for r in rows:
            self.assertLess(float(r["rel_diff"]), 5e-4)

    def test_regenerated_publication_figures(self) -> None:
        png_magic = b"\x89PNG\r\n\x1a\n"
        nc_expected_pngs = [
            "nc_plan_a/Fig1_Booster_Paradox_Headline.png",
            "nc_plan_a/Fig2_Global_Inequity_Assay_Gaps.png",
            "nc_plan_a/Fig3_Waves_Decouple_Seropositivity.png",
            "nc_plan_a/Fig4_China_Surge_Infant_Burden.png",
            "nc_plan_a/Fig5_CrossNational_Transfer_Validation.png",
            "nc_plan_a/Fig6_Infant_Sentinel_Paired_Sera_Solutions.png",
            "nc_plan_a/EDFig1_NonEquilibrium_Cohort_Lexis_Phase.png",
            "nc_plan_a/EDFig2_China_5D_Likelihood_Platform_Calibration.png",
            "nc_plan_a/EDFig3_Shandong_Strict_LOPO_Validation.png",
            "nc_plan_a/EDFig4_Zhejiang_Individual_MultiAntigen_Audit.png",
            "nc_plan_a/EDFig5_ThreeStream_ModelSelection_Hospital_PCR.png",
            "nc_plan_a/EDFig6_Additional_International_Validation.png",
            "nc_plan_a/EDFig7_Booster_Trajectories_Operating_Boundaries.png",
            "nc_plan_a/SuppFig_S1_PRISMA_Flow.png",
            "nc_plan_a/SuppFig_S2_Global_Evidence_Quality_Sensitivity.png",
            "nc_plan_a/SuppFig_S3_Model_Architecture.png",
            "nc_plan_a/SuppFig_S4_5D_Likelihood_Slices_Cohort_Audit.png",
            "nc_plan_a/SuppFig_S5_Continuous_Profile_Sensitivity.png",
            "nc_plan_a/SuppFig_S6_Netherlands_Platform_PiCo_IgA_ROC.png",
        ]
        expected_pngs = list(nc_expected_pngs)
        if (paths.ROOT / "src/figures_r/ch4_sero_fusion_figures_cn.R").is_file():
            expected_pngs.extend(
                [
                    "ch4_m4_sveiars_architecture_cn.png",
                    "ch4_infant_portal_meta_fusion_cn.png",
                    "ch4_multitier_age_rr_profile_cn.png",
                    "ch4_9prov_infant_risk_decomp_cn.png",
                    "ch4_ext1_pcr_positivity_multicenter_cn.png",
                    "ch4_ext1_clinical_severity_spectrum_cn.png",
                    "ch4_ext2_china65_sero_heterogeneity_cn.png",
                    "ch4_m1_latent_lifespan_landscape_cn.png",
                    "ch4_m1_multicutoff_elasticity_calibration_cn.png",
                    "ch4_m2_catalytic_surveillance_pyramid_cn.png",
                    "ch4_m2_identifiability_profile_cn.png",
                    "ch4_ext3_national_four_tier_burden_share_cn.png",
                    "ch4_m4_dynamic_burden_dilution_cn.png",
                    "ch4_m4_surge_decomposition_2021_2024_cn.png",
                    "ch4_m4_ngm_reservoir_elasticity_cn.png",
                    "ch4_m4_dynamic_waifw_phases_cn.png",
                ]
            )
        for name in expected_pngs:
            p = paths.FIGURES_DIR / name
            with self.subTest(figure=name):
                self.assertTrue(p.is_file(), f"Missing figure: {p}")
                self.assertGreater(p.stat().st_size, 20_000, f"Figure unexpectedly small: {p}")
                with p.open("rb") as fh:
                    self.assertEqual(fh.read(8), png_magic)


if __name__ == "__main__":
    unittest.main(verbosity=2)
