#!/usr/bin/env python3
"""
Comprehensive Verification & Zero-Oracle Integrity Suite for Nature Communications Plan A Refactor.
"""
from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(
    (p for p in [THIS_DIR, *THIS_DIR.parents] if (p / ".bp_serology_root").is_file()),
    THIS_DIR.parent,
)
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nc_upgrades import nc_model_core as core  # noqa: E402


class TestNCZeroOracleAndLegacyIsolation(unittest.TestCase):
    """Enforce zero legacy path couplings and zero ground-truth oracle leakage in u01 & u03."""

    def test_zero_legacy_couplings_in_nc_upgrades(self) -> None:
        forbidden = (
            "PROJECT_STRUCTURE.md",
            "PhD_degree",
            "analysis/chapters/",
            "analysis_layout",
        )
        for p in sorted((REPO_ROOT / "src/nc_upgrades").glob("*.py")):
            txt = p.read_text(encoding="utf-8")
            for tok in forbidden:
                self.assertNotIn(tok, txt, f"{p.name} contains forbidden legacy token {tok!r}")

    def test_u01_optimizers_never_reference_true_config(self) -> None:
        u01_path = REPO_ROOT / "src/nc_upgrades/u01_simulation_recovery.py"
        tree = ast.parse(u01_path.read_text(encoding="utf-8"))
        target_funcs = {"_fit_dynamic_estimator", "_fit_blind_epistemic_ensemble"}
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in target_funcs:
                found.add(node.name)
                names_used = {
                    sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)
                }
                self.assertNotIn(
                    "TRUE_CONFIG",
                    names_used,
                    f"Oracle leak: {node.name} in u01 references TRUE_CONFIG!",
                )
        self.assertEqual(found, target_funcs)

    def test_u03_zero_oracle_tokens(self) -> None:
        u03_path = REPO_ROOT / "src/nc_upgrades/u03_osse_serosurveillance_design.py"
        tree = ast.parse(u03_path.read_text(encoding="utf-8"))
        # Inspect OSSE, paired-sera estimator, and IgA sensitivity ASTs (ignoring docstrings)
        forbidden_keys = {"true_curr_inf_share", "inf_prob_yr", "h_vax1y_100", "h_vax1y_40"}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in {
                "run_osse_monte_carlo",
                "estimate_paired_multiwave_zero_oracle",
                "run_iga_and_prior_sensitivity_sweep",
            }:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        self.assertNotIn(
                            sub.value,
                            forbidden_keys,
                            f"Oracle key {sub.value!r} accessed inside {node.name}!",
                        )
        raw_code = "\n".join(
            line for line in u03_path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith(("#", '"'))
        )
        self.assertNotIn("std(mean0_null", raw_code, "Cross-trial oracle SE detected in u03!")


class TestFullTextSerologyCurationIntegrity(unittest.TestCase):
    """Verify 100% exact-integer counts, >=3y vaccine screening, and Shandong 8-yr serial marginals."""

    def test_fulltext_serology_exact_integers_and_weights(self) -> None:
        csv_p = REPO_ROOT / "data/tables/nc_china_fulltext_serology_2015_2025.csv"
        self.assertTrue(csv_p.is_file())
        df = pd.read_csv(csv_p)
        self.assertEqual(len(df), 150)
        self.assertEqual(df["study_id"].nunique(), 22)
        self.assertEqual(df["province"].nunique(), 12)
        self.assertEqual(int(df["n_tot"].sum()), 54407)
        self.assertTrue(((df["k_pos"] % 1) == 0).all())
        self.assertTrue(((df["n_tot"] % 1) == 0).all())
        self.assertTrue((df["k_pos"] >= 0).all() and (df["k_pos"] <= df["n_tot"]).all())
        self.assertTrue((df["age_lo_yr"] >= 3.0).all(), "Vaccine-confounded <3y stratum leaked!")

        w_cols = [f"w_{k}" for k in core.AGE_KEYS]
        w_sums = df[w_cols].sum(axis=1).to_numpy()
        np.testing.assert_allclose(w_sums, 1.0, atol=1e-4)

    def test_shandong_8year_serial_exact_marginals(self) -> None:
        sd_p = REPO_ROOT / "data/tables/nc_china_shandong_serial_2017_2024.csv"
        self.assertTrue(sd_p.is_file())
        sd = pd.read_csv(sd_p)
        self.assertEqual(len(sd), 48)
        ge3 = sd[sd["is_vaccine_screened_ge3y"]]
        self.assertEqual(len(ge3), 40)
        self.assertEqual(int(ge3["n_tot"].sum()), 9282)

        expected_ge3_k = {2017: 19, 2018: 29, 2019: 53, 2020: 9, 2021: 22, 2022: 30, 2023: 21, 2024: 66}
        got_ge3_k = ge3.groupby("survey_year")["k_pos"].sum().to_dict()
        self.assertEqual(got_ge3_k, expected_ge3_k)


class TestAumannShapleyAndQuantitativeUpgrades(unittest.TestCase):
    """Verify Dynamic PPV conservation, u01/u02/u03/u04 outputs, and 6 English NC Main Figures."""

    def test_aumann_shapley_4way_ppv_conservation(self) -> None:
        wk = pd.read_csv(REPO_ROOT / "results/nc_upgrades/u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv")
        sums = (
            wk["ppv_recent_inf_lt1y_pct"]
            + wk["share_residual_inf_1_10y_pct"]
            + wk["share_immune_boost_pct"]
            + wk["share_assay_bg_pct"]
        ).to_numpy()
        np.testing.assert_allclose(sums, 100.0, atol=1e-4)

    def test_u01_simulation_recovery_hierarchy_and_structural_misspecification(self) -> None:
        s1 = json.loads((REPO_ROOT / "results/nc_upgrades/u01_summary.json").read_text(encoding="utf-8"))
        est = s1["all_age_incidence_estimator_benchmark"]
        self.assertGreater(est["E1_static_serocatalytic"]["overall_mean_rel_rmse_pct"], 200.0)
        self.assertGreater(est["E2_steady_state_ppv_domenech2025"]["overall_mean_rel_rmse_pct"], 120.0)
        self.assertLess(est["E4_lagrangian_sveiars_sirws"]["overall_mean_rel_rmse_pct"], 12.0)
        self.assertLess(est["E5_lagrangian_blind_epistemic"]["overall_mean_rel_rmse_pct"], 25.0)

        wr_e5 = s1["wave_ratio_recovery"]["E5_lagrangian_blind_epistemic"]
        self.assertAlmostEqual(
            wr_e5["est_ratio_2024_vs_2019"], wr_e5["true_ratio_2024_vs_2019"], delta=0.15
        )

        # Anti-inverse-crime structural misspecification benchmark (E6 vs E1/E2)
        sm_csv = REPO_ROOT / "results/nc_upgrades/u01_structural_misspecification_benchmark.csv"
        self.assertTrue(sm_csv.is_file())
        sm_df = pd.read_csv(sm_csv)
        self.assertEqual(
            set(sm_df["estimator"].unique()),
            {
                "E1_struct_misspec_static",
                "E2_struct_misspec_const_ppv",
                "E6_lagrangian_structural_misspec",
            },
        )
        sm = s1["structural_misspecification_benchmark"]["all_age_incidence_estimator_benchmark"]
        self.assertGreater(sm["E1_struct_misspec_static"]["overall_mean_rel_rmse_pct"], 200.0)
        self.assertGreater(sm["E2_struct_misspec_const_ppv"]["overall_mean_rel_rmse_pct"], 120.0)
        self.assertLess(sm["E6_lagrangian_structural_misspec"]["overall_mean_rel_rmse_pct"], 45.0)

        wr_e6 = s1["structural_misspecification_benchmark"]["wave_ratio_recovery"]["E6_lagrangian_structural_misspec"]
        self.assertGreater(wr_e6["est_ratio_2024_vs_2019"], 2.0)
        self.assertAlmostEqual(
            wr_e6["est_ratio_2025_vs_2024"], wr_e6["true_ratio_2025_vs_2024"], delta=0.03
        )

    def test_u02_240cell_full5d_and_mrbp_factorial(self) -> None:
        grid = pd.read_csv(REPO_ROOT / "results/nc_upgrades/u02_orthogonal_4d_grid_results.csv")
        self.assertEqual(len(grid), 240)
        self.assertEqual(set(grid["dr_yr"].unique()), {20.0, 33.5, 50.0, 80.0, 120.0, 500.0})
        self.assertEqual(set(grid["eta"].unique()), {0.0, 0.35, 0.70, 0.85, 0.95})
        self.assertEqual(set(grid["psi_boost"].unique()), {0.0, 0.35, 0.70, 1.0})
        self.assertEqual(set(grid["kernel"].unique()), {"nominal_ecdc", "serion_2008"})

        # Interior D_R peak and rejection of D_R=500, D_R=120, eta==0, and nominal_ecdc
        best_dr500_dll = float(grid[grid["dr_yr"] == 500.0]["delta_ll_profiled"].max())
        best_dr120_dll = float(grid[grid["dr_yr"] == 120.0]["delta_ll_profiled"].max())
        best_eta0_dll = float(grid[grid["eta"] == 0.0]["delta_ll_profiled"].max())
        best_ecdc_dll = float(grid[grid["kernel"] == "nominal_ecdc"]["delta_ll_profiled"].max())
        self.assertLess(best_dr500_dll, -20.0)
        self.assertLess(best_dr120_dll, -3.0)
        self.assertLess(best_eta0_dll, -5.0)
        self.assertLess(best_ecdc_dll, -30.0)

        # Structural invariance of bidirectional hysteresis across interior 95% profile ridge
        ridge = grid[grid["delta_ll_profiled"] >= -3.0]
        self.assertEqual(len(ridge), 9)
        self.assertTrue(set(ridge["dr_yr"].unique()).issubset({50.0, 80.0}))
        self.assertTrue((ridge["hysteresis_D_2021_trough"] > 2.5).all())
        self.assertTrue((ridge["hysteresis_D_2024_peak"] < 0.65).all())
        self.assertTrue((ridge["hysteresis_D_2025_hangover"] > 5.0).all())

        # True 3-stream MRBP x School-PCR factorial test
        mrbp = pd.read_csv(REPO_ROOT / "results/nc_upgrades/u02_mrbp_surge_sensitivity.csv").set_index("regime_id")
        self.assertEqual(len(mrbp), 5)
        self.assertTrue((mrbp["R0_pre2022"] >= 8.99).all())
        best_3s_aic = float(mrbp["aic_total_3stream"].min())
        self.assertEqual(str(mrbp["aic_total_3stream"].idxmin()), "M2_ModerateMRBP_SchoolPCRShift")
        self.assertGreater(float(mrbp.loc["M0_SingleStrain_NoAgePCRShift", "aic_total_3stream"]) - best_3s_aic, 50.0)
        self.assertGreater(float(mrbp.loc["M4_StrongMRBP_NoAgePCRShift", "aic_total_3stream"]) - best_3s_aic, 50.0)

    def test_u02_shandong_lopo_and_assay_family_sensitivity(self) -> None:
        u02_sum = json.loads((REPO_ROOT / "results/nc_upgrades/u02_summary.json").read_text(encoding="utf-8"))

        # Strict Shandong LOPO out-of-sample validation (non-degradation)
        lopo_p = REPO_ROOT / "results/nc_upgrades/u02_shandong_lopo_out_of_sample.csv"
        self.assertTrue(lopo_p.is_file())
        lopo_df = pd.read_csv(lopo_p)
        self.assertEqual(len(lopo_df), 8)
        self.assertEqual(list(lopo_df["year_int"]), list(range(2017, 2025)))

        lopo_s = u02_sum["shandong_lopo_validation"]
        self.assertEqual(lopo_s["n_train_non_shandong_strata"], 110)
        self.assertEqual(lopo_s["n_heldout_shandong_strata"], 40)
        m_lopo = lopo_s["heldout_40strata_predictive_metrics"]
        self.assertLess(
            abs(m_lopo["ll_bb_sd40_lopo_oos_top1"] - m_lopo["ll_bb_sd40_full_insample_top1"]),
            1.0,
        )
        self.assertLessEqual(
            m_lopo["lopo_oos_40strata"]["rmse_pct"],
            m_lopo["full_fit_40strata"]["rmse_pct"] + 0.1,
        )
        self.assertLessEqual(
            m_lopo["annual_crude_lopo_oos"]["rmse_pct"],
            m_lopo["annual_crude_full_fit"]["rmse_pct"] + 0.1,
        )

        # Assay-family platform sensitivity (non-significant 2-df LRT & <2% D(t) shift)
        af_p = REPO_ROOT / "results/nc_upgrades/u02_assay_family_sensitivity.csv"
        self.assertTrue(af_p.is_file())
        af_df = pd.read_csv(af_p)
        self.assertEqual(len(af_df), 10)
        self.assertTrue((af_df["lrt_pval_2df"] > 0.05).all())

        af_s = u02_sum["assay_family_platform_sensitivity"]
        self.assertGreater(af_s["mle_profiled_assay_offset_fixed_5d"]["lrt_pval_2df"], 0.05)
        self.assertGreater(af_s["mle_joint_reoptimized_5d_with_assay_offset"]["lrt_pval_2df"], 0.05)
        inv = af_s["invariance_verification_reopt_vs_base"]
        for metric_key in ("D_2021_rel_diff_pct", "D_2024_rel_diff_pct", "D_2025_rel_diff_pct"):
            self.assertLess(abs(float(inv[metric_key])), 2.0, f"{metric_key} shifted >=2%!")

    def test_u03_zero_oracle_osse_and_iga_sweep(self) -> None:
        acc = pd.read_csv(REPO_ROOT / "results/nc_upgrades/u03_osse_incidence_accuracy.csv")
        pwr = pd.read_csv(REPO_ROOT / "results/nc_upgrades/u03_osse_policy_power_table.csv")
        self.assertEqual(set(acc["sample_size_N"].unique()), {500, 1000, 2000, 5000})

        s1_1000 = acc[
            (acc["schedule_arm"] == "S1")
            & (acc["sample_size_N"] == 1000)
            & (acc["eval_window"] == "full_horizon_2025_2032")
            & (acc["target_stratum"] == "child_5_9y")
        ].set_index("design")
        self.assertGreater(float(s1_1000.loc["D1_single_cutoff_100_xsec", "rel_bias_pct"]), 100.0)
        self.assertLess(abs(float(s1_1000.loc["D4_paired_12m_dual_marker", "rel_bias_pct"])), 15.0)

        p_1000 = pwr[
            (pwr["sample_size_N"] == 1000)
            & (pwr["target_stratum"] == "policy_effect_5_9y_2027_2032")
        ].set_index("design")
        self.assertAlmostEqual(float(p_1000.loc["D1_single_cutoff_100_xsec", "true_reduction_pct"]), 7.27, delta=0.2)
        self.assertGreater(float(p_1000.loc["D1_single_cutoff_100_xsec", "sign_reversal_rr_gt1_pct"]), 55.0)
        self.assertLessEqual(float(p_1000.loc["D4_paired_12m_dual_marker", "null_type1_error_pct"]), 10.0)

        # PT-IgA separation x prior misspecification x Ttx vaccine screening sensitivity sweep
        iga_p = REPO_ROOT / "results/nc_upgrades/u03_iga_prior_sensitivity_sweep.csv"
        self.assertTrue(iga_p.is_file())
        iga_df = pd.read_csv(iga_p)
        self.assertEqual(len(iga_df), 66)
        non_d1 = iga_df[iga_df["design"] != "D1_single_cutoff_100_xsec"]
        self.assertEqual(len(non_d1), 64)
        self.assertTrue(non_d1["beats_d1_5_9y_bias_and_rmse"].all())

    def test_standardized_tables_manifest_and_compendium(self) -> None:
        tab_dir = REPO_ROOT / "results/nc_tables"
        expected_tables = [
            "Table1_Chinese_FullText_Serology_Calibration_Cohorts.csv",
            "Table2_ZeroOracle_SimRecovery_Estimator_Benchmark.csv",
            "Table3A_Full5D_Identifiability_Ridge_vs_Invariants.csv",
            "Table3B_MRBP_x_SchoolPCR_Factorial_Matrix.csv",
            "Table4_Multicenter_PCR_Denominators_and_Clinical_Severity.csv",
            "Table5_Post2025_Schedule_Switch_ZeroOracle_OSSE.csv",
            "Table6_Independent_External_Validation_Benchmarks.csv",
            "SuppTable_S1_150_ExactInteger_Serology_Strata.csv",
            "SuppTable_S2_Shandong_8Yr_SameLab_Euroimmun_2017_2024.csv",
            "SuppTable_S3_240Cell_Full5D_Profile_Likelihood_Grid.csv",
            "SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv",
            "SuppTable_S5_Age_Surge_Collapse_Decomposition_M0_M4.csv",
            "SuppTable_S7_MultiCountry_WHO_JRF_Resurgence_Collapse_2018_2025.csv",
            "SuppTable_S8_Netherlands_ZeroRefit_Transfer_and_Estimator_Benchmark.csv",
            "SuppTable_S9_Structural_Misspecification_Benchmark.csv",
            "SuppTable_S10_Shandong_LOPO_OutOfSample_Validation.csv",
            "SuppTable_S11_Assay_Family_Platform_Sensitivity.csv",
            "SuppTable_S12_PT_IgA_and_Ttx_Operating_Boundaries.csv",
            "SuppTable_S13_Netherlands_PIENTER3_Platform_Sensitivity.csv",
            "SuppTable_S14_Japan_5Wave_NESVPD_2008_2025_and_2026_Collapse.csv",
        ]
        for t_name in expected_tables:
            tp = tab_dir / t_name
            self.assertTrue(tp.is_file(), f"Missing standardized table: {tp}")
            self.assertGreater(len(pd.read_csv(tp)), 0, f"Empty table: {tp}")

        # Key schema & row-count invariants across compiled tables
        t2 = pd.read_csv(tab_dir / "Table2_ZeroOracle_SimRecovery_Estimator_Benchmark.csv")
        self.assertEqual(len(t2), 5)

        t3a = pd.read_csv(tab_dir / "Table3A_Full5D_Identifiability_Ridge_vs_Invariants.csv")
        self.assertIn("grid_rank_of_240", t3a.columns)
        self.assertEqual(len(t3a), 12)
        self.assertIn(500.0, set(t3a["D_R_yr"].unique()))

        t3b = pd.read_csv(tab_dir / "Table3B_MRBP_x_SchoolPCR_Factorial_Matrix.csv")
        for col in (
            "ll_monthly_nb2",
            "ll_serology_bb",
            "ll_age_matrix_nb2",
            "aic_age_matrix_nb2",
            "aic_total_3stream",
            "delta_aic_3stream",
        ):
            self.assertIn(col, t3b.columns)
        self.assertTrue(t3b["aic_total_3stream"].is_monotonic_increasing)

        t5 = pd.read_csv(tab_dir / "Table5_Post2025_Schedule_Switch_ZeroOracle_OSSE.csv")
        self.assertIn("est_5_9y_policy_reduction_pct_true_7p3", t5.columns)

        self.assertEqual(len(pd.read_csv(tab_dir / "SuppTable_S3_240Cell_Full5D_Profile_Likelihood_Grid.csv")), 240)
        s8 = pd.read_csv(tab_dir / "SuppTable_S8_Netherlands_ZeroRefit_Transfer_and_Estimator_Benchmark.csv")
        np.testing.assert_allclose(
            s8["ratio_vs_12m_resurgence_truth"].to_numpy(), [1.0, 0.18, 0.07, 0.40], atol=0.01
        )
        self.assertEqual(len(pd.read_csv(tab_dir / "SuppTable_S9_Structural_Misspecification_Benchmark.csv")), 3)
        self.assertEqual(len(pd.read_csv(tab_dir / "SuppTable_S10_Shandong_LOPO_OutOfSample_Validation.csv")), 8)
        self.assertEqual(len(pd.read_csv(tab_dir / "SuppTable_S11_Assay_Family_Platform_Sensitivity.csv")), 10)
        self.assertEqual(len(pd.read_csv(tab_dir / "SuppTable_S12_PT_IgA_and_Ttx_Operating_Boundaries.csv")), 66)
        self.assertEqual(len(pd.read_csv(tab_dir / "SuppTable_S13_Netherlands_PIENTER3_Platform_Sensitivity.csv")), 72)
        s14 = pd.read_csv(tab_dir / "SuppTable_S14_Japan_5Wave_NESVPD_2008_2025_and_2026_Collapse.csv")
        self.assertEqual(len(s14), 35)
        self.assertEqual(int(s14["n_tot"].sum()), 6630)
        self.assertEqual(sorted(s14["year"].unique().tolist()), [2008, 2013, 2018, 2023, 2025])

        manifest_p = tab_dir / "nc_results_master_manifest.json"
        self.assertTrue(manifest_p.is_file())
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        self.assertEqual(manifest["headline_verified_metrics"]["orthogonal_grid_cells"], 240)
        self.assertEqual(len(manifest["main_tables"]), 7)
        self.assertEqual(len(manifest["supplementary_tables"]), 13)

        comp_p = REPO_ROOT / "docs/RESULTS_COMPENDIUM_NATURE_COMMUNICATIONS.md"
        self.assertTrue(comp_p.is_file())
        comp_txt = comp_p.read_text(encoding="utf-8")
        self.assertGreater(len(comp_txt), 12_000)
        self.assertIn("240-Cell", comp_txt)
        self.assertNotIn("128-Cell", comp_txt)
        self.assertNotIn("True +6.1%", comp_txt)

    def test_nc_english_figures_and_physical_mm_qa(self) -> None:
        fig_dir = REPO_ROOT / "figures/nc_plan_a"
        expected_stems = [
            "Fig1_Global_China_Sero_Architecture",
            "Fig2_NonEquilibrium_Theory_SimRecovery",
            "Fig3_China_5D_Identifiability_Hysteresis",
            "Fig4_MRBP_Age_Surge_Collapse_2021_2025",
            "Fig5_Schedule_Switch_ZeroOracle_OSSE",
            "Fig6_Independent_External_Validation",
        ]
        for stem in expected_stems:
            for ext in (".pdf", ".png"):
                fp = fig_dir / f"{stem}{ext}"
                self.assertTrue(fp.is_file(), f"Missing NC figure: {fp}")
                self.assertGreater(fp.stat().st_size, 25_000, f"Suspiciously small figure: {fp}")

        qa_p = REPO_ROOT / "results/nc_tables/nc_all_figures_qa.tsv"
        self.assertTrue(qa_p.is_file(), "Missing combined physical-mm figure QA audit table!")
        qa_df = pd.read_csv(qa_p, sep="\t")
        self.assertEqual(len(qa_df), 6)
        self.assertTrue(
            (qa_df["width_mm"] > qa_df["height_mm"] * 1.5).all(),
            f"All main figures must be wide-format landscape (>1.5:1):\n{qa_df[['figure', 'width_mm', 'height_mm']]}",
        )
        self.assertTrue(
            (qa_df["n_out_of_bounds"] == 0).all(),
            f"Figure text clipping or collision detected:\n{qa_df[['figure', 'n_out_of_bounds', 'oob_detail']]}",
        )

        # Verify data-driven Supplementary Figures S3-S6 and their physical-mm QA audit
        supp_stems = [
            "SuppFig_S3_Antibody_Kernels_Booster_Calibration",
            "SuppFig_S4_5D_Likelihood_Slices_Cohort_Audit",
            "SuppFig_S5_AllAge_Dynamic_PPV_AgeMatrix_Residuals",
            "SuppFig_S6_Netherlands_Platform_PiCo_IgA_ROC",
        ]
        for stem in supp_stems:
            for ext in (".pdf", ".png"):
                fp = fig_dir / f"{stem}{ext}"
                self.assertTrue(fp.is_file(), f"Missing NC supplementary figure: {fp}")
                self.assertGreater(fp.stat().st_size, 20_000, f"Suspiciously small supplementary figure: {fp}")

        supp_qa_p = REPO_ROOT / "results/nc_tables/nc_supp_figures_qa.tsv"
        self.assertTrue(supp_qa_p.is_file(), "Missing supplementary physical-mm figure QA audit table!")
        supp_qa_df = pd.read_csv(supp_qa_p, sep="\t")
        self.assertEqual(len(supp_qa_df), 4)
        self.assertTrue(
            (supp_qa_df["width_mm"] > supp_qa_df["height_mm"] * 1.5).all(),
            f"All supplementary data figures must be wide-format landscape (>1.5:1):\n{supp_qa_df[['figure', 'width_mm', 'height_mm']]}",
        )
        self.assertTrue(
            (supp_qa_df["n_out_of_bounds"] == 0).all(),
            f"Supp figure text clipping or collision detected:\n{supp_qa_df[['figure', 'n_out_of_bounds', 'oob_detail']]}",
        )


class TestIndependentExternalValidationSuite(unittest.TestCase):
    """Verify multi-country & active-cohort held-out external validation integrity (u05)."""

    def test_netherlands_pienter_multicutoff_conservation_and_transfer(self) -> None:
        # Authentic Prem 2021 NLD 16x16 contact matrix
        prem_nld_p = REPO_ROOT / "data/demography_contact/prem2021_netherlands_16x16.csv"
        self.assertTrue(prem_nld_p.is_file(), f"Missing Prem 2021 NLD contact matrix: {prem_nld_p}")
        prem_nld = pd.read_csv(prem_nld_p)
        self.assertEqual(len(prem_nld), 1280)
        self.assertEqual(set(prem_nld["iso3"].unique()), {"NLD"})
        self.assertEqual(set(prem_nld["setting"].unique()), {"all", "home", "school", "work", "others"})
        self.assertTrue((prem_nld["contact_rate"] >= 0.0).all())

        # Corrected Gaasbeek et al. 2026 Fig. 4 cross-sectional multicutoff conservation
        sero_p = REPO_ROOT / "data/tables/nc_extval_netherlands_gaasbeek2026_serology.csv"
        self.assertTrue(sero_p.is_file())
        df = pd.read_csv(sero_p)
        xsec = df[df["record_type"] == "cross_sectional_multicutoff"]
        self.assertEqual(len(xsec), 12)
        sums = (xsec["pct_lt50_iu_ml"] + xsec["pct_50_100_iu_ml"] + xsec["pct_ge100_iu_ml"]).to_numpy()
        np.testing.assert_allclose(sums, 100.0, atol=0.05)

        x_6_18 = xsec[xsec["age_group"] == "6-18y"].set_index("survey_label")
        self.assertAlmostEqual(float(x_6_18.loc["PIENTER-Corona (Oct 2024)", "pct_ge100_iu_ml"]), 3.15, delta=0.05)
        self.assertEqual(int(x_6_18.loc["PIENTER-Corona (Oct 2024)", "n_participants"]), 64)
        self.assertAlmostEqual(float(x_6_18.loc["PIENTER-3 (2016/2017)", "pct_ge100_iu_ml"]), 10.95, delta=0.05)
        self.assertEqual(int(x_6_18.loc["PIENTER-3 (2016/2017)", "n_participants"]), 845)

        u05_sum = json.loads((REPO_ROOT / "results/nc_upgrades/u05_summary.json").read_text(encoding="utf-8"))
        nld = u05_sum["netherlands_ridge_transfer"]
        self.assertEqual(nld["n_ridge_cells"], 9)
        self.assertIn("Prem et al. 2021", nld["contact_matrix_source"])
        self.assertIn("NLD", nld["contact_matrix_source"])
        self.assertAlmostEqual(nld["oct24_6_18y_obs_ge100_pct"], 3.15, delta=0.05)
        self.assertAlmostEqual(nld["pienter3_6_18y_obs_ge100_pct"], 10.95, delta=0.05)
        self.assertGreater(nld["monthly_log_corr_range"][0], 0.94)
        self.assertLess(nld["pred_2025_collapse_pct_range"][1], -90.0)
        # All-age 2-yr cumulative incidence prediction overlaps empirical 95% CI (4.4-8.2%)
        self.assertGreaterEqual(nld["pred_2yr_cum_all_age_pct_range"][0], 4.4)
        self.assertLessEqual(nld["pred_2yr_cum_all_age_pct_range"][1], 8.6)
        # Static cross-sectional estimator severely underestimates longitudinal 6-18y resurgence truth (~0.18x)
        self.assertLess(nld["static_cat_oct24_6_18y_ann_pct"] / nld["obs_12m_resurg_6_18y_pct"], 0.25)

        # PIENTER-3 platform-anchored calibration sensitivity
        p3_csv = REPO_ROOT / "results/nc_upgrades/u05_netherlands_pienter3_platform_sensitivity.csv"
        self.assertTrue(p3_csv.is_file())
        self.assertEqual(len(pd.read_csv(p3_csv)), 72)
        p3_s = u05_sum["pienter3_platform_anchored_sensitivity"]
        self.assertLess(
            p3_s["pienter3_2016_2017_mae_ge100_pp"]["pienter3_anchored"],
            p3_s["pienter3_2016_2017_mae_ge100_pp"]["raw_zero_refit"],
        )
        self.assertGreater(
            p3_s["heldout_oct2024_mae_ge100_pp"]["pienter3_anchored"],
            p3_s["heldout_oct2024_mae_ge100_pp"]["raw_zero_refit"],
        )

    def test_heldout_yiwu_active_surveillance_and_who_jrf_collapse(self) -> None:
        u05_sum = json.loads((REPO_ROOT / "results/nc_upgrades/u05_summary.json").read_text(encoding="utf-8"))
        yw = u05_sum["yiwu_heldout_active_surveillance"]
        cri_lo, cri_hi = yw["obs_all_age_95cri"]
        self.assertGreaterEqual(yw["pred_mle_all_age_per_100k"], cri_lo)
        self.assertLessEqual(yw["pred_mle_all_age_per_100k"], cri_hi)
        self.assertAlmostEqual(yw["pred_mle_all_age_per_100k"], yw["obs_all_age_per_100k"], delta=6.0)
        self.assertGreater(
            yw["pred_eta0_rejected_adult_18_64y_per_100k"] / yw["obs_adult_20_59y_per_100k"],
            10.0,
        )

        who_df = pd.read_csv(REPO_ROOT / "data/tables/nc_extval_who_jrf_resurgence_collapse_2016_2025.csv")
        resurg_14 = who_df[who_df["cycle_archetype"] != "2025_delayed_surge"]
        self.assertEqual(len(resurg_14), 14)
        self.assertTrue((resurg_14["change_2025_vs_23_24_peak_pct"] < -50.0).all())
        jpn = who_df[who_df["iso3"] == "JPN"].iloc[0]
        self.assertGreater(float(jpn["change_2025_vs_23_24_peak_pct"]), 1500.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
