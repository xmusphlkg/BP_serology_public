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
        self.assertAlmostEqual(float(p_1000.loc["D1_single_cutoff_100_xsec", "true_reduction_pct"]), 4.05, delta=0.2)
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
            "Fig1_Booster_Paradox_Headline",
            "Fig2_Global_Inequity_Assay_Gaps",
            "Fig3_Waves_Decouple_Seropositivity",
            "Fig4_China_Surge_Infant_Burden",
            "Fig5_CrossNational_Transfer_Validation",
            "Fig6_Infant_Sentinel_Paired_Sera_Solutions",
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

        # Verify Extended Data Figures 1-7 and their physical-mm QA audit
        ed_stems = [
            "EDFig1_NonEquilibrium_Cohort_Lexis_Phase",
            "EDFig2_China_5D_Likelihood_Platform_Calibration",
            "EDFig3_Shandong_Strict_LOPO_Validation",
            "EDFig4_Zhejiang_Individual_MultiAntigen_Audit",
            "EDFig5_ThreeStream_ModelSelection_Hospital_PCR",
            "EDFig6_Additional_International_Validation",
            "EDFig7_Booster_Trajectories_Operating_Boundaries",
        ]
        for stem in ed_stems:
            for ext in (".pdf", ".png"):
                fp = fig_dir / f"{stem}{ext}"
                self.assertTrue(fp.is_file(), f"Missing Extended Data figure: {fp}")
                self.assertGreater(fp.stat().st_size, 20_000, f"Suspiciously small ED figure: {fp}")

        ed_qa_p = REPO_ROOT / "results/nc_tables/nc_ed_figures_qa.tsv"
        self.assertTrue(ed_qa_p.is_file(), "Missing Extended Data physical-mm figure QA audit table!")
        ed_qa_df = pd.read_csv(ed_qa_p, sep="\t")
        self.assertEqual(len(ed_qa_df), 7)
        self.assertTrue(
            (ed_qa_df["width_mm"] > ed_qa_df["height_mm"] * 1.5).all(),
            f"All Extended Data figures must be wide-format landscape (>1.5:1):\n{ed_qa_df[['figure', 'width_mm', 'height_mm']]}",
        )
        self.assertTrue(
            (ed_qa_df["n_out_of_bounds"] == 0).all(),
            f"ED figure text clipping or collision detected:\n{ed_qa_df[['figure', 'n_out_of_bounds', 'oob_detail']]}",
        )

        # Verify data-driven Supplementary Figures S2 & S4-S6 and their physical-mm QA audit
        supp_stems = [
            "SuppFig_S2_Global_Evidence_Quality_Sensitivity",
            "SuppFig_S4_5D_Likelihood_Slices_Cohort_Audit",
            "SuppFig_S5_Continuous_Profile_Sensitivity",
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

    def test_u06_russia_sep2025_hangover_and_copurified_booster(self) -> None:
        hng = pd.read_csv(REPO_ROOT / "results/nc_upgrades/u06_russia_spb_2025_hangover.csv")
        strata = hng[hng["record_type"] == "stratum"]
        self.assertEqual(len(strata), 18)
        self.assertEqual(int(strata["n_tot"].sum()), 3525)
        self.assertTrue((strata["k_ge100"] + strata["k_40_100"] == strata["k_ge40"]).all())

        pooled = hng[(hng["record_type"] == "pooled") & (hng["region"] == "Pooled (SPb + LenReg)")].set_index("age_group")
        self.assertEqual(int(pooled.loc[">=6y (screened)", "n_tot"]), 3492)
        self.assertAlmostEqual(float(pooled.loc["6-17y (unboosted)", "pct_ge100"]), 4.14, delta=0.05)
        self.assertAlmostEqual(float(pooled.loc[">=18y (adults)", "pct_ge100"]), 1.06, delta=0.05)
        self.assertAlmostEqual(float(pooled.loc["6-17y (unboosted)", "pct_ge40"]), 15.47, delta=0.05)
        self.assertAlmostEqual(float(pooled.loc[">=6y (screened)", "intermed_share_of_ge40_pct"]), 82.4, delta=0.2)

        cmp = pd.read_csv(REPO_ROOT / "results/nc_upgrades/u06_copurified_vs_component_booster.csv")
        self.assertEqual(len(cmp), 2)
        self.assertTrue((cmp["true_inf_change_pct"] < -3.0).all())
        self.assertTrue((cmp["p100_raw_change_vs_s0_pct"] > 5.0).all())
        self.assertTrue((cmp["p40_raw_change_vs_s0_pct"] > 15.0).all())
        copur = cmp[cmp["formulation"].str.contains("co-purified", case=False)].iloc[0]
        self.assertAlmostEqual(float(copur["day28_gmc_iu_ml"]), 51.95, delta=0.05)
        self.assertAlmostEqual(float(copur["day28_pred_ge20_pct"]), 85.8, delta=0.3)
        self.assertAlmostEqual(float(copur["p100_raw_change_vs_s0_pct"]), 9.21, delta=0.15)
        self.assertAlmostEqual(float(copur["p40_raw_change_vs_s0_pct"]), 17.03, delta=0.15)


class TestPeerReviewExtensionsU07(unittest.TestCase):
    """Verify all u07a-u07e peer-review robustness, dynamic comparator, empirical PPV, OSSE & Rank 1 Fig 6 invariants."""

    EXPECTED_U07_CSVS = (
        "u07a_continuous_profiles.csv",
        "u07a_unequal_rw_split.csv",
        "u07a_global_fixed_param_sensitivity.csv",
        "u07a_etab0_age_reporting_counterfactual.csv",
        "u07a_assay_offset_profile_ci.csv",
        "u07a_within_cutoff_and_free_tail.csv",
        "u07b_dynamic_comparator_benchmark.csv",
        "u07b_expanded_misspec_e7_e8.csv",
        "u07c_strict_shandong_lopo.csv",
        "u07c_strict_shandong_lopo_annual.csv",
        "u07c_shandong_baseline_comparison.csv",
        "u07c_pienter_empirical_ppv.csv",
        "u07c_pienter_fig4_exact_cis.csv",
        "u07c_pcr_volume_constrained_mrbp.csv",
        "u07c_testing_fatigue_2025_counterfactual.csv",
        "u07c_metareg_fixed_cutoff_year.csv",
        "u07d_copurified_osse_accuracy.csv",
        "u07d_copurified_osse_power.csv",
        "u07d_rank1_component_osse_accuracy.csv",
        "u07d_rank1_component_osse_power.csv",
        "u07d_ridge9_schedule_and_inversion.csv",
        "u07d_booster_mechanism_sensitivity.csv",
        "u07e_rank1_forward_2025_2032_trajectories.csv",
        "u07e_rank1_yearly_estimates_N1000.csv",
        "u07e_rank1_iga_prior_sensitivity_sweep.csv",
    )
    EXPECTED_U07_JSONS = (
        "u07a_summary.json",
        "u07b_summary.json",
        "u07c_summary.json",
        "u07d_summary.json",
        "u07e_summary.json",
    )

    def test_u07_all_deliverables_exist_and_zero_nan_inf(self) -> None:
        nc_dir = REPO_ROOT / "results/nc_upgrades"
        for fname in self.EXPECTED_U07_CSVS:
            fp = nc_dir / fname
            self.assertTrue(fp.is_file(), f"Missing u07 CSV deliverable: {fp}")
            df = pd.read_csv(fp)
            self.assertGreater(len(df), 0, f"Empty u07 CSV: {fp}")
            num = df.select_dtypes(include=[np.number])
            if num.shape[1] > 0:
                self.assertEqual(int(num.isna().sum().sum()), 0, f"NaN detected in {fname}")
                self.assertEqual(int(np.isinf(num.to_numpy()).sum()), 0, f"Inf detected in {fname}")

        for fname in self.EXPECTED_U07_JSONS:
            fp = nc_dir / fname
            self.assertTrue(fp.is_file(), f"Missing u07 JSON summary: {fp}")
            data = json.loads(fp.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)
            self.assertGreater(len(data), 0)

    def test_u07a_continuous_profiles_and_global_sensitivity(self) -> None:
        nc_dir = REPO_ROOT / "results/nc_upgrades"
        s7a = json.loads((nc_dir / "u07a_summary.json").read_text(encoding="utf-8"))
        a1 = s7a["analysis_1_continuous_profiles"]

        ci_10 = a1["D_R_profile_psi_le_1p0_bounds"]["ci95_1d_delta192"]
        ci_12 = a1["D_R_profile_psi_le_1p2_bounds"]["ci95_1d_delta192"]
        self.assertFalse(ci_10["lower_at_grid_edge"])
        self.assertFalse(ci_10["upper_at_grid_edge"])
        self.assertFalse(ci_12["lower_at_grid_edge"])
        self.assertFalse(ci_12["upper_at_grid_edge"])
        self.assertAlmostEqual(float(ci_10["lower"]), 44.43, delta=0.2)
        self.assertAlmostEqual(float(ci_10["upper"]), 88.79, delta=0.2)
        self.assertAlmostEqual(float(ci_12["lower"]), 48.96, delta=0.2)
        self.assertAlmostEqual(float(ci_12["upper"]), 102.92, delta=0.2)
        self.assertLess(float(a1["exact_lrt_eta_b_eq_0"]["vs_psi_le_1p2_mle"]["p_1df"]), 1e-4)

        sens = pd.read_csv(nc_dir / "u07a_global_fixed_param_sensitivity.csv")
        self.assertEqual(len(sens), 20)
        self.assertTrue((sens["hysteresis_D_2021"] > 2.5).all())
        self.assertTrue((sens["hysteresis_D_2024"] < 0.55).all())
        self.assertTrue((sens["hysteresis_D_2025"] > 5.0).all())
        self.assertTrue((sens["ppv_18_39y_fold_swing"] > 10.0).all())
        self.assertTrue((sens["collapse_2025_pct"] > 90.0).all())

    def test_u07b_tvfoi_comparators_and_e7_e8_misspec_hierarchy(self) -> None:
        nc_dir = REPO_ROOT / "results/nc_upgrades"
        base = pd.read_csv(nc_dir / "u07b_dynamic_comparator_benchmark.csv")
        base_aa = base[base["stratum"] == "all_ages"].groupby("estimator")["rel_rmse_pct"].mean()

        for sero_only in (
            "E1_static_serocatalytic",
            "E2_steady_state_ppv_domenech2025",
            "E_tvFoI_100",
            "E_tvFoI_100_ppv",
            "E_tvFoI_multi",
            "E_tvFoI_multi_ppv",
        ):
            self.assertGreater(float(base_aa[sero_only]), 100.0, f"{sero_only} unexpectedly <= 100% rRMSE")
        self.assertAlmostEqual(float(base_aa["E_tvFoI_multi_ppv"]), 103.32, delta=0.5)
        self.assertLess(float(base_aa["E5_lagrangian_blind_epistemic"]), 25.0)

        e78 = pd.read_csv(nc_dir / "u07b_expanded_misspec_e7_e8.csv")
        e78_aa = e78[e78["stratum"] == "all_ages"].groupby(["scenario", "estimator"])["rel_rmse_pct"].mean()
        for scen in ("E7_breakthrough_fast_decay", "E8_spatial_12prov_metapop"):
            self.assertGreater(float(e78_aa[(scen, "E1_static_serocatalytic")]), 200.0)
            self.assertGreater(float(e78_aa[(scen, "E2_steady_state_ppv_domenech2025")]), 120.0)
            self.assertGreater(float(e78_aa[(scen, "E_tvFoI_100_ppv")]), 100.0)
            self.assertLess(float(e78_aa[(scen, "E5_lagrangian_blind_epistemic")]), 25.0)

    def test_u07c_pienter_empirical_ppv_shandong_lopo_and_fixed_cutoff_metareg(self) -> None:
        nc_dir = REPO_ROOT / "results/nc_upgrades"

        # 1. Empirical PIENTER-Corona 6-month longitudinal PPV surge (Apr 2024 vs Apr 2023, >=6y)
        ppv = pd.read_csv(nc_dir / "u07c_pienter_empirical_ppv.csv")
        sub = ppv[
            (ppv["age_stratum"] == "Excl_2_5y_ge6y")
            & (ppv["lookback_window"] == "6m_prev_wave")
            & (ppv["fold_criterion"] == ">=4x")
            & (ppv["wave"] == "April 2024")
        ].set_index("cutoff_iu_ml")
        self.assertLess(float(sub.loc[50, "fisher_p_vs_ref"]), 0.01)
        self.assertLess(float(sub.loc[100, "fisher_p_vs_ref"]), 0.01)
        self.assertGreater(float(sub.loc[50, "emp_ppv_pct"]), 45.0)
        self.assertGreater(float(sub.loc[100, "emp_ppv_pct"]), 75.0)

        # 2. Strict Shandong LOPO (excluding both SD serology & SD notifications) beats all baselines on annual MAE
        sd_cmp = pd.read_csv(nc_dir / "u07c_shandong_baseline_comparison.csv")
        baselines = (
            "Baseline1_Constant_NonSD_Pooled",
            "Baseline2_AgeSpecific_NonSD_Overlap",
            "Baseline2b_AgeSpecific_NonSD_Midpoint",
            "Baseline3_LastYear_Persistence",
        )
        for scope in (
            "annual_crude_8yr_2017_2024",
            "annual_crude_7yr_2018_2024",
            "annual_agestd_8yr_2017_2024",
            "annual_agestd_7yr_2018_2024",
        ):
            sc_df = sd_cmp[sd_cmp["eval_scope"] == scope].set_index("model_id")
            strict_mae = float(sc_df.loc["Strict_LOPO_NoSDNotif_Rank1", "mae_pct"])
            for bl in baselines:
                if bl in sc_df.index:
                    self.assertLess(
                        strict_mae,
                        float(sc_df.loc[bl, "mae_pct"]),
                        f"Strict LOPO did not beat {bl} on {scope} MAE!",
                    )

        # 3. Fixed-cutoff >=100 IU/mL meta-regression: assay antigen specificity share > 70%
        mr = pd.read_csv(nc_dir / "u07c_metareg_fixed_cutoff_year.csv")
        for spec_id in ("spec1_fixed_cutoff_100iu_4era", "spec1b_fixed_cutoff_100iu_cont_year"):
            row = mr[(mr["spec_id"] == spec_id) & (mr["block_key"] == "target")].iloc[0]
            self.assertGreater(float(row["shapley_pct_of_r2_m"]), 70.0)

    def test_u07d_copurified_and_component_rank1_osse_and_ridge9(self) -> None:
        nc_dir = REPO_ROOT / "results/nc_upgrades"

        # Verify 2025 schedule ODE invariants (no 0-2m double-counting, no premature >=1y coverage jump)
        self.assertEqual(float(core.VAX_COV_S1[0]), 0.0)
        np.testing.assert_allclose(core.VAX_COV_S1[2:], core.VAX_COV_S0[2:], atol=1e-12)
        np.testing.assert_allclose(core.TGT_DIST_S1[2:], core.TGT_DIST_S0[2:], atol=1e-12)

        r9 = pd.read_csv(nc_dir / "u07d_ridge9_schedule_and_inversion.csv")
        self.assertEqual(len(r9), 9)
        self.assertTrue((r9["inf_5_9y_2027_2032_chg_pct"] < -1.0).all())
        self.assertTrue((r9["copur_p100_raw_chg_pct"] > 5.0).all())
        self.assertTrue((r9["comp_p100_raw_chg_pct"] > 40.0).all())

        cop = pd.read_csv(nc_dir / "u07d_copurified_osse_power.csv")
        cmp = pd.read_csv(nc_dir / "u07d_rank1_component_osse_power.csv")

        r1_cop = cop[
            (cop["param_set"] == "Rank1_Global_MLE_dr80_eta0.95_psi1.00")
            & (cop["target_stratum"] == "policy_effect_5_9y_2027_2032")
        ]
        r1_cmp = cmp[
            (cmp["param_set"] == "Rank1_Global_MLE_dr80_eta0.95_psi1.00")
            & (cmp["target_stratum"] == "policy_effect_5_9y_2027_2032")
        ]

        self.assertTrue(
            (r1_cop[r1_cop["design"] == "D1_single_cutoff_100_xsec"]["sign_reversal_rr_gt1_pct"] > 60.0).all()
        )
        self.assertTrue(
            (r1_cop[r1_cop["design"] == "D1_ge40_single_cutoff_40_xsec"]["sign_reversal_rr_gt1_pct"] > 80.0).all()
        )
        self.assertTrue(
            (r1_cmp[r1_cmp["design"] == "D1_single_cutoff_100_xsec"]["sign_reversal_rr_gt1_pct"] >= 95.0).all()
        )
        self.assertTrue(
            (
                r1_cmp[
                    (r1_cmp["design"] == "D1_single_cutoff_100_xsec") & (r1_cmp["sample_size_N"] >= 1000)
                ]["false_alarm_significant_increase_pct"]
                > 50.0
            ).all()
        )
        self.assertTrue(
            (r1_cop[r1_cop["design"] == "D4_paired_12m_dual_marker"]["false_alarm_significant_increase_pct"] < 2.5).all()
        )
        self.assertTrue(
            (r1_cmp[r1_cmp["design"] == "D4_paired_12m_dual_marker"]["false_alarm_significant_increase_pct"] < 2.5).all()
        )

    def test_u07e_rank1_fig6_unification_invariants(self) -> None:
        nc_dir = REPO_ROOT / "results/nc_upgrades"

        fwd = pd.read_csv(nc_dir / "u07e_rank1_forward_2025_2032_trajectories.csv")
        r9_r1 = pd.read_csv(nc_dir / "u07d_ridge9_schedule_and_inversion.csv").iloc[0]
        self.assertEqual(sorted(fwd["year"].unique().tolist()), list(range(2025, 2033)))
        s0_59 = fwd[(fwd["schedule_arm"] == "S0_old_3_4_5_18m") & (fwd["age_key"] == "child_5_9y") & (fwd["year"] >= 2027)]
        s1_59 = fwd[(fwd["schedule_arm"] == "S1_new_2_4_6_18m_plus_6y_booster") & (fwd["age_key"] == "child_5_9y") & (fwd["year"] >= 2027)]
        self.assertAlmostEqual(float(s0_59["p100_copurified_raw_pct"].mean()), float(r9_r1["copur_p100_s0_raw_pct"]), delta=1e-6)
        self.assertAlmostEqual(float(s1_59["p100_copurified_raw_pct"].mean()), float(r9_r1["copur_p100_s1_raw_pct"]), delta=1e-6)
        self.assertAlmostEqual(float(s1_59["p100_raw_with_vax_pct"].mean()), float(r9_r1["comp_p100_s1_raw_pct"]), delta=1e-6)

        yr = pd.read_csv(nc_dir / "u07e_rank1_yearly_estimates_N1000.csv")
        self.assertEqual(
            set(yr["booster_formulation"].unique()),
            {"component_purified_DTaP", "copurified_DTaP_Tang2025"},
        )
        for req_des in (
            "D1_single_cutoff_100_xsec",
            "D1_single_cutoff_40_xsec",
            "D3_repeat_xsec_lagrangian_deconv",
            "D4_paired_12m_dual_marker",
        ):
            self.assertIn(req_des, set(yr["design"].unique()))

        u03_iga = pd.read_csv(nc_dir / "u03_iga_prior_sensitivity_sweep.csv")
        u07e_iga = pd.read_csv(nc_dir / "u07e_rank1_iga_prior_sensitivity_sweep.csv")
        self.assertEqual(list(u07e_iga.columns), list(u03_iga.columns))
        self.assertEqual(len(u07e_iga), 66)
        self.assertEqual(int(u07e_iga.isna().sum().sum()), 0)
        non_d1 = u07e_iga[u07e_iga["design"] != "D1_single_cutoff_100_xsec"]
        self.assertEqual(len(non_d1), 64)
        self.assertTrue(non_d1["beats_d1_5_9y_bias_and_rmse"].all())

        s7e = json.loads((nc_dir / "u07e_summary.json").read_text(encoding="utf-8"))
        self.assertLess(float(s7e["verification"]["ridge9_row1_inversion_max_abs_diff"]), 1e-10)
        self.assertLess(float(s7e["verification"]["u07d_n1000_yearly_vs_accuracy_max_abs_diff"]), 1e-9)

    def test_u08_zhejiang_individual_audit_zero_pii_and_invariants(self) -> None:
        nc_dir = REPO_ROOT / "results/nc_upgrades"
        u08_csvs = (
            "u08_zj2020_multicutoff_tail.csv",
            "u08_zj2020_multiantigen_coelevation.csv",
            "u08_zj2020_city_overdispersion.csv",
            "u08_zj2020_age_waning_discontinuity.csv",
        )
        forbidden_pii = {"name", "birthday", "id", "phone", "address"}

        dfs = {}
        for fname in u08_csvs:
            fp = nc_dir / fname
            self.assertTrue(fp.is_file(), f"Missing u08 CSV deliverable: {fp}")
            df = pd.read_csv(fp)
            self.assertGreater(len(df), 0, f"Empty u08 CSV: {fp}")
            dfs[fname] = df

            # Zero PII columns (exact or underscore-delimited token)
            for col in df.columns:
                col_l = str(col).lower()
                tokens = set(col_l.split("_"))
                self.assertNotIn(col_l, forbidden_pii, f"PII column {col!r} leaked in {fname}!")
                self.assertFalse(
                    tokens & forbidden_pii,
                    f"PII column token {tokens & forbidden_pii} leaked in {fname} ({col!r})!",
                )

            # Zero Infs across all numeric columns; zero NaNs across all non-optional columns
            num = df.select_dtypes(include=[np.number])
            if num.shape[1] > 0:
                self.assertEqual(
                    int(np.isinf(num.to_numpy(dtype=float)).sum()),
                    0,
                    f"Inf detected in {fname}",
                )
            if fname == "u08_zj2020_multicutoff_tail.csv":
                eq_cols = {"ecdc_eq_ratio_vs_100", "serion_eq_ratio_vs_100"}
                core_cols = [c for c in df.columns if c not in eq_cols]
                self.assertEqual(int(df[core_cols].isna().sum().sum()), 0, f"NaN in core cols of {fname}")
                eq_sub = df[df["cutoff_iu_ml"].isin([5.0, 40.0, 80.0, 100.0])]
                self.assertEqual(int(eq_sub[list(eq_cols)].isna().sum().sum()), 0, f"Missing kernel ratio in {fname}")
            else:
                self.assertEqual(int(df.isna().sum().sum()), 0, f"NaN detected in {fname}")

        sum_p = nc_dir / "u08_zj2020_audit_summary.json"
        self.assertTrue(sum_p.is_file(), f"Missing u08 summary JSON: {sum_p}")
        s8 = json.loads(sum_p.read_text(encoding="utf-8"))
        self.assertIsInstance(s8, dict)

        def _check_no_pii_keys(obj: object) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    self.assertNotIn(str(k).lower(), forbidden_pii, f"PII key {k!r} leaked in u08 JSON!")
                    _check_no_pii_keys(v)
            elif isinstance(obj, list):
                for item in obj:
                    _check_no_pii_keys(item)

        _check_no_pii_keys(s8)

        # Exact quantitative invariants
        self.assertEqual(int(s8["n_total"]), 4459)
        self.assertEqual(int(s8["n_ge5y"]), 2912)
        self.assertEqual(int(s8["n_lt5y"]), 1547)

        mc_s = s8["multicutoff_ge5y"]
        self.assertAlmostEqual(float(mc_s["ratio_40_100"]), 4.45, places=2)
        self.assertEqual([round(float(x), 2) for x in mc_s["ratio_40_100_ci95"]], [2.87, 8.83])

        mc_df = dfs["u08_zj2020_multicutoff_tail.csv"]
        r40 = mc_df[mc_df["cutoff_iu_ml"] == 40.0].iloc[0]
        self.assertAlmostEqual(float(r40["ratio_vs_100"]), 4.45, delta=0.01)
        self.assertAlmostEqual(float(r40["ratio_ci_lo"]), 2.87, delta=0.01)
        self.assertAlmostEqual(float(r40["ratio_ci_hi"]), 8.83, delta=0.01)

        self.assertAlmostEqual(float(s8["within_lt5y_waning"]["half_life_yr"]), 1.87, places=2)
        m_bb_ge40 = float(s8["spatial_11cities_ge5y"]["betabinom_by_cutoff"]["ge40"]["M_bb"])
        self.assertAlmostEqual(m_bb_ge40, 208.0, delta=1.0)

        city_df = dfs["u08_zj2020_city_overdispersion.csv"]
        self.assertEqual(len(city_df), 11)
        self.assertEqual(int(city_df["n_tot"].sum()), 2912)
        ma_df = dfs["u08_zj2020_multiantigen_coelevation.csv"]
        self.assertEqual(len(ma_df), 5)
        self.assertEqual(int(ma_df["n_tot"].sum()), 2912)

        # Welch log10 GMCR 95% CIs present and finite
        ma_s = s8["multiantigen_ge5y"]
        for val_k, ci_k, expect_gt1 in (
            ("fha_gmcr_40_79_vs_lt20", "fha_gmcr_40_79_vs_lt20_ci95", True),
            ("prn_gmcr_40_79_vs_lt20", "prn_gmcr_40_79_vs_lt20_ci95", True),
            ("fha_gmcr_ge100_vs_lt20", "fha_gmcr_ge100_vs_lt20_ci95", True),
            ("prn_gmcr_ge100_vs_lt20", "prn_gmcr_ge100_vs_lt20_ci95", False),
        ):
            self.assertIn(val_k, ma_s)
            self.assertIn(ci_k, ma_s)
            val = float(ma_s[val_k])
            lo, hi = float(ma_s[ci_k][0]), float(ma_s[ci_k][1])
            self.assertLess(lo, val)
            self.assertLess(val, hi)
            if expect_gt1:
                self.assertGreater(lo, 1.0)

    def test_u10_formal_epidemiological_ratios_and_typing(self) -> None:
        nc_dir = REPO_ROOT / "results/nc_upgrades"
        csv_p = nc_dir / "u10_formal_epidemiological_ratios.csv"
        json_p = nc_dir / "u10_formal_epidemiological_ratios.json"
        self.assertTrue(csv_p.is_file(), f"Missing u10 CSV: {csv_p}")
        self.assertTrue(json_p.is_file(), f"Missing u10 JSON: {json_p}")

        df = pd.read_csv(csv_p)
        s10 = json.loads(json_p.read_text(encoding="utf-8"))
        m = s10["metrics_by_id"]

        # Strict separation between epidemiological_ratio, calibration_bias_metric, operational_ratio
        self.assertEqual(
            set(df["construct_class"].unique()),
            {"epidemiological_ratio", "calibration_bias_metric", "operational_ratio"},
        )
        # Calibration metrics must never be typed as IRR/RR/PR/OR
        cal = df[df["construct_class"] == "calibration_bias_metric"]
        self.assertTrue(set(cal["metric_type"]).issubset({"distortion_ratio_D", "predicted_to_observed_ratio"}))
        # Operational ratios must never be typed as IRR/RR/PR/OR
        ops = df[df["construct_class"] == "operational_ratio"]
        self.assertTrue(set(ops["metric_type"]).issubset({"test_volume_ratio", "case_count_ratio"}))

        # Exact verified quantitative benchmarks
        self.assertAlmostEqual(float(m["CHN_5_9y_NOTIF_IRR_2024_vs_2021"]["estimate"]), 89.08, delta=0.05)
        self.assertAlmostEqual(float(m["EU18_TTX_TOP5_VS_LT95_PT100_PR"]["estimate"]), 1.970, delta=0.005)
        self.assertAlmostEqual(float(m["EU18_TTX_TOP5_VS_LT95_PT100_PR"]["ci95_lo"]), 1.495, delta=0.02)
        self.assertAlmostEqual(float(m["EU18_TTX_TOP5_VS_LT95_PT100_PR"]["ci95_hi"]), 2.578, delta=0.02)
        self.assertAlmostEqual(float(m["RUS_SEP2025_6_17y_VS_ADULT_GE100_PR"]["estimate"]), 3.923, delta=0.01)
        self.assertAlmostEqual(float(m["NLD_PIENTER_GE6y_PPV_RATIO_GE50_APR24_VS_APR23"]["estimate"]), 4.703, delta=0.01)
        self.assertGreater(float(m["NLD_PIENTER_GE6y_PPV_RATIO_GE100_APR24_VS_APR23"]["ci95_lo"]), 1.0)
        self.assertAlmostEqual(float(m["META60_WHOLECELL_VS_PT_OR"]["estimate"]), 4.773, delta=0.02)
        self.assertAlmostEqual(float(m["U02_CHINA_STATIC_DISTORTION_D_2021_TROUGH"]["estimate"]), 3.541, delta=0.01)
        self.assertAlmostEqual(float(m["U02_CHINA_STATIC_DISTORTION_D_2025_POSTWAVE"]["estimate"]), 9.202, delta=0.01)
        # Paired marginal PRs must not have spurious independent CIs
        self.assertIsNone(m["SHAANXI_WHO_RECALIBRATED_VS_NOMINAL_PR"]["ci95_lo"])
        self.assertAlmostEqual(float(m["SHAANXI_WHO_RECALIBRATED_VS_NOMINAL_PR"]["estimate"]), 3.190, delta=0.005)
        self.assertIsNone(m["KOREA_INHOUSE_VS_WHO_MARGINAL_PR"]["ci95_lo"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
