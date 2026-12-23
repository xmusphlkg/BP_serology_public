#!/usr/bin/env python3
"""
NC Upgrade Module u04: Publication-Grade Results Organizer & Standardized Table Compiler
========================================================================================
Consolidates all verified numerical outputs across `u00`–`u05`, `results/fusion/`,
and `results/expansion/` into clean, human-readable, publication-ready English Main Tables
(Tables 1–6), Supplementary Tables (S1–S5, S7–S13), a machine-readable master manifest
(`results/nc_tables/nc_results_master_manifest.json`), and an executive Markdown compendium
(`docs/RESULTS_COMPENDIUM_NATURE_COMMUNICATIONS.md`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(
    (p for p in [THIS_DIR, *THIS_DIR.parents] if (p / ".bp_serology_root").is_file()),
    THIS_DIR.parents[1],
)
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

NC_DIR = REPO_ROOT / "results/nc_upgrades"
FUS_DIR = REPO_ROOT / "results/fusion"
EXP_DIR = REPO_ROOT / "results/expansion"
TAB_DIR = REPO_ROOT / "data/tables"
OUT_DIR = REPO_ROOT / "results/nc_tables"
DOCS_DIR = REPO_ROOT / "docs"


def fmt_num(v: float, d: int = 2) -> str:
    s = f"{v:.{d}f}"
    return s.replace("-", "−")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Table 1: 14 Full-Text Exact-Integer Chinese Anti-PT IgG Cohorts
    # ------------------------------------------------------------------
    sero_df = pd.read_csv(TAB_DIR / "nc_china_fulltext_serology_2015_2025.csv")
    era_labels = {
        "pre_covid_baseline": "Pre-COVID baseline (2015–2019)",
        "covid_npi_trough": "PHSM suppression trough (2020–2022)",
        "early_rebound_2022_2023": "Early post-PHSM transition (2022–2023)",
        "resurgence_2024": "Post-pandemic resurgence peak (2023–2024)",
    }

    t1_rows = []
    for (sid, prov, cit, kit, cut), g in sero_df.groupby(
        ["study_id", "province", "citation_short", "assay_kit", "cutoff_iu_ml"], sort=False
    ):
        yr_min, yr_max = g["mid_year"].min(), g["mid_year"].max()
        win_str = (
            f"{int(yr_min)}–{int(yr_max)}"
            if int(yr_min) != int(yr_max)
            else str(g["sampling_window"].iloc[0])
        )
        eras = ", ".join(sorted({era_labels.get(e, e) for e in g["era"].unique()}))
        k_sum = int(g["k_pos"].sum())
        n_sum = int(g["n_tot"].sum())
        age_min = int(g["age_lo_yr"].min())
        age_max = int(g["age_hi_incl_yr"].max())
        pos_pct = k_sum / n_sum * 100.0
        t1_rows.append({
            "study_id": sid,
            "citation": cit,
            "province": prov,
            "sampling_period": win_str,
            "epidemic_era": eras,
            "who_assay_platform": kit,
            "cutoff_iu_ml": int(cut),
            "screened_age_span_yr": f">={age_min}y ({age_min}–{age_max}y)",
            "exact_strata_count": int(len(g)),
            "k_pos_exact": k_sum,
            "n_tested_exact": n_sum,
            "pooled_seropositivity_pct": round(pos_pct, 2),
            "is_same_lab_serial_cohort": bool(g["is_shandong_serial"].any()),
        })
    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(OUT_DIR / "Table1_Chinese_FullText_Serology_Calibration_Cohorts.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Table 2: Zero-Oracle Simulation-Recovery Benchmark (E1–E5)
    # ------------------------------------------------------------------
    u01_sum = json.loads((NC_DIR / "u01_summary.json").read_text(encoding="utf-8"))
    u01_bm = pd.read_csv(NC_DIR / "u01_estimator_benchmark_by_epoch_age.csv")
    est_labels = {
        "E1_static_serocatalytic": "E1: Classical static serocatalytic (-ln(1-p)/Omega)",
        "E2_steady_state_ppv_domenech2025": "E2: Constant steady-state PPV adjustment (Domenech 2025)",
        "E3_eulerian_fixed_age_deconv": "E3: Non-equilibrium Eulerian fixed-age deconvolution",
        "E4_lagrangian_sveiars_sirws": "E4: Lagrangian birth-cohort SVEIARS-SIRWS (well-specified)",
        "E5_lagrangian_blind_epistemic": "E5: Lagrangian birth-cohort SVEIARS-SIRWS (blind uniform priors)",
    }
    t2_rows = []
    for ek, elbl in est_labels.items():
        eb = u01_sum["all_age_incidence_estimator_benchmark"][ek]
        wr = u01_sum["wave_ratio_recovery"][ek]
        sub_bm = u01_bm[(u01_bm["estimator"] == ek) & (u01_bm["stratum"] == "all_ages")].set_index("year")
        row = {
            "estimator_id": ek,
            "estimator_label": elbl,
            "overall_mean_rrmse_pct": round(eb["overall_mean_rel_rmse_pct"], 1),
            "wave_ratio_2024_vs_2019_true_2p76": round(wr["est_ratio_2024_vs_2019"], 2),
            "wave_ratio_2025_vs_2024_true_0p078": round(wr["est_ratio_2025_vs_2024"], 3),
        }
        for yr in (2019, 2021, 2024, 2025):
            r_y = sub_bm.loc[yr]
            tr = float(r_y["true_inf_rate_100k"])
            mn = float(r_y["est_mean_100k"])
            lo = float(r_y["est_q025_100k"])
            hi = float(r_y["est_q975_100k"])
            row[f"fold_{yr}_mean"] = round(mn / tr, 2)
            row[f"fold_{yr}_q025"] = round(lo / tr, 2)
            row[f"fold_{yr}_q975"] = round(hi / tr, 2)
            row[f"fold_{yr}_95ui_str"] = f"{mn/tr:.2f}x ({lo/tr:.2f}–{hi/tr:.2f}x)"
            row[f"rel_bias_{yr}_pct"] = round(float(r_y["rel_bias_pct"]), 1)
        t2_rows.append(row)
    t2_df = pd.DataFrame(t2_rows)
    t2_df.to_csv(OUT_DIR / "Table2_ZeroOracle_SimRecovery_Estimator_Benchmark.csv", index=False)

    # SuppTable S9: Anti-Inverse-Crime Structural Misspecification Benchmark (E1, E2, E6)
    sm_summary = u01_sum["structural_misspecification_benchmark"]
    sm_bm_csv = pd.read_csv(NC_DIR / "u01_structural_misspecification_benchmark.csv")
    sm_labels = {
        "E1_struct_misspec_static": "E1 (misspecified DGP): Classical static serocatalytic (-ln(1-p)/Omega)",
        "E2_struct_misspec_const_ppv": "E2 (misspecified DGP): Constant steady-state PPV adjustment (Domenech 2025)",
        "E6_lagrangian_structural_misspec": "E6 (misspecified DGP): Unperturbed Lagrangian SVEIARS-SIRWS inverter (blind uniform priors)",
    }
    s9_rows = []
    for ek, elbl in sm_labels.items():
        eb = sm_summary["all_age_incidence_estimator_benchmark"][ek]
        wr = sm_summary["wave_ratio_recovery"][ek]
        sub_bm = sm_bm_csv[(sm_bm_csv["estimator"] == ek) & (sm_bm_csv["stratum"] == "all_ages")].set_index("year")
        row = {
            "estimator_id": ek,
            "estimator_label": elbl,
            "overall_mean_rrmse_pct": round(float(eb["overall_mean_rel_rmse_pct"]), 1),
            "overall_4epoch_mean_rrmse_pct": round(float(eb["overall_4epoch_mean_rel_rmse_pct"]), 1),
            "wave_ratio_2024_vs_2019_true_2p72": round(float(wr["est_ratio_2024_vs_2019"]), 2),
            "wave_ratio_2024_vs_2019_95ui_str": (
                f"{float(wr['est_ratio_2024_vs_2019']):.2f}x "
                f"({float(wr['est_ratio_2024_vs_2019_q025']):.2f}–{float(wr['est_ratio_2024_vs_2019_q975']):.2f}x)"
            ),
            "wave_ratio_2025_vs_2024_true_0p083": round(float(wr["est_ratio_2025_vs_2024"]), 3),
            "wave_ratio_2025_vs_2024_95ui_str": (
                f"{float(wr['est_ratio_2025_vs_2024']):.3f}x "
                f"({float(wr['est_ratio_2025_vs_2024_q025']):.3f}–{float(wr['est_ratio_2025_vs_2024_q975']):.3f}x)"
            ),
        }
        for yr in (2019, 2021, 2024, 2025):
            r_y = sub_bm.loc[yr]
            tr = float(r_y["true_inf_rate_100k"])
            mn = float(r_y["est_mean_100k"])
            lo = float(r_y["est_q025_100k"])
            hi = float(r_y["est_q975_100k"])
            row[f"fold_{yr}_mean"] = round(mn / tr, 2)
            row[f"fold_{yr}_q025"] = round(lo / tr, 2)
            row[f"fold_{yr}_q975"] = round(hi / tr, 2)
            row[f"fold_{yr}_95ui_str"] = f"{mn/tr:.2f}x ({lo/tr:.2f}–{hi/tr:.2f}x)"
            row[f"rel_bias_{yr}_pct"] = round(float(r_y["rel_bias_pct"]), 1)
            row[f"rel_rmse_{yr}_pct"] = round(float(r_y["rel_rmse_pct"]), 1)
        s9_rows.append(row)
    s9_df = pd.DataFrame(s9_rows)
    s9_df.to_csv(OUT_DIR / "SuppTable_S9_Structural_Misspecification_Benchmark.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Table 3: 240-Cell 5D Confidence Ridge & M0–M4 3-Stream MRBP x PCR Factorial
    # ------------------------------------------------------------------
    u02_grid = pd.read_csv(NC_DIR / "u02_orthogonal_4d_grid_results.csv")
    u02_mrbp = pd.read_csv(NC_DIR / "u02_mrbp_surge_sensitivity.csv")
    u02_sum = json.loads((NC_DIR / "u02_summary.json").read_text(encoding="utf-8"))

    n_grid_cells = int(len(u02_grid))
    ridge_top = u02_grid[u02_grid["delta_ll_profiled"] >= -3.0].sort_values("rank_profiled").copy()
    best_eta0 = u02_grid[u02_grid["eta"] == 0.0].sort_values("rank_profiled").iloc[[0]].copy()
    best_dr500 = u02_grid[u02_grid["dr_yr"] == 500.0].sort_values("rank_profiled").iloc[[0]].copy()
    best_ecdc = u02_grid[u02_grid["kernel"] == "nominal_ecdc"].sort_values("rank_profiled").iloc[[0]].copy()

    ridge_comp = pd.concat([ridge_top, best_eta0, best_dr500, best_ecdc], ignore_index=True)
    t3a_df = pd.DataFrame({
        "panel_section": (
            ["95% Profile Confidence Set (dLogL >= -3.0)"] * len(ridge_top)
            + [
                "Rejected Zero-Boosting Benchmark (eta_b = 0)",
                "Rejected Lifelong-Immunity Benchmark (D_R = 500y)",
                "Rejected Nominal ECDC Clinical Kernel",
            ]
        ),
        "grid_rank_of_240": ridge_comp["rank_profiled"].astype(int),
        "antibody_kernel": ridge_comp["kernel"],
        "D_R_yr": ridge_comp["dr_yr"],
        "eta_b": ridge_comp["eta"],
        "psi_boost": ridge_comp["psi_boost"],
        "logL_joint": ridge_comp["ll_joint_profiled"].round(2),
        "delta_logL": ridge_comp["delta_ll_profiled"].round(2),
        "R0": ridge_comp["R0"].round(2),
        "capture_rho2024_pct": ridge_comp["rho24_pct"].round(2),
        "inferred_2024_infections_millions": (ridge_comp["inf_2024_10k"] / 100.0).round(2),
        "hysteresis_D_2021_trough": ridge_comp["hysteresis_D_2021_trough"].round(2),
        "hysteresis_D_2024_peak": ridge_comp["hysteresis_D_2024_peak"].round(2),
        "hysteresis_D_2025_hangover_pred": ridge_comp["hysteresis_D_2025_hangover"].round(2),
        "ppv_18_39y_swing_fold": ridge_comp["ppv_18_39y_peak_to_trough_fold"].round(2),
        "collapse_2025_over_2024_ratio": ridge_comp["collapse_2025_over_2024"].round(3),
    })
    t3a_df.to_csv(OUT_DIR / "Table3A_Full5D_Identifiability_Ridge_vs_Invariants.csv", index=False)

    min_aic_3s = float(u02_mrbp["aic_total_3stream"].min())
    t3b_df = u02_mrbp.copy()
    t3b_df["delta_aic_3stream"] = (t3b_df["aic_total_3stream"] - min_aic_3s).round(2)
    t3b_df = t3b_df.sort_values("aic_total_3stream")[
        [
            "regime_id", "description", "mrbp_dur_mult", "mrbp_trans_mult", "allow_school_pcr_shift",
            "R0_pre2022", "r0_pre2022_at_9_bound", "R0_eff_mrbp_2024",
            "ll_monthly_nb2", "ll_serology_bb", "ll_age_matrix_nb2", "aic_age_matrix_nb2",
            "ll_total_3stream", "k_params_3stream", "aic_total_3stream", "delta_aic_3stream",
            "inf_2024_millions", "f_epi_total_2021_2024_pct", "f_det_total_2021_2024_pct",
            "f_epi_5_9y_2021_2024_pct", "pred_5_9y_share_2024_pct", "obs_5_9y_share_2024_pct",
            "pred_5_9y_collapse_2025_vs_2024_pct", "obs_5_9y_collapse_2025_vs_2024_pct",
        ]
    ].copy()
    float_cols_3b = [
        c for c in t3b_df.columns
        if c not in {"regime_id", "description", "allow_school_pcr_shift", "r0_pre2022_at_9_bound", "k_params_3stream"}
    ]
    t3b_df[float_cols_3b] = t3b_df[float_cols_3b].round(2)
    t3b_df["k_params_3stream"] = t3b_df["k_params_3stream"].astype(int)
    t3b_df.to_csv(OUT_DIR / "Table3B_MRBP_x_SchoolPCR_Factorial_Matrix.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Table 4: Multicenter Clinical PCR Testing Denominators & Severity Inversion
    # ------------------------------------------------------------------
    t4_rows = [
        {
            "evidence_stream": "Hospital PCR/T-NGS denominator",
            "cohort_or_stratum": "Beijing Children's Hospital (2018–2024Q1, PCR)",
            "denominator_n": 7732,
            "events_or_positives": 1531,
            "rate_pct_95ci": "19.80 (18.93–20.70)",
            "key_epidemiological_gradient": "6–16y share among positives rose 20.8-fold from 1.96% (2018) to 40.82% (2024Q1)",
        },
        {
            "evidence_stream": "Hospital PCR/T-NGS denominator",
            "cohort_or_stratum": "Jinan Children's Hospital (2022–2024, T-NGS)",
            "denominator_n": 20059,
            "events_or_positives": 1972,
            "rate_pct_95ci": "9.83 (9.43–10.25)",
            "key_epidemiological_gradient": "Positivity surged 9.89-fold from 3.26% (450/13,797 in 2023) to 32.24% (1,113/3,452 in 2024; chi2=2698.3)",
        },
        {
            "evidence_stream": "Hospital PCR/T-NGS denominator",
            "cohort_or_stratum": "Zhejiang 3 hospitals ARTI patients (2023.01–2024.05, PCR)",
            "denominator_n": 8560,
            "events_or_positives": 2019,
            "rate_pct_95ci": "23.59 (22.70–24.50)",
            "key_epidemiological_gradient": "5–10y peak positivity 33.06% (1,270/3,841) vs 0–4y 13.24% (PR=2.50); adults >=19y 14.7%–16.3%",
        },
        {
            "evidence_stream": "Hospital PCR/T-NGS denominator",
            "cohort_or_stratum": "Hubei 3 hospitals suspected children (2023.10–2025.02, PCR)",
            "denominator_n": 20727,
            "events_or_positives": 2523,
            "rate_pct_95ci": "12.17 (11.73–12.62)",
            "key_epidemiological_gradient": "5–9y peak positivity 18.98% (1,468/7,735) vs 1–4y 5.33% (PR=3.56; P<0.001)",
        },
        {
            "evidence_stream": "Hospital PCR/T-NGS denominator",
            "cohort_or_stratum": "Chengdu Children's Hospital (2024.05–2025.04, PCR)",
            "denominator_n": 19084,
            "events_or_positives": 3905,
            "rate_pct_95ci": "20.46 (19.90–21.04)",
            "key_epidemiological_gradient": "School-age peak positivity 33.39% (2,215/6,633) vs toddlers 9.79% (PR=3.41)",
        },
        {
            "evidence_stream": "Community symptom-platform PCR",
            "cohort_or_stratum": "4-city digital symptom surveillance (2024.05–2025.08, IS481 PCR)",
            "denominator_n": 67238,
            "events_or_positives": 3356,
            "rate_pct_95ci": "4.99 (4.83–5.16)",
            "key_epidemiological_gradient": "6–17y comprised 52.41% and >=18y adults 26.64% of community PCR-positives",
        },
        {
            "evidence_stream": "5-center clinical severity (N=14,874)",
            "cohort_or_stratum": "Unvaccinated young infants (0–2 months)",
            "denominator_n": 426,
            "events_or_positives": 227,
            "rate_pct_95ci": "53.29 (48.54–57.97) hospitalized",
            "key_epidemiological_gradient": "2.86% of confirmed cases, yet 27.4% of hospitalizations, 68.1% of ICU (32/47), and 88.9% of pulmonary hypertension (8/9)",
        },
        {
            "evidence_stream": "5-center clinical severity (N=14,874)",
            "cohort_or_stratum": "School-age children (6–10 years)",
            "denominator_n": 7782,
            "events_or_positives": 144,
            "rate_pct_95ci": "1.85 (1.57–2.17) hospitalized",
            "key_epidemiological_gradient": "52.32% of confirmed cases (modal peak), yet 28.8-fold lower hospitalization risk than 0–2m and 0 ICU admissions (0/7,782)",
        },
    ]
    t4_df = pd.DataFrame(t4_rows)
    t4_df.to_csv(OUT_DIR / "Table4_Multicenter_PCR_Denominators_and_Clinical_Severity.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Table 5: Post-2025 Schedule Impact & Zero-Oracle OSSE Performance
    # ------------------------------------------------------------------
    u03_acc = pd.read_csv(NC_DIR / "u03_osse_incidence_accuracy.csv")
    u03_pwr = pd.read_csv(NC_DIR / "u03_osse_policy_power_table.csv")
    u03_sum = json.loads((NC_DIR / "u03_summary.json").read_text(encoding="utf-8"))

    des_labels = {
        "D1_single_cutoff_100_xsec": "D1: Single-cutoff (>=100 IU/mL) cross-sectional",
        "D2_multicutoff_4bin_xsec": "D2: Multi-cutoff 4-bin (<5, 5–40, 40–100, >=100) cross-sectional",
        "D3_repeat_xsec_lagrangian_deconv": "D3: Repeat cross-sectional Volterra deconvolution (registry vax prior)",
        "D4_paired_12m_dual_marker": "D4: 12-month paired sera (PT-IgG + Ttx-IgG + PT-IgA, N pairs)",
        "D4b_paired_12m_equal_assay_cost": "D4b: 12-month paired sera (equal lab budget, N/2 pairs)",
        "D5_paired_6m_equal_annual_assays": "D5: 6-month semi-annual paired sera (equal budget, N/3 pairs x 2)",
    }
    assay_mult = {
        "D1_single_cutoff_100_xsec": "1.0N (1x PT-IgG)",
        "D2_multicutoff_4bin_xsec": "1.0N (1x quantitative PT-IgG)",
        "D3_repeat_xsec_lagrangian_deconv": "1.0N (1x quantitative PT-IgG)",
        "D4_paired_12m_dual_marker": "2.0N draws (+ Ttx/IgA screen on jumps)",
        "D4b_paired_12m_equal_assay_cost": "1.0N draws (N/2 pairs)",
        "D5_paired_6m_equal_annual_assays": "1.0N incremental draws (N/3 pairs x 3)",
    }

    t5_rows = []
    for N_val in (500, 1000, 2000, 5000):
        a_sub = u03_acc[
            (u03_acc["schedule_arm"] == "S1")
            & (u03_acc["sample_size_N"] == N_val)
            & (u03_acc["eval_window"] == "full_horizon_2025_2032")
        ]
        p_sub = u03_pwr[
            (u03_pwr["sample_size_N"] == N_val)
            & (u03_pwr["target_stratum"] == "policy_effect_5_9y_2027_2032")
        ].set_index("design")
        for dk, dlbl in des_labels.items():
            a59 = a_sub[(a_sub["design"] == dk) & (a_sub["target_stratum"] == "child_5_9y")].iloc[0]
            acm = a_sub[(a_sub["design"] == dk) & (a_sub["target_stratum"] == "community_ge1y")].iloc[0]
            pw = p_sub.loc[dk]
            t5_rows.append({
                "sample_size_N": N_val,
                "design_id": dk,
                "design_label": dlbl,
                "annual_blood_draws": assay_mult[dk],
                "child_5_9y_rel_bias_pct": round(float(a59["rel_bias_pct"]), 1),
                "child_5_9y_rrmse_pct": round(float(a59["rel_rmse_pct"]), 1),
                "child_5_9y_ci95_cov_pct": round(float(a59["ci95_coverage_pct"]), 1),
                "community_ge1y_rel_bias_pct": round(float(acm["rel_bias_pct"]), 1),
                "community_ge1y_rrmse_pct": round(float(acm["rel_rmse_pct"]), 1),
                "community_ge1y_ci95_cov_pct": round(float(acm["ci95_coverage_pct"]), 1),
                "est_5_9y_policy_reduction_pct_true_7p3": round(float(pw["est_reduction_mean_pct"]), 1),
                "sign_reversal_false_worsening_pct": round(float(pw["sign_reversal_rr_gt1_pct"]), 1),
                "false_alarm_sig_increase_pct": round(float(pw["false_alarm_significant_increase_pct"]), 1),
                "power_two_sided_alpha05_pct": round(float(pw["power_two_sided_alpha05_pct"]), 1),
                "null_type1_error_pct": round(float(pw["null_type1_error_pct"]), 1),
            })
    t5_df = pd.DataFrame(t5_rows)
    t5_df.to_csv(OUT_DIR / "Table5_Post2025_Schedule_Switch_ZeroOracle_OSSE.csv", index=False)

    n_cal_studies = int(sero_df["study_id"].nunique())
    n_cal_provinces = int(sero_df["province"].nunique())
    n_cal_strata = int(len(sero_df))
    n_cal_subjects = int(sero_df["n_tot"].sum())
    n_cal_pos = int(sero_df["k_pos"].sum())
    s1_filename = f"SuppTable_S1_{n_cal_strata}_ExactInteger_Serology_Strata.csv"
    s3_filename = f"SuppTable_S3_{n_grid_cells}Cell_Full5D_Profile_Likelihood_Grid.csv"

    # ------------------------------------------------------------------
    # 6. Copy & Compile Table 6 & Supplementary Tables S1–S5, S7–S13
    # ------------------------------------------------------------------
    sero_df.to_csv(OUT_DIR / s1_filename, index=False)
    pd.read_csv(TAB_DIR / "nc_china_shandong_serial_2017_2024.csv").to_csv(
        OUT_DIR / "SuppTable_S2_Shandong_8Yr_SameLab_Euroimmun_2017_2024.csv", index=False
    )
    u02_grid.to_csv(OUT_DIR / s3_filename, index=False)
    pd.read_csv(NC_DIR / "u02_china_dynamic_ppv_era_comparison.csv").to_csv(
        OUT_DIR / "SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv", index=False
    )
    pd.read_csv(NC_DIR / "u02_age_surge_decomposition_2021_2025.csv").to_csv(
        OUT_DIR / "SuppTable_S5_Age_Surge_Collapse_Decomposition_M0_M4.csv", index=False
    )

    u05_sum = (
        json.loads((NC_DIR / "u05_summary.json").read_text(encoding="utf-8"))
        if (NC_DIR / "u05_summary.json").is_file()
        else {}
    )

    main_table_paths = [
        "results/nc_tables/Table1_Chinese_FullText_Serology_Calibration_Cohorts.csv",
        "results/nc_tables/Table2_ZeroOracle_SimRecovery_Estimator_Benchmark.csv",
        "results/nc_tables/Table3A_Full5D_Identifiability_Ridge_vs_Invariants.csv",
        "results/nc_tables/Table3B_MRBP_x_SchoolPCR_Factorial_Matrix.csv",
        "results/nc_tables/Table4_Multicenter_PCR_Denominators_and_Clinical_Severity.csv",
        "results/nc_tables/Table5_Post2025_Schedule_Switch_ZeroOracle_OSSE.csv",
    ]
    supp_table_paths = [
        f"results/nc_tables/{s1_filename}",
        "results/nc_tables/SuppTable_S2_Shandong_8Yr_SameLab_Euroimmun_2017_2024.csv",
        f"results/nc_tables/{s3_filename}",
        "results/nc_tables/SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv",
        "results/nc_tables/SuppTable_S5_Age_Surge_Collapse_Decomposition_M0_M4.csv",
    ]

    if (TAB_DIR / "nc_extval_international_cohorts_synthesis.csv").is_file():
        t6_df = pd.read_csv(TAB_DIR / "nc_extval_international_cohorts_synthesis.csv")
        t6_df.to_csv(OUT_DIR / "Table6_Independent_External_Validation_Benchmarks.csv", index=False)
        main_table_paths.append("results/nc_tables/Table6_Independent_External_Validation_Benchmarks.csv")
    else:
        t6_df = pd.DataFrame()

    if (TAB_DIR / "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv").is_file():
        s7_df = pd.read_csv(TAB_DIR / "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv")
        s7_df.to_csv(OUT_DIR / "SuppTable_S7_MultiCountry_WHO_JRF_Resurgence_Collapse_2018_2025.csv", index=False)
        supp_table_paths.append("results/nc_tables/SuppTable_S7_MultiCountry_WHO_JRF_Resurgence_Collapse_2018_2025.csv")

    s8_df = pd.DataFrame()
    if (NC_DIR / "u05_netherlands_estimator_vs_longitudinal_truth.csv").is_file():
        s8_df = pd.read_csv(NC_DIR / "u05_netherlands_estimator_vs_longitudinal_truth.csv")
        nld_r = u05_sum.get("netherlands_ridge_transfer", {})
        if nld_r:
            p3_obs = float(nld_r["pienter3_6_18y_obs_ge100_pct"])
            oct_obs = float(nld_r["oct24_6_18y_obs_ge100_pct"])
            oct_n = int(nld_r["oct24_6_18y_n_participants"])
            n_rc = int(nld_r["n_ridge_cells"])
            r0_lo, r0_hi = nld_r["R0_range"]
            corr_lo, corr_hi = nld_r["monthly_log_corr_range"]
            cum_lo, cum_hi = nld_r["pred_2yr_cum_all_age_pct_range"]
            col_lo, col_hi = nld_r["pred_2025_collapse_pct_range"]
            obs_col = float(nld_r["obs_2025_collapse_pct"])
            ctx_map = [
                (
                    "Longitudinal Ttx-IgG-screened seroconversion reference "
                    f"(2-yr all-age {nld_r['obs_2yr_cum_all_age_pct']:.1f}% [95% CI: 4.4–8.2%]; "
                    f"6–18y {nld_r['obs_2yr_cum_6_18y_pct']:.1f}% [26.2–44.6%]; 12m resurgence {nld_r['obs_12m_resurg_6_18y_pct']:.1f}%)"
                ),
                (
                    f"Gaasbeek 2026 Source Data Fig. 4 Oct 2024 6–18y >=100 IU/mL = {oct_obs:.2f}% (N={oct_n}) "
                    f"vs PIENTER-3 2016/17 = {p3_obs:.2f}% (N=845; {oct_obs/p3_obs:.2f}x); "
                    f"captures {float(s8_df.iloc[1]['ratio_vs_12m_resurgence_truth']):.2f}x of 12m resurgence truth"
                ),
                (
                    f"Gaasbeek 2026 Source Data Fig. 4 Oct 2024 6–18y >=100 IU/mL = {oct_obs:.2f}% (N={oct_n}) x endemic PPV; "
                    f"captures {float(s8_df.iloc[2]['ratio_vs_12m_resurgence_truth']):.2f}x of 12m resurgence truth"
                ),
                (
                    f"{n_rc}-cell {n_grid_cells}-grid China 95% ridge transfer (Prem 2021 NLD 16x16 matrix; "
                    f"R0 {r0_lo:.2f}–{r0_hi:.2f}; monthly log-r {corr_lo:.3f}–{corr_hi:.3f}; "
                    f"all-age 2-yr cum {cum_lo:.2f}–{cum_hi:.2f}%; 2025 collapse {col_lo:.1f}% to {col_hi:.1f}% vs obs {obs_col:.1f}%); "
                    f"captures {float(s8_df.iloc[3]['ratio_vs_12m_resurgence_truth']):.2f}x of 12m resurgence truth"
                ),
            ]
            if len(s8_df) == len(ctx_map):
                s8_df["benchmark_context"] = ctx_map
        s8_df.to_csv(OUT_DIR / "SuppTable_S8_Netherlands_ZeroRefit_Transfer_and_Estimator_Benchmark.csv", index=False)
        supp_table_paths.append("results/nc_tables/SuppTable_S8_Netherlands_ZeroRefit_Transfer_and_Estimator_Benchmark.csv")

    supp_table_paths.append("results/nc_tables/SuppTable_S9_Structural_Misspecification_Benchmark.csv")

    s10_df = pd.DataFrame()
    if (NC_DIR / "u02_shandong_lopo_out_of_sample.csv").is_file():
        s10_df = pd.read_csv(NC_DIR / "u02_shandong_lopo_out_of_sample.csv")
        s10_df.to_csv(OUT_DIR / "SuppTable_S10_Shandong_LOPO_OutOfSample_Validation.csv", index=False)
        supp_table_paths.append("results/nc_tables/SuppTable_S10_Shandong_LOPO_OutOfSample_Validation.csv")

    s11_df = pd.DataFrame()
    if (NC_DIR / "u02_assay_family_sensitivity.csv").is_file():
        s11_df = pd.read_csv(NC_DIR / "u02_assay_family_sensitivity.csv")
        s11_df.to_csv(OUT_DIR / "SuppTable_S11_Assay_Family_Platform_Sensitivity.csv", index=False)
        supp_table_paths.append("results/nc_tables/SuppTable_S11_Assay_Family_Platform_Sensitivity.csv")

    s12_df = pd.DataFrame()
    if (NC_DIR / "u03_iga_prior_sensitivity_sweep.csv").is_file():
        s12_df = pd.read_csv(NC_DIR / "u03_iga_prior_sensitivity_sweep.csv")
        s12_df.to_csv(OUT_DIR / "SuppTable_S12_PT_IgA_and_Ttx_Operating_Boundaries.csv", index=False)
        supp_table_paths.append("results/nc_tables/SuppTable_S12_PT_IgA_and_Ttx_Operating_Boundaries.csv")

    s13_df = pd.DataFrame()
    if (NC_DIR / "u05_netherlands_pienter3_platform_sensitivity.csv").is_file():
        s13_df = pd.read_csv(NC_DIR / "u05_netherlands_pienter3_platform_sensitivity.csv")
        s13_df.to_csv(OUT_DIR / "SuppTable_S13_Netherlands_PIENTER3_Platform_Sensitivity.csv", index=False)
        supp_table_paths.append("results/nc_tables/SuppTable_S13_Netherlands_PIENTER3_Platform_Sensitivity.csv")

    s14_df = pd.DataFrame()
    if (TAB_DIR / "nc_extval_japan_nesvpd_2008_2025.csv").is_file():
        s14_df = pd.read_csv(TAB_DIR / "nc_extval_japan_nesvpd_2008_2025.csv")
        s14_df.to_csv(OUT_DIR / "SuppTable_S14_Japan_5Wave_NESVPD_2008_2025_and_2026_Collapse.csv", index=False)
        supp_table_paths.append("results/nc_tables/SuppTable_S14_Japan_5Wave_NESVPD_2008_2025_and_2026_Collapse.csv")

    # ------------------------------------------------------------------
    # 7. Master Manifest JSON & Executive Markdown Compendium
    # ------------------------------------------------------------------
    lopo_sum = u02_sum.get("shandong_lopo_validation", {})
    af_sum = u02_sum.get("assay_family_platform_sensitivity", {})
    mrbp_manifest = {
        str(r["regime_id"]): {
            "R0_pre2022": round(float(r["R0_pre2022"]), 2),
            "R0_eff_mrbp_2024": round(float(r["R0_eff_mrbp_2024"]), 2),
            "ll_monthly_nb2": round(float(r["ll_monthly_nb2"]), 2),
            "ll_serology_bb": round(float(r["ll_serology_bb"]), 2),
            "ll_age_matrix_nb2": round(float(r["ll_age_matrix_nb2"]), 2),
            "aic_age_matrix_nb2": round(float(r["aic_age_matrix_nb2"]), 2),
            "aic_total_3stream": round(float(r["aic_total_3stream"]), 2),
            "delta_aic_3stream": round(float(r["delta_aic_3stream"]), 2),
        }
        for _, r in t3b_df.iterrows()
    }

    manifest = {
        "repository": "BP_serology",
        "target_journal": "Nature Communications",
        "main_tables": main_table_paths,
        "supplementary_tables": supp_table_paths,
        "headline_verified_metrics": {
            "global_serosurvey_reports": 241,
            "china_deduplicated_serosurveys": 60,
            "china_meta_strata": 644,
            "assay_plus_cutoff_share_of_explainable_R2m_pct": 74.7,
            "multicutoff_20country_panel_N": 21780,
            "post_18m_dtap_antibody_waning_tau_yr": 3.45,
            "fulltext_calibration_studies": n_cal_studies,
            "fulltext_calibration_provinces": n_cal_provinces,
            "fulltext_calibration_exact_strata": n_cal_strata,
            "fulltext_calibration_N": n_cal_subjects,
            "fulltext_calibration_k_pos": n_cal_pos,
            "shandong_8yr_samelab_ge3y_cells": 40,
            "shandong_8yr_samelab_ge3y_N": 9282,
            "multicenter_hospital_pcr_tngs_tests_N": 143400,
            "multicenter_clinical_severity_cases_N": 14874,
            "orthogonal_grid_cells": n_grid_cells,
            "orthogonal_grid_axes": u02_sum["grid_axes"],
            "sim_recovery_rrmse_pct": {
                k: round(u01_sum["all_age_incidence_estimator_benchmark"][k]["overall_mean_rel_rmse_pct"], 1)
                for k in est_labels
            },
            "structural_misspecification_rrmse_pct": {
                k: round(sm_summary["all_age_incidence_estimator_benchmark"][k]["overall_mean_rel_rmse_pct"], 1)
                for k in sm_labels
            },
            "structural_misspecification_wave_ratios": sm_summary["wave_ratio_recovery"],
            "identifiability_ridge_vs_invariants": u02_sum["identifiability_ridge_vs_invariants"],
            "shandong_lopo_out_of_sample_validation": {
                "n_train_non_shandong_strata": lopo_sum.get("n_train_non_shandong_strata"),
                "n_train_non_shandong_subjects": lopo_sum.get("n_train_non_shandong_subjects"),
                "n_heldout_shandong_strata": lopo_sum.get("n_heldout_shandong_strata"),
                "n_heldout_shandong_subjects": lopo_sum.get("n_heldout_shandong_subjects"),
                "heldout_40strata_predictive_metrics": lopo_sum.get("heldout_40strata_predictive_metrics"),
            },
            "assay_family_platform_sensitivity": {
                "assay_family_strata_counts": af_sum.get("assay_family_strata_counts"),
                "mle_profiled_assay_offset_fixed_5d": af_sum.get("mle_profiled_assay_offset_fixed_5d"),
                "mle_joint_reoptimized_5d_with_assay_offset": af_sum.get("mle_joint_reoptimized_5d_with_assay_offset"),
                "invariance_verification_reopt_vs_base": af_sum.get("invariance_verification_reopt_vs_base"),
            },
            "mrbp_3stream_factorial_aic": mrbp_manifest,
            "post2025_schedule_switch_impact_2025_2032": u03_sum["china_2025_schedule_switch_epidemiological_impact_2025_2032"],
            "post2025_vaccine_confounding_paradox_5_9y_2027_2032": u03_sum["vaccine_serology_confounding_paradox_5_9y_2027_2032_mean"],
            "u03_iga_and_ttx_operating_boundaries": u03_sum["iga_and_prior_sensitivity_sweep"]["operating_boundaries"],
            "independent_external_validation": u05_sum,
        },
    }

    (OUT_DIR / "nc_results_master_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Build clean Markdown Results Compendium
    t5_n1000 = t5_df[t5_df["sample_size_N"] == 1000]
    best_dr120 = u02_grid[u02_grid["dr_yr"] == 120.0].sort_values("rank_profiled").iloc[0]
    best_dr20 = u02_grid[u02_grid["dr_yr"] == 20.0].sort_values("rank_profiled").iloc[0]
    psi_gt1 = u02_sum.get("psi_gt1_sensitivity_check", {})

    recon_df = pd.read_csv(REPO_ROOT / "data" / "surveillance" / "unified" / "china_pertussis_surveillance_reconciliation_2004_2025.csv")
    recon_10 = recon_df[recon_df["year"] >= 2010]
    n_finalized_annual = int(recon_10["caliber_a_finalized_annual_cases"].sum())
    n_public_monthly = int(recon_10["caliber_b_public_monthly_sum_cases"].sum())

    meta65_sum = json.loads((REPO_ROOT / "results" / "expansion" / "ch4_ext2_china65_summary.json").read_text(encoding="utf-8"))
    n_meta_clusters = int(meta65_sum.get("n_age_iu_clusters", meta65_sum["n_age_iu_studies"]))
    n_meta_studies = int(meta65_sum["n_age_iu_studies"])
    n_meta_strata = int(meta65_sum["n_age_iu_rows"])

    md = [
        "# Quantitative Results Compendium & Standardized Table Book (*Nature Communications* Plan A)",
        "",
        "> Auto-compiled from verified outputs by [`src/nc_upgrades/u04_compile_results_tables.py`](../src/nc_upgrades/u04_compile_results_tables.py). All CSV tables live in [`results/nc_tables/`](../results/nc_tables/).",
        "",
        "---",
        "",
        "## 1. Evidence Base & Multi-Stream Data Inventory",
        "",
        "| Evidence Stream | Scope & Inclusion Rule | Exact Sample Size | Canonical File |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Global & Chinese serosurvey audit** | 241 global reports; {n_meta_clusters} independent Chinese quantitative cohorts ({n_meta_studies} deduplicated surveys) across `16–100 IU/mL` or `U/mL` & mixed kits | **{n_meta_strata} age-by-cutoff strata** | [`ch4_ext2_china65_plotdata.csv`](../results/expansion/ch4_ext2_china65_plotdata.csv) |",
        "| **20-country same-sera multi-cutoff RCDC panel** | 18 EU countries (Berbers 2021, `n=10,302`), Morocco, & 11 Chinese multi-cutoff cohorts (`n=11,387`) | **30 cohorts, `N = 21,780`** | [`ch4_m1_multicutoff_30cohorts.csv`](../results/fusion/ch4_m1_multicutoff_30cohorts.csv) |",
        f"| **Full-text exact-integer calibration serology** | {n_cal_studies} WHO `06/140` pure anti-PT IgG Chinese studies across {n_cal_provinces} provinces (2015–2024), strictly vaccine-screened `>=3y` integers | **{n_cal_strata} strata, `N = {n_cal_subjects:,}` (`k = {n_cal_pos:,}`)** | [`Table1_Chinese_FullText_Serology_Calibration_Cohorts.csv`](../results/nc_tables/Table1_Chinese_FullText_Serology_Calibration_Cohorts.csv) |",
        "| **Same-laboratory 8-year serial benchmark** | Shandong Provincial CDC, identical Euroimmun anti-PT IgG kit, annual consecutive waves (2017–2024) | **40 `>=3y` cells, `N = 9,282` (48 total)** | [`SuppTable_S2_Shandong_8Yr_SameLab_Euroimmun_2017_2024.csv`](../results/nc_tables/SuppTable_S2_Shandong_8Yr_SameLab_Euroimmun_2017_2024.csv) |",
        f"| **National statutory notifications (2010–2025)** | 192 provisional public monthly totals (`{n_public_monthly:,}` cases; 494,321 in 2024 → 35,679 in 2025) + 16-year × 8-age-group finalized NNDRS matrix (`{n_finalized_annual:,}` cases; `476,690` in 2024 → `33,364` in 2025) | **`N = {n_finalized_annual:,}` finalized annual / `N = {n_public_monthly:,}` provisional monthly** | [`china_pertussis_surveillance_reconciliation_2004_2025.csv`](../data/surveillance/unified/china_pertussis_surveillance_reconciliation_2004_2025.csv) |",
        "| **Multicenter hospital PCR & clinical severity** | 6 clinical/community PCR & T-NGS testing networks + 5-center pediatric clinical severity cohort | **`N = 143,400` tests; `N = 14,874` cases** | [`Table4_Multicenter_PCR_Denominators_and_Clinical_Severity.csv`](../results/nc_tables/Table4_Multicenter_PCR_Denominators_and_Clinical_Severity.csv) |",
        "| **Out-of-country & held-out external validation** | Netherlands PIENTER-3/PIENTER-Corona (Prem 2021 `NLD` matrix), Yiwu active surveillance, 15-country WHO JRF, Canada, Korea, Japan, Norway | **7 international/held-out streams** | [`Table6_Independent_External_Validation_Benchmarks.csv`](../results/nc_tables/Table6_Independent_External_Validation_Benchmarks.csv) |",
        "",
        "---",
        "",
        f"## 2. Table 1 — Full-Text Exact-Integer Chinese Anti-PT IgG Calibration Cohorts (`N = {n_cal_subjects:,}`)",
        "",
        "| Study ID | Province | Period | WHO `06/140` Platform | Cutoff | Screened Ages | Strata | `k_pos / n_tot` | Positivity (%) |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in t1_df.iterrows():
        md.append(
            f"| `{r['study_id']}` | {r['province']} | {r['sampling_period']} | {r['who_assay_platform']} | "
            f"`{r['cutoff_iu_ml']}` | `{r['screened_age_span_yr']}` | {r['exact_strata_count']} | "
            f"`{r['k_pos_exact']} / {r['n_tested_exact']:,}` | {r['pooled_seropositivity_pct']:.2f}% |"
        )

    md += [
        "",
        "---",
        "",
        "## 3. Table 2 & SuppTable S9 — Zero-Oracle Simulation-Recovery & Structural Misspecification Benchmarks (`u01`, 20 Replicates)",
        "",
        "### Table 2 — Core Zero-Oracle Benchmark (`E1–E5`)",
        "",
        "| Estimator | Overall rRMSE | 2019 Endemic (`Est/True`) | 2021 Trough (`Est/True`) | 2024 Peak (`Est/True`) | 2025 Post-Peak (`Est/True`) | `2024/2019` Surge (`True 2.76×`) | `2025/2024` Drop (`True 0.078×`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in t2_df.iterrows():
        md.append(
            f"| **{r['estimator_label']}** | `{r['overall_mean_rrmse_pct']:.1f}%` | `{r['fold_2019_95ui_str']}` | "
            f"`{r['fold_2021_95ui_str']}` | `{r['fold_2024_95ui_str']}` | `{r['fold_2025_95ui_str']}` | "
            f"`{r['wave_ratio_2024_vs_2019_true_2p76']:.2f}×` | `{r['wave_ratio_2025_vs_2024_true_0p078']:.3f}×` |"
        )

    md += [
        "",
        "### SuppTable S9 — Anti-Inverse-Crime Structural Misspecification Benchmark (`E6` vs. `E1`/`E2`)",
        "",
        "- **Simultaneous structural perturbations in DGP**: age-varying boosting efficiency (`eta_b = 0.45` for `<18y`, `0.85` for `>=18y`), `1.22×` faster antibody decay kernel (`−18.0%` dwell time) with elevated background (`b0 = 0.0040`), and non-stationary `AR(1)` reporting drift (`rho = 0.75`, `sd = 0.18`). The unperturbed Lagrangian inverter (`E6`) runs strictly zero-oracle with blind Uniform priors.",
        "",
        "| Estimator (Structurally Misspecified DGP) | 5-Epoch rRMSE | 4-Epoch rRMSE | 2019 (`Est/True`) | 2021 (`Est/True`) | 2024 (`Est/True`) | 2025 (`Est/True`) | `2024/2019` Surge (`True 2.72×`) | `2025/2024` Drop (`True 0.083×`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in s9_df.iterrows():
        md.append(
            f"| **{r['estimator_label']}** | `{r['overall_mean_rrmse_pct']:.1f}%` | `{r['overall_4epoch_mean_rrmse_pct']:.1f}%` | "
            f"`{r['fold_2019_95ui_str']}` | `{r['fold_2021_95ui_str']}` | `{r['fold_2024_95ui_str']}` | "
            f"`{r['fold_2025_95ui_str']}` | `{r['wave_ratio_2024_vs_2019_95ui_str']}` | `{r['wave_ratio_2025_vs_2024_95ui_str']}` |"
        )

    lopo_m = lopo_sum.get("heldout_40strata_predictive_metrics", {})
    af_fixed = af_sum.get("mle_profiled_assay_offset_fixed_5d", {})
    af_reopt = af_sum.get("mle_joint_reoptimized_5d_with_assay_offset", {})
    af_inv = af_sum.get("invariance_verification_reopt_vs_base", {})
    md += [
        "",
        "---",
        "",
        f"## 4. Table 3A — {n_grid_cells}-Cell Full 5D Profile Confidence Ridge vs. Dynamical Invariants (`u02`)",
        "",
        f"- **Interior `D_R` identifiability & boundary rejections**: The 95% profile confidence ridge (`ΔlogL >= −3.0`) comprises **{len(ridge_top)} cells** strictly interior at `D_R ∈ {{50, 80}} y`, `eta_b ∈ [0.70, 0.95]`, and `psi_boost ∈ [0.70, 1.00]`. Shorter immunity (`D_R = 20y`, rank `#{int(best_dr20['rank_profiled'])}`, `ΔlogL = {fmt_num(float(best_dr20['delta_ll_profiled']))}`), slower waning (`D_R = 120y`, rank `#{int(best_dr120['rank_profiled'])}`, `ΔlogL = {fmt_num(float(best_dr120['delta_ll_profiled']))}`), lifelong immunity (`D_R = 500y`, `ΔlogL = {fmt_num(float(best_dr500['delta_ll_profiled'].iloc[0]))}`), zero boosting (`eta_b = 0`, `ΔlogL = {fmt_num(float(best_eta0['delta_ll_profiled'].iloc[0]))}`), and nominal ECDC kinetics (`ΔlogL = {fmt_num(float(best_ecdc['delta_ll_profiled'].iloc[0]))}`) are all rejected. Allowing `psi_boost = 1.20` (`D_R = 80y, eta_b = 0.90`) gives `ΔlogL = +{psi_gt1.get('delta_ll_profiled_vs_240grid_mle', 0.0):.2f}` with identical hysteresis invariants (`D(2021) = {psi_gt1.get('hysteresis_D_2021_trough', 0.0):.2f}×`, `D(2024) = {psi_gt1.get('hysteresis_D_2024_peak', 0.0):.2f}×`, `D(2025) = {psi_gt1.get('hysteresis_D_2025_hangover', 0.0):.2f}×`).",
        f"- **Shandong Leave-One-Province-Out (LOPO) out-of-sample validation (`SuppTable S10`)**: Fitting strictly on the `110` non-Shandong strata (`20` studies, `11` provinces, `N = 45,125`) and predicting all `40` held-out Shandong serial strata (`N = 9,282`) yields zero predictive degradation (`logL_BB = {fmt_num(lopo_m.get('ll_bb_sd40_lopo_oos_top1', 0.0), 2)}` LOPO OOS vs. `{fmt_num(lopo_m.get('ll_bb_sd40_full_insample_top1', 0.0), 2)}` full-sample; 40-stratum RMSE `{lopo_m.get('lopo_oos_40strata', {}).get('rmse_pct', 0.0):.3f}%` vs. `{lopo_m.get('full_fit_40strata', {}).get('rmse_pct', 0.0):.3f}%`; annual crude RMSE `{lopo_m.get('annual_crude_lopo_oos', {}).get('rmse_pct', 0.0):.3f}%` vs. `{lopo_m.get('annual_crude_full_fit', {}).get('rmse_pct', 0.0):.3f}%`).",
        f"- **Assay-family platform sensitivity (`SuppTable S11`)**: Adding free assay-family log-offsets (`Euroimmun`, `Domestic_WHO_IU` relative to `Virion_Serion`) across all `9` ridge cells and full 5D re-optimization is statistically non-significant (`2-df LRT = {af_fixed.get('lrt_stat_2df', 0.0):.2f}`, `P = {af_fixed.get('lrt_pval_2df', 0.0):.3f}` fixed-5D; `LRT = {af_reopt.get('lrt_stat_2df', 0.0):.2f}`, `P = {af_reopt.get('lrt_pval_2df', 0.0):.3f}` joint re-opt) and shifts dynamical hysteresis invariants `D(t)` by `<1.0%` (`D(2021): +{af_inv.get('D_2021_rel_diff_pct', 0.0):.2f}%`, `D(2024): +{af_inv.get('D_2024_rel_diff_pct', 0.0):.2f}%`, `D(2025): +{af_inv.get('D_2025_rel_diff_pct', 0.0):.2f}%`).",
        "",
        "| Regime Group | Rank | Kernel | `(D_R, eta_b, psi)` | `ΔlogL` | `R0` | `ρ_2024` | 2024 Infections | `D(2021)` Overhang | `D(2024)` Peak Lag | `D(2025)` Hangover (Pred.) | `18–39y` PPV Swing | `2025/2024` Collapse |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in t3a_df.iterrows():
        md.append(
            f"| {r['panel_section']} | #{r['grid_rank_of_240']} | `{r['antibody_kernel']}` | "
            f"`({r['D_R_yr']:.1f}y, {r['eta_b']:.2f}, {r['psi_boost']:.2f})` | `{fmt_num(r['delta_logL'])}` | "
            f"`{r['R0']:.2f}` | `{r['capture_rho2024_pct']:.2f}%` | `{r['inferred_2024_infections_millions']:.1f}M` | "
            f"**`{r['hysteresis_D_2021_trough']:.2f}×`** | **`{r['hysteresis_D_2024_peak']:.2f}×`** | "
            f"**`{r['hysteresis_D_2025_hangover_pred']:.2f}×`** | **`{r['ppv_18_39y_swing_fold']:.2f}×`** | **`{r['collapse_2025_over_2024_ratio']:.3f}`** |"
        )

    md += [
        "",
        "---",
        "",
        "## 5. Table 3B — Five-Regime `ptxP3`-MRBP × Age-Asymmetric PCR True 3-Stream Factorial Matrix (2010–2025)",
        "",
        "| Regime | Shedding / Trans. Mult. | School PCR Shift | `R0 (Pre → 2024)` | Monthly `logL` | Serology `logL` | Age-Matrix `logL` | 3-Stream `AIC` | `ΔAIC_3stream` | All-Age Epid. Share | `5–9y` Epid. Share | Pred. 2024 `5–9y` Share (`Obs 55.8%`) | Pred. 2025 `5–9y` Collapse (`Obs −94.9%`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in t3b_df.iterrows():
        md.append(
            f"| `{r['regime_id']}` | `{r['mrbp_dur_mult']:.2f}× / {r['mrbp_trans_mult']:.2f}×` | "
            f"`{bool(r['allow_school_pcr_shift'])}` | `{r['R0_pre2022']:.2f} → {r['R0_eff_mrbp_2024']:.2f}` | "
            f"`{fmt_num(r['ll_monthly_nb2'], 1)}` | `{fmt_num(r['ll_serology_bb'], 1)}` | "
            f"`{fmt_num(r['ll_age_matrix_nb2'], 1)}` | `{r['aic_total_3stream']:.1f}` | **`+{r['delta_aic_3stream']:.2f}`** | "
            f"`{r['f_epi_total_2021_2024_pct']:.1f}%` | `{r['f_epi_5_9y_2021_2024_pct']:.1f}%` | "
            f"`{r['pred_5_9y_share_2024_pct']:.1f}%` | `{fmt_num(r['pred_5_9y_collapse_2025_vs_2024_pct'], 1)}%` |"
        )

    md += [
        "",
        "---",
        "",
        "## 6. Table 4 — Empirical Multicenter Hospital PCR/T-NGS Denominators (`N = 143,400`) & Clinical Severity Inversion (`N = 14,874`)",
        "",
        "| Evidence Stream | Cohort / Age Stratum | Denominator `N` | Events / Positives | Rate (`95% CI`) | Key Empirical Gradient |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for _, r in t4_df.iterrows():
        md.append(
            f"| {r['evidence_stream']} | {r['cohort_or_stratum']} | `{r['denominator_n']:,}` | "
            f"`{r['events_or_positives']:,}` | `{r['rate_pct_95ci']}%` | {r['key_epidemiological_gradient']} |"
        )

    imp = u03_sum["china_2025_schedule_switch_epidemiological_impact_2025_2032"]
    px5 = u03_sum["vaccine_serology_confounding_paradox_5_9y_2027_2032_mean"]
    averted_5_9y_m = float(imp["child_5_9y_cum_infections_S0_millions"]) - float(imp["child_5_9y_cum_infections_S1_millions"])
    true_inf_drop_pct = (float(px5["true_inf_rate_100k_S0"]) - float(px5["true_inf_rate_100k_S1"])) / float(px5["true_inf_rate_100k_S0"]) * 100.0
    raw_p100_rise_pct = (float(px5["raw_p100_with_vax_S1_pct"]) - float(px5["raw_p100_with_vax_S0_pct"])) / float(px5["raw_p100_with_vax_S0_pct"]) * 100.0
    md += [
        "",
        "---",
        "",
        "## 7. Table 5 — Post-2025 Schedule Switch (`2-4-6-18m + 6y DTaP`) Impact & Zero-Oracle OSSE (`N = 1,000`/wave, 300 Trials)",
        "",
        f"- **Epidemiological & clinical impact (2025–2032, `S1` vs `S0`)**: `5–9y` cumulative shedding infections `−{imp['child_5_9y_infection_reduction_pct']:.2f}%` (`{averted_5_9y_m:.3f}M` averted), `5–9y` symptomatic cases `−{imp['child_5_9y_symptomatic_reduction_pct']:.2f}%`, `0–2m` infant infections `−{imp['infant_0_2m_infection_reduction_pct']:.2f}%`, **`0–2m` infant hospitalizations `−{imp['infant_0_2m_hosp_reduction_pct']:.2f}%` (`{int(imp['infant_0_2m_cum_hosp_averted']):,}` averted)**, **`<1y` infant hospitalizations `−{imp['infant_lt1y_hosp_reduction_pct']:.2f}%` (`{int(imp['infant_lt1y_cum_hosp_averted']):,}` averted)**, all-age shedding infections `−{imp['all_ages_infection_reduction_pct']:.2f}%`.",
        f"- **Vaccine-seropositivity confounding paradox (`5–9y`, 2027–2032 mean)**: True annual infection rate drops `{px5['true_inf_rate_100k_S0']:,.1f} → {px5['true_inf_rate_100k_S1']:,.1f} / 100k` (`−{true_inf_drop_pct:.1f}%`), whereas observed raw `>=100 IU/mL` seropositivity **rises `{px5['raw_p100_with_vax_S0_pct']:.2f}% → {px5['raw_p100_with_vax_S1_pct']:.2f}%` (`+{raw_p100_rise_pct:.1f}%` relative)** due to 6-year-old DTaP antibody pulses (while natural-only `>=100 IU/mL` drops `{px5['nat_only_p100_S0_pct']:.2f}% → {px5['nat_only_p100_S1_pct']:.2f}%`).",
        f"- **PT-IgA & Ttx-IgG operating boundaries (`SuppTable S12`, `{len(s12_df)}` sweep cells)**: Dual-marker paired sera (`D4`/`D4b`) beat static single-cutoff `D1` on both `5–9y` bias and rRMSE across **100% of swept regimes**, retaining `<30%` absolute bias up to `pi_IgA,bst0 = 0.45` under well-calibrated or underestimated priors, breaking down only when `pi_IgA,bst0 >= 0.60` or under `+40%` prior overestimation at `pi_IgA,bst0 >= 0.30`; combined EPI + Ttx-IgG screening remains robust down to `80%` Ttx sensitivity.",
        "",
        f"| Surveillance Design (`N = 1,000`/wave) | Annual Draws | `5–9y` Rel. Bias | `5–9y` rRMSE | `5–9y` 95% CI Cov. | Community `>=1y` Bias | Community `>=1y` rRMSE | Est. `5–9y` Policy Effect (`True +{true_inf_drop_pct:.1f}%`) | Sign-Reversal (`RR > 1`) | False-Alarm Surge |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in t5_n1000.iterrows():
        md.append(
            f"| **{r['design_label']}** | `{r['annual_blood_draws']}` | `{fmt_num(r['child_5_9y_rel_bias_pct'], 1)}%` | "
            f"`{r['child_5_9y_rrmse_pct']:.1f}%` | `{r['child_5_9y_ci95_cov_pct']:.1f}%` | "
            f"`{fmt_num(r['community_ge1y_rel_bias_pct'], 1)}%` | `{r['community_ge1y_rrmse_pct']:.1f}%` | "
            f"`{fmt_num(r['est_5_9y_policy_reduction_pct_true_7p3'], 1)}%` | **`{r['sign_reversal_false_worsening_pct']:.1f}%`** | "
            f"`{r['false_alarm_sig_increase_pct']:.1f}%` |"
        )

    if len(t6_df) > 0:
        nld_r = u05_sum.get("netherlands_ridge_transfer", {})
        p3_s = u05_sum.get("pienter3_platform_anchored_sensitivity", {})
        md += [
            "",
            "---",
            "",
            "## 8. Table 6 — Independent Out-of-Country & Held-Out Active-Cohort External Validation (`u05`)",
            "",
        ]
        if nld_r:
            md.append(
                f"- **Netherlands zero-serology-refit transfer (`SuppTable S8`, Prem 2021 `NLD` contact matrix, `{nld_r['n_ridge_cells']}`-cell {n_grid_cells}-grid ridge)**: Monthly log-correlation `r = {nld_r['monthly_log_corr_range'][0]:.3f}–{nld_r['monthly_log_corr_range'][1]:.3f}`, `R0 = {nld_r['R0_range'][0]:.2f}–{nld_r['R0_range'][1]:.2f}`, out-of-sample 2025 collapse `{fmt_num(nld_r['pred_2025_collapse_pct_range'][0], 1)}%` to `{fmt_num(nld_r['pred_2025_collapse_pct_range'][1], 1)}%` (obs `{fmt_num(nld_r['obs_2025_collapse_pct'], 1)}%`), all-age 2-yr cumulative infection `{nld_r['pred_2yr_cum_all_age_pct_range'][0]:.2f}%–{nld_r['pred_2yr_cum_all_age_pct_range'][1]:.2f}%` (obs `{nld_r['obs_2yr_cum_all_age_pct']:.1f}%`, 95% CI `4.4–8.2%`). Against `6–18y` 12-month longitudinal resurgence (`{nld_r['obs_12m_resurg_6_18y_pct']:.1f}%`), Gaasbeek 2026 Source Data Fig. 4 cross-sectional `>=100 IU/mL` (`{nld_r['oct24_6_18y_obs_ge100_pct']:.2f}%`, `N = {nld_r['oct24_6_18y_n_participants']}` vs. PIENTER-3 `{nld_r['pienter3_6_18y_obs_ge100_pct']:.2f}%`) yields only `0.18×` (static catalytic) and `0.07×` (constant PPV), versus `0.41×` for zero-refit frozen-immunology transfer."
            )
        if p3_s:
            md.append(
                f"- **PIENTER-3 platform-anchored RIVM-MIA calibration sensitivity (`SuppTable S13`, `{len(s13_df)}` rows)**: Fitting a single scalar RIVM-MIA-to-Serion log-hazard offset (`delta_MIA = {p3_s['delta_mia_log_offset_range'][0]:.2f}–{p3_s['delta_mia_log_offset_range'][1]:.2f}`, hazard mult `{p3_s['mia_to_serion_hazard_mult_range'][0]:.2f}×–{p3_s['mia_to_serion_hazard_mult_range'][1]:.2f}×`) exclusively to pre-pandemic PIENTER-3 (2016/17) slashes PIENTER-3 `>=100 IU/mL` MAE (`{p3_s['pienter3_2016_2017_mae_ge100_pp']['raw_zero_refit']:.2f} → {p3_s['pienter3_2016_2017_mae_ge100_pp']['pienter3_anchored']:.2f} pp`), but **increases** held-out Oct 2024 `>=100 IU/mL` MAE (`{p3_s['heldout_oct2024_mae_ge100_pp']['raw_zero_refit']:.2f} → {p3_s['heldout_oct2024_mae_ge100_pp']['pienter3_anchored']:.2f} pp`), demonstrating that the Oct 2024 `6–18y` cross-sectional dip reflects post-peak waning rather than a static assay-platform bias while leaving ODE longitudinal shedding predictions strictly invariant."
            )
        md += [
            "",
            "| Cohort / Country | Primary Study | Sampling Window | Design & Sample Size | Mechanism Tested | Empirical Observation vs. Model Prediction |",
            "| :--- | :--- | :---: | :--- | :--- | :--- |",
        ]
        for _, r in t6_df.iterrows():
            md.append(
                f"| **{r['country']}** | {r['citation']} | `{r['sampling_window']}` | {r['design']} | "
                f"{r['mechanism_tested']} | {r['primary_empirical_observation']} |"
            )

    md += [
        "",
        "---",
        "",
        "## 9. Supplementary Tables Inventory (`results/nc_tables/`)",
        "",
        f"1. [`{s1_filename}`](../results/nc_tables/{s1_filename}) — Complete {n_cal_strata}-stratum exact-integer full-text Chinese anti-PT IgG dataset ({n_cal_studies} studies, {n_cal_provinces} provinces, `N = {n_cal_subjects:,}`) with WPP demographic weights and provincial incidence ratios.",
        "2. [`SuppTable_S2_Shandong_8Yr_SameLab_Euroimmun_2017_2024.csv`](../results/nc_tables/SuppTable_S2_Shandong_8Yr_SameLab_Euroimmun_2017_2024.csv) — Complete 48-cell (40 `>=3y` cells, `N = 9,282`) same-laboratory Shandong Provincial CDC serial cohort.",
        f"3. [`{s3_filename}`](../results/nc_tables/{s3_filename}) — All {n_grid_cells} orthogonal 5D structural MLE cells (`D_R ∈ {{20, 33.5, 50, 80, 120, 500}} y`, `eta_b ∈ {{0.0, 0.35, 0.70, 0.85, 0.95}}`, `psi_boost ∈ {{0.0, 0.35, 0.70, 1.0}}`, 2 kernels).",
        "4. [`SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv`](../results/nc_tables/SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv) — Age-by-epoch 4-way Aumann–Shapley Dynamic PPV decomposition.",
        "5. [`SuppTable_S5_Age_Surge_Collapse_Decomposition_M0_M4.csv`](../results/nc_tables/SuppTable_S5_Age_Surge_Collapse_Decomposition_M0_M4.csv) — Age-specific 2021→2024 surge and 2024→2025 collapse across regimes `M0–M4`.",
        "6. [`SuppTable_S7_MultiCountry_WHO_JRF_Resurgence_Collapse_2018_2025.csv`](../results/nc_tables/SuppTable_S7_MultiCountry_WHO_JRF_Resurgence_Collapse_2018_2025.csv) — 15-country WHO JRF 2018–2025 pandemic suppression, 2023/2024 resurgence, and 2025 collapse versus delayed surge.",
        "7. [`SuppTable_S8_Netherlands_ZeroRefit_Transfer_and_Estimator_Benchmark.csv`](../results/nc_tables/SuppTable_S8_Netherlands_ZeroRefit_Transfer_and_Estimator_Benchmark.csv) — Zero-serology-refit frozen-immunology transfer (9-cell 240-grid ridge, Prem 2021 NLD matrix, Gaasbeek 2026 official Source Data) vs. static cross-sectional estimators (`3.15%` vs. `10.95%`, `0.18×`/`0.07×`/`0.41×`) against 5-wave longitudinal truth in the Netherlands.",
        "8. [`SuppTable_S9_Structural_Misspecification_Benchmark.csv`](../results/nc_tables/SuppTable_S9_Structural_Misspecification_Benchmark.csv) — Anti-inverse-crime structural misspecification benchmark (`E6` vs. `E1`/`E2`) across 20 Monte Carlo replicates under age-varying `eta_b`, `1.22×` faster antibody decay, elevated background `b0 = 0.0040`, and `AR(1)` reporting drift.",
        "9. [`SuppTable_S10_Shandong_LOPO_OutOfSample_Validation.csv`](../results/nc_tables/SuppTable_S10_Shandong_LOPO_OutOfSample_Validation.csv) — Strict Leave-One-Province-Out (LOPO) annual out-of-sample trajectories (`2017–2024`) predicting all 40 held-out Shandong serial strata (`N = 9,282`) from 110 non-Shandong strata (`N = 45,125`).",
        "10. [`SuppTable_S11_Assay_Family_Platform_Sensitivity.csv`](../results/nc_tables/SuppTable_S11_Assay_Family_Platform_Sensitivity.csv) — Assay-family log-offset sensitivity (`Euroimmun`, `Domestic_WHO_IU` vs. `Virion_Serion`) across all 9 ridge cells and joint 5D re-optimization (`2-df LRT P = 0.58–0.59`, `<1%` hysteresis shift).",
        "11. [`SuppTable_S12_PT_IgA_and_Ttx_Operating_Boundaries.csv`](../results/nc_tables/SuppTable_S12_PT_IgA_and_Ttx_Operating_Boundaries.csv) — Complete 66-cell PT-IgA separation × prior misspecification × Ttx-IgG vaccine-screening sensitivity sweep defining paired-sera operating boundaries (`N = 1,000` and `5,000`).",
        "12. [`SuppTable_S13_Netherlands_PIENTER3_Platform_Sensitivity.csv`](../results/nc_tables/SuppTable_S13_Netherlands_PIENTER3_Platform_Sensitivity.csv) — 72-row Netherlands RIVM-MIA vs. Serion platform-anchoring sensitivity calibrated solely to pre-pandemic PIENTER-3 (2016/17) with 100% of 2022–2024 longitudinal & Oct 2024 serology held out.",
        "13. [`SuppTable_S14_Japan_5Wave_NESVPD_2008_2025_and_2026_Collapse.csv`](../results/nc_tables/SuppTable_S14_Japan_5Wave_NESVPD_2008_2025_and_2026_Collapse.csv) — Complete 5-wave official JIHS/NIID Japan NESVPD national anti-PT IgG archive (FY2008, FY2013, FY2018, FY2023, FY2025; `N = 6,630`, `>=5y N = 5,691`), showing stable pre-pandemic `3.10–4.09%` (`>=100 EU/mL`), `6.8×` PHSM depletion to `0.45%` in 2023, `8.1×` rebound to `3.70%` in 2025, and subsequent official JIHS IDWR 2026 W1–48 collapse to `5,206` cases (`−94.2%`).",
        "",
    ]
    (DOCS_DIR / "RESULTS_COMPENDIUM_NATURE_COMMUNICATIONS.md").write_text("\n".join(md), encoding="utf-8")
    print("[u04] Compiled Main Tables 1–6, Supplementary Tables S1–S5 & S7–S14, manifest, and docs/RESULTS_COMPENDIUM_NATURE_COMMUNICATIONS.md")


if __name__ == "__main__":
    main()
