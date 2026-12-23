#!/usr/bin/env python3
"""Compile Nature Health Source Data workbook (Source_Data.xlsx).

Creates one worksheet per panel across Main Figures 1–6 (Fig 1a–Fig 6e),
Extended Data Figures 1–7 (ED Fig 1a–ED Fig 7b), and data-driven Supplementary
Figures 2 and 4–6, plus a structured README cover sheet, reading verbatim from
the exact upstream CSV and JSON tables consumed by `src/figures_r/`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_XLSX = ROOT / "results" / "Source_Data.xlsx"
MANUSCRIPT_EXPORT_XLSX = ROOT / "manuscript" / "submission_ready" / "export" / "Source_Data.xlsx"

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Calibri", size=10, color="111111")
TITLE_FONT = Font(name="Calibri", size=12, bold=True, color="1F4E78")
SUBTITLE_FONT = Font(name="Calibri", size=10, italic=True, color="444444")
THIN_BORDER = Border(
    bottom=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"),
)


def _clean_val(v):
    if pd.isna(v):
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def _write_panel_sheet(
    wb: openpyxl.Workbook,
    sheet_name: str,
    title: str,
    source_files: str,
    df: pd.DataFrame,
) -> dict:
    ws = wb.create_sheet(title=sheet_name)
    ws.cell(row=1, column=1, value=title).font = TITLE_FONT
    ws.cell(row=2, column=1, value=f"Upstream source: {source_files}").font = SUBTITLE_FONT

    start_row = 4
    cols = list(df.columns)
    for c_idx, col in enumerate(cols, start=1):
        cell = ws.cell(row=start_row, column=c_idx, value=str(col))
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_offset, row_vals in enumerate(df.itertuples(index=False, name=None), start=1):
        r_num = start_row + r_offset
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=r_num, column=c_idx, value=_clean_val(val))
            cell.font = BODY_FONT
            cell.border = THIN_BORDER

    ws.freeze_panes = f"A{start_row + 1}"
    ws.auto_filter.ref = f"A{start_row}:{get_column_letter(max(1, len(cols)))}{start_row + len(df)}"

    for c_idx, col in enumerate(cols, start=1):
        sample_vals = [str(col)] + [str(v) for v in df.iloc[:200, c_idx - 1].dropna().tolist()]
        max_len = max((len(s) for s in sample_vals), default=10)
        ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 3, 10), 42)

    return {
        "Worksheet": sheet_name,
        "Figure Panel Description": title,
        "Rows": int(len(df)),
        "Columns": int(len(cols)),
        "Upstream Source File(s)": source_files,
    }


def _load_fig1_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    tab_dir = ROOT / "data" / "tables"
    nc_dir = ROOT / "results" / "nc_upgrades"
    fus_dir = ROOT / "results" / "fusion"

    who = pd.read_csv(tab_dir / "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv")
    jpn_extra = pd.DataFrame([
        {"iso3": "JPN", "country": "Japan", "year": 2022, "cases": 505, "source": "JIHS/NIID NESID"},
        {"iso3": "JPN", "country": "Japan", "year": 2023, "cases": 860, "source": "JIHS/NIID NESID"},
        {"iso3": "JPN", "country": "Japan", "year": 2026, "cases": 5206, "source": "JIHS/NIID IDWR 2026 W1–48"},
    ])
    who_long = who.melt(
        id_vars=["iso3", "country", "source"],
        value_vars=[f"cases_{y}" for y in range(2018, 2026)],
        var_name="yr_col",
        value_name="cases",
    ).dropna(subset=["cases"])
    who_long["year"] = who_long["yr_col"].str.replace("cases_", "", regex=False).astype(int)
    f1a = pd.concat([who_long[["iso3", "country", "year", "cases", "source"]], jpn_extra], ignore_index=True)
    base19 = f1a[f1a["year"] == 2019].set_index("iso3")["cases"]
    f1a["ratio_vs_2019"] = (f1a["cases"] / f1a["iso3"].map(base19)).round(4)
    f1a = f1a.sort_values(["iso3", "year"]).reset_index(drop=True)

    f1b = pd.read_csv(nc_dir / "u07d_ridge9_schedule_and_inversion.csv")

    pwr_cop = pd.read_csv(nc_dir / "u07d_copurified_osse_power.csv")
    pwr_cop.insert(0, "source_table", "copurified_DTaP_osse_power")
    pwr_cmp = pd.read_csv(nc_dir / "u07d_rank1_component_osse_power.csv")
    pwr_cmp.insert(0, "source_table", "component_purified_DTaP_osse_power")
    acc_cop = pd.read_csv(nc_dir / "u07d_copurified_osse_accuracy.csv")
    acc_cmp = pd.read_csv(nc_dir / "u07d_rank1_component_osse_accuracy.csv")
    acc_s1_59 = pd.concat([acc_cop, acc_cmp], ignore_index=True)
    acc_s1_59 = acc_s1_59[
        (acc_s1_59["target_stratum"] == "child_5_9y")
        & (acc_s1_59["schedule_arm"] == "S1")
        & (acc_s1_59["eval_window"] == "full_horizon_2025_2032")
    ][["param_set", "booster_formulation", "sample_size_N", "design", "rel_bias_pct", "rel_rmse_pct", "ci95_coverage_pct"]]
    f1c = pd.concat([pwr_cop, pwr_cmp], ignore_index=True).merge(
        acc_s1_59,
        on=["param_set", "booster_formulation", "sample_size_N", "design"],
        how="left",
    )

    coh30 = pd.read_csv(fus_dir / "ch4_m1_multicutoff_30cohorts.csv")[["cohort_id", "country_en", "N", "inflation_40_vs_100"]].dropna()
    coh30 = coh30.rename(columns={"inflation_40_vs_100": "est_over_true_ratio"})
    coh30.insert(0, "layer", "Assay_40_vs_100_same_sera")

    grid = pd.read_csv(nc_dir / "u02_orthogonal_4d_grid_results.csv")
    ridge9 = grid[(grid["kernel"] == "serion_2008") & (grid["delta_ll_profiled"] >= -3.0)]
    wave_rows = []
    for col, lbl in (
        ("hysteresis_D_2021_trough", "Waves_2021_trough"),
        ("hysteresis_D_2024_peak", "Waves_2024_peak"),
        ("hysteresis_D_2025_hangover", "Waves_2025_collapse"),
    ):
        for _, r in ridge9.iterrows():
            wave_rows.append({"layer": lbl, "cohort_id": f"D_R={r['dr_yr']}_eta={r['eta']}_psi={r['psi_boost']}", "est_over_true_ratio": r[col]})
    rank1_id = "Rank1_Global_MLE_dr80_eta0.95_psi1.00"
    for acc_df, des, lbl in (
        (acc_cop, "D1_single_cutoff_100_xsec", "Booster_single100_copurified"),
        (acc_cmp, "D1_single_cutoff_100_xsec", "Booster_single100_component"),
        (acc_cop, "D4_paired_12m_dual_marker", "Corrected_paired12m_copurified"),
        (acc_cmp, "D4_paired_12m_dual_marker", "Corrected_paired12m_component"),
    ):
        sub = acc_df[(acc_df["param_set"] == rank1_id) & (acc_df["target_stratum"] == "child_5_9y") & (acc_df["schedule_arm"] == "S1") & (acc_df["eval_window"] == "full_horizon_2025_2032") & (acc_df["design"] == des)]
        for _, r in sub.iterrows():
            wave_rows.append({"layer": lbl, "cohort_id": f"N={int(r['sample_size_N'])}", "est_over_true_ratio": 1.0 + r["rel_bias_pct"] / 100.0})
    u01_bm = pd.read_csv(nc_dir / "u01_estimator_benchmark_by_epoch_age.csv")
    e5 = u01_bm[(u01_bm["stratum"] == "all_ages") & (u01_bm["estimator"] == "E5_lagrangian_blind_epistemic")]
    for _, r in e5.iterrows():
        wave_rows.append({"layer": "Corrected_birth_cohort_filter_blind", "cohort_id": str(r["epoch_key"]), "est_over_true_ratio": r["fold_ratio_est_over_true"]})
    f1d = pd.concat([coh30, pd.DataFrame(wave_rows)], ignore_index=True)

    return [
        (
            "Fig 1a",
            "Figure 1a: Multi-country post-pandemic pertussis case trajectories indexed to 2019 (15 WHO JRF countries, 2018–2026)",
            "data/tables/nc_extval_who_jrf_resurgence_collapse_2016_2025.csv; JIHS/NIID NESID/IDWR",
            f1a,
        ),
        (
            "Fig 1b",
            "Figure 1b: Projected 2025–2032 health outcome reductions vs raw cross-sectional serosurvey inflation under China's 2025 schedule (9-set 95% CR)",
            "results/nc_upgrades/u07d_ridge9_schedule_and_inversion.csv",
            f1b,
        ),
        (
            "Fig 1c",
            "Figure 1c: Reported 2027–2032 5–9-year incidence change, false-surge rates, and full-horizon relative bias across surveillance designs and N = 500–5,000 (300 blinded trials)",
            "results/nc_upgrades/u07d_copurified_osse_power.csv; u07d_rank1_component_osse_power.csv; u07d_*_osse_accuracy.csv",
            f1c,
        ),
        (
            "Fig 1d",
            "Figure 1d: Quantitative distortion ledger (estimated / true ratio) across assay, epidemic wave, booster, and corrected surveillance layers",
            "results/fusion/ch4_m1_multicutoff_30cohorts.csv; results/nc_upgrades/u02_orthogonal_4d_grid_results.csv; u07d_*_osse_accuracy.csv; u01_estimator_benchmark_by_epoch_age.csv",
            f1d,
        ),
    ]


def _load_fig2_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    exp_dir = ROOT / "results" / "expansion"
    fus_dir = ROOT / "results" / "fusion"

    f2a_dedup = pd.read_csv(nc_dir / "fig_ext_fig1a_wb_strata_dedup.csv")
    f2a_dedup.insert(0, "table_block", "deduplicated_unique_reports_wb_strata")
    f2a_global = pd.read_csv(nc_dir / "fig_ext_supp2_global_map.csv")
    f2a_global.insert(0, "table_block", "country_level_report_entries_65countries")
    f2a = pd.concat([f2a_dedup, f2a_global], ignore_index=True)

    f2b_pts = pd.read_csv(exp_dir / "ch4_ext2_china65_plotdata.csv")
    f2b_pts.insert(0, "series_type", "observed_stratum")
    f2b_curves = pd.read_csv(nc_dir / "fig_ext_china60_probit_curves_crve.csv")
    f2b_curves.insert(0, "series_type", "probit_fit_curve_crve95ci")
    f2b = pd.concat([f2b_pts, f2b_curves], ignore_index=True)

    f2c = pd.read_csv(nc_dir / "u07c_metareg_fixed_cutoff_year.csv")
    f2c = f2c[f2c["spec_id"].isin([
        "spec0_full644_4era_baseline",
        "spec1_fixed_cutoff_100iu_4era",
        "spec2_fixed_cutoff_40iu_4era",
    ])].reset_index(drop=True)

    f2d_elast = pd.read_csv(fus_dir / "ch4_m1_threshold_elasticity_curves.csv")
    f2d_elast.insert(0, "series_type", "power_law_elasticity_curve")
    f2d_coh = pd.read_csv(fus_dir / "ch4_m1_multicutoff_30cohorts.csv")
    f2d_coh.insert(0, "series_type", "cohort_multicutoff_observation")
    f2d = pd.concat([f2d_coh, f2d_elast], ignore_index=True)

    f2e_str = pd.read_csv(fus_dir / "ch4_m1_chinese_lifespan_strata.csv")
    f2e_str.insert(0, "series_type", "chinese_lifespan_stratum")
    f2e_cur = pd.read_csv(fus_dir / "ch4_m1_lifespan_predicted_curves.csv")
    f2e_cur.insert(0, "series_type", "lifespan_predicted_curve")
    f2e_coh = pd.read_csv(ROOT / "data" / "demography_contact" / "pertussis_selected_single_age_cohorts.csv")
    f2e_coh = f2e_coh[(f2e_coh["country"] == "CHN") & (f2e_coh["observation_year"] == 2023)].sort_values("age").copy()
    f2e_coh = pd.DataFrame({
        "series_type": "dtp3_theoretical_cohort_waning_reference",
        "age_years": f2e_coh["age"].astype(float),
        "lt5_pred_pct": (f2e_coh["gap_waning_strict"] * 100.0).round(4),
    })
    f2e = pd.concat([f2e_str, f2e_cur, f2e_coh], ignore_index=True)

    return [
        (
            "Fig 2a",
            "Figure 2a: Global distribution and WHO NIBSC 06/140 standardization across 214 unique country-mapped serosurveys (65 countries)",
            "results/nc_upgrades/fig_ext_fig1a_wb_strata_dedup.csv; fig_ext_supp2_global_map.csv",
            f2a,
        ),
        (
            "Fig 2b",
            "Figure 2b: Chinese quantitative serosurveys (57 independent cohorts / 58 surveys, 616 strata spanning 16–100 IU/mL or U/mL) & probit fits (95% CRVE CIs)",
            "results/expansion/ch4_ext2_china65_plotdata.csv; results/nc_upgrades/fig_ext_china60_probit_curves_crve.csv",
            f2b,
        ),
        (
            "Fig 2c",
            "Figure 2c: Exact Shapley variance decomposition across all 616 strata and fixed >=100 / >=40 IU/mL or U/mL specifications",
            "results/nc_upgrades/u07c_metareg_fixed_cutoff_year.csv",
            f2c,
        ),
        (
            "Fig 2d",
            "Figure 2d: Same-sample multi-cutoff power-law RCDC tail across 30 cohorts in 20 countries (N = 21,780)",
            "results/fusion/ch4_m1_multicutoff_30cohorts.csv; ch4_m1_threshold_elasticity_curves.csv",
            f2d,
        ),
        (
            "Fig 2e",
            "Figure 2e: Lifespan undetectable anti-PT IgG (<5 IU/mL) waning & 2023–2025 back-fill (75 Chinese strata + DTP3 waning curve)",
            "results/fusion/ch4_m1_chinese_lifespan_strata.csv; ch4_m1_lifespan_predicted_curves.csv; data/demography_contact/pertussis_selected_single_age_cohorts.csv",
            f2e,
        ),
    ]


def _load_fig3_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    f3a = pd.read_csv(nc_dir / "u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv")
    f3a = f3a[f3a["age_key"] == "all_ages"].reset_index(drop=True)

    f3bd_mo = pd.read_csv(nc_dir / "u02_r1_nb2_monthly_fit_2010_2025.csv")
    f3bd_mo.insert(0, "series_type", "monthly_notifications_and_rank1_fit")
    f3bd_wk = pd.read_csv(nc_dir / "u09_ridge9_biweekly_envelope_2010_2025.csv")
    f3bd_wk.insert(0, "series_type", "biweekly_rank1_and_9ridge_envelope")
    f3bd = pd.concat([f3bd_mo, f3bd_wk], ignore_index=True)

    f3c = pd.read_csv(nc_dir / "u01_dynamic_ppv_phase_age_table.csv")

    u07b_bm = pd.read_csv(nc_dir / "u07b_dynamic_comparator_benchmark.csv")
    u07b_bm.insert(0, "benchmark_suite", "baseline_9_estimators_u07b")
    sm = pd.read_csv(nc_dir / "u01_structural_misspecification_benchmark.csv")
    sm.insert(0, "benchmark_suite", "E6_triple_structural_misspec")
    e78 = pd.read_csv(nc_dir / "u07b_expanded_misspec_e7_e8.csv")
    e78.insert(0, "benchmark_suite", "E7_fast_decay_and_E8_12prov_metapop")
    f3e = pd.concat([u07b_bm, sm, e78], ignore_index=True)

    return [
        (
            "Fig 3a",
            "Figure 3a: Synthetic non-equilibrium counter-clockwise hysteresis orbit (birth-cohort >=100 IU/mL vs trailing 6-month incidence)",
            "results/nc_upgrades/u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv",
            f3a,
        ),
        (
            "Fig 3b & 3d",
            "Figure 3b,d: China 2010–2025 monthly notifications, NB2 fit, transmissible infection rate, static bias & real-world dynamic PPV",
            "results/nc_upgrades/u02_r1_nb2_monthly_fit_2010_2025.csv; u09_ridge9_biweekly_envelope_2010_2025.csv",
            f3bd,
        ),
        (
            "Fig 3c",
            "Figure 3c: Four-channel Aumann–Shapley attribution of >=100 IU/mL seropositivity across epidemic epochs in 5–9 y and 18–39 y",
            "results/nc_upgrades/u01_dynamic_ppv_phase_age_table.csv",
            f3c,
        ),
        (
            "Fig 3e",
            "Figure 3e: Blinded 20-replicate simulation–recovery and structural misspecification rRMSE across nine incidence estimators (Baseline, E6–E8)",
            "results/nc_upgrades/u07b_dynamic_comparator_benchmark.csv; u01_structural_misspecification_benchmark.csv; u07b_expanded_misspec_e7_e8.csv",
            f3e,
        ),
    ]


def _load_fig4_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    exp_dir = ROOT / "results" / "expansion"
    tab_dir = ROOT / "data" / "tables"

    f4a_age = pd.read_csv(ROOT / "data" / "surveillance" / "unified" / "china_pertussis_age_year_2004_2025_19groups.csv")
    f4a_age.insert(0, "series_type", "national_age_notifications")
    f4a_gen = pd.read_csv(tab_dir / "nc_china_ptxp3_mt28_genomic_series_2015_2025.csv")
    f4a_gen.insert(0, "series_type", "ptxp3_mt28_l10207_genomic_series")
    f4a = pd.concat([f4a_age, f4a_gen], ignore_index=True)

    f4bd_fit = pd.read_csv(nc_dir / "u02_age_surge_decomposition_2021_2025.csv")
    f4bd_fit.insert(0, "table_block", "constant_reporting_full_2010_2025_fit")
    f4bd_ho = pd.read_csv(nc_dir / "u09_mrbp_pre2025_holdout_validation.csv")
    f4bd_ho.insert(0, "table_block", "strict_2010_2024_holdout_refits")
    f4bd = pd.concat([f4bd_fit, f4bd_ho], ignore_index=True)

    f4c = pd.read_csv(exp_dir / "ch4_ext1_severity_spectrum_plotdata.csv")

    return [
        (
            "Fig 4a",
            "Figure 4a: China national age-stratified notifications (2010–2025) & ptxP3-MT28 (L1_02.07) clonal sweep",
            "data/surveillance/unified/china_pertussis_age_year_2004_2025_19groups.csv; data/tables/nc_china_ptxp3_mt28_genomic_series_2015_2025.csv",
            f4a,
        ),
        (
            "Fig 4b & 4d",
            "Figure 4b,d: Age-specific 2021–2024 log-surge attribution and constant-reporting 2024–2025 collapse fits (+ strict 2010–2024 holdout)",
            "results/nc_upgrades/u02_age_surge_decomposition_2021_2025.csv; u09_mrbp_pre2025_holdout_validation.csv",
            f4bd,
        ),
        (
            "Fig 4c",
            "Figure 4c: Five-center pediatric clinical severity inversion across 14,874 confirmed pertussis cases",
            "results/expansion/ch4_ext1_severity_spectrum_plotdata.csv",
            f4c,
        ),
    ]


def _load_fig5_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    tab_dir = ROOT / "data" / "tables"

    f5a_mo = pd.read_csv(nc_dir / "u05_netherlands_monthly_fit_2010_2025.csv")
    f5a_mo.insert(0, "table_block", "monthly_rivm_fit_2010_2024")
    f5a_25 = pd.read_csv(nc_dir / "u05_netherlands_ridge_transfer_summary.csv")
    f5a_25.insert(0, "table_block", "heldout_2025_ridge_transfer_projection")
    f5a = pd.concat([f5a_mo, f5a_25], ignore_index=True)

    f5b = pd.read_csv(nc_dir / "u05_netherlands_longitudinal_5wave_validation.csv")
    f5c = pd.read_csv(nc_dir / "u07c_pienter_empirical_ppv.csv")
    f5d = pd.read_csv(nc_dir / "u05_yiwu_active_surveillance_validation.csv")

    f5e_who = pd.read_csv(tab_dir / "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv")
    jpn26_row = pd.DataFrame([{
        "iso3": "JPN26", "country": "Japan (2026 W1–48 IDWR)", "region": "East Asia",
        "peak_23_24_cases": 89387, "cases_2025": 5206,
        "peak_over_2019_ratio": round(89577.0 / 16845.0, 4),
        "change_2025_vs_23_24_peak_pct": round((5206.0 / 89387.0 - 1.0) * 100.0, 2),
        "source": "JIHS/NIID IDWR 2026 W1–48 follow-up point plotted as Japan '26 arrow endpoint",
    }])
    f5e = pd.concat([f5e_who, jpn26_row], ignore_index=True)

    return [
        (
            "Fig 5a",
            "Figure 5a: Netherlands zero-serology-refit frozen-ridge transfer (2010–2024 monthly RIVM fit & held-out 2025 collapse)",
            "results/nc_upgrades/u05_netherlands_monthly_fit_2010_2025.csv; u05_netherlands_ridge_transfer_summary.csv",
            f5a,
        ),
        (
            "Fig 5b",
            "Figure 5b: Dutch PIENTER-Corona 5-wave longitudinal all-age incidence vs frozen-ridge transfer",
            "results/nc_upgrades/u05_netherlands_longitudinal_5wave_validation.csv",
            f5b,
        ),
        (
            "Fig 5c",
            "Figure 5c: Direct empirical 6-month longitudinal PPV_recent in Dutch PIENTER-Corona (>=6 y, >=50 & >=100 IU/mL) vs frozen transfer",
            "results/nc_upgrades/u07c_pienter_empirical_ppv.csv",
            f5c,
        ),
        (
            "Fig 5d",
            "Figure 5d: Held-out Yiwu active community surveillance validation (9-cell confidence ridge vs rejected eta_b = 0)",
            "results/nc_upgrades/u05_yiwu_active_surveillance_validation.csv",
            f5d,
        ),
        (
            "Fig 5e",
            "Figure 5e: 15-country WHO JRF 2016–2025 resurgence-to-collapse phase portrait (+ Japan 2025 to 2026 collapse)",
            "data/tables/nc_extval_who_jrf_resurgence_collapse_2016_2025.csv",
            f5e,
        ),
    ]


def _load_fig6_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    f6a = pd.read_csv(nc_dir / "fig_ext_booster_gmc_calibration.csv")
    f6b = pd.read_csv(nc_dir / "u07e_rank1_yearly_estimates_N1000.csv")

    acc_cop = pd.read_csv(nc_dir / "u07d_copurified_osse_accuracy.csv")
    pwr_cop = pd.read_csv(nc_dir / "u07d_copurified_osse_power.csv")
    acc_cmp = pd.read_csv(nc_dir / "u07d_rank1_component_osse_accuracy.csv")
    pwr_cmp = pd.read_csv(nc_dir / "u07d_rank1_component_osse_power.csv")
    acc_cop.insert(0, "table_block", "copurified_incidence_accuracy")
    pwr_cop.insert(0, "table_block", "copurified_policy_power_and_sign_reversal")
    acc_cmp.insert(0, "table_block", "component_incidence_accuracy")
    pwr_cmp.insert(0, "table_block", "component_policy_power_and_sign_reversal")
    f6c = pd.concat([acc_cop, pwr_cop, acc_cmp, pwr_cmp], ignore_index=True)

    iga_sweep = pd.read_csv(nc_dir / "u07e_rank1_iga_prior_sensitivity_sweep.csv")
    f6d = iga_sweep[iga_sweep["sweep_block"] == "ttx_vaccine_screening_sensitivity"].reset_index(drop=True)
    f6e = pd.read_csv(nc_dir / "fig_ext_gaasbeek_pt_iga_thresholds.csv")

    return [
        (
            "Fig 6a",
            "Figure 6a: Post-booster anti-PT IgG GMC kinetics in human cohorts vs co-purified and component-purified DTaP curves",
            "results/nc_upgrades/fig_ext_booster_gmc_calibration.csv",
            f6a,
        ),
        (
            "Fig 6b",
            "Figure 6b: Blinded annual 5–9-year incidence tracking across surveillance designs (Rank 1 MLE, N = 1,000, 300 trials)",
            "results/nc_upgrades/u07e_rank1_yearly_estimates_N1000.csv",
            f6b,
        ),
        (
            "Fig 6c",
            "Figure 6c: Sample-size scaling (N = 500–5,000, 300 blinded trials) of 5–9-year rRMSE and statistically significant false-surge alarms",
            "results/nc_upgrades/u07d_copurified_osse_accuracy.csv; u07d_copurified_osse_power.csv; u07d_rank1_component_osse_accuracy.csv; u07d_rank1_component_osse_power.csv",
            f6c,
        ),
        (
            "Fig 6d",
            "Figure 6d: Vaccine-screening protocol x cohort-size robustness (relative bias & 95% CI coverage for 12-month paired sera)",
            "results/nc_upgrades/u07e_rank1_iga_prior_sensitivity_sweep.csv",
            f6d,
        ),
        (
            "Fig 6e",
            "Figure 6e: Empirical community (>=1.6 IU/mL) vs hospital (>=12 IU/mL) serum anti-PT IgA sensitivity and specificity",
            "results/nc_upgrades/fig_ext_gaasbeek_pt_iga_thresholds.csv; references/primary_archives/020_gaasbeek2026antibody_source_data.xlsx",
            f6e,
        ),
    ]


def _load_ed_fig_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    exp_dir = ROOT / "results" / "expansion"
    fus_dir = ROOT / "results" / "fusion"
    tab_dir = ROOT / "data" / "tables"

    # ED Fig 1 (Non-equilibrium cohort filtering, Lexis PPV & wave-amplitude recovery)
    ed1ab = pd.read_csv(nc_dir / "u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv")
    wr = pd.read_csv(nc_dir / "fig_ext_u01_wave_ratio_intervals.csv")
    u07b_sum = json.loads((nc_dir / "u07b_summary.json").read_text(encoding="utf-8"))
    u07b_wr_dict = u07b_sum["benchmark1_dynamic_comparators"]["wave_ratio_recovery"]
    tvfoi_wr_rows = []
    for est_id in ("E_tvFoI_100", "E_tvFoI_100_ppv", "E_tvFoI_multi", "E_tvFoI_multi_ppv"):
        rec = u07b_wr_dict[est_id]
        tvfoi_wr_rows.append({
            "estimator_id": est_id,
            "true_ratio_2024_vs_2019": rec["true_peak_2024_vs_2019"],
            "est_ratio_2024_vs_2019": rec["est_peak_2024_vs_2019_ratio_of_means"],
            "q025_2024_vs_2019": rec["est_peak_2024_vs_2019_q025"],
            "q975_2024_vs_2019": rec["est_peak_2024_vs_2019_q975"],
            "true_ratio_2025_vs_2024": rec["true_collapse_2025_vs_2024"],
            "est_ratio_2025_vs_2024": rec["est_collapse_2025_vs_2024_ratio_of_means"],
            "q025_2025_vs_2024": rec["est_collapse_2025_vs_2024_q025"],
            "q975_2025_vs_2024": rec["est_collapse_2025_vs_2024_q975"],
        })
    ed1c = pd.concat([wr, pd.DataFrame(tvfoi_wr_rows)], ignore_index=True)

    # ED Fig 2
    ed2a = pd.read_csv(nc_dir / "u02_orthogonal_4d_grid_results.csv")
    ed2b = pd.read_csv(nc_dir / "u02_r1_betabinom_serology_fit.csv")

    # ED Fig 3
    ed3a = pd.read_csv(nc_dir / "u07c_strict_shandong_lopo_annual.csv")
    ed3b = pd.read_csv(tab_dir / "nc_china_shandong_serial_2017_2024.csv")

    # ED Fig 4 (Zhejiang 2020 individual-level multi-antigen audit, zero-PII verified)
    ed4a = pd.read_csv(nc_dir / "u08_zj2020_multicutoff_tail.csv")
    ed4b = pd.read_csv(nc_dir / "u08_zj2020_multiantigen_coelevation.csv")
    ed4c = pd.read_csv(nc_dir / "u08_zj2020_city_overdispersion.csv")
    ed4d = pd.read_csv(nc_dir / "u08_zj2020_age_waning_discontinuity.csv")

    forbidden_pii = {"name", "birthday", "id", "phone", "address"}
    for sf_name, sf_df in (
        ("ED Fig 4a", ed4a), ("ED Fig 4b", ed4b), ("ED Fig 4c", ed4c), ("ED Fig 4d", ed4d),
    ):
        for col in sf_df.columns:
            tokens = set(str(col).lower().split("_"))
            if str(col).lower() in forbidden_pii or (tokens & forbidden_pii):
                raise ValueError(f"PII column {col!r} detected in {sf_name}!")

    # ED Fig 5
    ed5a = pd.read_csv(nc_dir / "u02_mrbp_surge_sensitivity.csv")
    pcr_age = pd.read_csv(exp_dir / "ch4_ext1_pcr_positivity_plotdata.csv")
    pcr_age.insert(0, "table_block", "age_stratified_hospital_pcr_positivity")
    jinan_age = pd.read_csv(
        ROOT / "data" / "serology" / "raw_provenance" / "ch03_web"
        / "jinan_pertussis_pcr_annual_2022_2024" / "aggregate" / "ch4_jinan_pertussis_tngs_age_2022_2024.csv"
    )
    jinan_age = jinan_age[jinan_age["year"] == 2024].copy()
    jinan_age.insert(0, "table_block", "jinan_2024_tngs_age_profile")
    pcr_ts = pd.read_csv(tab_dir / "nc_china_pcr_denominator_timeseries_2018_2025.csv")
    pcr_ts.insert(0, "table_block", "annual_pcr_tngs_testing_denominators")
    ed5b = pd.concat([pcr_age, jinan_age, pcr_ts], ignore_index=True)

    # ED Fig 6
    ed6a = pd.read_csv(nc_dir / "u05_netherlands_estimator_vs_longitudinal_truth.csv")
    ed6b_ser = pd.read_csv(tab_dir / "nc_extval_japan_nesvpd_2008_2025.csv")
    ed6b_ser.insert(0, "table_block", "nesvpd_5wave_serology")
    ed6b_notif = pd.DataFrame([
        {"table_block": "nesid_idwr_annual_notifications", "year": 2018, "annual_cases": 11190, "note": "NESID full year"},
        {"table_block": "nesid_idwr_annual_notifications", "year": 2019, "annual_cases": 16845, "note": "NESID full year"},
        {"table_block": "nesid_idwr_annual_notifications", "year": 2020, "annual_cases": 2938, "note": "NESID full year"},
        {"table_block": "nesid_idwr_annual_notifications", "year": 2021, "annual_cases": 752, "note": "NESID full year"},
        {"table_block": "nesid_idwr_annual_notifications", "year": 2022, "annual_cases": 505, "note": "NESID full year"},
        {"table_block": "nesid_idwr_annual_notifications", "year": 2023, "annual_cases": 860, "note": "NESID full year"},
        {"table_block": "nesid_idwr_annual_notifications", "year": 2024, "annual_cases": 4095, "note": "NESID full year"},
        {"table_block": "nesid_idwr_annual_notifications", "year": 2025, "annual_cases": 89387, "note": "NESID/IDWR 2025 surge"},
        {"table_block": "nesid_idwr_annual_notifications", "year": 2026, "annual_cases": 5206, "note": "IDWR 2026 W1–48 (-94.2% vs 2025)"},
    ])
    ed6b = pd.concat([ed6b_ser, ed6b_notif], ignore_index=True)
    ed6c = pd.read_csv(nc_dir / "fig_ext_vancouver_korea_cohorts.csv")

    # ED Fig 7
    ed7a = pd.read_csv(nc_dir / "u07e_rank1_forward_2025_2032_trajectories.csv")
    ed7b_all = pd.read_csv(nc_dir / "u07e_rank1_iga_prior_sensitivity_sweep.csv")
    ed7b = ed7b_all[ed7b_all["sweep_block"] == "iga_separation_x_prior_misspec"].reset_index(drop=True)

    return [
        ("ED Fig 1a-b", "Extended Data Figure 1a,b: Synthetic non-equilibrium wave & age-by-time dynamic PPV Lexis surface", "results/nc_upgrades/u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv", ed1ab),
        ("ED Fig 1c", "Extended Data Figure 1c: Wave-amplitude recovery phase plane (2024/2019 surge vs 2025/2024 collapse ratios)", "results/nc_upgrades/fig_ext_u01_wave_ratio_intervals.csv; u07b_summary.json", ed1c),
        ("ED Fig 2a", "Extended Data Figure 2a: Complete 240-cell 5D profile log-likelihood surface (D_R, eta_b, psi_boost, kernel)", "results/nc_upgrades/u02_orthogonal_4d_grid_results.csv", ed2a),
        ("ED Fig 2b", "Extended Data Figure 2b: 150 WHO-calibrated Chinese serological strata (22 studies, 12 provinces, N = 54,407)", "results/nc_upgrades/u02_r1_betabinom_serology_fit.csv", ed2b),
        ("ED Fig 3a", "Extended Data Figure 3a: Strict notification-excluded Shandong LOPO annual seropositivity (2017–2024, 9 ridge cells)", "results/nc_upgrades/u07c_strict_shandong_lopo_annual.csv", ed3a),
        ("ED Fig 3b", "Extended Data Figure 3b: Shandong Provincial CDC same-laboratory Euroimmun age-by-year matrix (N = 9,282)", "data/tables/nc_china_shandong_serial_2017_2024.csv", ed3b),
        ("ED Fig 4a", "Extended Data Figure 4a: Zhejiang 2020 individual-level multi-cutoff anti-PT IgG tail ratio (>=5 y, N = 2,912)", "results/nc_upgrades/u08_zj2020_multicutoff_tail.csv", ed4a),
        ("ED Fig 4b", "Extended Data Figure 4b: Zhejiang 2020 multi-antigen co-elevation of anti-FHA & anti-PRN IgG across anti-PT tiers", "results/nc_upgrades/u08_zj2020_multiantigen_coelevation.csv", ed4b),
        ("ED Fig 4c", "Extended Data Figure 4c: Zhejiang 2020 11-city spatial heterogeneity and Beta-Binomial overdispersion (>=5 y)", "results/nc_upgrades/u08_zj2020_city_overdispersion.csv", ed4c),
        ("ED Fig 4d", "Extended Data Figure 4d: Zhejiang 2020 post-4th-dose <5 y waning & age-5.00 assay-resolution discontinuity (N = 4,459)", "results/nc_upgrades/u08_zj2020_age_waning_discontinuity.csv", ed4d),
        ("ED Fig 5a", "Extended Data Figure 5a: Simultaneous 3-stream joint AIC comparison across five ptxP3 x school-PCR factorial regimes", "results/nc_upgrades/u02_mrbp_surge_sensitivity.csv", ed5a),
        ("ED Fig 5b", "Extended Data Figure 5b: Multicenter hospital PCR/tNGS age-positivity spectrum & denominators (N = 143,400)", "results/expansion/ch4_ext1_pcr_positivity_plotdata.csv; ch4_jinan_pertussis_tngs_age_2022_2024.csv; data/tables/nc_china_pcr_denominator_timeseries_2018_2025.csv", ed5b),
        ("ED Fig 6a", "Extended Data Figure 6a: Dutch 6–18 y resurgence-year incidence estimator benchmark vs longitudinal truth", "results/nc_upgrades/u05_netherlands_estimator_vs_longitudinal_truth.csv", ed6a),
        ("ED Fig 6b", "Extended Data Figure 6b: Official 5-wave Japan NESVPD FY2008–FY2025 anti-PT IgG (N = 6,630) & 2026 IDWR collapse", "data/tables/nc_extval_japan_nesvpd_2008_2025.csv", ed6b),
        ("ED Fig 6c", "Extended Data Figure 6c: Cross-regional replication in Vancouver paired sera vs flat GMC and South Korea dual-platform sera", "results/nc_upgrades/fig_ext_vancouver_korea_cohorts.csv", ed6c),
        ("ED Fig 7a", "Extended Data Figure 7a: Forward 2025–2032 5–9-year trajectories & vaccine-induced raw IgG gap under co-purified vs component boosters", "results/nc_upgrades/u07e_rank1_forward_2025_2032_trajectories.csv", ed7a),
        ("ED Fig 7b", "Extended Data Figure 7b: Operating boundary sweep across silent-boosting IgA reactivity (15–60%) & kinetic prior mismatch (+/-40%)", "results/nc_upgrades/u07e_rank1_iga_prior_sensitivity_sweep.csv", ed7b),
    ]


def _load_supp_fig_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"

    sf2_map = pd.read_csv(nc_dir / "fig_ext_supp2_global_map.csv")
    sf2_map.insert(0, "panel_block", "global_241_country_coverage")
    sf2_era = pd.read_csv(nc_dir / "fig_ext_supp2_global_assay_era.csv")
    sf2_era.insert(0, "panel_block", "global_241_assay_era_evolution")
    sf2_jbi = pd.read_csv(nc_dir / "fig_ext_supp2_jbi_quality_22cohorts.csv")
    sf2_jbi.insert(0, "panel_block", "jbi_quality_22_who_cohorts")
    sf2_res = pd.read_csv(nc_dir / "fig_ext_supp2_small_sample_residuals.csv")
    sf2_res.insert(0, "panel_block", "regression_adjusted_residual_funnel")
    sf2 = pd.concat([sf2_map, sf2_era, sf2_jbi, sf2_res], ignore_index=True)

    sf4 = pd.read_csv(nc_dir / "u02_assay_family_sensitivity.csv")

    sf5_prof = pd.read_csv(nc_dir / "u07a_continuous_profiles.csv")
    sf5_prof.insert(0, "panel_block", "continuous_1d_profile_likelihood")
    sf5_sens = pd.read_csv(nc_dir / "u07a_global_fixed_param_sensitivity.csv")
    sf5_sens.insert(0, "panel_block", "global_20scenario_fixed_param_sensitivity")
    sf5 = pd.concat([sf5_prof, sf5_sens], ignore_index=True)

    sf6_p3 = pd.read_csv(nc_dir / "u05_netherlands_pienter3_platform_sensitivity.csv")
    sf6_p3.insert(0, "panel_block", "pienter3_platform_sensitivity")
    sf6_pc = pd.read_csv(nc_dir / "fig_ext_nl_pico_contacts_by_round.csv")
    sf6_pc.insert(0, "panel_block", "pico_contact_diaries")
    sf6_rc = pd.read_csv(nc_dir / "fig_ext_gaasbeek_pt_iga_roc.csv")
    sf6_rc.insert(0, "panel_block", "pt_iga_vs_igg_roc")
    sf6 = pd.concat([sf6_p3, sf6_pc, sf6_rc], ignore_index=True)

    return [
        ("Supp Fig 2", "Supplementary Figure 2: Global 241-report geographic coverage, assay standardization evolution, JBI quality appraisal & residual funnel", "results/nc_upgrades/fig_ext_supp2_global_map.csv; fig_ext_supp2_global_assay_era.csv; fig_ext_supp2_jbi_quality_22cohorts.csv; fig_ext_supp2_small_sample_residuals.csv", sf2),
        ("Supp Fig 4", "Supplementary Figure 4: Assay-family 7D platform-offset sensitivity (complementing ED Fig 2)", "results/nc_upgrades/u02_assay_family_sensitivity.csv", sf4),
        ("Supp Fig 5", "Supplementary Figure 5: Continuous 1D D_R profile likelihood & 20-scenario global fixed-parameter sensitivity of D(t)", "results/nc_upgrades/u07a_continuous_profiles.csv; u07a_global_fixed_param_sensitivity.csv", sf5),
        ("Supp Fig 6", "Supplementary Figure 6: Dutch PIENTER-3 platform sensitivity, PiCo daily contact diaries (N = 62,490) & PT-IgA ROC curves", "results/nc_upgrades/u05_netherlands_pienter3_platform_sensitivity.csv; fig_ext_nl_pico_contacts_by_round.csv; fig_ext_gaasbeek_pt_iga_roc.csv", sf6),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for Source_Data.xlsx (default: results/Source_Data.xlsx).",
    )
    args = parser.parse_args()
    out_xlsx = args.output.resolve() if args.output is not None else DEFAULT_OUT_XLSX
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    readme_ws = wb.active
    readme_ws.title = "README"

    panels: list[tuple[str, str, str, pd.DataFrame]] = (
        _load_fig1_panels()
        + _load_fig2_panels()
        + _load_fig3_panels()
        + _load_fig4_panels()
        + _load_fig5_panels()
        + _load_fig6_panels()
        + _load_ed_fig_panels()
        + _load_supp_fig_panels()
    )

    index_rows = []
    for sheet_name, title, src, df in panels:
        index_rows.append(_write_panel_sheet(wb, sheet_name, title, src, df))

    readme_ws.cell(
        row=1,
        column=1,
        value="Source Data — Epidemic waves and childhood boosters distort serological evaluation of pertussis vaccination",
    ).font = TITLE_FONT
    readme_ws.cell(
        row=2,
        column=1,
        value="Nature Health Source Data workbook compiling verbatim numeric plotting tables for Main Figures 1–6, Extended Data Figures 1–7, and Supplementary Figures 2 and 4–6.",
    ).font = SUBTITLE_FONT

    idx_df = pd.DataFrame(index_rows)
    start_row = 4
    for c_idx, col in enumerate(idx_df.columns, start=1):
        cell = readme_ws.cell(row=start_row, column=c_idx, value=col)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
    for r_off, row_vals in enumerate(idx_df.itertuples(index=False, name=None), start=1):
        for c_idx, val in enumerate(row_vals, start=1):
            cell = readme_ws.cell(row=start_row + r_off, column=c_idx, value=_clean_val(val))
            cell.font = BODY_FONT
            cell.border = THIN_BORDER

    readme_ws.freeze_panes = "A5"
    for c_idx, width in enumerate([18, 78, 10, 10, 72], start=1):
        readme_ws.column_dimensions[get_column_letter(c_idx)].width = width

    wb.save(out_xlsx)
    print(f"Wrote {out_xlsx} ({len(panels)} figure-panel sheets + README, {out_xlsx.stat().st_size / 1024:.1f} KB)")
    if args.output is None and (ROOT / "manuscript" / "submission_ready").is_dir():
        MANUSCRIPT_EXPORT_XLSX.parent.mkdir(parents=True, exist_ok=True)
        if out_xlsx.resolve() != MANUSCRIPT_EXPORT_XLSX.resolve():
            shutil.copy2(out_xlsx, MANUSCRIPT_EXPORT_XLSX)
            print(f"Mirrored Source_Data.xlsx to {MANUSCRIPT_EXPORT_XLSX}")
    for r in index_rows:
        print(f"  {r['Worksheet']:16s} | rows={r['Rows']:5d} | cols={r['Columns']:2d}")


if __name__ == "__main__":
    main()
