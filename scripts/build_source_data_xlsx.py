#!/usr/bin/env python3
"""Compile Nature Communications Source Data workbook (Source_Data.xlsx).

Creates one worksheet per panel across Main Figures 1–6 (Fig 1a–Fig 6f) and
data-driven Supplementary Figures 3–6, plus a structured README cover sheet,
reading verbatim from the exact upstream CSV and JSON tables consumed by
`src/figures_r/fig1_*.R`–`fig6_*.R` and `src/figures_r/supp_fig3_*.R`–`supp_fig6_*.R`.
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
    nc_dir = ROOT / "results" / "nc_upgrades"
    exp_dir = ROOT / "results" / "expansion"
    fus_dir = ROOT / "results" / "fusion"

    f1a = pd.read_csv(nc_dir / "fig_ext_china_prov_sero_coverage.csv")

    f1b_pts = pd.read_csv(exp_dir / "ch4_ext2_china65_plotdata.csv")
    f1b_pts.insert(0, "series_type", "observed_stratum")
    f1b_curves = pd.read_csv(exp_dir / "ch4_ext2_china65_pred_curves.csv")
    f1b_curves.insert(0, "series_type", "probit_fit_curve")
    f1b = pd.concat([f1b_pts, f1b_curves], ignore_index=True)

    f1c = pd.read_csv(exp_dir / "ch4_ext2_china65_variance_decomp_cn.csv")

    f1d_elast = pd.read_csv(fus_dir / "ch4_m1_threshold_elasticity_curves.csv")
    f1d_elast.insert(0, "series_type", "power_law_elasticity_curve")
    f1d_coh = pd.read_csv(fus_dir / "ch4_m1_multicutoff_30cohorts.csv")
    f1d_coh.insert(0, "series_type", "cohort_multicutoff_observation")
    f1d = pd.concat([f1d_coh, f1d_elast], ignore_index=True)

    f1e = pd.read_csv(nc_dir / "fig_ext_eu18_ttx_pt_coelevation.csv")

    f1f_str = pd.read_csv(fus_dir / "ch4_m1_chinese_lifespan_strata.csv")
    f1f_str.insert(0, "series_type", "chinese_lifespan_stratum")
    f1f_cur = pd.read_csv(fus_dir / "ch4_m1_lifespan_predicted_curves.csv")
    f1f_cur.insert(0, "series_type", "lifespan_predicted_curve")
    f1f = pd.concat([f1f_str, f1f_cur], ignore_index=True)

    return [
        (
            "Fig 1a",
            "Figure 1a: Provincial coverage of 22 WHO NIBSC 06/140 Chinese cohorts (12 provinces, N = 54,407) vs non-WHO surveys",
            "results/nc_upgrades/fig_ext_china_prov_sero_coverage.csv; results/nc_tables/Table1_Chinese_FullText_Serology_Calibration_Cohorts.csv",
            f1a,
        ),
        (
            "Fig 1b",
            "Figure 1b: Chinese quantitative serosurveys (60 studies, 644 strata), probit fits & mixed-antigen gap",
            "results/expansion/ch4_ext2_china65_plotdata.csv; ch4_ext2_china65_pred_curves.csv",
            f1b,
        ),
        (
            "Fig 1c",
            "Figure 1c: Three-level Shapley variance decomposition (R2m, tau2, sigma2)",
            "results/expansion/ch4_ext2_china65_variance_decomp_cn.csv",
            f1c,
        ),
        (
            "Fig 1d",
            "Figure 1d: 20-country, 30-cohort same-sera multi-cutoff RCDC curves (N = 21,780)",
            "results/fusion/ch4_m1_multicutoff_30cohorts.csv; ch4_m1_threshold_elasticity_curves.csv",
            f1d,
        ),
        (
            "Fig 1e",
            "Figure 1e: Individual-level 18-country European adult sera (N = 10,302): Ttx-IgG vaccine co-elevation gradient",
            "results/nc_upgrades/fig_ext_eu18_ttx_pt_coelevation.csv; data/external_open/berbers2021_eu",
            f1e,
        ),
        (
            "Fig 1f",
            "Figure 1f: Lifespan undetectable anti-PT IgG (<5 IU/mL) waning & 2023–2025 back-fill (75 Chinese strata)",
            "results/fusion/ch4_m1_chinese_lifespan_strata.csv; ch4_m1_lifespan_predicted_curves.csv",
            f1f,
        ),
    ]


def _load_fig2_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    f2abc = pd.read_csv(nc_dir / "u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv")
    f2d = pd.read_csv(nc_dir / "u01_dynamic_ppv_phase_age_table.csv")

    bm = pd.read_csv(nc_dir / "u01_estimator_benchmark_by_epoch_age.csv")
    bm.insert(0, "benchmark_suite", "core_zero_oracle_E1_to_E5")
    sm = pd.read_csv(nc_dir / "u01_structural_misspecification_benchmark.csv")
    sm.insert(0, "benchmark_suite", "anti_inverse_crime_struct_misspec_E6")
    f2e = pd.concat([bm, sm], ignore_index=True)

    t2 = pd.read_csv(ROOT / "results" / "nc_tables" / "Table2_ZeroOracle_SimRecovery_Estimator_Benchmark.csv")
    t2.insert(0, "benchmark_suite", "core_baseline_DGP")
    s9 = pd.read_csv(ROOT / "results" / "nc_tables" / "SuppTable_S9_Structural_Misspecification_Benchmark.csv")
    s9.insert(0, "benchmark_suite", "anti_inverse_crime_struct_misspec_DGP")
    f2f = pd.concat([t2, s9], ignore_index=True)

    return [
        (
            "Fig 2a-c",
            "Figure 2a–c: Synthetic non-equilibrium wave, counter-clockwise hysteresis loop & age-by-time dynamic PPV Lexis surface",
            "results/nc_upgrades/u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv",
            f2abc,
        ),
        (
            "Fig 2d",
            "Figure 2d: Four-channel Aumann–Shapley dynamic PPV decomposition across epidemic epochs",
            "results/nc_upgrades/u01_dynamic_ppv_phase_age_table.csv",
            f2d,
        ),
        (
            "Fig 2e",
            "Figure 2e: Blinded simulation–recovery & structural misspecification benchmark across incidence estimators",
            "results/nc_upgrades/u01_estimator_benchmark_by_epoch_age.csv; u01_structural_misspecification_benchmark.csv",
            f2e,
        ),
        (
            "Fig 2f",
            "Figure 2f: Wave-amplitude recovery phase plane (2024/2019 surge vs 2025/2024 collapse ratios)",
            "results/nc_upgrades/u01_summary.json; results/nc_tables/Table2_ZeroOracle_SimRecovery_Estimator_Benchmark.csv",
            f2f,
        ),
    ]


def _load_fig3_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    tab_dir = ROOT / "data" / "tables"

    f3a_mo = pd.read_csv(nc_dir / "u02_r1_nb2_monthly_fit_2010_2025.csv")
    f3a_mo.insert(0, "series_type", "monthly_notifications_and_fit")
    f3ae_wk = pd.read_csv(nc_dir / "u02_china_dynamic_ppv_biweekly_2010_2025.csv")
    f3ae_wk.insert(0, "series_type", "biweekly_infection_ppv_and_static_inversion")
    f3ae = pd.concat([f3a_mo, f3ae_wk], ignore_index=True)

    f3b = pd.read_csv(nc_dir / "u02_orthogonal_4d_grid_results.csv")
    f3c = pd.read_csv(ROOT / "results" / "nc_tables" / "Table3A_Full5D_Identifiability_Ridge_vs_Invariants.csv")
    f3d = pd.read_csv(nc_dir / "u02_r1_betabinom_serology_fit.csv")
    f3f = pd.read_csv(nc_dir / "u02_shandong_lopo_out_of_sample.csv")
    f3g = pd.read_csv(tab_dir / "nc_china_shandong_serial_2017_2024.csv")

    return [
        (
            "Fig 3a & 3e",
            "Figure 3a,e: China 2010–2025 monthly notifications, NB2 fit, shedding rate, static bias & real-world dynamic PPV swing",
            "results/nc_upgrades/u02_r1_nb2_monthly_fit_2010_2025.csv; u02_china_dynamic_ppv_biweekly_2010_2025.csv",
            f3ae,
        ),
        (
            "Fig 3b",
            "Figure 3b: Complete 240-cell 5D profile log-likelihood surface (D_R, eta_b, psi_boost, antibody kernel)",
            "results/nc_upgrades/u02_orthogonal_4d_grid_results.csv",
            f3b,
        ),
        (
            "Fig 3c",
            "Figure 3c: 2024 national infection scale ridge vs conserved hysteresis distortion ratios D(t)",
            "results/nc_tables/Table3A_Full5D_Identifiability_Ridge_vs_Invariants.csv",
            f3c,
        ),
        (
            "Fig 3d",
            "Figure 3d: All 150 WHO-calibrated Chinese serological strata (22 studies, 12 provinces, N = 54,407) & platform parity",
            "results/nc_upgrades/u02_r1_betabinom_serology_fit.csv; u02_assay_family_sensitivity.csv",
            f3d,
        ),
        (
            "Fig 3f",
            "Figure 3f: Strict Leave-One-Province-Out (LOPO) out-of-sample Shandong annual seropositivity (2017–2024)",
            "results/nc_upgrades/u02_shandong_lopo_out_of_sample.csv",
            f3f,
        ),
        (
            "Fig 3g",
            "Figure 3g: Shandong Provincial CDC same-laboratory Euroimmun age-by-year seropositivity matrix (N = 9,282)",
            "data/tables/nc_china_shandong_serial_2017_2024.csv",
            f3g,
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

    f4b = pd.read_csv(nc_dir / "u02_mrbp_surge_sensitivity.csv")
    f4cf = pd.read_csv(nc_dir / "u02_age_surge_decomposition_2021_2025.csv")

    pcr_age = pd.read_csv(exp_dir / "ch4_ext1_pcr_positivity_plotdata.csv")
    pcr_age.insert(0, "table_block", "age_stratified_hospital_pcr_positivity")
    pcr_ts = pd.read_csv(tab_dir / "nc_china_pcr_denominator_timeseries_2018_2025.csv")
    pcr_ts.insert(0, "table_block", "annual_pcr_tngs_testing_denominators")
    f4d = pd.concat([pcr_age, pcr_ts], ignore_index=True)

    f4e = pd.read_csv(exp_dir / "ch4_ext1_severity_spectrum_plotdata.csv")

    return [
        (
            "Fig 4a",
            "Figure 4a: China national age-stratified notifications (2010–2025) & ptxP3-MT28 (L1_02.07) clonal sweep",
            "data/surveillance/unified/china_pertussis_age_year_2004_2025_19groups.csv; data/tables/nc_china_ptxp3_mt28_genomic_series_2015_2025.csv",
            f4a,
        ),
        (
            "Fig 4b",
            "Figure 4b: Simultaneous 3-stream joint AIC comparison across five ptxP3-MRBP x school-PCR factorial regimes",
            "results/nc_upgrades/u02_mrbp_surge_sensitivity.csv",
            f4b,
        ),
        (
            "Fig 4c & 4f",
            "Figure 4c,f: Age-specific 2021–2024 log-surge attribution and out-of-sample 2024–2025 collapse validation",
            "results/nc_upgrades/u02_age_surge_decomposition_2021_2025.csv",
            f4cf,
        ),
        (
            "Fig 4d",
            "Figure 4d: Independent multicenter hospital PCR/tNGS testing denominators & school-age positivity peak (N = 143,400)",
            "results/expansion/ch4_ext1_pcr_positivity_plotdata.csv; data/tables/nc_china_pcr_denominator_timeseries_2018_2025.csv",
            f4d,
        ),
        (
            "Fig 4e",
            "Figure 4e: Five-center pediatric clinical severity inversion across 14,874 confirmed pertussis cases",
            "results/expansion/ch4_ext1_severity_spectrum_plotdata.csv",
            f4e,
        ),
    ]


def _load_fig5_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    tab_dir = ROOT / "data" / "tables"

    f5a = pd.read_csv(nc_dir / "u05_netherlands_monthly_fit_2010_2025.csv")
    f5b = pd.read_csv(nc_dir / "u05_netherlands_longitudinal_5wave_validation.csv")
    f5c = pd.read_csv(nc_dir / "u05_netherlands_estimator_vs_longitudinal_truth.csv")
    f5d = pd.read_csv(nc_dir / "u05_yiwu_active_surveillance_validation.csv")
    f5e_jpn = pd.read_csv(tab_dir / "nc_extval_japan_nesvpd_2008_2025.csv")
    f5f_intl = pd.read_csv(nc_dir / "fig_ext_vancouver_korea_cohorts.csv")
    f5g_who = pd.read_csv(tab_dir / "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv")

    return [
        (
            "Fig 5a",
            "Figure 5a: Netherlands zero-serology-refit frozen-ridge transfer (2010–2025 monthly RIVM fit & 2025 collapse)",
            "results/nc_upgrades/u05_netherlands_monthly_fit_2010_2025.csv",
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
            "Figure 5c: Dutch 6–18 y resurgence-year incidence estimator benchmark vs longitudinal truth",
            "results/nc_upgrades/u05_netherlands_estimator_vs_longitudinal_truth.csv",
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
            "Figure 5e: Official 5-wave JIHS/NIID Japan NESVPD FY2008–FY2025 anti-PT IgG (N = 6,630) & 2026 W1–48 IDWR collapse",
            "data/tables/nc_extval_japan_nesvpd_2008_2025.csv; results/nc_tables/SuppTable_S14_Japan_5Wave_NESVPD_2008_2025_and_2026_Collapse.csv",
            f5e_jpn,
        ),
        (
            "Fig 5f",
            "Figure 5f: Cross-regional replication in Vancouver longitudinal paired sera vs flat GMC and South Korea dual-platform sera",
            "results/nc_upgrades/fig_ext_vancouver_korea_cohorts.csv; data/tables/nc_extval_international_cohorts_synthesis.csv",
            f5f_intl,
        ),
        (
            "Fig 5g",
            "Figure 5g: 15-country WHO JRF 2016–2025 resurgence-to-collapse phase portrait",
            "data/tables/nc_extval_who_jrf_resurgence_collapse_2016_2025.csv",
            f5g_who,
        ),
    ]


def _load_fig6_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    f6a = pd.read_csv(nc_dir / "u03_forward_2025_2032_trajectories.csv")

    u03_sum = json.loads((nc_dir / "u03_summary.json").read_text(encoding="utf-8"))
    impact = u03_sum.get(
        "china_2025_schedule_switch_epidemiological_impact_2025_2032",
        u03_sum.get("epidemiological_impact_2025_2032", {}),
    )
    if isinstance(impact, dict) and impact:
        f6b = pd.DataFrame(
            [{"endpoint": k, "value": v if not isinstance(v, (dict, list)) else json.dumps(v)} for k, v in impact.items()]
        )
    else:
        f6b = pd.read_csv(ROOT / "results" / "nc_tables" / "Table5_Post2025_Schedule_Switch_ZeroOracle_OSSE.csv")

    f6c = pd.read_csv(nc_dir / "fig_ext_gaasbeek_pt_iga_thresholds.csv")
    f6d = pd.read_csv(nc_dir / "u03_osse_yearly_estimates_N1000.csv")

    acc = pd.read_csv(nc_dir / "u03_osse_incidence_accuracy.csv")
    pwr = pd.read_csv(nc_dir / "u03_osse_policy_power_table.csv")
    acc.insert(0, "table_block", "incidence_accuracy")
    pwr.insert(0, "table_block", "policy_power_and_sign_reversal")
    f6e = pd.concat([acc, pwr], ignore_index=True)

    f6f = pd.read_csv(nc_dir / "u03_iga_prior_sensitivity_sweep.csv")

    return [
        (
            "Fig 6a",
            "Figure 6a: Forward 2025–2032 projections & vaccine-derived IgG confounding under China's 2025 6-year DTaP booster",
            "results/nc_upgrades/u03_forward_2025_2032_trajectories.csv",
            f6a,
        ),
        (
            "Fig 6b",
            "Figure 6b: Cumulative 2025–2032 clinical and transmission reductions under China's 2025 schedule",
            "results/nc_upgrades/u03_summary.json",
            f6b,
        ),
        (
            "Fig 6c",
            "Figure 6c: Empirical community (>=1.6 IU/mL) vs hospital (>=12 IU/mL) anti-PT IgA sensitivity and specificity",
            "results/nc_upgrades/fig_ext_gaasbeek_pt_iga_thresholds.csv; references/primary_archives/020_gaasbeek2026antibody_source_data.xlsx",
            f6c,
        ),
        (
            "Fig 6d",
            "Figure 6d: Blinded annual 5–9-year incidence tracking across surveillance designs (N = 1,000, 300 trials)",
            "results/nc_upgrades/u03_osse_yearly_estimates_N1000.csv",
            f6d,
        ),
        (
            "Fig 6e",
            "Figure 6e: Sample-size scaling trajectories (N = 500–5,000) across 5–9 y rRMSE, sign reversal & false alarms",
            "results/nc_upgrades/u03_osse_incidence_accuracy.csv; u03_osse_policy_power_table.csv",
            f6e,
        ),
        (
            "Fig 6f",
            "Figure 6f: 66-regime operating boundary surface across boost PT-IgA reactivity, kinetic priors & Ttx-IgG screening",
            "results/nc_upgrades/u03_iga_prior_sensitivity_sweep.csv",
            f6f,
        ),
    ]


def _load_supp_fig_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    res_tab = ROOT / "results" / "nc_tables"

    sf3_k = pd.read_csv(nc_dir / "fig_ext_antibody_kernels_daily.csv")
    sf3_g = pd.read_csv(nc_dir / "fig_ext_booster_gmc_calibration.csv")
    sf3_k.insert(0, "panel_block", "exceedance_kernels")
    sf3_g.insert(0, "panel_block", "dtap_booster_gmc_calibration")
    sf3 = pd.concat([sf3_k, sf3_g], ignore_index=True)

    sf4 = pd.read_csv(nc_dir / "u02_assay_family_sensitivity.csv")

    sf5_ppv = pd.read_csv(res_tab / "SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv")
    sf5_ppv.insert(0, "panel_block", "all_age_dynamic_ppv_4way")
    sf5_mat = pd.read_csv(nc_dir / "fig_ext_mrbp_128cell_age_matrix.csv")
    sf5_mat.insert(0, "panel_block", "age_matrix_128cell_fit_residuals")
    sf5 = pd.concat([sf5_ppv, sf5_mat], ignore_index=True)

    sf6_p3 = pd.read_csv(nc_dir / "u05_netherlands_pienter3_platform_sensitivity.csv")
    sf6_p3.insert(0, "panel_block", "pienter3_platform_sensitivity")
    sf6_pc = pd.read_csv(nc_dir / "fig_ext_nl_pico_contacts_by_round.csv")
    sf6_pc.insert(0, "panel_block", "pico_contact_diaries")
    sf6_rc = pd.read_csv(nc_dir / "fig_ext_gaasbeek_pt_iga_roc.csv")
    sf6_rc.insert(0, "panel_block", "pt_iga_vs_igg_roc")
    sf6 = pd.concat([sf6_p3, sf6_pc, sf6_rc], ignore_index=True)

    return [
        (
            "Supp Fig 3",
            "Supplementary Figure 3: WHO Serion, clinical ECDC & 6-year DTaP booster antibody exceedance kernels and GMC calibration",
            "results/nc_upgrades/fig_ext_antibody_kernels_daily.csv; fig_ext_booster_gmc_calibration.csv",
            sf3,
        ),
        (
            "Supp Fig 4",
            "Supplementary Figure 4: Assay-family 7D platform-offset sensitivity (complementing 240-cell grid in Fig 3b & 150 strata in Fig 3d)",
            "results/nc_upgrades/u02_assay_family_sensitivity.csv",
            sf4,
        ),
        (
            "Supp Fig 5",
            "Supplementary Figure 5: All 8-age-group dynamic PPV decomposition & 128-cell statutory notification fit/residuals across five factorial regimes",
            "results/nc_tables/SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv; results/nc_upgrades/fig_ext_mrbp_128cell_age_matrix.csv",
            sf5,
        ),
        (
            "Supp Fig 6",
            "Supplementary Figure 6: Dutch PIENTER-3 platform sensitivity, PiCo daily contact diaries (N = 62,490) & PT-IgA ROC curves",
            "results/nc_upgrades/u05_netherlands_pienter3_platform_sensitivity.csv; fig_ext_nl_pico_contacts_by_round.csv; fig_ext_gaasbeek_pt_iga_roc.csv",
            sf6,
        ),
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
        + _load_supp_fig_panels()
    )

    index_rows = []
    for sheet_name, title, src, df in panels:
        index_rows.append(_write_panel_sheet(wb, sheet_name, title, src, df))

    readme_ws.cell(
        row=1,
        column=1,
        value="Source Data — Reconstructing non-equilibrium antibody dynamics resolves hidden pertussis waves and guides dual-marker serosurveillance",
    ).font = TITLE_FONT
    readme_ws.cell(
        row=2,
        column=1,
        value="Nature Communications Source Data workbook compiling verbatim numeric plotting tables for Main Figures 1–6 and Supplementary Figures 3–6.",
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
    for c_idx, width in enumerate([18, 74, 10, 10, 72], start=1):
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
