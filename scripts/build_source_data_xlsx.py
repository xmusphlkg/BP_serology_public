#!/usr/bin/env python3
"""Compile Nature Communications Source Data workbook (Source_Data.xlsx).

Creates one worksheet per panel across Main Figures 1–6 (Fig 1a–Fig 6f) and
data-driven Supplementary Figures 2 and 4–10, plus a structured README cover sheet,
reading verbatim from the exact upstream CSV and JSON tables consumed by
`src/figures_r/fig1_*.R`–`fig6_*.R`, `src/figures_r/supp_fig2_*.R`, and
`src/figures_r/supp_fig4_*.R`–`supp_fig10_*.R`.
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

    f1a_dedup = pd.read_csv(nc_dir / "fig_ext_fig1a_wb_strata_dedup.csv")
    f1a_dedup.insert(0, "table_block", "deduplicated_unique_reports_wb_strata")
    f1a_global = pd.read_csv(nc_dir / "fig_ext_supp2_global_map.csv")
    hic_isos = {
        "ARE", "AUS", "AUT", "BEL", "CAN", "CZE", "DEU", "DNK", "ESP", "EST",
        "FIN", "FRA", "GBR", "GRC", "HRV", "HUN", "IRL", "ISR", "ITA", "JPN",
        "KOR", "LTU", "LUX", "LVA", "NLD", "NOR", "NZL", "POL", "PRT", "ROU",
        "RUS", "SAU", "SGP", "SVK", "SVN", "SWE", "USA",
    }
    umic_other = {"ARG", "BRA", "COL", "GNQ", "IDN", "IRN", "MEX", "THA", "TUR", "ZAF"}
    ssa_isos = {"CMR", "GMB", "GNQ", "KEN", "MDG", "MWI", "SEN", "TZA", "ZAF"}
    f1a_global["wb_stratum"] = f1a_global["CODE"].map(
        lambda c: "High-income" if c in hic_isos else ("China (UMIC; 12 WHO prov.)" if c == "CHN" else ("Other upper-middle" if c in umic_other else "Low & lower-middle"))
    )
    f1a_global["is_sub_saharan_africa"] = f1a_global["CODE"].isin(ssa_isos)
    f1a_global.insert(0, "table_block", "country_level_report_entries_65countries")
    f1a = pd.concat([f1a_dedup, f1a_global], ignore_index=True)

    f1b_pts = pd.read_csv(exp_dir / "ch4_ext2_china65_plotdata.csv")
    f1b_pts.insert(0, "series_type", "observed_stratum")
    f1b_curves = pd.read_csv(nc_dir / "fig_ext_china60_probit_curves_crve.csv")
    f1b_curves.insert(0, "series_type", "probit_fit_curve_crve95ci")
    f1b = pd.concat([f1b_pts, f1b_curves], ignore_index=True)

    f1c = pd.read_csv(nc_dir / "u07c_metareg_fixed_cutoff_year.csv")
    f1c = f1c[f1c["spec_id"] == "spec0_full644_4era_baseline"].reset_index(drop=True)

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
    f1f_coh = pd.read_csv(ROOT / "data" / "demography_contact" / "pertussis_selected_single_age_cohorts.csv")
    f1f_coh = f1f_coh[(f1f_coh["country"] == "CHN") & (f1f_coh["observation_year"] == 2023)].sort_values("age").copy()
    f1f_coh = pd.DataFrame({
        "series_type": "dtp3_theoretical_cohort_waning_reference",
        "age_years": f1f_coh["age"].astype(float),
        "lt5_pred_pct": (f1f_coh["gap_waning_strict"] * 100.0).round(4),
    })
    f1f = pd.concat([f1f_str, f1f_cur, f1f_coh], ignore_index=True)

    return [
        (
            "Fig 1a",
            "Figure 1a: Global distribution and WHO NIBSC 06/140 standardization across 214 deduplicated country-mapped serosurvey reports (plus 27 unmapped = 241 total across 65 countries)",
            "results/nc_upgrades/fig_ext_fig1a_wb_strata_dedup.csv; results/nc_upgrades/fig_ext_supp2_global_map.csv",
            f1a,
        ),
        (
            "Fig 1b",
            "Figure 1b: Chinese quantitative serosurveys (60 studies, 644 strata spanning 16–100 IU/mL) & probit fits (2015–2019 reference era, 95% CRVE CIs)",
            "results/expansion/ch4_ext2_china65_plotdata.csv; results/nc_upgrades/fig_ext_china60_probit_curves_crve.csv",
            f1b,
        ),
        (
            "Fig 1c",
            "Figure 1c: Exact three-level Shapley variance decomposition (R2m, tau2, sigma2; matching Supplementary Table 4)",
            "results/nc_upgrades/u07c_metareg_fixed_cutoff_year.csv (spec0_full644_4era_baseline)",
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
            "Figure 1f: Lifespan undetectable anti-PT IgG (<5 IU/mL) waning & 2023–2025 back-fill (75 Chinese strata + theoretical DTP3 reference curve)",
            "results/fusion/ch4_m1_chinese_lifespan_strata.csv; ch4_m1_lifespan_predicted_curves.csv; data/demography_contact/pertussis_selected_single_age_cohorts.csv",
            f1f,
        ),
    ]


def _load_fig2_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    f2abc = pd.read_csv(nc_dir / "u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv")
    f2d = pd.read_csv(nc_dir / "u01_dynamic_ppv_phase_age_table.csv")

    bm = pd.read_csv(nc_dir / "u01_estimator_benchmark_by_epoch_age.csv")
    bm.insert(0, "benchmark_suite", "core_zero_oracle_E1_to_E5")
    u07b_bm = pd.read_csv(nc_dir / "u07b_dynamic_comparator_benchmark.csv")
    u07b_bm = u07b_bm[u07b_bm["estimator"].str.startswith("E_tvFoI")].copy()
    u07b_bm.insert(0, "benchmark_suite", "dynamic_serology_tvFoI_comparators_u07b")
    sm = pd.read_csv(nc_dir / "u01_structural_misspecification_benchmark.csv")
    sm.insert(0, "benchmark_suite", "anti_inverse_crime_struct_misspec_E6")
    f2e = pd.concat([bm, u07b_bm, sm], ignore_index=True)

    t2 = pd.read_csv(ROOT / "results" / "nc_tables" / "Table2_ZeroOracle_SimRecovery_Estimator_Benchmark.csv")
    t2.insert(0, "benchmark_suite", "core_baseline_DGP")
    s9 = pd.read_csv(ROOT / "results" / "nc_tables" / "SuppTable_S9_Structural_Misspecification_Benchmark.csv")
    s9.insert(0, "benchmark_suite", "anti_inverse_crime_struct_misspec_DGP")
    wr = pd.read_csv(nc_dir / "fig_ext_u01_wave_ratio_intervals.csv")
    u07b_sum = json.loads((nc_dir / "u07b_summary.json").read_text(encoding="utf-8"))
    u07b_wr_dict = u07b_sum["benchmark1_dynamic_comparators"]["wave_ratio_recovery"]
    tvfoi_wr_rows = []
    for est_id in ("E_tvFoI_100", "E_tvFoI_100_ppv", "E_tvFoI_multi", "E_tvFoI_multi_ppv"):
        rec = u07b_wr_dict[est_id]
        tvfoi_wr_rows.append(
            {
                "estimator_id": est_id,
                "true_ratio_2024_vs_2019": rec["true_peak_2024_vs_2019"],
                "est_ratio_2024_vs_2019": rec["est_peak_2024_vs_2019_ratio_of_means"],
                "q025_2024_vs_2019": rec["est_peak_2024_vs_2019_q025"],
                "q975_2024_vs_2019": rec["est_peak_2024_vs_2019_q975"],
                "true_ratio_2025_vs_2024": rec["true_collapse_2025_vs_2024"],
                "est_ratio_2025_vs_2024": rec["est_collapse_2025_vs_2024_ratio_of_means"],
                "q025_2025_vs_2024": rec["est_collapse_2025_vs_2024_q025"],
                "q975_2025_vs_2024": rec["est_collapse_2025_vs_2024_q975"],
            }
        )
    wr = pd.concat([wr, pd.DataFrame(tvfoi_wr_rows)], ignore_index=True)
    wr.insert(0, "benchmark_suite", "wave_ratio_20rep_95pct_intervals_E1_to_E6_and_tvFoI")
    f2f = pd.concat([wr, t2, s9], ignore_index=True)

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
            "Figure 2e: Blinded simulation–recovery, serology-only time-varying FoI & structural misspecification benchmark across incidence estimators",
            "results/nc_upgrades/u01_estimator_benchmark_by_epoch_age.csv; u07b_dynamic_comparator_benchmark.csv; u01_structural_misspecification_benchmark.csv",
            f2e,
        ),
        (
            "Fig 2f",
            "Figure 2f: Wave-amplitude recovery phase plane (2024/2019 surge vs 2025/2024 collapse ratios & 20-rep 95% intervals, incl. Serology tv-FoI)",
            "results/nc_upgrades/fig_ext_u01_wave_ratio_intervals.csv; u07b_summary.json; u01_summary.json; Table2_ZeroOracle_SimRecovery_Estimator_Benchmark.csv",
            f2f,
        ),
    ]


def _load_fig3_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    tab_dir = ROOT / "data" / "tables"

    f3a_mo = pd.read_csv(nc_dir / "u02_r1_nb2_monthly_fit_2010_2025.csv")
    f3a_mo.insert(0, "series_type", "monthly_notifications_and_rank1_fit")
    f3ae_wk = pd.read_csv(nc_dir / "u09_ridge9_biweekly_envelope_2010_2025.csv")
    f3ae_wk.insert(0, "series_type", "biweekly_rank1_and_9ridge_envelope")
    f3ae = pd.concat([f3a_mo, f3ae_wk], ignore_index=True)

    f3b = pd.read_csv(nc_dir / "u02_orthogonal_4d_grid_results.csv")
    f3c = f3b[(f3b["kernel"] == "serion_2008") & (f3b["delta_ll_profiled"] >= -12.0)].copy().reset_index(drop=True)
    f3d = pd.read_csv(nc_dir / "u02_r1_betabinom_serology_fit.csv")
    f3f = pd.read_csv(nc_dir / "u07c_strict_shandong_lopo_annual.csv")
    f3g = pd.read_csv(tab_dir / "nc_china_shandong_serial_2017_2024.csv")

    return [
        (
            "Fig 3a & 3e",
            "Figure 3a,e: China 2010–2025 monthly notifications, NB2 fit, transmissible infection rate, static bias & real-world dynamic PPV swing",
            "results/nc_upgrades/u02_r1_nb2_monthly_fit_2010_2025.csv; u09_ridge9_biweekly_envelope_2010_2025.csv",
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
            "Figure 3c: 2024 national infection scale ridge vs conserved hysteresis distortion ratios D(t) across all 42 plausible WHO Serion models (Delta logL >= -12)",
            "results/nc_upgrades/u02_orthogonal_4d_grid_results.csv (kernel == serion_2008, delta_ll_profiled >= -12)",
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
            "Figure 3f: Strict notification-excluded Leave-One-Province-Out (LOPO) Shandong annual seropositivity (2017–2024, all 9 ridge cells)",
            "results/nc_upgrades/u07c_strict_shandong_lopo_annual.csv",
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
    f4cf_fit = pd.read_csv(nc_dir / "u02_age_surge_decomposition_2021_2025.csv")
    f4cf_fit.insert(0, "table_block", "constant_reporting_full_2010_2025_fit")
    f4cf_ho = pd.read_csv(nc_dir / "u09_mrbp_pre2025_holdout_validation.csv")
    f4cf_ho.insert(0, "table_block", "strict_2010_2024_holdout_refits")
    f4cf = pd.concat([f4cf_fit, f4cf_ho], ignore_index=True)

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
    f4d = pd.concat([pcr_age, jinan_age, pcr_ts], ignore_index=True)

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
            "Figure 4b: Simultaneous 3-stream joint AIC comparison across five macrolide-resistant ptxP3 x school-PCR factorial regimes",
            "results/nc_upgrades/u02_mrbp_surge_sensitivity.csv",
            f4b,
        ),
        (
            "Fig 4c & 4f",
            "Figure 4c,f: Age-specific 2021–2024 log-surge attribution and constant-reporting 2024–2025 collapse fits (plus strict 2010–2024 holdout refits)",
            "results/nc_upgrades/u02_age_surge_decomposition_2021_2025.csv; u09_mrbp_pre2025_holdout_validation.csv",
            f4cf,
        ),
        (
            "Fig 4d",
            "Figure 4d: Independent multicenter hospital PCR/tNGS testing denominators & school-age positivity peak (incl. Jinan 2024 tNGS age profile; N = 143,400)",
            "results/expansion/ch4_ext1_pcr_positivity_plotdata.csv; ch4_jinan_pertussis_tngs_age_2022_2024.csv; data/tables/nc_china_pcr_denominator_timeseries_2018_2025.csv",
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

    f5a_mo = pd.read_csv(nc_dir / "u05_netherlands_monthly_fit_2010_2025.csv")
    f5a_mo.insert(0, "table_block", "monthly_rivm_fit_2010_2024")
    f5a_25 = pd.read_csv(nc_dir / "u05_netherlands_ridge_transfer_summary.csv")
    f5a_25.insert(0, "table_block", "heldout_2025_ridge_transfer_projection")
    f5a = pd.concat([f5a_mo, f5a_25], ignore_index=True)

    f5b = pd.read_csv(nc_dir / "u05_netherlands_longitudinal_5wave_validation.csv")
    f5c = pd.read_csv(nc_dir / "u05_netherlands_estimator_vs_longitudinal_truth.csv")
    f5d = pd.read_csv(nc_dir / "u05_yiwu_active_surveillance_validation.csv")

    f5e_ser = pd.read_csv(tab_dir / "nc_extval_japan_nesvpd_2008_2025.csv")
    f5e_ser.insert(0, "table_block", "nesvpd_5wave_serology")
    f5e_notif = pd.DataFrame([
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
    f5e_jpn = pd.concat([f5e_ser, f5e_notif], ignore_index=True)

    f5f_intl = pd.read_csv(nc_dir / "fig_ext_vancouver_korea_cohorts.csv")
    f5g_who = pd.read_csv(tab_dir / "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv")
    jpn26_row = pd.DataFrame([{
        "iso3": "JPN26", "country": "Japan (2026 W1–48 IDWR)", "region": "East Asia",
        "peak_2023_2024_cases": 89387, "cases_2025": 5206,
        "surge_fold_vs_pre2020": round(89577.0 / 16845.0, 4),
        "collapse_2025_vs_peak_pct": round((5206.0 / 89387.0 - 1.0) * 100.0, 2),
        "source_note": "JIHS/NIID IDWR 2026 W1–48 follow-up point plotted as JPN '26 arrow endpoint",
    }])
    f5g_who = pd.concat([f5g_who, jpn26_row], ignore_index=True)

    return [
        (
            "Fig 5a",
            "Figure 5a: Netherlands zero-serology-refit frozen-ridge transfer (2010–2024 monthly RIVM fit & held-out 2025 collapse projection)",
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
    f6a = pd.read_csv(nc_dir / "u07e_rank1_forward_2025_2032_trajectories.csv")
    f6b = pd.read_csv(nc_dir / "u07d_ridge9_schedule_and_inversion.csv")
    f6c = pd.read_csv(nc_dir / "fig_ext_gaasbeek_pt_iga_thresholds.csv")
    f6d = pd.read_csv(nc_dir / "u07e_rank1_yearly_estimates_N1000.csv")

    acc_cop = pd.read_csv(nc_dir / "u07d_copurified_osse_accuracy.csv")
    pwr_cop = pd.read_csv(nc_dir / "u07d_copurified_osse_power.csv")
    acc_cmp = pd.read_csv(nc_dir / "u07d_rank1_component_osse_accuracy.csv")
    pwr_cmp = pd.read_csv(nc_dir / "u07d_rank1_component_osse_power.csv")
    acc_cop.insert(0, "table_block", "copurified_incidence_accuracy")
    pwr_cop.insert(0, "table_block", "copurified_policy_power_and_sign_reversal")
    acc_cmp.insert(0, "table_block", "component_incidence_accuracy")
    pwr_cmp.insert(0, "table_block", "component_policy_power_and_sign_reversal")
    f6e = pd.concat([acc_cop, pwr_cop, acc_cmp, pwr_cmp], ignore_index=True)

    f6f = pd.read_csv(nc_dir / "u07e_rank1_iga_prior_sensitivity_sweep.csv")

    return [
        (
            "Fig 6a",
            "Figure 6a: Forward 2025–2032 projections & vaccine-derived IgG confounding under China's 2025 component-purified and co-purified 6-year DTaP booster (Rank 1 Global MLE)",
            "results/nc_upgrades/u07e_rank1_forward_2025_2032_trajectories.csv",
            f6a,
        ),
        (
            "Fig 6b",
            "Figure 6b: Cumulative 2025–2032 clinical and transmission reductions under China's 2025 schedule (Rank 1 Global MLE row 1 & full 9-cell 95% confidence ridge)",
            "results/nc_upgrades/u07d_ridge9_schedule_and_inversion.csv; u07e_summary.json",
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
            "Figure 6d: Blinded annual 5–9-year incidence tracking across surveillance designs (Rank 1 Global MLE, N = 1,000, 300 trials, component- and co-purified)",
            "results/nc_upgrades/u07e_rank1_yearly_estimates_N1000.csv",
            f6d,
        ),
        (
            "Fig 6e",
            "Figure 6e: Sample-size scaling trajectories (N = 500–5,000) across 5–9 y rRMSE, sign reversal & false alarms for co-purified and component-purified boosters (Rank 1 Global MLE, 300 trials)",
            "results/nc_upgrades/u07d_copurified_osse_accuracy.csv; u07d_copurified_osse_power.csv; u07d_rank1_component_osse_accuracy.csv; u07d_rank1_component_osse_power.csv",
            f6e,
        ),
        (
            "Fig 6f",
            "Figure 6f: 66-regime operating boundary surface across boost PT-IgA reactivity, kinetic priors & Ttx-IgG screening (Rank 1 Global MLE, 120 trials/cell)",
            "results/nc_upgrades/u07e_rank1_iga_prior_sensitivity_sweep.csv",
            f6f,
        ),
    ]


def _load_supp_fig_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    res_tab = ROOT / "results" / "nc_tables"

    sf2_map = pd.read_csv(nc_dir / "fig_ext_supp2_global_map.csv")
    sf2_map.insert(0, "panel_block", "global_241_country_coverage")
    sf2_era = pd.read_csv(nc_dir / "fig_ext_supp2_global_assay_era.csv")
    sf2_era.insert(0, "panel_block", "global_241_assay_era_evolution")
    sf2_jbi = pd.read_csv(nc_dir / "fig_ext_supp2_jbi_quality_22cohorts.csv")
    sf2_jbi.insert(0, "panel_block", "jbi_quality_22_who_cohorts")
    sf2_res = pd.read_csv(nc_dir / "fig_ext_supp2_small_sample_residuals.csv")
    sf2_res.insert(0, "panel_block", "regression_adjusted_residual_funnel")
    sf2 = pd.concat([sf2_map, sf2_era, sf2_jbi, sf2_res], ignore_index=True)

    sf4_k = pd.read_csv(nc_dir / "fig_ext_antibody_kernels_daily.csv")
    sf4_g = pd.read_csv(nc_dir / "fig_ext_booster_gmc_calibration.csv")
    sf4_f = pd.read_csv(nc_dir / "u06_copurified_vs_component_booster.csv")
    sf4_k.insert(0, "panel_block", "exceedance_kernels")
    sf4_g.insert(0, "panel_block", "dtap_booster_gmc_calibration")
    sf4_f.insert(0, "panel_block", "copurified_vs_component_booster_confounding")
    sf4 = pd.concat([sf4_k, sf4_g, sf4_f], ignore_index=True)

    sf5 = pd.read_csv(nc_dir / "u02_assay_family_sensitivity.csv")

    sf6_ppv = pd.read_csv(res_tab / "SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv")
    sf6_ppv.insert(0, "panel_block", "all_age_dynamic_ppv_4way")
    sf6_mat = pd.read_csv(nc_dir / "fig_ext_mrbp_128cell_age_matrix.csv")
    sf6_mat.insert(0, "panel_block", "age_matrix_128cell_fit_residuals")
    sf6 = pd.concat([sf6_ppv, sf6_mat], ignore_index=True)

    sf7_p3 = pd.read_csv(nc_dir / "u05_netherlands_pienter3_platform_sensitivity.csv")
    sf7_p3.insert(0, "panel_block", "pienter3_platform_sensitivity")
    sf7_pc = pd.read_csv(nc_dir / "fig_ext_nl_pico_contacts_by_round.csv")
    sf7_pc.insert(0, "panel_block", "pico_contact_diaries")
    sf7_rc = pd.read_csv(nc_dir / "fig_ext_gaasbeek_pt_iga_roc.csv")
    sf7_rc.insert(0, "panel_block", "pt_iga_vs_igg_roc")
    sf7 = pd.concat([sf7_p3, sf7_pc, sf7_rc], ignore_index=True)

    sf8_raw = pd.read_csv(ROOT / "data" / "tables" / "nc_extval_russia_spb_2025.csv")
    sf8_raw.insert(0, "panel_block", "russia_spb_lenreg_notifications_and_raw_strata")
    sf8_hng = pd.read_csv(nc_dir / "u06_russia_spb_2025_hangover.csv")
    sf8_hng.insert(0, "panel_block", "russia_sep2025_seropositivity_and_wilson_ci")
    sf8_cmp = pd.read_csv(nc_dir / "u06_hangover_cross_country_comp.csv")
    sf8_cmp.insert(0, "panel_block", "post_collapse_unboosted_cross_cohort_comparison")
    sf8 = pd.concat([sf8_raw, sf8_hng, sf8_cmp], ignore_index=True)

    sf9a_cop = pd.read_csv(nc_dir / "u07d_copurified_osse_power.csv")
    sf9a_cop.insert(0, "source_table", "u07d_copurified_osse_power")
    sf9a_cmp = pd.read_csv(nc_dir / "u07d_rank1_component_osse_power.csv")
    sf9a_cmp.insert(0, "source_table", "u07d_rank1_component_osse_power")
    sf9a = pd.concat([sf9a_cmp, sf9a_cop], ignore_index=True)

    sf9b_prof = pd.read_csv(nc_dir / "u07a_continuous_profiles.csv")
    sf9b_prof.insert(0, "panel_block", "continuous_1d_profile_likelihood")
    sf9b_sens = pd.read_csv(nc_dir / "u07a_global_fixed_param_sensitivity.csv")
    sf9b_sens.insert(0, "panel_block", "global_20scenario_fixed_param_sensitivity")
    sf9b = pd.concat([sf9b_prof, sf9b_sens], ignore_index=True)

    sf9c = pd.read_csv(nc_dir / "u07c_pienter_empirical_ppv.csv")

    sf9d_base = pd.read_csv(nc_dir / "u07b_dynamic_comparator_benchmark.csv")
    sf9d_base.insert(0, "benchmark_block", "u07b_baseline_dynamic_comparators")
    sf9d_e6 = pd.read_csv(nc_dir / "u01_structural_misspecification_benchmark.csv")
    sf9d_e6.insert(0, "scenario", "E6_triple_structural_misspec")
    sf9d_e6.insert(0, "benchmark_block", "u01_E6_triple_structural_misspec")
    sf9d_e78 = pd.read_csv(nc_dir / "u07b_expanded_misspec_e7_e8.csv")
    sf9d_e78.insert(0, "benchmark_block", "u07b_E7_fast_decay_and_E8_12prov_metapop")
    sf9d = pd.concat([sf9d_base, sf9d_e6, sf9d_e78], ignore_index=True)

    sf10a = pd.read_csv(nc_dir / "u08_zj2020_multicutoff_tail.csv")
    sf10b = pd.read_csv(nc_dir / "u08_zj2020_multiantigen_coelevation.csv")
    sf10c = pd.read_csv(nc_dir / "u08_zj2020_city_overdispersion.csv")
    sf10d = pd.read_csv(nc_dir / "u08_zj2020_age_waning_discontinuity.csv")

    forbidden_pii = {"name", "birthday", "id", "phone", "address"}
    for sf_name, sf_df in (
        ("Supp Fig 10a", sf10a),
        ("Supp Fig 10b", sf10b),
        ("Supp Fig 10c", sf10c),
        ("Supp Fig 10d", sf10d),
    ):
        for col in sf_df.columns:
            tokens = set(str(col).lower().split("_"))
            if str(col).lower() in forbidden_pii or (tokens & forbidden_pii):
                raise ValueError(f"PII column {col!r} detected in {sf_name}!")

    return [
        (
            "Supp Fig 2",
            "Supplementary Figure 2: Global 241-report geographic coverage, assay standardization evolution, JBI quality appraisal (22 WHO cohorts) & residual funnel diagnostics",
            "results/nc_upgrades/fig_ext_supp2_global_map.csv; fig_ext_supp2_global_assay_era.csv; fig_ext_supp2_jbi_quality_22cohorts.csv; fig_ext_supp2_small_sample_residuals.csv",
            sf2,
        ),
        (
            "Supp Fig 4",
            "Supplementary Figure 4: WHO Serion, clinical ECDC, component-purified & Chinese co-purified 6-year DTaP booster exceedance kernels, GMC calibration & formulation confounding",
            "results/nc_upgrades/fig_ext_antibody_kernels_daily.csv; fig_ext_booster_gmc_calibration.csv; u06_copurified_vs_component_booster.csv",
            sf4,
        ),
        (
            "Supp Fig 5",
            "Supplementary Figure 5: Assay-family 7D platform-offset sensitivity (complementing 240-cell grid in Fig 3b & 150 strata in Fig 3d)",
            "results/nc_upgrades/u02_assay_family_sensitivity.csv",
            sf5,
        ),
        (
            "Supp Fig 6",
            "Supplementary Figure 6: All 8-age-group dynamic PPV decomposition & 128-cell statutory notification fit/residuals across five factorial regimes",
            "results/nc_tables/SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv; results/nc_upgrades/fig_ext_mrbp_128cell_age_matrix.csv",
            sf6,
        ),
        (
            "Supp Fig 7",
            "Supplementary Figure 7: Dutch PIENTER-3 platform sensitivity, PiCo daily contact diaries (N = 62,490) & PT-IgA ROC curves",
            "results/nc_upgrades/u05_netherlands_pienter3_platform_sensitivity.csv; fig_ext_nl_pico_contacts_by_round.csv; fig_ext_gaasbeek_pt_iga_roc.csv",
            sf7,
        ),
        (
            "Supp Fig 8",
            "Supplementary Figure 8: St. Petersburg & Leningrad Region September 2025 post-collapse unboosted antibody persistence (N = 3,525) & cross-cohort comparison",
            "data/tables/nc_extval_russia_spb_2025.csv; results/nc_upgrades/u06_russia_spb_2025_hangover.csv; results/nc_upgrades/u06_hangover_cross_country_comp.csv",
            sf8,
        ),
        (
            "Supp Fig 9a",
            "Supplementary Figure 9a: Prospective 300-trial Rank 1 Global MLE OSSE power, direction error & false surge alarms for co-purified vs component-purified DTaP",
            "results/nc_upgrades/u07d_copurified_osse_power.csv; u07d_rank1_component_osse_power.csv",
            sf9a,
        ),
        (
            "Supp Fig 9b",
            "Supplementary Figure 9b: Continuous 1D D_R profile likelihood & 20-scenario global fixed-parameter sensitivity invariance of hysteresis distortion D(t)",
            "results/nc_upgrades/u07a_continuous_profiles.csv; u07a_global_fixed_param_sensitivity.csv",
            sf9b,
        ),
        (
            "Supp Fig 9c",
            "Supplementary Figure 9c: Direct empirical 6-month longitudinal PPV_recent in Dutch PIENTER-Corona (>=6y) with Wilson 95% CIs vs frozen-immunology Netherlands transfer",
            "results/nc_upgrades/u07c_pienter_empirical_ppv.csv",
            sf9c,
        ),
        (
            "Supp Fig 9d",
            "Supplementary Figure 9d: Expanded blinded simulation–recovery & structural misspecification benchmark (Baseline, E6 triple, E7 1.8x fast decay, E8 12-province metapopulation)",
            "results/nc_upgrades/u07b_dynamic_comparator_benchmark.csv; u01_structural_misspecification_benchmark.csv; u07b_expanded_misspec_e7_e8.csv",
            sf9d,
        ),
        (
            "Supp Fig 10a",
            "Supplementary Figure 10a: Zhejiang 2020 individual-level multi-cutoff anti-PT IgG tail & non-equilibrium ratio vs equilibrium kernels (>=5 y, N = 2,912)",
            "results/nc_upgrades/u08_zj2020_multicutoff_tail.csv",
            sf10a,
        ),
        (
            "Supp Fig 10b",
            "Supplementary Figure 10b: Zhejiang 2020 multi-antigen co-elevation of anti-FHA and anti-PRN IgG across anti-PT IgG tiers (>=5 y, N = 2,912)",
            "results/nc_upgrades/u08_zj2020_multiantigen_coelevation.csv",
            sf10b,
        ),
        (
            "Supp Fig 10c",
            "Supplementary Figure 10c: Zhejiang 2020 11-city spatial heterogeneity and Beta-Binomial overdispersion (>=5 y, N = 2,912)",
            "results/nc_upgrades/u08_zj2020_city_overdispersion.csv",
            sf10c,
        ),
        (
            "Supp Fig 10d",
            "Supplementary Figure 10d: Zhejiang 2020 post-4th-dose <5 y antibody waning and age-5.00 assay-resolution discontinuity (N = 4,459)",
            "results/nc_upgrades/u08_zj2020_age_waning_discontinuity.csv",
            sf10d,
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
        value="Source Data — Epidemic waves distort and childhood boosters invert pertussis incidence serosurveillance",
    ).font = TITLE_FONT
    readme_ws.cell(
        row=2,
        column=1,
        value="Nature Communications Source Data workbook compiling verbatim numeric plotting tables for Main Figures 1–6 and Supplementary Figures 2 and 4–10.",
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
