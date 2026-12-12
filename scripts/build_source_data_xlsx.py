#!/usr/bin/env python3
"""Compile Nature Communications Source Data workbook (Source_Data.xlsx).

Creates one worksheet per panel across Main Figures 1–6 (Fig 1a–Fig 6d) plus a
structured README cover sheet, reading verbatim from the exact upstream CSV and
JSON tables consumed by `src/figures_r/nc_figs_1to3_en.R`,
`src/figures_r/nc_figs_4to5_en.R`, and `src/figures_r/nc_fig_6_external_validation_en.R`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Iterable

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

    # Auto-width capped sensibly for readability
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
    exp_dir = ROOT / "results" / "expansion"
    fus_dir = ROOT / "results" / "fusion"

    f1a_pts = pd.read_csv(exp_dir / "ch4_ext2_china65_plotdata.csv")
    f1a_pts.insert(0, "series_type", "observed_stratum")
    f1a_curves = pd.read_csv(exp_dir / "ch4_ext2_china65_pred_curves.csv")
    f1a_curves.insert(0, "series_type", "probit_fit_curve")
    f1a = pd.concat([f1a_pts, f1a_curves], ignore_index=True)

    f1b = pd.read_csv(exp_dir / "ch4_ext2_china65_variance_decomp_cn.csv")

    f1c_elast = pd.read_csv(fus_dir / "ch4_m1_threshold_elasticity_curves.csv")
    f1c_elast.insert(0, "series_type", "power_law_elasticity_curve")
    f1c_coh = pd.read_csv(fus_dir / "ch4_m1_multicutoff_30cohorts.csv")
    f1c_coh.insert(0, "series_type", "cohort_multicutoff_observation")
    f1c = pd.concat([f1c_coh, f1c_elast], ignore_index=True)

    f1d_str = pd.read_csv(fus_dir / "ch4_m1_chinese_lifespan_strata.csv")
    f1d_str.insert(0, "series_type", "chinese_lifespan_stratum")
    f1d_cur = pd.read_csv(fus_dir / "ch4_m1_lifespan_predicted_curves.csv")
    f1d_cur.insert(0, "series_type", "lifespan_predicted_curve")
    f1d = pd.concat([f1d_str, f1d_cur], ignore_index=True)

    return [
        (
            "Fig 1a",
            "Figure 1a: Chinese quantitative serosurveys (60 studies, 644 strata) and mixed-effects probit fits",
            "results/expansion/ch4_ext2_china65_plotdata.csv; ch4_ext2_china65_pred_curves.csv",
            f1a,
        ),
        (
            "Fig 1b",
            "Figure 1b: Three-level Shapley variance decomposition (R2m, tau2, sigma2)",
            "results/expansion/ch4_ext2_china65_variance_decomp_cn.csv",
            f1b,
        ),
        (
            "Fig 1c",
            "Figure 1c: 20-country, 30-cohort same-sera multi-cutoff RCDC curves (N = 21,780)",
            "results/fusion/ch4_m1_multicutoff_30cohorts.csv; ch4_m1_threshold_elasticity_curves.csv",
            f1c,
        ),
        (
            "Fig 1d",
            "Figure 1d: Lifespan undetectable anti-PT IgG (<5 IU/mL) waning & 2023–2025 back-fill (75 Chinese strata)",
            "results/fusion/ch4_m1_chinese_lifespan_strata.csv; ch4_m1_lifespan_predicted_curves.csv",
            f1d,
        ),
    ]


def _load_fig2_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    f2a = pd.read_csv(nc_dir / "u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv")
    f2b = pd.read_csv(nc_dir / "u01_dynamic_ppv_phase_age_table.csv")

    bm = pd.read_csv(nc_dir / "u01_estimator_benchmark_by_epoch_age.csv")
    bm.insert(0, "benchmark_suite", "core_zero_oracle_E1_to_E5")
    sm = pd.read_csv(nc_dir / "u01_structural_misspecification_benchmark.csv")
    sm.insert(0, "benchmark_suite", "anti_inverse_crime_struct_misspec_E6")
    f2c = pd.concat([bm, sm], ignore_index=True)

    t2 = pd.read_csv(ROOT / "results" / "nc_tables" / "Table2_ZeroOracle_SimRecovery_Estimator_Benchmark.csv")
    t2.insert(0, "benchmark_suite", "core_baseline_DGP")
    s9 = pd.read_csv(ROOT / "results" / "nc_tables" / "SuppTable_S9_Structural_Misspecification_Benchmark.csv")
    s9.insert(0, "benchmark_suite", "anti_inverse_crime_struct_misspec_DGP")
    f2d = pd.concat([t2, s9], ignore_index=True)

    return [
        (
            "Fig 2a",
            "Figure 2a: Synthetic non-equilibrium epidemic wave, Lagrangian vs Eulerian seroprevalence & hysteresis",
            "results/nc_upgrades/u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv",
            f2a,
        ),
        (
            "Fig 2b",
            "Figure 2b: Four-channel Aumann–Shapley dynamic PPV decomposition across epidemic epochs",
            "results/nc_upgrades/u01_dynamic_ppv_phase_age_table.csv",
            f2b,
        ),
        (
            "Fig 2c",
            "Figure 2c: Blinded simulation–recovery & anti-inverse-crime structural misspecification benchmark (E1–E6)",
            "results/nc_upgrades/u01_estimator_benchmark_by_epoch_age.csv; u01_structural_misspecification_benchmark.csv",
            f2c,
        ),
        (
            "Fig 2d",
            "Figure 2d: Wave-amplitude recovery phase plane (2024/2019 surge vs 2025/2024 collapse ratios)",
            "results/nc_upgrades/u01_summary.json; results/nc_tables/Table2_ZeroOracle_SimRecovery_Estimator_Benchmark.csv",
            f2d,
        ),
    ]


def _load_fig3_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    tab_dir = ROOT / "data" / "tables"

    f3a_mo = pd.read_csv(nc_dir / "u02_r1_nb2_monthly_fit_2010_2025.csv")
    f3a_mo.insert(0, "series_type", "monthly_notifications_and_fit")
    f3a_wk = pd.read_csv(nc_dir / "u02_china_dynamic_ppv_biweekly_2010_2025.csv")
    f3a_wk.insert(0, "series_type", "biweekly_infection_and_static_inversion")
    f3a = pd.concat([f3a_mo, f3a_wk], ignore_index=True)

    f3b = pd.read_csv(nc_dir / "u02_orthogonal_4d_grid_results.csv")
    f3c = pd.read_csv(ROOT / "results" / "nc_tables" / "Table3A_Full5D_Identifiability_Ridge_vs_Invariants.csv")
    f3d = pd.read_csv(nc_dir / "u02_shandong_lopo_out_of_sample.csv")
    f3e = pd.read_csv(tab_dir / "nc_china_shandong_serial_2017_2024.csv")

    return [
        (
            "Fig 3a",
            "Figure 3a: China 2010–2025 monthly notifications, NB2 fit, inferred shedding rate & static serocatalytic bias",
            "results/nc_upgrades/u02_r1_nb2_monthly_fit_2010_2025.csv; u02_china_dynamic_ppv_biweekly_2010_2025.csv",
            f3a,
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
            "Figure 3d: Strict Leave-One-Province-Out (LOPO) out-of-sample Shandong annual seropositivity (2017–2024)",
            "results/nc_upgrades/u02_shandong_lopo_out_of_sample.csv",
            f3d,
        ),
        (
            "Fig 3e",
            "Figure 3e: Shandong Provincial CDC same-laboratory Euroimmun age-by-year seropositivity matrix (N = 9,282)",
            "data/tables/nc_china_shandong_serial_2017_2024.csv",
            f3e,
        ),
    ]


def _load_fig4_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    f4a = pd.read_csv(ROOT / "data" / "surveillance" / "unified" / "china_pertussis_age_year_2004_2025_19groups.csv")
    f4b = pd.read_csv(nc_dir / "u02_mrbp_surge_sensitivity.csv")
    f4cd = pd.read_csv(nc_dir / "u02_age_surge_decomposition_2021_2025.csv")
    return [
        (
            "Fig 4a",
            "Figure 4a: China national age-stratified statutory pertussis notifications, 2004–2025 (19 reporting bands)",
            "data/surveillance/unified/china_pertussis_age_year_2004_2025_19groups.csv",
            f4a,
        ),
        (
            "Fig 4b",
            "Figure 4b: Simultaneous 3-stream joint AIC comparison across ptxP3-MRBP x school-PCR factorial regimes (M0–M4)",
            "results/nc_upgrades/u02_mrbp_surge_sensitivity.csv",
            f4b,
        ),
        (
            "Fig 4c-d",
            "Figure 4c–d: Age-specific 2021–2024 log-surge attribution and out-of-sample 2024–2025 collapse validation",
            "results/nc_upgrades/u02_age_surge_decomposition_2021_2025.csv",
            f4cd,
        ),
    ]


def _load_fig5_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    tab_dir = ROOT / "data" / "tables"

    f5a = pd.read_csv(nc_dir / "u05_netherlands_monthly_fit_2010_2025.csv")
    f5b_long = pd.read_csv(nc_dir / "u05_netherlands_longitudinal_5wave_validation.csv")
    f5b_est = pd.read_csv(nc_dir / "u05_netherlands_estimator_vs_longitudinal_truth.csv")
    f5c = pd.read_csv(nc_dir / "u05_yiwu_active_surveillance_validation.csv")
    f5d_who = pd.read_csv(tab_dir / "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv")
    f5d_jpn = pd.read_csv(tab_dir / "nc_extval_japan_nesvpd_2008_2025.csv")

    return [
        (
            "Fig 5a",
            "Figure 5a: Netherlands zero-serology-refit frozen-ridge transfer (2010–2025 monthly RIVM fit & 2025 collapse)",
            "results/nc_upgrades/u05_netherlands_monthly_fit_2010_2025.csv",
            f5a,
        ),
        (
            "Fig 5b (top)",
            "Figure 5b (top): PIENTER-Corona 5-wave longitudinal incidence vs zero-serology-refit frozen-ridge predictions",
            "results/nc_upgrades/u05_netherlands_longitudinal_5wave_validation.csv",
            f5b_long,
        ),
        (
            "Fig 5b (bottom)",
            "Figure 5b (bottom): Dutch 6–18 y resurgence incidence benchmark (longitudinal truth vs transfer, static, constant-PPV)",
            "results/nc_upgrades/u05_netherlands_estimator_vs_longitudinal_truth.csv",
            f5b_est,
        ),
        (
            "Fig 5c",
            "Figure 5c: Held-out Yiwu active community surveillance validation (9-cell confidence ridge vs rejected eta_b = 0)",
            "results/nc_upgrades/u05_yiwu_active_surveillance_validation.csv",
            f5c,
        ),
        (
            "Fig 5d",
            "Figure 5d: 15-country WHO JRF 2016–2025 resurgence-to-collapse trajectories",
            "data/tables/nc_extval_who_jrf_resurgence_collapse_2016_2025.csv",
            f5d_who,
        ),
        (
            "Fig 5d (Japan)",
            "Figure 5d (corroboration): Official 5-wave JIHS/NIID Japan NESVPD FY2008–FY2025 anti-PT IgG (N = 6,630; 2026 W1–48 IDWR collapse to 5,206 cases, -94.2%)",
            "data/tables/nc_extval_japan_nesvpd_2008_2025.csv; data/external_open/japan_nesvpd/idwr_2026_w48_zensu.csv",
            f5d_jpn,
        ),
    ]


def _load_fig6_panels() -> list[tuple[str, str, str, pd.DataFrame]]:
    nc_dir = ROOT / "results" / "nc_upgrades"
    f6a = pd.read_csv(nc_dir / "u03_forward_2025_2032_trajectories.csv")

    u03_sum = json.loads((nc_dir / "u03_summary.json").read_text(encoding="utf-8"))
    impact = u03_sum.get("epidemiological_impact_2025_2032", u03_sum.get("schedule_switch_impact_2025_2032", {}))
    if isinstance(impact, dict) and impact:
        f6b = pd.DataFrame(
            [{"endpoint": k, "value": v if not isinstance(v, (dict, list)) else json.dumps(v)} for k, v in impact.items()]
        )
    else:
        f6b = pd.read_csv(ROOT / "results" / "nc_tables" / "Table5_Post2025_Schedule_Switch_ZeroOracle_OSSE.csv")

    f6c = pd.read_csv(nc_dir / "u03_osse_yearly_estimates_N1000.csv")

    acc = pd.read_csv(nc_dir / "u03_osse_incidence_accuracy.csv")
    pwr = pd.read_csv(nc_dir / "u03_osse_policy_power_table.csv")
    acc.insert(0, "table_block", "incidence_accuracy")
    pwr.insert(0, "table_block", "policy_power_and_sign_reversal")
    f6d = pd.concat([acc, pwr], ignore_index=True)

    return [
        (
            "Fig 6a",
            "Figure 6a: Forward 2025–2032 projections under pre-2025 vs 2025 6-year DTaP booster schedule",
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
            "Figure 6c: Blinded annual 5–9-year incidence tracking across surveillance designs (N = 1,000, 300 trials)",
            "results/nc_upgrades/u03_osse_yearly_estimates_N1000.csv",
            f6c,
        ),
        (
            "Fig 6d",
            "Figure 6d: Accuracy–confounding trajectory plane (5–9 y rRMSE vs sign-reversal rate, N = 500–5,000)",
            "results/nc_upgrades/u03_osse_incidence_accuracy.csv; u03_osse_policy_power_table.csv",
            f6d,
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
    )

    index_rows = []
    for sheet_name, title, src, df in panels:
        index_rows.append(_write_panel_sheet(wb, sheet_name, title, src, df))

    # Populate README cover sheet
    readme_ws.cell(
        row=1,
        column=1,
        value="Source Data — Reconstructing non-equilibrium antibody dynamics resolves hidden pertussis waves and guides dual-marker serosurveillance",
    ).font = TITLE_FONT
    readme_ws.cell(
        row=2,
        column=1,
        value="Nature Communications Source Data workbook compiling verbatim numeric plotting tables for Main Figures 1–6.",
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
    for c_idx, width in enumerate([18, 72, 10, 10, 68], start=1):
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
