#!/usr/bin/env python3
r"""
u10_formal_ratio_metrics_audit.py — Formal Biostatistical Ratio & Calibration-Metric Audit.

Eliminates informal colloquial multipliers ("-fold", "×") by computing strictly typed,
biostatistically appropriate effect and calibration measures with finite-sample 95% CIs
directly from audited repository outputs:

1. `epidemiological_ratio`:
   - `IRR` (Incidence Rate Ratio): exact person-time / UN WPP 2024 population-adjusted
     statutory notification rates with Poisson log-Wald 95% CIs, plus paired cohort IRR.
   - `PR` (Prevalence Ratio): independent cross-sectional binomial comparisons using
     Miettinen–Nurminen (1985) finite-sample inverted-score 95% CIs and two-sided Fisher
     exact P values; paired same-sample multi-cutoff PR via Zhejiang 5,000-replicate
     individual bootstrap; paired marginal PRs explicitly annotated without invalid
     independent-sample CIs.
   - `PPV_ratio` (Positive Predictive Value Ratio): Miettinen–Nurminen finite-sample
     score 95% CIs + absolute ΔPPV (percentage points) + Fisher exact P (avoiding OR
     inflation at high predictive values in PIENTER-Corona).
   - `GMCR` (Geometric Mean Concentration Ratio): Welch two-sample t-interval on
     log10 antibody concentrations from Zhejiang individual-level audit (`u08`).
   - `OR` (Odds Ratio): cluster-robust (CRVE) three-level mixed-effects logit
     meta-regression odds ratio for whole-cell/mixed-antigen vs WHO-calibrated PT-IgG.

2. `calibration_bias_metric` (strictly distinct from `IRR`/`RR`):
   - `distortion_ratio_D` (`E/T = \hat{\lambda}_{\mathrm{static}}(t)/\lambda_{\mathrm{true}}(t)`)
     and `relative_bias_pct` (`(E - T) / T * 100`) for synthetic (`u01`) and China
     calibrated (`u02`) static estimators against latent truth.
   - `predicted_to_observed_ratio` (`P/O`) for held-out Yiwu adult validation (`u07a`/`u05`).

3. `operational_ratio` (strictly distinct from `RR`/`IRR`, no population-at-risk denominator):
   - Hospital pediatric PCR / tNGS `test_volume_ratio` (Beijing, Jinan).
   - Crude statutory `case_count_ratio` contrasted against demographic-adjusted `IRR`.

Zero PII is accessed or emitted. Outputs:
  - `results/nc_upgrades/u10_formal_epidemiological_ratios.csv`
  - `results/nc_upgrades/u10_formal_epidemiological_ratios.json`
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / ".bp_serology_root").is_file()),
    Path(__file__).resolve().parents[2],
)
NC_DIR = REPO_ROOT / "results" / "nc_upgrades"
EXP_DIR = REPO_ROOT / "results" / "expansion"
DATA_DIR = REPO_ROOT / "data"


def mn_binomial_ratio_ci(
    k1: int, n1: int, k0: int, n0: int, alpha: float = 0.05
) -> Tuple[float, float, float, float]:
    """Miettinen–Nurminen (1985) finite-sample score CI for p1 / p0 + Fisher exact P."""
    pr = (k1 / n1) / (k0 / n0)
    z2 = float(stats.chi2.ppf(1.0 - alpha, df=1))
    n_tot = float(n1 + n0)
    corr = (n_tot - 1.0) / n_tot

    def score_fn(theta: float) -> float:
        a = theta * n_tot
        b = -(theta * (k0 + n1) + k1 + n0)
        c = float(k1 + k0)
        disc = max(b * b - 4.0 * a * c, 0.0)
        p0 = (-b - math.sqrt(disc)) / (2.0 * a)
        p1 = theta * p0
        p0 = min(max(p0, 1e-12), 1.0 - 1e-12)
        p1 = min(max(p1, 1e-12), 1.0 - 1e-12)
        v1 = ((k1 - n1 * p1) ** 2) / (n1 * p1 * (1.0 - p1))
        v0 = ((k0 - n0 * p0) ** 2) / (n0 * p0 * (1.0 - p0))
        return corr * (v1 + v0) - z2

    lo = float(optimize.brentq(score_fn, 1e-6, pr))
    hi = float(optimize.brentq(score_fn, pr, 1e4))
    _, fisher_p = stats.fisher_exact([[k1, n1 - k1], [k0, n0 - k0]], alternative="two-sided")
    return pr, lo, hi, float(fisher_p)


def poisson_irr_ci(
    c1: float, py1: float, c0: float, py0: float, alpha: float = 0.05
) -> Tuple[float, float, float, float]:
    """Poisson incidence rate ratio (c1/py1)/(c0/py0) with log-Wald 95% CI and z-test P."""
    r1 = c1 / py1
    r0 = c0 / py0
    irr = r1 / r0
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    se = math.sqrt(1.0 / c1 + 1.0 / c0)
    lo = irr * math.exp(-z * se)
    hi = irr * math.exp(z * se)
    z_stat = math.log(irr) / se
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return irr, lo, hi, p_val


def make_row(
    metric_id: str,
    construct_class: str,
    metric_type: str,
    cohort_or_analysis: str,
    comparison: str,
    estimate: float,
    ci95_lo: Optional[float] = None,
    ci95_hi: Optional[float] = None,
    ci_method: str = "",
    p_value: Optional[float] = None,
    abs_diff_or_rel_bias: Optional[float] = None,
    abs_diff_unit: str = "",
    numerator_detail: str = "",
    denominator_detail: str = "",
    source_file: str = "",
    biostatistical_note: str = "",
) -> Dict[str, Any]:
    return {
        "metric_id": metric_id,
        "construct_class": construct_class,
        "metric_type": metric_type,
        "cohort_or_analysis": cohort_or_analysis,
        "comparison": comparison,
        "estimate": round(float(estimate), 4),
        "ci95_lo": None if ci95_lo is None or math.isnan(ci95_lo) else round(float(ci95_lo), 4),
        "ci95_hi": None if ci95_hi is None or math.isnan(ci95_hi) else round(float(ci95_hi), 4),
        "ci_method": ci_method,
        "p_value": None if p_value is None or math.isnan(p_value) else float(f"{p_value:.4g}"),
        "abs_diff_or_rel_bias": (
            None
            if abs_diff_or_rel_bias is None or math.isnan(abs_diff_or_rel_bias)
            else round(float(abs_diff_or_rel_bias), 3)
        ),
        "abs_diff_unit": abs_diff_unit,
        "numerator_detail": numerator_detail,
        "denominator_detail": denominator_detail,
        "source_file": source_file,
        "biostatistical_note": biostatistical_note,
    }


def build_formal_ratio_audit() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. China Statutory Surveillance IRR (UN WPP 2024 population denominator)
    # ------------------------------------------------------------------
    cn_path = DATA_DIR / "surveillance" / "unified" / "china_pertussis_age_year_2004_2025_19groups.csv"
    cn = pd.read_csv(cn_path)

    def _cn_age_totals(year: int, age_group: Optional[str] = None) -> Tuple[int, float, float]:
        sub = cn[cn["year"] == year]
        if age_group is not None:
            sub = sub[sub["age_group"] == age_group]
            cases = int(sub["cases"].sum())
            pop = float(sub["wpp_pop"].sum())
        else:
            cases = int(sub["cases"].sum())
            pop = float(sub[sub["age_group"] != "unknown"]["wpp_pop"].sum())
        return cases, pop, cases / pop * 1e5

    c21_59, p21_59, r21_59 = _cn_age_totals(2021, "5-9")
    c24_59, p24_59, r24_59 = _cn_age_totals(2024, "5-9")
    c25_59, p25_59, r25_59 = _cn_age_totals(2025, "5-9")
    irr_59_24v21, lo, hi, pval = poisson_irr_ci(c24_59, p24_59, c21_59, p21_59)
    rows.append(
        make_row(
            metric_id="CHN_5_9y_NOTIF_IRR_2024_vs_2021",
            construct_class="epidemiological_ratio",
            metric_type="IRR",
            cohort_or_analysis="China statutory pertussis surveillance (5–9 yr)",
            comparison="2024 peak vs 2021 PHSM trough (UN WPP 2024 population-adjusted)",
            estimate=irr_59_24v21,
            ci95_lo=lo,
            ci95_hi=hi,
            ci_method="Poisson_log_Wald_95CI",
            p_value=pval,
            abs_diff_or_rel_bias=r24_59 - r21_59,
            abs_diff_unit="per_100k_yr",
            numerator_detail=f"{c24_59} / {int(round(p24_59))} ({r24_59:.2f}/100k)",
            denominator_detail=f"{c21_59} / {int(round(p21_59))} ({r21_59:.2f}/100k)",
            source_file=str(cn_path.relative_to(REPO_ROOT)),
            biostatistical_note="Accounts for 3.5% demographic contraction of China's 5–9 yr cohort (2021–2024); crude case-count ratio is 85.95.",
        )
    )
    rows.append(
        make_row(
            metric_id="CHN_5_9y_CRUDE_COUNT_RATIO_2024_vs_2021",
            construct_class="operational_ratio",
            metric_type="case_count_ratio",
            cohort_or_analysis="China statutory pertussis surveillance (5–9 yr)",
            comparison="2024 vs 2021 crude notification counts (unadjusted for denominator)",
            estimate=c24_59 / c21_59,
            ci_method="deterministic_census_count_ratio",
            numerator_detail=f"{c24_59} cases",
            denominator_detail=f"{c21_59} cases",
            source_file=str(cn_path.relative_to(REPO_ROOT)),
            biostatistical_note="Crude count ratio (85.95) understates population-adjusted IRR (89.08) by 3.5% due to shrinking 5–9 yr birth cohorts.",
        )
    )

    irr_59_25v24, lo, hi, pval = poisson_irr_ci(c25_59, p25_59, c24_59, p24_59)
    rows.append(
        make_row(
            metric_id="CHN_5_9y_NOTIF_IRR_2025_vs_2024",
            construct_class="epidemiological_ratio",
            metric_type="IRR",
            cohort_or_analysis="China statutory pertussis surveillance (5–9 yr)",
            comparison="2025 post-wave collapse vs 2024 peak (UN WPP 2024 population-adjusted)",
            estimate=irr_59_25v24,
            ci95_lo=lo,
            ci95_hi=hi,
            ci_method="Poisson_log_Wald_95CI",
            p_value=pval,
            abs_diff_or_rel_bias=(irr_59_25v24 - 1.0) * 100.0,
            abs_diff_unit="pct_change",
            numerator_detail=f"{c25_59} / {int(round(p25_59))} ({r25_59:.2f}/100k)",
            denominator_detail=f"{c24_59} / {int(round(p24_59))} ({r24_59:.2f}/100k)",
            source_file=str(cn_path.relative_to(REPO_ROOT)),
            biostatistical_note="94.7% population-adjusted rate reduction in 5–9 yr cohort before age-6 booster accumulation.",
        )
    )

    c21_all, p21_all, r21_all = _cn_age_totals(2021, None)
    c24_all, p24_all, r24_all = _cn_age_totals(2024, None)
    c25_all, p25_all, r25_all = _cn_age_totals(2025, None)
    irr_all_24v21, lo, hi, pval = poisson_irr_ci(c24_all, p24_all, c21_all, p21_all)
    rows.append(
        make_row(
            metric_id="CHN_ALL_NOTIF_IRR_2024_vs_2021",
            construct_class="epidemiological_ratio",
            metric_type="IRR",
            cohort_or_analysis="China statutory pertussis surveillance (all ages)",
            comparison="2024 peak vs 2021 trough (UN WPP 2024 population-adjusted)",
            estimate=irr_all_24v21,
            ci95_lo=lo,
            ci95_hi=hi,
            ci_method="Poisson_log_Wald_95CI",
            p_value=pval,
            abs_diff_or_rel_bias=r24_all - r21_all,
            abs_diff_unit="per_100k_yr",
            numerator_detail=f"{c24_all} / {int(round(p24_all))} ({r24_all:.2f}/100k)",
            denominator_detail=f"{c21_all} / {int(round(p21_all))} ({r21_all:.2f}/100k)",
            source_file=str(cn_path.relative_to(REPO_ROOT)),
        )
    )
    irr_all_25v24, lo, hi, pval = poisson_irr_ci(c25_all, p25_all, c24_all, p24_all)
    rows.append(
        make_row(
            metric_id="CHN_ALL_NOTIF_IRR_2025_vs_2024",
            construct_class="epidemiological_ratio",
            metric_type="IRR",
            cohort_or_analysis="China statutory pertussis surveillance (all ages)",
            comparison="2025 collapse vs 2024 peak (UN WPP 2024 population-adjusted)",
            estimate=irr_all_25v24,
            ci95_lo=lo,
            ci95_hi=hi,
            ci_method="Poisson_log_Wald_95CI",
            p_value=pval,
            abs_diff_or_rel_bias=(irr_all_25v24 - 1.0) * 100.0,
            abs_diff_unit="pct_change",
            numerator_detail=f"{c25_all} / {int(round(p25_all))} ({r25_all:.2f}/100k)",
            denominator_detail=f"{c24_all} / {int(round(p24_all))} ({r24_all:.2f}/100k)",
            source_file=str(cn_path.relative_to(REPO_ROOT)),
        )
    )

    # ------------------------------------------------------------------
    # 2. Three-level Logit Meta-Regression OR (Non-WHO vs WHO PT-IgG)
    # ------------------------------------------------------------------
    meta_path = EXP_DIR / "ch4_ext2_china65_meta_coefs.csv"
    meta_sum = json.loads((EXP_DIR / "ch4_ext2_china65_summary.json").read_text(encoding="utf-8"))
    meta = pd.read_csv(meta_path)
    meta_row = meta[meta["parameter"].str.contains("全菌/混合抗原", na=False)].iloc[0]
    logit_b = float(meta_row["logit_beta"])
    logit_se = float(meta_row["logit_se_crve"])
    probit_b = float(meta_row["probit_beta"])
    probit_se = float(meta_row["probit_se_crve"])
    n_clusters = int(meta_sum.get("n_age_iu_clusters", meta_sum.get("n_age_iu_studies", 57)))
    df_crve = int(meta_sum.get("full_model_df_crve", n_clusters - len(meta)))
    t_crit_meta = float(stats.t.ppf(0.975, df=df_crve))
    or_val = math.exp(logit_b)
    or_lo = math.exp(logit_b - t_crit_meta * logit_se)
    or_hi = math.exp(logit_b + t_crit_meta * logit_se)
    rows.append(
        make_row(
            metric_id="META60_WHOLECELL_VS_PT_OR",
            construct_class="epidemiological_ratio",
            metric_type="OR",
            cohort_or_analysis=f"China {n_clusters}-cohort three-level logit sensitivity meta-regression",
            comparison="Whole-cell/mixed-antigen ELISA vs WHO-calibrated anti-PT IgG",
            estimate=or_val,
            ci95_lo=or_lo,
            ci95_hi=or_hi,
            ci_method=f"CRVE_t{df_crve}_logit_95CI",
            p_value=float(meta_row["logit_p_crve"]),
            numerator_detail=f"logit_beta={logit_b:.4f}, SE_CRVE={logit_se:.4f}",
            denominator_detail="Reference: WHO-calibrated anti-PT IgG",
            source_file=str(meta_path.relative_to(REPO_ROOT)),
            biostatistical_note=f"Derived directly from the three-level logit sensitivity model (probit primary beta = {probit_b:.4f}, SE {probit_se:.4f}, df = {df_crve}).",
        )
    )

    # ------------------------------------------------------------------
    # 3. Independent Cross-Sectional Prevalence Ratios (Miettinen–Nurminen score 95% CI)
    # ------------------------------------------------------------------
    eu_path = NC_DIR / "fig_ext_eu18_ttx_pt_coelevation.csv"
    eu = pd.read_csv(eu_path)
    eu_top5 = eu[eu["ttx_tier"] == "Top 5% (≥95%)"].iloc[0]
    eu_ref = eu[eu["ttx_tier"] == "Reference (<95%)"].iloc[0]
    pr_eu, lo, hi, pval = mn_binomial_ratio_ci(
        int(eu_top5["k_pt_ge100"]), int(eu_top5["n_sera"]),
        int(eu_ref["k_pt_ge100"]), int(eu_ref["n_sera"]),
    )
    rows.append(
        make_row(
            metric_id="EU18_TTX_TOP5_VS_LT95_PT100_PR",
            construct_class="epidemiological_ratio",
            metric_type="PR",
            cohort_or_analysis="European 18-country individual serosurvey (N=10,302)",
            comparison="Top 5% Ttx-IgG (>=8.39 IU/mL) vs <95% Ttx-IgG for PT-IgG >=100 IU/mL",
            estimate=pr_eu,
            ci95_lo=lo,
            ci95_hi=hi,
            ci_method="Miettinen_Nurminen_score_95CI",
            p_value=pval,
            abs_diff_or_rel_bias=float(eu_top5["pt_ge100_pct"]) - float(eu_ref["pt_ge100_pct"]),
            abs_diff_unit="percentage_points",
            numerator_detail=f"{int(eu_top5['k_pt_ge100'])}/{int(eu_top5['n_sera'])} ({float(eu_top5['pt_ge100_pct']):.2f}%)",
            denominator_detail=f"{int(eu_ref['k_pt_ge100'])}/{int(eu_ref['n_sera'])} ({float(eu_ref['pt_ge100_pct']):.2f}%)",
            source_file=str(eu_path.relative_to(REPO_ROOT)),
            biostatistical_note="Exact disjoint-group PR is 1.97 (not 1.98 from rounded percentages 9.9/5.0).",
        )
    )

    ru_path = NC_DIR / "u06_russia_spb_2025_hangover.csv"
    ru = pd.read_csv(ru_path)
    ru_pool = ru[(ru["record_type"] == "pooled") & (ru["region"] == "Pooled (SPb + LenReg)")]
    ru_c = ru_pool[ru_pool["age_group"] == "6-17y (unboosted)"].iloc[0]
    ru_a = ru_pool[ru_pool["age_group"] == ">=18y (adults)"].iloc[0]
    for cut_lbl, k_col, pct_col in [("GE100", "k_ge100", "pct_ge100"), ("GE40", "k_ge40", "pct_ge40")]:
        pr_ru, lo, hi, pval = mn_binomial_ratio_ci(
            int(ru_c[k_col]), int(ru_c["n_tot"]),
            int(ru_a[k_col]), int(ru_a["n_tot"]),
        )
        rows.append(
            make_row(
                metric_id=f"RUS_SEP2025_6_17y_VS_ADULT_{cut_lbl}_PR",
                construct_class="epidemiological_ratio",
                metric_type="PR",
                cohort_or_analysis="Russia Sep 2025 St. Petersburg & Leningrad Region (N=3,525)",
                comparison=f"Unboosted 6–17 yr vs >=18 yr adults at PT-IgG {cut_lbl}",
                estimate=pr_ru,
                ci95_lo=lo,
                ci95_hi=hi,
                ci_method="Miettinen_Nurminen_score_95CI",
                p_value=pval,
                abs_diff_or_rel_bias=float(ru_c[pct_col]) - float(ru_a[pct_col]),
                abs_diff_unit="percentage_points",
                numerator_detail=f"{int(ru_c[k_col])}/{int(ru_c['n_tot'])} ({float(ru_c[pct_col]):.2f}%)",
                denominator_detail=f"{int(ru_a[k_col])}/{int(ru_a['n_tot'])} ({float(ru_a[pct_col]):.2f}%)",
                source_file=str(ru_path.relative_to(REPO_ROOT)),
                biostatistical_note="Independent cross-sectional age strata; Miettinen–Nurminen score 95% CI.",
            )
        )

    jp_path = DATA_DIR / "tables" / "nc_extval_japan_nesvpd_2008_2025.csv"
    jp = pd.read_csv(jp_path)
    jp_ge5 = jp[jp["age_group"].isin(["5-9y", "10-17y", "18-39y", "40-59y", "60+y"])]
    jp23 = jp_ge5[jp_ge5["year"] == 2023]
    jp25 = jp_ge5[jp_ge5["year"] == 2025]
    k25_jp, n25_jp = int(jp25["ge100"].sum()), int(jp25["n_tot"].sum())
    k23_jp, n23_jp = int(jp23["ge100"].sum()), int(jp23["n_tot"].sum())
    pr_jp, lo, hi, pval = mn_binomial_ratio_ci(k25_jp, n25_jp, k23_jp, n23_jp)
    rows.append(
        make_row(
            metric_id="JPN_NESVPD_GE5y_2025_VS_2023_GE100_PR",
            construct_class="epidemiological_ratio",
            metric_type="PR",
            cohort_or_analysis="Japan JIHS NESVPD national serosurvey (>=5 yr)",
            comparison="2025 epidemic wave vs 2023 PHSM trough (anti-PT IgG >=100 EU/mL)",
            estimate=pr_jp,
            ci95_lo=lo,
            ci95_hi=hi,
            ci_method="Miettinen_Nurminen_score_95CI",
            p_value=pval,
            abs_diff_or_rel_bias=(k25_jp / n25_jp - k23_jp / n23_jp) * 100.0,
            abs_diff_unit="percentage_points",
            numerator_detail=f"{k25_jp}/{n25_jp} ({k25_jp / n25_jp * 100:.2f}%)",
            denominator_detail=f"{k23_jp}/{n23_jp} ({k23_jp / n23_jp * 100:.2f}%)",
            source_file=str(jp_path.relative_to(REPO_ROOT)),
        )
    )

    # ------------------------------------------------------------------
    # 4. Dutch PIENTER-Corona Empirical PPV Ratio (Miettinen–Nurminen 95% CI + ΔPPV)
    # ------------------------------------------------------------------
    ppv_path = NC_DIR / "u07c_pienter_empirical_ppv.csv"
    ppv = pd.read_csv(ppv_path)
    ppv_sub = ppv[
        (ppv["lookback_window"] == "6m_prev_wave")
        & (ppv["age_stratum"] == "Excl_2_5y_ge6y")
        & (ppv["fold_criterion"] == ">=4x")
    ]
    for cut in (50, 100):
        r_apr24 = ppv_sub[(ppv_sub["cutoff_iu_ml"] == cut) & (ppv_sub["wave"] == "April 2024")].iloc[0]
        r_apr23 = ppv_sub[(ppv_sub["cutoff_iu_ml"] == cut) & (ppv_sub["wave"] == "April 2023")].iloc[0]
        k1, n1 = int(r_apr24["k_recent_seroconv"]), int(r_apr24["n_seropos"])
        k0, n0 = int(r_apr23["k_recent_seroconv"]), int(r_apr23["n_seropos"])
        ppv_r, lo, hi, pval = mn_binomial_ratio_ci(k1, n1, k0, n0)
        dppv = (k1 / n1 - k0 / n0) * 100.0
        rows.append(
            make_row(
                metric_id=f"NLD_PIENTER_GE6y_PPV_RATIO_GE{cut}_APR24_VS_APR23",
                construct_class="epidemiological_ratio",
                metric_type="PPV_ratio",
                cohort_or_analysis="Dutch PIENTER-Corona longitudinal cohort (>=6 yr, 6-month lookback)",
                comparison=f"April 2024 peak vs April 2023 trough at PT-IgG >={cut} IU/mL",
                estimate=ppv_r,
                ci95_lo=lo,
                ci95_hi=hi,
                ci_method="Miettinen_Nurminen_score_95CI",
                p_value=pval,
                abs_diff_or_rel_bias=dppv,
                abs_diff_unit="percentage_points",
                numerator_detail=f"{k1}/{n1} ({k1 / n1 * 100:.1f}%)",
                denominator_detail=f"{k0}/{n0} ({k0 / n0 * 100:.1f}%)",
                source_file=str(ppv_path.relative_to(REPO_ROOT)),
                biostatistical_note=(
                    f"Preferred over OR ({float(r_apr24['fisher_or_vs_ref']):.2f}), which severely inflates "
                    f"probability shifts at high outcome prevalence ({k1 / n1 * 100:.1f}%). Exact two-sided Fisher P = {pval:.4g}."
                ),
            )
        )

    # ------------------------------------------------------------------
    # 5. Zhejiang 2020 Individual-Level Paired Bootstrap PR & Welch Log10 GMCR (u08)
    # ------------------------------------------------------------------
    u08_path = NC_DIR / "u08_zj2020_audit_summary.json"
    s8 = json.loads(u08_path.read_text(encoding="utf-8"))
    mc8 = s8["multicutoff_ge5y"]
    rows.append(
        make_row(
            metric_id="ZHEJIANG_2020_GE5y_PT40_VS_PT100_PAIRED_PR",
            construct_class="epidemiological_ratio",
            metric_type="PR",
            cohort_or_analysis="Zhejiang 2020 11-city individual serosurvey (>=5 yr, N=2,912)",
            comparison="PT-IgG >=40 IU/mL vs >=100 IU/mL within identical specimens",
            estimate=float(mc8["ratio_40_100"]),
            ci95_lo=float(mc8["ratio_40_100_ci95"][0]),
            ci95_hi=float(mc8["ratio_40_100_ci95"][1]),
            ci_method="paired_individual_bootstrap_5000",
            numerator_detail=f"{mc8['pct_ge40']:.2f}% (k={mc8['k_ge40']}/{s8['n_ge5y']})",
            denominator_detail=f"{mc8['pct_ge100']:.2f}% (k={mc8['k_ge100']}/{s8['n_ge5y']})",
            source_file=str(u08_path.relative_to(REPO_ROOT)),
            biostatistical_note="Nested binary indicators on identical individuals; 5,000-replicate paired bootstrap handles positive covariance.",
        )
    )

    ma8 = s8["multiantigen_ge5y"]
    for val_key, ci_key, mid, comp, num_d, den_d in [
        (
            "fha_gmcr_40_79_vs_lt20",
            "fha_gmcr_40_79_vs_lt20_ci95",
            "ZHEJIANG_2020_GE5y_FHA_GMCR_40_79_VS_LT20",
            "Anti-FHA IgG GMC in PT-IgG 40–79 vs <20 IU/mL",
            f"GMC={ma8['fha_gmc_40_79']:.2f} IU/mL",
            f"GMC={ma8['fha_gmc_lt20']:.2f} IU/mL",
        ),
        (
            "prn_gmcr_40_79_vs_lt20",
            "prn_gmcr_40_79_vs_lt20_ci95",
            "ZHEJIANG_2020_GE5y_PRN_GMCR_40_79_VS_LT20",
            "Anti-PRN IgG GMC in PT-IgG 40–79 vs <20 IU/mL",
            "PT 40–79 IU/mL",
            "PT <20 IU/mL",
        ),
        (
            "fha_gmcr_ge100_vs_lt20",
            "fha_gmcr_ge100_vs_lt20_ci95",
            "ZHEJIANG_2020_GE5y_FHA_GMCR_GE100_VS_LT20",
            "Anti-FHA IgG GMC in PT-IgG >=100 vs <20 IU/mL",
            f"GMC={ma8['fha_gmc_ge100']:.2f} IU/mL",
            f"GMC={ma8['fha_gmc_lt20']:.2f} IU/mL",
        ),
        (
            "prn_gmcr_ge100_vs_lt20",
            "prn_gmcr_ge100_vs_lt20_ci95",
            "ZHEJIANG_2020_GE5y_PRN_GMCR_GE100_VS_LT20",
            "Anti-PRN IgG GMC in PT-IgG >=100 vs <20 IU/mL",
            "PT >=100 IU/mL (k=11)",
            "PT <20 IU/mL",
        ),
    ]:
        ci_pair = ma8[ci_key]
        rows.append(
            make_row(
                metric_id=mid,
                construct_class="epidemiological_ratio",
                metric_type="GMCR",
                cohort_or_analysis="Zhejiang 2020 11-city individual serosurvey (>=5 yr, N=2,912)",
                comparison=comp,
                estimate=float(ma8[val_key]),
                ci95_lo=float(ci_pair[0]),
                ci95_hi=float(ci_pair[1]),
                ci_method="Welch_t_log10_95CI",
                numerator_detail=num_d,
                denominator_detail=den_d,
                source_file=str(u08_path.relative_to(REPO_ROOT)),
                biostatistical_note="Formal geometric mean concentration ratio (GMCR) with Welch two-sample t-interval on log10 titers.",
            )
        )

    age5 = s8["age5_protocol_discontinuity"]
    for ag_lbl, rkey, ckey, pkey in [
        ("PT", "pt_ratio", "pt_gmcr_ci95", "pt_mw_p"),
        ("FHA", "fha_ratio", "fha_gmcr_ci95", "fha_mw_p"),
    ]:
        ci_pair = age5[ckey]
        rows.append(
            make_row(
                metric_id=f"ZHEJIANG_2020_AGE5_PROTOCOL_STEP_{ag_lbl}_GMCR",
                construct_class="epidemiological_ratio",
                metric_type="GMCR",
                cohort_or_analysis=f"Zhejiang 2020 birth cohort {age5['birth_cohort']} (<5 yr n={age5['n_lt5']} vs >=5 yr n={age5['n_ge5']})",
                comparison=f"Anti-{ag_lbl} IgG GMC (<5 yr vs >=5 yr across age-5 assay protocol boundary)",
                estimate=float(age5[rkey]),
                ci95_lo=float(ci_pair[0]),
                ci95_hi=float(ci_pair[1]),
                ci_method="Welch_t_log10_95CI",
                p_value=float(age5[pkey]),
                numerator_detail=f"<5 yr (n={age5['n_lt5']})",
                denominator_detail=f">=5 yr (n={age5['n_ge5']})",
                source_file=str(u08_path.relative_to(REPO_ROOT)),
                biostatistical_note="Quantifies the age-5 assay/dilution protocol step discontinuity within identical 2015Q2–Q3 birth cohorts.",
            )
        )

    # Paired marginal PRs (explicitly without invalid independent Katz CIs)
    rows.append(
        make_row(
            metric_id="SHAANXI_WHO_RECALIBRATED_VS_NOMINAL_PR",
            construct_class="epidemiological_ratio",
            metric_type="PR",
            cohort_or_analysis="Shaanxi adult cohort WHO reference-curve recalibration (N=4,307)",
            comparison="WHO-recalibrated Virion/Serion vs nominal Virion/Serion (>=100 IU/mL)",
            estimate=3.9254 / (53.0 / 4307.0 * 100.0),
            ci_method="not_computed_model_recalibration_sensitivity",
            abs_diff_or_rel_bias=3.9254 - (53.0 / 4307.0 * 100.0),
            abs_diff_unit="percentage_points",
            numerator_detail="3.93% (WHO-recalibrated sensitivity, 3.9254%)",
            denominator_detail="1.23% (nominal observed, 53/4,307 = 1.2306%)",
            source_file="results/fusion/ch4_m1_summary_metrics.json (shaanxi_sensitivity_contrast)",
            biostatistical_note="Riffelmann 2010 German-2008 reference-curve recalibration on the same Shaanxi cohort (N=4,307); exact ratio 3.1899 -> 3.19.",
        )
    )
    rows.append(
        make_row(
            metric_id="KOREA_INHOUSE_VS_WHO_MARGINAL_PR",
            construct_class="epidemiological_ratio",
            metric_type="PR",
            cohort_or_analysis="South Korea nationwide serosurvey (N=1,374)",
            comparison="In-house ELISA vs WHO-calibrated Euroimmun (>=100 IU/mL)",
            estimate=19.6 / 7.6,
            ci_method="not_computed_paired_marginals_only",
            abs_diff_or_rel_bias=19.6 - 7.6,
            abs_diff_unit="percentage_points",
            numerator_detail="19.6% (in-house)",
            denominator_detail="7.6% (WHO-calibrated)",
            source_file="data/tables/nc_extval_international_cohorts_synthesis.csv",
            biostatistical_note="Overlapping specimens across assays without published paired 2x2 cross-tab; marginal PR reported without invalid independent CI.",
        )
    )
    rows.append(
        make_row(
            metric_id="CANADA_VANCOUVER_ADULT_PAIRED_IRR_2023_VS_2022",
            construct_class="epidemiological_ratio",
            metric_type="IRR",
            cohort_or_analysis="Vancouver, Canada paired adult cohort (N=195)",
            comparison="2023 vs 2022 paired anti-PT IgG seroconversion incidence rate",
            estimate=14.9 / 4.6,
            ci_method="published_rate_ratio_person_years",
            abs_diff_or_rel_bias=14.9 - 4.6,
            abs_diff_unit="per_100_person_years",
            numerator_detail="14.9 per 100 person-years (2023)",
            denominator_detail="4.6 per 100 person-years (2022)",
            source_file="data/tables/nc_extval_international_cohorts_synthesis.csv",
            biostatistical_note="True longitudinal person-time IRR (contrasted against static cross-sectional GMC ratio 1.02).",
        )
    )

    # ------------------------------------------------------------------
    # 6. Hospital PCR / tNGS: Separate Operational Test-Volume Ratio vs Positivity PR
    # ------------------------------------------------------------------
    pcr_path = DATA_DIR / "tables" / "nc_china_pcr_denominator_timeseries_2018_2025.csv"
    pcr = pd.read_csv(pcr_path)
    bj = pcr[pcr["cohort"].str.contains("Beijing", na=False)]
    bj21 = bj[bj["period"] == "2021"].iloc[0]
    bj24 = bj[bj["period"] == "2024Q1"].iloc[0]
    bj_ann_24 = int(bj24["tested"]) * 4
    rows.append(
        make_row(
            metric_id="BEIJING_PCR_TEST_VOLUME_RATIO_2024Q1ANN_VS_2021",
            construct_class="operational_ratio",
            metric_type="test_volume_ratio",
            cohort_or_analysis="Beijing Children's Hospital pediatric PCR series",
            comparison="Annualized 2024Q1 testing volume vs 2021 volume",
            estimate=bj_ann_24 / int(bj21["tested"]),
            ci_method="operational_volume_ratio_no_pop_denominator",
            numerator_detail=f"{bj_ann_24} tests/yr annualized (877 in Q1)",
            denominator_detail=f"{int(bj21['tested'])} tests/yr (2021)",
            source_file=str(pcr_path.relative_to(REPO_ROOT)),
            biostatistical_note="Operational utilization ratio without a defined catchment population-at-risk; strictly NOT an RR or IRR.",
        )
    )
    pr_bj, lo, hi, pval = mn_binomial_ratio_ci(
        int(bj24["positives"]), int(bj24["tested"]),
        int(bj21["positives"]), int(bj21["tested"]),
    )
    rows.append(
        make_row(
            metric_id="BEIJING_PCR_POSITIVITY_PR_2024Q1_VS_2021",
            construct_class="epidemiological_ratio",
            metric_type="PR",
            cohort_or_analysis="Beijing Children's Hospital pediatric PCR series",
            comparison="2024Q1 vs 2021 test-positivity proportion",
            estimate=pr_bj,
            ci95_lo=lo,
            ci95_hi=hi,
            ci_method="Miettinen_Nurminen_score_95CI",
            p_value=pval,
            abs_diff_or_rel_bias=float(bj24["positivity_pct"]) - float(bj21["positivity_pct"]),
            abs_diff_unit="percentage_points",
            numerator_detail=f"{int(bj24['positives'])}/{int(bj24['tested'])} ({float(bj24['positivity_pct']):.2f}%)",
            denominator_detail=f"{int(bj21['positives'])}/{int(bj21['tested'])} ({float(bj21['positivity_pct']):.2f}%)",
            source_file=str(pcr_path.relative_to(REPO_ROOT)),
            biostatistical_note="Valid positivity PR across independent test cohorts.",
        )
    )

    jn = pcr[pcr["cohort"].str.contains("Jinan", na=False)]
    jn22 = jn[jn["period"] == "2022"].iloc[0]
    jn23 = jn[jn["period"] == "2023"].iloc[0]
    jn24 = jn[jn["period"] == "2024"].iloc[0]
    rows.append(
        make_row(
            metric_id="JINAN_TNGS_TEST_VOLUME_RATIO_2023_VS_2022",
            construct_class="operational_ratio",
            metric_type="test_volume_ratio",
            cohort_or_analysis="Jinan Children's Hospital pediatric ARTI tNGS series",
            comparison="2023 vs 2022 tNGS testing volume",
            estimate=int(jn23["tested"]) / int(jn22["tested"]),
            ci_method="operational_volume_ratio_no_pop_denominator",
            numerator_detail=f"{int(jn23['tested'])} tests (2023)",
            denominator_detail=f"{int(jn22['tested'])} tests (2022)",
            source_file=str(pcr_path.relative_to(REPO_ROOT)),
            biostatistical_note="Operational utilization ratio without a defined catchment population-at-risk; strictly NOT an RR or IRR.",
        )
    )
    pr_jn, lo, hi, pval = mn_binomial_ratio_ci(
        int(jn24["positives"]), int(jn24["tested"]),
        int(jn23["positives"]), int(jn23["tested"]),
    )
    rows.append(
        make_row(
            metric_id="JINAN_TNGS_POSITIVITY_PR_2024_VS_2023",
            construct_class="epidemiological_ratio",
            metric_type="PR",
            cohort_or_analysis="Jinan Children's Hospital pediatric ARTI tNGS series",
            comparison="2024 vs 2023 tNGS test-positivity proportion",
            estimate=pr_jn,
            ci95_lo=lo,
            ci95_hi=hi,
            ci_method="Miettinen_Nurminen_score_95CI",
            p_value=pval,
            abs_diff_or_rel_bias=float(jn24["positivity_pct"]) - float(jn23["positivity_pct"]),
            abs_diff_unit="percentage_points",
            numerator_detail=f"{int(jn24['positives'])}/{int(jn24['tested'])} ({float(jn24['positivity_pct']):.2f}%)",
            denominator_detail=f"{int(jn23['positives'])}/{int(jn23['tested'])} ({float(jn23['positivity_pct']):.2f}%)",
            source_file=str(pcr_path.relative_to(REPO_ROOT)),
        )
    )

    # ------------------------------------------------------------------
    # 7. Strictly Typed Calibration / Bias Metrics (NOT IRR!)
    # ------------------------------------------------------------------
    u01_path = NC_DIR / "u01_estimator_benchmark_by_epoch_age.csv"
    u1 = pd.read_csv(u01_path)
    u1_e1 = u1[(u1["stratum"] == "all_ages") & (u1["estimator"] == "E1_static_serocatalytic")]
    for ep_key, mid_suf in [
        ("2021_phsm_suppression", "2021_TROUGH"),
        ("2024_resurgence_peak", "2024_PEAK"),
        ("2025_postpeak_trough", "2025_COLLAPSE"),
    ]:
        r_ep = u1_e1[u1_e1["epoch_key"] == ep_key].iloc[0]
        true_r = float(r_ep["true_inf_rate_100k"])
        est_lo = float(r_ep["est_q025_100k"]) / true_r
        est_hi = float(r_ep["est_q975_100k"]) / true_r
        rows.append(
            make_row(
                metric_id=f"U01_SYNTHETIC_E1_DISTORTION_D_{mid_suf}",
                construct_class="calibration_bias_metric",
                metric_type="distortion_ratio_D",
                cohort_or_analysis="u01 zero-oracle simulation recovery (20 replicates, all ages)",
                comparison=f"Static estimator E1 vs ground-truth incidence at {ep_key}",
                estimate=float(r_ep["fold_ratio_est_over_true"]),
                ci95_lo=est_lo,
                ci95_hi=est_hi,
                ci_method="Monte_Carlo_empirical_95_interval_20reps",
                abs_diff_or_rel_bias=float(r_ep["rel_bias_pct"]),
                abs_diff_unit="relative_bias_pct",
                numerator_detail=f"E1 mean={float(r_ep['est_mean_100k']):.1f}/100k",
                denominator_detail=f"True={true_r:.1f}/100k",
                source_file=str(u01_path.relative_to(REPO_ROOT)),
                biostatistical_note="Estimator-vs-truth calibration distortion D = E/T (relative bias %); NOT an epidemiological IRR.",
            )
        )

    u02_path = NC_DIR / "u02_orthogonal_4d_grid_results.csv"
    u2 = pd.read_csv(u02_path)
    ridge = u2[u2["delta_ll_profiled"] >= -3.0]
    mle = ridge.sort_values("delta_ll_profiled", ascending=False).iloc[0]
    for col, mid_suf, lbl in [
        ("hysteresis_D_2021_trough", "2021_TROUGH", "2021 PHSM trough"),
        ("hysteresis_D_2024_peak", "2024_PEAK", "2024 epidemic peak"),
        ("hysteresis_D_2025_hangover", "2025_POSTWAVE", "2025 post-wave collapse"),
    ]:
        d_mle = float(mle[col])
        d_min = float(ridge[col].min())
        d_max = float(ridge[col].max())
        rows.append(
            make_row(
                metric_id=f"U02_CHINA_STATIC_DISTORTION_D_{mid_suf}",
                construct_class="calibration_bias_metric",
                metric_type="distortion_ratio_D",
                cohort_or_analysis="China calibrated 5D 95% profile-likelihood ridge (9 cells)",
                comparison=f"Static estimator vs dynamic latent incidence at {lbl}",
                estimate=d_mle,
                ci95_lo=d_min,
                ci95_hi=d_max,
                ci_method="95pct_profile_likelihood_ridge_range",
                abs_diff_or_rel_bias=(d_mle - 1.0) * 100.0,
                abs_diff_unit="relative_bias_pct",
                numerator_detail=f"MLE D={d_mle:.3f} (rel bias {(d_mle - 1.0) * 100:+.1f}%)",
                denominator_detail=f"Ridge range D={d_min:.3f}–{d_max:.3f} (rel bias {(d_min - 1.0) * 100:+.1f}% to {(d_max - 1.0) * 100:+.1f}%)",
                source_file=str(u02_path.relative_to(REPO_ROOT)),
                biostatistical_note="Estimator-vs-truth calibration distortion ratio D(t) = lambda_hat_static(t)/lambda_true(t); NOT an IRR.",
            )
        )

    u07a_path = NC_DIR / "u07a_etab0_age_reporting_counterfactual.csv"
    u7a = pd.read_csv(u07a_path)
    zb_50_80 = u7a[u7a["model_id"].isin(["ZeroBoost_DR50_M1", "ZeroBoost_DR50_M2", "ZeroBoost_DR80_M1", "ZeroBoost_DR80_M2"])]
    zb_all_r0 = u7a[u7a["model_id"].isin([
        "ZeroBoost_DR50_M1", "ZeroBoost_DR50_M2", "ZeroBoost_DR80_M1", "ZeroBoost_DR80_M2",
        "ZeroBoost_DR120_M1", "ZeroBoost_DR120_M2",
    ])]
    po_min_50_80 = float(zb_50_80["yiwu_adult_fold_vs_obs"].min())
    po_max_50_80 = float(zb_50_80["yiwu_adult_fold_vs_obs"].max())
    po_min_all = float(zb_all_r0["yiwu_adult_fold_vs_obs"].min())
    rows.append(
        make_row(
            metric_id="U07A_YIWU_ZEROBOOST_ADULT_PO_RATIO_DR50_80",
            construct_class="calibration_bias_metric",
            metric_type="predicted_to_observed_ratio",
            cohort_or_analysis="Held-out Yiwu active surveillance (adults 20–59 yr, obs=11.2/100k)",
            comparison="Zero-boosting (eta_b=0, D_R=50–80 yr) predicted vs observed adult symptomatic incidence",
            estimate=0.5 * (po_min_50_80 + po_max_50_80),
            ci95_lo=po_min_50_80,
            ci95_hi=po_max_50_80,
            ci_method="sensitivity_range_DR50_to_80yr_M1_M2",
            numerator_detail=f"Pred={float(zb_50_80['yiwu_pred_18_64y_per_100k'].min()):.1f}–{float(zb_50_80['yiwu_pred_18_64y_per_100k'].max()):.1f}/100k",
            denominator_detail=f"Obs=11.2/100k (including D_R=120 yr: P/O={po_min_all:.2f}–{po_max_50_80:.2f})",
            source_file=str(u07a_path.relative_to(REPO_ROOT)),
            biostatistical_note="Model calibration Predicted-to-Observed (P/O) ratio against held-out active surveillance; NOT an IRR.",
        )
    )

    df_out = pd.DataFrame(rows)
    csv_out = NC_DIR / "u10_formal_epidemiological_ratios.csv"
    json_out = NC_DIR / "u10_formal_epidemiological_ratios.json"
    df_out.to_csv(csv_out, index=False)

    summary = {
        "n_metrics_audited": int(len(df_out)),
        "counts_by_construct_class": df_out["construct_class"].value_counts().to_dict(),
        "counts_by_metric_type": df_out["metric_type"].value_counts().to_dict(),
        "metrics_by_id": {r["metric_id"]: r for r in rows},
    }
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return df_out, summary


def main() -> None:
    df, summary = build_formal_ratio_audit()
    print(f"[u10] Formal biostatistical ratio audit complete: {summary['n_metrics_audited']} metrics")
    print(f"      Classes: {summary['counts_by_construct_class']}")
    print(f"      Types:   {summary['counts_by_metric_type']}")
    for _, r in df.iterrows():
        ci_txt = (
            f" (95% CI: {r['ci95_lo']:.2f}-{r['ci95_hi']:.2f})"
            if pd.notna(r["ci95_lo"]) and pd.notna(r["ci95_hi"])
            else ""
        )
        print(f"  [{r['construct_class']:23s}] {r['metric_id']:48s} | {r['metric_type']:27s} = {r['estimate']:.3f}{ci_txt}")


if __name__ == "__main__":
    main()
