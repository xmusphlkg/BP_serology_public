#!/usr/bin/env python3
"""
u08_zhejiang_individual_audit.py
-------------------------------------------------------------------------------
De-identified individual-level supplementary audit & validation of the Zhejiang
2020 11-city cross-sectional serosurvey (He et al., Vaccine 2022; N = 4,459;
N = 2,912 aged >=5 y) against BP_serology model assumptions:
  1. Multi-cutoff continuous titer tail (>=5, 20, 40, 62.5, 80, 100, 125 IU/mL)
     and non-equilibrium >=40/>=100 ratio vs ECDC Model-4 / Serion-2008 kernels.
  2. Multi-antigen co-elevation (anti-PT IgG vs anti-FHA IgG & anti-PRN IgG)
     confirming biological specificity of intermediate 40-79 IU/mL titers.
  3. 11-city spatial heterogeneity & empirical Beta-Binomial overdispersion.
  4. Age-discontinuity & assay-resolution forensic audit at age 5.00 y (0.1 vs
     0.2 IU/mL decimal step) and within-<5 y homogeneous post-4th-dose DTaP
     waning half-life (ages 1.75-4.99 y).
  5. Quantitative consistency & tension audit against the calibrated 5D China
     model's 2020 Zhejiang predictions (u02_r1_betabinom_serology_fit.csv).

Privacy guarantee: PII columns (name, birthday, raw id) are dropped immediately
after computing the de-identified 2015 Q2-Q3 birth-quarter indicator and are
NEVER written to any output file or stdout.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "nc_upgrades"))
import nc_model_core as core

RAW_CSV = ROOT / "data" / "serology" / "individual_data" / "zhejiang_cdc.csv"
OUT_DIR = ROOT / "results" / "nc_upgrades"

CITY_EN = {
    "杭州": "Hangzhou",
    "宁波": "Ningbo",
    "温州": "Wenzhou",
    "嘉兴": "Jiaxing",
    "湖州": "Huzhou",
    "绍兴": "Shaoxing",
    "金华": "Jinhua",
    "衢州": "Quzhou",
    "舟山": "Zhoushan",
    "台州": "Taizhou",
    "丽水": "Lishui",
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def gmc_with_ci(vals: np.ndarray, floor: float = 0.5) -> tuple[float, float, float]:
    x = np.log10(np.clip(np.asarray(vals, dtype=float), floor, None))
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    m = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    return (10.0 ** m, 10.0 ** (m - 1.96 * se), 10.0 ** (m + 1.96 * se))


def gmcr_with_ci(
    vals1: np.ndarray, vals0: np.ndarray, floor: float = 0.5
) -> tuple[float, float, float]:
    """Welch two-sample t-interval for Geometric Mean Concentration Ratio (GMCR)."""
    x1 = np.log10(np.clip(np.asarray(vals1, dtype=float), floor, None))
    x0 = np.log10(np.clip(np.asarray(vals0, dtype=float), floor, None))
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    if len(x1) < 2 or len(x0) < 2:
        return (np.nan, np.nan, np.nan)
    diff = float(np.mean(x1) - np.mean(x0))
    v1 = float(np.var(x1, ddof=1)) / len(x1)
    v0 = float(np.var(x0, ddof=1)) / len(x0)
    se = float(np.sqrt(v1 + v0))
    df_w = ((v1 + v0) ** 2) / ((v1 ** 2) / (len(x1) - 1) + (v0 ** 2) / (len(x0) - 1))
    t_crit = float(stats.t.ppf(0.975, df=df_w))
    return (10.0 ** diff, 10.0 ** (diff - t_crit * se), 10.0 ** (diff + t_crit * se))


def fit_betabinom_mle(k_arr: np.ndarray, n_arr: np.ndarray) -> Dict[str, float]:
    k_arr = np.asarray(k_arr, dtype=float)
    n_arr = np.asarray(n_arr, dtype=float)
    p_hat = float(np.sum(k_arr) / np.sum(n_arr))
    ll_bin = float(
        np.sum(
            special.gammaln(n_arr + 1)
            - special.gammaln(k_arr + 1)
            - special.gammaln(n_arr - k_arr + 1)
            + k_arr * np.log(max(p_hat, 1e-12))
            + (n_arr - k_arr) * np.log(max(1.0 - p_hat, 1e-12))
        )
    )

    def nll(params: np.ndarray) -> float:
        logit_p, log_m = params
        p = 1.0 / (1.0 + np.exp(-np.clip(logit_p, -20.0, 20.0)))
        m = float(np.exp(np.clip(log_m, -6.0, 14.0)))
        a, b = p * m, (1.0 - p) * m
        ll = np.sum(
            special.gammaln(n_arr + 1)
            - special.gammaln(k_arr + 1)
            - special.gammaln(n_arr - k_arr + 1)
            + special.betaln(k_arr + a, n_arr - k_arr + b)
            - special.betaln(a, b)
        )
        return -float(ll)

    p0 = np.clip(p_hat, 1e-5, 1.0 - 1e-5)
    best = None
    for init_m in [20.0, 100.0, 500.0, 2000.0]:
        res = optimize.minimize(
            nll,
            np.array([np.log(p0 / (1.0 - p0)), np.log(init_m)]),
            method="Nelder-Mead",
            options={"maxiter": 4000},
        )
        if best is None or res.fun < best.fun:
            best = res
    p_bb = float(1.0 / (1.0 + np.exp(-best.x[0])))
    m_bb = float(np.exp(best.x[1]))
    rho_bb = float(1.0 / (1.0 + m_bb))
    ll_bb = float(-best.fun)
    lrt = max(0.0, 2.0 * (ll_bb - ll_bin))
    p_lrt = float(0.5 * stats.chi2.sf(lrt, df=1))
    return {
        "pooled_pct": p_hat * 100.0,
        "p_bb_pct": p_bb * 100.0,
        "M_bb": m_bb,
        "rho_bb": rho_bb,
        "ll_bin": ll_bin,
        "ll_bb": ll_bb,
        "lrt": lrt,
        "p_lrt": p_lrt,
    }


def main() -> None:
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            f"Restricted individual-level Zhejiang dataset not found at {RAW_CSV}. "
            "Aggregated outputs in results/nc_upgrades/u08_zj2020_* are provided for public reproduction."
        )

    df = pd.read_csv(RAW_CSV, encoding="gb18030", low_memory=False)
    # Extract birth-quarter indicator for RDD straddle audit, then immediately drop all PII
    bdt = pd.to_datetime(df["birthday"], errors="coerce")
    if bdt.isna().all():
        bdt = pd.to_datetime(df["birthday"], format="%Y年%m月%d日", errors="coerce")
    df["birth_quarter"] = bdt.dt.to_period("Q").astype(str)
    df = df.drop(columns=[c for c in ["name", "birthday", "id", "Unnamed: 0"] if c in df.columns])

    df["dt"] = pd.to_datetime(df["cjdate"], format="%Y年%m月%d日", errors="coerce")
    df["month"] = df["dt"].dt.month
    df["city_en"] = df["city"].map(CITY_EN).fillna("Unknown")
    df["log10_pt"] = np.log10(df["PT"].clip(lower=0.5))
    df["log10_fha"] = np.log10(df["FHA"].clip(lower=0.5))
    df["log10_prn"] = np.log10(df["PRN"].clip(lower=0.5))
    df["pt_odd_tenth"] = (np.round(df["PT"] * 10.0).astype(int) % 2 == 1)

    ge5 = df[df["age"] >= 5.0].copy()
    n_ge5 = len(ge5)

    # -------------------------------------------------------------------------
    # 1. Multi-cutoff tail & kernel ratio comparison
    # -------------------------------------------------------------------------
    kernels = core.load_daily_antibody_kernels()
    ecdc_areas = {c: float(np.sum(kernels["nominal_ecdc"][c]) / 365.25) for c in [5, 40, 80, 100]}
    serion_areas = {c: float(np.sum(kernels["serion_2008"][c]) / 365.25) for c in [5, 40, 80, 100]}

    rng = np.random.default_rng(20261215)
    pt_vals = ge5["PT"].values
    n_boot = 5000
    cutoffs = [5.0, 20.0, 40.0, 62.5, 80.0, 100.0, 125.0]
    boot_ratios: Dict[float, List[float]] = {c: [] for c in cutoffs}
    for _ in range(n_boot):
        samp = rng.choice(pt_vals, size=n_ge5, replace=True)
        k100 = int(np.sum(samp >= 100.0))
        if k100 > 0:
            for c in cutoffs:
                boot_ratios[c].append(float(np.sum(samp >= c) / k100))

    k100_obs = int(np.sum(pt_vals >= 100.0))
    mc_rows = []
    for c in cutoffs:
        k = int(np.sum(pt_vals >= c))
        lo, hi = wilson_ci(k, n_ge5)
        r_obs = k / k100_obs
        r_lo, r_hi = (
            float(np.percentile(boot_ratios[c], 2.5)),
            float(np.percentile(boot_ratios[c], 97.5)),
        )
        ecdc_r = ecdc_areas[int(c)] / ecdc_areas[100] if int(c) in ecdc_areas and c == int(c) else np.nan
        serion_r = serion_areas[int(c)] / serion_areas[100] if int(c) in serion_areas and c == int(c) else np.nan
        mc_rows.append(
            {
                "cutoff_iu_ml": c,
                "k_pos": k,
                "n_tot": n_ge5,
                "obs_pct": k / n_ge5 * 100.0,
                "ci_lo_pct": lo * 100.0,
                "ci_hi_pct": hi * 100.0,
                "ratio_vs_100": r_obs,
                "ratio_ci_lo": r_lo,
                "ratio_ci_hi": r_hi,
                "ecdc_eq_ratio_vs_100": ecdc_r,
                "serion_eq_ratio_vs_100": serion_r,
            }
        )
    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(OUT_DIR / "u08_zj2020_multicutoff_tail.csv", index=False)

    # -------------------------------------------------------------------------
    # 2. Multi-antigen co-elevation in >=5 y
    # -------------------------------------------------------------------------
    band_labels = ["<20", "20-39", "40-79", "80-99", ">=100"]
    ge5["pt_band"] = pd.cut(ge5["PT"], bins=[-1, 20, 40, 80, 100, 1e9], labels=band_labels, right=False)
    ma_rows = []
    for b in band_labels:
        g = ge5[ge5["pt_band"] == b]
        fha_g, fha_lo, fha_hi = gmc_with_ci(g["FHA"].values)
        prn_g, prn_lo, prn_hi = gmc_with_ci(g["PRN"].dropna().values)
        k_fha40 = int((g["FHA"] >= 40.0).sum())
        k_prn20 = int((g["PRN"] >= 20.0).sum())
        n_prn = int(g["PRN"].notna().sum())
        fha40_lo, fha40_hi = wilson_ci(k_fha40, len(g))
        prn20_lo, prn20_hi = wilson_ci(k_prn20, n_prn)
        ma_rows.append(
            {
                "pt_band": b,
                "n_tot": len(g),
                "pt_median": float(g["PT"].median()),
                "fha_gmc": fha_g,
                "fha_gmc_lo": fha_lo,
                "fha_gmc_hi": fha_hi,
                "fha_ge40_pct": k_fha40 / len(g) * 100.0,
                "fha_ge40_lo": fha40_lo * 100.0,
                "fha_ge40_hi": fha40_hi * 100.0,
                "prn_gmc": prn_g,
                "prn_gmc_lo": prn_lo,
                "prn_gmc_hi": prn_hi,
                "prn_ge20_pct": k_prn20 / n_prn * 100.0,
                "prn_ge20_lo": prn20_lo * 100.0,
                "prn_ge20_hi": prn20_hi * 100.0,
            }
        )
    ma_df = pd.DataFrame(ma_rows)
    ma_df.to_csv(OUT_DIR / "u08_zj2020_multiantigen_coelevation.csv", index=False)

    # -------------------------------------------------------------------------
    # 3. 11-city spatial heterogeneity & Beta-Binomial overdispersion (>=5 y)
    # -------------------------------------------------------------------------
    city_rows = []
    for city_en, g in ge5.groupby("city_en"):
        pt_g, pt_lo, pt_hi = gmc_with_ci(g["PT"].values)
        fha_g, _, _ = gmc_with_ci(g["FHA"].values)
        prn_g, _, _ = gmc_with_ci(g["PRN"].dropna().values)
        n_c = len(g)
        k20 = int((g["PT"] >= 20.0).sum())
        k40 = int((g["PT"] >= 40.0).sum())
        k100 = int((g["PT"] >= 100.0).sum())
        p40_lo, p40_hi = wilson_ci(k40, n_c)
        p100_lo, p100_hi = wilson_ci(k100, n_c)
        city_rows.append(
            {
                "city": city_en,
                "n_tot": n_c,
                "pt_gmc": pt_g,
                "pt_gmc_lo": pt_lo,
                "pt_gmc_hi": pt_hi,
                "k_ge20": k20,
                "pct_ge20": k20 / n_c * 100.0,
                "k_ge40": k40,
                "pct_ge40": k40 / n_c * 100.0,
                "pct_ge40_lo": p40_lo * 100.0,
                "pct_ge40_hi": p40_hi * 100.0,
                "k_ge100": k100,
                "pct_ge100": k100 / n_c * 100.0,
                "pct_ge100_lo": p100_lo * 100.0,
                "pct_ge100_hi": p100_hi * 100.0,
                "fha_gmc": fha_g,
                "prn_gmc": prn_g,
                "median_month": float(g["month"].median()),
            }
        )
    city_df = pd.DataFrame(city_rows).sort_values("pt_gmc", ascending=False).reset_index(drop=True)
    city_df.to_csv(OUT_DIR / "u08_zj2020_city_overdispersion.csv", index=False)

    kw_stat, kw_p = stats.kruskal(*[g["log10_pt"].values for _, g in ge5.groupby("city_en")])
    bb_by_cutoff = {}
    for thr in [20, 40, 80, 100]:
        g_c = ge5.groupby("city_en")["PT"].agg(k=lambda x: int((x >= thr).sum()), n="count")
        bb_by_cutoff[f"ge{thr}"] = fit_betabinom_mle(g_c["k"].values, g_c["n"].values)

    # -------------------------------------------------------------------------
    # 4. Age waning (<5 y homogeneous batch) & age=5.00 protocol discontinuity
    # -------------------------------------------------------------------------
    bins = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0]
    df["age_bin"] = pd.cut(df["age"], bins=bins, right=False)
    age_rows = []
    for ab, g in df.dropna(subset=["age_bin"]).groupby("age_bin", observed=True):
        pt_g, pt_lo, pt_hi = gmc_with_ci(g["PT"].values)
        fha_g, _, _ = gmc_with_ci(g["FHA"].values)
        prn_g, _, _ = gmc_with_ci(g["PRN"].dropna().values)
        age_rows.append(
            {
                "age_bin": str(ab),
                "age_mid": 0.5 * (ab.left + ab.right),
                "regime": "<5 y (0.1 IU/mL step)" if ab.right <= 5.0 else ">=5 y (0.2 IU/mL step)",
                "n_tot": len(g),
                "pt_gmc": pt_g,
                "pt_gmc_lo": pt_lo,
                "pt_gmc_hi": pt_hi,
                "fha_gmc": fha_g,
                "prn_gmc": prn_g,
                "pct_ge40": float((g["PT"] >= 40.0).mean() * 100.0),
                "pct_ge100": float((g["PT"] >= 100.0).mean() * 100.0),
                "odd_tenth_pct": float(g["pt_odd_tenth"].mean() * 100.0),
                "dose4_pct": float((g["dose-number"] == "4").mean() * 100.0),
            }
        )
    age_df = pd.DataFrame(age_rows)
    age_df.to_csv(OUT_DIR / "u08_zj2020_age_waning_discontinuity.csv", index=False)

    # Half-life in 1.75-4.99 y 4-dose children
    u5_d4 = df[(df["age"] >= 1.75) & (df["age"] < 5.0) & (df["dose-number"] == "4")].copy()
    slope, intercept, r_val, p_val, std_err = stats.linregress(u5_d4["age"], u5_d4["log10_pt"])
    hl_yr = float(-np.log10(2.0) / slope)
    hl_lo = float(-np.log10(2.0) / (slope - 1.96 * std_err))
    hl_hi = float(-np.log10(2.0) / (slope + 1.96 * std_err))

    # 2015Q2-Q3 straddle RDD test
    strad = df[df["birth_quarter"].isin(["2015Q2", "2015Q3"])].copy()
    g_lo = strad[strad["age"] < 5.0]
    g_hi = strad[strad["age"] >= 5.0]
    _, p_mw_pt = stats.mannwhitneyu(g_lo["PT"], g_hi["PT"], alternative="two-sided")
    _, p_mw_fha = stats.mannwhitneyu(g_lo["FHA"], g_hi["FHA"], alternative="two-sided")
    pt_gmcr_step, pt_gmcr_step_lo, pt_gmcr_step_hi = gmcr_with_ci(g_lo["PT"].values, g_hi["PT"].values)
    fha_gmcr_step, fha_gmcr_step_lo, fha_gmcr_step_hi = gmcr_with_ci(g_lo["FHA"].values, g_hi["FHA"].values)

    # Multi-antigen Welch GMCR + 95% CI (40-79 and >=100 vs <20 IU/mL in >=5 y)
    g_lt20 = ge5[ge5["pt_band"] == "<20"]
    g_40_79 = ge5[ge5["pt_band"] == "40-79"]
    g_ge100 = ge5[ge5["pt_band"] == ">=100"]
    fha_gmcr_40, fha_gmcr_40_lo, fha_gmcr_40_hi = gmcr_with_ci(g_40_79["FHA"].values, g_lt20["FHA"].values)
    prn_gmcr_40, prn_gmcr_40_lo, prn_gmcr_40_hi = gmcr_with_ci(
        g_40_79["PRN"].dropna().values, g_lt20["PRN"].dropna().values
    )
    fha_gmcr_100, fha_gmcr_100_lo, fha_gmcr_100_hi = gmcr_with_ci(g_ge100["FHA"].values, g_lt20["FHA"].values)
    prn_gmcr_100, prn_gmcr_100_lo, prn_gmcr_100_hi = gmcr_with_ci(
        g_ge100["PRN"].dropna().values, g_lt20["PRN"].dropna().values
    )

    # -------------------------------------------------------------------------
    # 5. Consistency & tension audit against u02 model predictions for Zhejiang 2020
    # -------------------------------------------------------------------------
    u02_fit = pd.read_csv(OUT_DIR / "u02_r1_betabinom_serology_fit.csv")
    zj_fit = u02_fit[u02_fit["study_id"] == "He2022_ZJ_COVID"].copy()
    obs_pooled_100 = float(zj_fit["k_pos"].sum() / zj_fit["n_tot"].sum() * 100.0)
    pred_nat_pooled = float(np.sum(zj_fit["pred_bb_national_pct"] * zj_fit["n_tot"]) / zj_fit["n_tot"].sum())
    pred_prov_pooled = float(np.sum(zj_fit["pred_bb_prov_offset_pct"] * zj_fit["n_tot"]) / zj_fit["n_tot"].sum())

    # Compare Domestic_WHO_IU vs Virion_Serion vs Euroimmun in 2020 COVID trough
    trough_2020 = u02_fit[u02_fit["era"] == "covid_npi_trough"].copy()
    trough_by_study = (
        trough_2020.groupby(["study_id", "province", "assay_family", "cutoff"])
        .apply(
            lambda g: pd.Series(
                {
                    "n_tot": int(g["n_tot"].sum()),
                    "k_pos": int(g["k_pos"].sum()),
                    "obs_pct": float(g["k_pos"].sum() / g["n_tot"].sum() * 100.0),
                    "pred_prov_pct": float(np.sum(g["pred_bb_prov_offset_pct"] * g["n_tot"]) / g["n_tot"].sum()),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )

    summary = {
        "dataset": "Zhejiang 2020 11-city serosurvey (He et al., Vaccine 2022)",
        "n_total": int(len(df)),
        "n_ge5y": int(n_ge5),
        "n_lt5y": int(len(df) - n_ge5),
        "date_min": str(df["dt"].min().date()),
        "date_max": str(df["dt"].max().date()),
        "multicutoff_ge5y": {
            "k_ge100": k100_obs,
            "pct_ge100": round(k100_obs / n_ge5 * 100.0, 3),
            "k_ge80": int(np.sum(pt_vals >= 80.0)),
            "pct_ge80": round(float(np.mean(pt_vals >= 80.0) * 100.0), 3),
            "k_ge40": int(np.sum(pt_vals >= 40.0)),
            "pct_ge40": round(float(np.mean(pt_vals >= 40.0) * 100.0), 3),
            "ratio_40_100": round(float(mc_df.loc[mc_df["cutoff_iu_ml"] == 40.0, "ratio_vs_100"].iloc[0]), 2),
            "ratio_40_100_ci95": [
                round(float(mc_df.loc[mc_df["cutoff_iu_ml"] == 40.0, "ratio_ci_lo"].iloc[0]), 2),
                round(float(mc_df.loc[mc_df["cutoff_iu_ml"] == 40.0, "ratio_ci_hi"].iloc[0]), 2),
            ],
            "ecdc_eq_ratio_40_100": round(ecdc_areas[40] / ecdc_areas[100], 2),
            "ratio_80_100": round(float(mc_df.loc[mc_df["cutoff_iu_ml"] == 80.0, "ratio_vs_100"].iloc[0]), 2),
            "ratio_80_100_ci95": [
                round(float(mc_df.loc[mc_df["cutoff_iu_ml"] == 80.0, "ratio_ci_lo"].iloc[0]), 2),
                round(float(mc_df.loc[mc_df["cutoff_iu_ml"] == 80.0, "ratio_ci_hi"].iloc[0]), 2),
            ],
            "ecdc_eq_ratio_80_100": round(ecdc_areas[80] / ecdc_areas[100], 2),
        },
        "multiantigen_ge5y": {
            "spearman_pt_fha": round(float(stats.spearmanr(ge5["PT"], ge5["FHA"]).statistic), 3),
            "spearman_pt_prn": round(float(stats.spearmanr(ge5["PT"], ge5["PRN"], nan_policy="omit").statistic), 3),
            "fha_gmc_lt20": round(float(ma_df.loc[ma_df["pt_band"] == "<20", "fha_gmc"].iloc[0]), 2),
            "fha_gmc_40_79": round(float(ma_df.loc[ma_df["pt_band"] == "40-79", "fha_gmc"].iloc[0]), 2),
            "fha_gmc_ge100": round(float(ma_df.loc[ma_df["pt_band"] == ">=100", "fha_gmc"].iloc[0]), 2),
            "fha_gmcr_40_79_vs_lt20": round(fha_gmcr_40, 2),
            "fha_gmcr_40_79_vs_lt20_ci95": [round(fha_gmcr_40_lo, 2), round(fha_gmcr_40_hi, 2)],
            "prn_gmcr_40_79_vs_lt20": round(prn_gmcr_40, 2),
            "prn_gmcr_40_79_vs_lt20_ci95": [round(prn_gmcr_40_lo, 2), round(prn_gmcr_40_hi, 2)],
            "fha_gmcr_ge100_vs_lt20": round(fha_gmcr_100, 2),
            "fha_gmcr_ge100_vs_lt20_ci95": [round(fha_gmcr_100_lo, 2), round(fha_gmcr_100_hi, 2)],
            "prn_gmcr_ge100_vs_lt20": round(prn_gmcr_100, 2),
            "prn_gmcr_ge100_vs_lt20_ci95": [round(prn_gmcr_100_lo, 2), round(prn_gmcr_100_hi, 2)],
        },
        "spatial_11cities_ge5y": {
            "kruskal_wallis_H": round(float(kw_stat), 2),
            "kruskal_wallis_p": float(kw_p),
            "max_city_gmc": {"city": str(city_df.iloc[0]["city"]), "gmc": round(float(city_df.iloc[0]["pt_gmc"]), 2)},
            "min_city_gmc": {"city": str(city_df.iloc[-1]["city"]), "gmc": round(float(city_df.iloc[-1]["pt_gmc"]), 2)},
            "betabinom_by_cutoff": bb_by_cutoff,
        },
        "within_lt5y_waning": {
            "n_4dose_1p75_to_5y": int(len(u5_d4)),
            "half_life_yr": round(hl_yr, 2),
            "half_life_ci95": [round(hl_lo, 2), round(hl_hi, 2)],
            "r": round(float(r_val), 3),
            "p": float(p_val),
        },
        "age5_protocol_discontinuity": {
            "birth_cohort": "2015Q2-Q3",
            "n_lt5": int(len(g_lo)),
            "n_ge5": int(len(g_hi)),
            "pt_gmc_lt5": round(float(10 ** g_lo["log10_pt"].mean()), 2),
            "pt_gmc_ge5": round(float(10 ** g_hi["log10_pt"].mean()), 2),
            "pt_ratio": round(pt_gmcr_step, 2),
            "pt_gmcr_ci95": [round(pt_gmcr_step_lo, 2), round(pt_gmcr_step_hi, 2)],
            "pt_mw_p": float(p_mw_pt),
            "fha_ratio": round(fha_gmcr_step, 2),
            "fha_gmcr_ci95": [round(fha_gmcr_step_lo, 2), round(fha_gmcr_step_hi, 2)],
            "fha_mw_p": float(p_mw_fha),
            "odd_tenth_pct_lt5": round(float(df[df["age"] < 5.0]["pt_odd_tenth"].mean() * 100.0), 1),
            "odd_tenth_pct_ge5": round(float(ge5["pt_odd_tenth"].mean() * 100.0), 1),
        },
        "model_consistency_audit": {
            "zj2020_obs_ge100_pct": round(obs_pooled_100, 3),
            "model_pred_national_pct": round(pred_nat_pooled, 3),
            "model_pred_prov_offset_pct": round(pred_prov_pooled, 3),
            "model_overprediction_ratio": round(pred_prov_pooled / max(obs_pooled_100, 1e-6), 2),
            "covid_trough_2020_comparison": trough_by_study.to_dict(orient="records"),
        },
    }
    (OUT_DIR / "u08_zj2020_audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[u08] Exported de-identified Zhejiang 2020 audit tables and summary JSON to", OUT_DIR)
    print(json.dumps(summary["model_consistency_audit"], indent=2))


if __name__ == "__main__":
    main()
