#!/usr/bin/env python3
"""
Chapter 4 Multi-Center Disease Burden & Infant Risk Modeling Suite
==================================================================
Replaces single-source transcription of Yiwu/Yongcheng active surveillance tables
with four original, multi-province & cross-national quantitative statistical models:

  Module M-A: Multi-Province & Cross-National Hierarchical Log-Linear Model
              of Age-Specific Incidence vs. Hospitalization Gradients
              (China National 2021-2024 [476,690 cases in 2024], Hainan 2018-2024,
               Chongqing 2013-2024, Hunan 2010-2025, Zhejiang 2.84M <5y cohort,
               Yiwu & Yongcheng active surveillance, Tianjin active surveillance,
               Netherlands 2024, US CDC 2023-2024, Australia, EU PERTINENT).

  Module M-B: China Multi-Province Infant Hospitalization & ICU Risk Decomposition
              (9-Province East/Central/West n=11,611 [Li 2026], 5-Center n=14,874
               [Cai 2025], Hubei n=2,523 [Xu 2025], Yiwu/Yongcheng [Dai 2024/2025]):
              - DerSimonian-Laird / REML random-effects logit meta-analysis by entry tier
              - Vaccine dose-response (0->3 doses) on Hosp, ICU, and conditional ICU|Hosp
              - East-Central-West divergence test (general admission threshold vs ICU invariance)

  Module M-C: Atypical-Symptom Filtering Submodel (Li Jie 2025, n=400 lab-confirmed)
              & East-Central-West Post-Stratified National Tier-3 Hospitalization Model
              (NBS 7th Census / China Health Statistics 11-East / 8-Central / 12-West
               weights: 43.01% / 29.84% / 27.15%, coupled with 9-province regional RR).

  Module M-D: China-International Hospitalization, U-Shaped Conditional Risk,
              Elderly Mortality Tail, and Capture-Recapture Underreporting Synthesis.

Outputs saved to:
  results/multicenter_burden/
  and mirrored summary CSVs to data/tables/
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".bp_serology_root").is_file())
TABLE_DIR = ROOT / "data" / "tables"
WPP_SINGLE_AGE_CSV = (
    ROOT / "data" / "demography_contact" / "china_single_age_source.csv"
)
OUT_DIR = ROOT / "results" / "multicenter_burden"
OUT_DIR.mkdir(parents=True, exist_ok=True)

Z_975 = stats.norm.ppf(0.975)
RNG_SEED = 20261201


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------
def wilson_ci(k: float, n: float, z: float = Z_975) -> Tuple[float, float, float]:
    if n <= 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def garwood_poisson_rate_ci(cases: float, eff_pop: float) -> Tuple[float, float, float]:
    if eff_pop <= 0:
        return (np.nan, np.nan, np.nan)
    rate = cases / eff_pop * 1e5
    lo = 0.0 if cases == 0 else 0.5 * stats.chi2.ppf(0.025, 2.0 * cases) / eff_pop * 1e5
    hi = 0.5 * stats.chi2.ppf(0.975, 2.0 * (cases + 1.0)) / eff_pop * 1e5
    return (rate, lo, hi)


def pr_ci(k1: float, n1: float, k0: float, n0: float) -> Tuple[float, float, float]:
    c = 0.5 if (k1 == 0 or k0 == 0) else 0.0
    p1 = (k1 + c) / (n1 + 2.0 * c)
    p0 = (k0 + c) / (n0 + 2.0 * c)
    pr = p1 / p0
    se = math.sqrt((1.0 - p1) / (k1 + c) + (1.0 - p0) / (k0 + c))
    return (pr, pr * math.exp(-Z_975 * se), pr * math.exp(Z_975 * se))


def cochran_armitage_trend(k: np.ndarray, n: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    x = np.asarray(scores, dtype=float)
    N = np.sum(n)
    pbar = np.sum(k) / N
    xbar = np.sum(n * x) / N
    num = np.sum(k * (x - xbar))
    den = math.sqrt(pbar * (1.0 - pbar) * np.sum(n * (x - xbar) ** 2))
    if den == 0:
        return (0.0, 1.0)
    z = num / den
    p = 2.0 * stats.norm.sf(abs(z))
    return (float(z), float(p))


def dl_random_effects_logit(k: np.ndarray, n: np.ndarray) -> Dict[str, float]:
    """DerSimonian-Laird random-effects meta-analysis on logit proportions."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    # Continuity correction for 0 or n cells
    kc = np.where((k == 0) | (k == n), k + 0.5, k)
    nc = np.where((k == 0) | (k == n), n + 1.0, n)
    yi = np.log(kc / (nc - kc))
    vi = 1.0 / kc + 1.0 / (nc - kc)
    wi = 1.0 / vi
    theta_fe = np.sum(wi * yi) / np.sum(wi)
    Q = float(np.sum(wi * (yi - theta_fe) ** 2))
    df = len(k) - 1
    C = float(np.sum(wi) - np.sum(wi ** 2) / np.sum(wi))
    tau2 = max(0.0, (Q - df) / C) if df > 0 and C > 0 else 0.0
    w_re = 1.0 / (vi + tau2)
    theta_re = float(np.sum(w_re * yi) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    I2 = max(0.0, (Q - df) / Q * 100.0) if Q > 0 and df > 0 else 0.0
    inv_logit = lambda x: 1.0 / (1.0 + math.exp(-x))
    return {
        "k_studies": int(len(k)),
        "total_events": int(np.sum(k)),
        "total_n": int(np.sum(n)),
        "pooled_pct": inv_logit(theta_re) * 100.0,
        "ci_lo_pct": inv_logit(theta_re - Z_975 * se_re) * 100.0,
        "ci_hi_pct": inv_logit(theta_re + Z_975 * se_re) * 100.0,
        "tau2": tau2,
        "I2_pct": I2,
        "Q": Q,
        "df": int(df),
    }


def fit_binomial_glm_logit(X: np.ndarray, k: np.ndarray, n: np.ndarray) -> Dict[str, np.ndarray]:
    """Exact MLE Binomial GLM with logit link via BFGS + analytical Hessian."""
    X = np.asarray(X, dtype=float)
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p_dim = X.shape[1]

    def neg_ll(beta: np.ndarray) -> float:
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        ll = np.sum(k * np.log(np.clip(p, 1e-15, 1.0)) + (n - k) * np.log(np.clip(1.0 - p, 1e-15, 1.0)))
        return -float(ll)

    def grad(beta: np.ndarray) -> np.ndarray:
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        return -X.T @ (k - n * p)

    res = optimize.minimize(neg_ll, np.zeros(p_dim), jac=grad, method="BFGS")
    beta = res.x
    eta = np.clip(X @ beta, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    W = n * p * (1.0 - p)
    H = X.T @ (W[:, None] * X)
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pval = 2.0 * stats.norm.sf(np.abs(z))
    ll_full = -neg_ll(beta)
    return {
        "beta": beta,
        "se": se,
        "z": z,
        "pval": pval,
        "cov": cov,
        "ll": ll_full,
        "p_hat": p,
    }


def load_wpp2024_single_age(year: int) -> np.ndarray:
    wpp = pd.read_csv(WPP_SINGLE_AGE_CSV)
    sub = wpp[(wpp["Time"] == year) & (wpp["Variant"] == "Medium")].copy()
    sub["age"] = pd.to_numeric(sub["AgeGrpStart"], errors="coerce")
    arr = np.zeros(101, dtype=np.float64)
    for _, r in sub.dropna(subset=["age"]).iterrows():
        a = int(r["age"])
        if 0 <= a <= 100:
            arr[a] = float(r["PopTotal"]) * 1000.0
    assert arr.sum() > 0, f"Failed to load WPP 2024 population for {year}"
    return arr


# ---------------------------------------------------------------------------
# Module M-A: Multi-Province & Cross-National Age-Tier Burden Model
# ---------------------------------------------------------------------------
def run_module_ma() -> Dict[str, object]:
    # 1. Canonical shared unified China 2004–2024 26-age dataset (Caliber A, uniform UN WPP 2024 denominators)
    shared_dir = ROOT / "data/surveillance/unified"
    m26_all = pd.read_csv(shared_dir / "china_pertussis_age_year_2004_2024_26groups.csv")
    m26 = m26_all[(m26_all["year"] >= 2010) & (~m26_all["is_unknown_age"])].copy()
    m5 = pd.read_csv(shared_dir / "china_pertussis_age_year_2010_2024_5bands.csv")
    m8 = pd.read_csv(shared_dir / "china_pertussis_age_year_2010_2024_8groups.csv")

    nat_fine_df = m26[m26["year"].between(2021, 2024)].rename(
        columns={"age_group_26": "age_lbl", "rate_wpp_per_100k": "rate_per_100k"}
    )[["year", "age_rank", "age_lbl", "cases", "deaths", "share_pct", "wpp_pop", "rate_per_100k"]].copy()
    nat_5grp_df = m5[m5["year"].between(2021, 2024)].copy()
    nat_8grp_2024_df = m8[m8["year"] == 2024].sort_values("order").rename(
        columns={
            "age_label_cn": "age_group",
            "cases": "cases_2024",
            "share_pct": "share_2024_pct",
            "wpp_pop": "wpp_pop_2024",
            "rate_per_100k": "rate_2024_per_100k",
        }
    )[["age_group", "cases_2024", "share_2024_pct", "wpp_pop_2024", "rate_2024_per_100k"]].copy()

    nat_fine_df.to_csv(OUT_DIR / "ch4_ma_china_national_26age_2021_2024.csv", index=False)
    nat_5grp_df.to_csv(OUT_DIR / "ch4_ma_china_national_5age_2021_2024.csv", index=False)
    nat_8grp_2024_df.to_csv(OUT_DIR / "ch4_ma_china_national_8age_2024.csv", index=False)

    # Calculate 2024 vs 2021 and 2024 vs 2015-2019 mean expansion fold ratios by age band (all UN WPP 2024)
    p5_all = m5.pivot(index="age_band", columns="year", values="rate_per_100k")
    expansion_2024_vs_2021 = {
        band: {
            "rate_2021": float(p5_all.loc[band, 2021]),
            "rate_2024": float(p5_all.loc[band, 2024]),
            "fold_2024_vs_2021": float(p5_all.loc[band, 2024] / p5_all.loc[band, 2021]),
        }
        for band in ["<1岁", "1～4岁", "5～9岁", "10～19岁", "≥20岁"]
    }
    expansion_2024_vs_2015_2019 = {
        band: {
            "rate_2015_2019_mean": float(p5_all.loc[band, 2015:2019].mean()),
            "rate_2024": float(p5_all.loc[band, 2024]),
            "fold_2024_vs_2015_2019": float(p5_all.loc[band, 2024] / p5_all.loc[band, 2015:2019].mean()),
        }
        for band in ["<1岁", "1～4岁", "5～9岁", "10～19岁", "≥20岁"]
    }
    # Parental-age adult peak (30-39y) in 2024 national notifications
    sub24 = nat_fine_df[nat_fine_df["year"] == 2024]
    adult24_total = float(sub24[sub24["age_rank"] >= 13]["cases"].sum())
    adult24_30_39 = float(sub24[sub24["age_rank"].isin([15, 16])]["cases"].sum())
    peak_6y_2024 = int(sub24[sub24["age_rank"] == 7]["cases"].iloc[0])
    peak_6y_2021 = int(nat_fine_df[(nat_fine_df["year"] == 2021) & (nat_fine_df["age_rank"] == 7)]["cases"].iloc[0])

    # 2. Multi-province + International harmonized 5-age-band panel for Hierarchical Log-Linear Model
    # Age bands: 0 = <1y (ref), 1 = 1-4y, 2 = 5-9y, 3 = 10-19y, 4 = >=20y
    # Sources (21 complete 5-band series = 105 cells; strictly separating true pre-pandemic 2010-2019 baseline
    # from 2023-2024 resurgence without contaminating baseline with COVID-era 2020-2022!):
    #   Tier A (Active Community Symptomatic, k=1): Yiwu 2021-2022 (Dai 2024)
    #   Tier B (Population-Based Active Hospitalization, k=4): Yiwu & Yongcheng 2021-2022 (Dai 2025), US CDC 2023 & 2024
    #   Tier C1 (Pre-pandemic Baseline Notification, k=10): China National 2010-2019 (merged PHSDC+NNDRS, WPP 2024)
    #   Tier C2 (Resurgence Notification, k=6): China National 2023-2024, Hainan 2023-2024 (He 2025), US CDC 2023-2024
    dai_hosp = pd.read_csv(TABLE_DIR / "ch7_dai2025_two_city_hospitalization.csv")
    dai_yw = pd.read_csv(TABLE_DIR / "ch7_dai2024_yiwu_active_surveillance.csv")
    hainan = pd.read_csv(TABLE_DIR / "ch4_hainan_pertussis_age_year_2018_2024.csv")

    panel_rows = []
    # (a) China National 2010-2019 (true pre-pandemic baseline) & 2023-2024 (resurgence) from merged Caliber A
    for yr in list(range(2010, 2020)) + [2023, 2024]:
        period = "Resurgence_2023_2024" if yr >= 2023 else "Baseline_2010_2019"
        for b_lbl in ["<1岁", "1～4岁", "5～9岁", "10～19岁", "≥20岁"]:
            r = float(p5_all.loc[b_lbl, yr])
            panel_rows.append({
                "series_id": f"CN_Nat_{yr}",
                "region": "中国全国",
                "country": "China",
                "construct": "Notification",
                "period": period,
                "age_band": b_lbl,
                "rate_per_100k": r,
            })

    # (b) Hainan Province 2019, 2021, 2023, 2024 (Notification; 10-<15 -> 10-19y, 15+ -> >=20y proxy)
    hn_map = {"0-<1": "<1岁", "1-<5": "1～4岁", "5-<10": "5～9岁", "10-<15": "10～19岁", "15+": "≥20岁"}
    for yr in [2019, 2021, 2023, 2024]:
        period = "Resurgence_2023_2024" if yr >= 2023 else "Baseline_2019_2022"
        hsub = hainan[hainan["period_year"] == yr]
        for _, hr in hsub.iterrows():
            r = float(hr["published_rate_per_100k"])
            if r > 0:
                panel_rows.append({
                    "series_id": f"CN_Hainan_{yr}",
                    "region": "中国海南",
                    "country": "China",
                    "construct": "Notification",
                    "period": period,
                    "age_band": hn_map[hr["age_group"]],
                    "rate_per_100k": r,
                })

    # (c) Yiwu Active Community Symptomatic 2021-2022 (Dai 2024) + within-study 95% CI from published 95% CrIs
    yw_pop = dai_hosp[dai_hosp["site"].str.startswith("Yiwu")].set_index("age_group")["resident_population_n"].to_dict()
    yw_broad = dai_yw[dai_yw["age_level"] == "broad"].set_index("age_group")

    def _yw_rate_se(grp_lbl: str) -> Tuple[float, float]:
        r = float(yw_broad.loc[grp_lbl, "incidence_per_100k"])
        lo = float(yw_broad.loc[grp_lbl, "incidence_lower_95CrI"])
        hi = float(yw_broad.loc[grp_lbl, "incidence_upper_95CrI"])
        return r, (hi - lo) / (2.0 * Z_975)

    r_lt1_yw, se_lt1_yw = _yw_rate_se("<1 y")
    r_1y, se_1y = _yw_rate_se("1 y")
    r_23y, se_23y = _yw_rate_se("2–3 y")
    r_45y, se_45y = _yw_rate_se("4–5 y")
    r_619y, se_619y = _yw_rate_se("6–19 y")
    r_2059y, se_2059y = _yw_rate_se("20–59 y")
    r_60p, se_60p = _yw_rate_se("≥60 y")

    w14 = np.array([yw_pop["1 y"], yw_pop["2–3 y"], 0.5 * yw_pop["4–5 y"]], dtype=float)
    w14 /= w14.sum()
    yw_1_4_rate = float(np.dot(w14, [r_1y, r_23y, r_45y]))
    yw_1_4_se = float(math.sqrt(np.sum((w14 * np.array([se_1y, se_23y, se_45y])) ** 2)))

    w59 = np.array([0.5 * yw_pop["4–5 y"], (4.0 / 14.0) * yw_pop["6–19 y"]], dtype=float)
    w59 /= w59.sum()
    yw_5_9_rate = float(np.dot(w59, [r_45y, r_619y]))
    yw_5_9_se = float(math.sqrt(np.sum((w59 * np.array([se_45y, se_619y])) ** 2)))

    w20p = np.array([yw_pop["20–59 y"], yw_pop["60 y+"]], dtype=float)
    w20p /= w20p.sum()
    yw_20p_rate = float(np.dot(w20p, [r_2059y, r_60p]))
    yw_20p_se = float(math.sqrt(np.sum((w20p * np.array([se_2059y, se_60p])) ** 2)))

    yw_within_ci = {}
    for b_lbl, r_b, se_b in [
        ("<1岁", r_lt1_yw, se_lt1_yw),
        ("1～4岁", yw_1_4_rate, yw_1_4_se),
        ("5～9岁", yw_5_9_rate, yw_5_9_se),
        ("10～19岁", r_619y, se_619y),
        ("≥20岁", yw_20p_rate, yw_20p_se),
    ]:
        if b_lbl == "<1岁":
            yw_within_ci[b_lbl] = (np.nan, np.nan)
        else:
            rr_b = r_b / r_lt1_yw
            se_log_rr = math.sqrt((se_b / r_b) ** 2 + (se_lt1_yw / r_lt1_yw) ** 2)
            yw_within_ci[b_lbl] = (rr_b * math.exp(-Z_975 * se_log_rr), rr_b * math.exp(Z_975 * se_log_rr))

    for b_lbl, r in [
        ("<1岁", r_lt1_yw),
        ("1～4岁", yw_1_4_rate),
        ("5～9岁", yw_5_9_rate),
        ("10～19岁", r_619y),
        ("≥20岁", yw_20p_rate),
    ]:
        panel_rows.append({
            "series_id": "CN_Yiwu_ActiveSym_2021_22",
            "region": "浙江义乌（主动社区）",
            "country": "China",
            "construct": "Active_Symptomatic",
            "period": "Baseline_2019_2022",
            "age_band": b_lbl,
            "rate_per_100k": r,
        })

    # (d) Yiwu & Yongcheng Population-Based Active Hospitalization 2021-2022 (Dai 2025)
    for city, site_prefix, cn_lbl in [
        ("Yiwu", "Yiwu", "浙江义乌（主动住院）"),
        ("Yongcheng", "Yongcheng", "河南永城（主动住院）"),
    ]:
        csub = dai_hosp[dai_hosp["site"].str.startswith(site_prefix)].set_index("age_group")
        eff = (csub["resident_population_n"] * csub["coverage_percent"] / 100.0).to_dict()
        cas = csub["confirmed_cases_n"].to_dict()
        r_lt1 = cas["<1 y"] / eff["<1 y"] * 1e5
        r_1_4 = (cas["1 y"] + cas["2–3 y"] + 0.5 * cas["4–5 y"]) / (eff["1 y"] + eff["2–3 y"] + 0.5 * eff["4–5 y"]) * 1e5
        r_5_9 = (0.5 * cas["4–5 y"] + (4.0 / 14.0) * cas["6–19 y"]) / (0.5 * eff["4–5 y"] + (4.0 / 14.0) * eff["6–19 y"]) * 1e5
        r_10_19 = ((10.0 / 14.0) * cas["6–19 y"]) / ((10.0 / 14.0) * eff["6–19 y"]) * 1e5
        r_20p = (cas["20–59 y"] + cas["60 y+"]) / (eff["20–59 y"] + eff["60 y+"]) * 1e5
        for b_lbl, r in [("<1岁", r_lt1), ("1～4岁", r_1_4), ("5～9岁", r_5_9), ("10～19岁", r_10_19), ("≥20岁", r_20p)]:
            panel_rows.append({
                "series_id": f"CN_{city}_ActiveHosp_2021_22",
                "region": cn_lbl,
                "country": "China",
                "construct": "Hospitalization",
                "period": "Baseline_2019_2022",
                "age_band": b_lbl,
                "rate_per_100k": r,
            })

    # (e) US CDC 2023 Final & 2024 Provisional (Notification & Population Hospitalization = Inc * Hosp%)
    # Exact CDC tables: <6m, 6-11m -> average <1y; 1-6y -> 1-4y proxy; 7-10y -> 5-9y proxy; 11-19y -> 10-19y; 20+ -> >=20y
    us_data = {
        2023: [
            ("<1岁", (24.6 + 21.7) / 2.0, (24.6 * 0.240 + 21.7 * 0.073) / 2.0),
            ("1～4岁", 9.2, 9.2 * 0.036),
            ("5～9岁", 4.5, 4.5 * 0.013),
            ("10～19岁", 3.8, 3.8 * 0.012),
            ("≥20岁", 0.8, 0.8 * 0.106),
        ],
        2024: [
            ("<1岁", (85.4 + 62.4) / 2.0, (85.4 * 0.334 + 62.4 * 0.112) / 2.0),
            ("1～4岁", 28.7, 28.7 * 0.035),
            ("5～9岁", 30.7, 30.7 * 0.014),
            ("10～19岁", 39.5, 39.5 * 0.011),
            ("≥20岁", 2.4, 2.4 * 0.103),
        ],
    }
    for yr, rows in us_data.items():
        for b_lbl, r_not, r_hosp in rows:
            panel_rows.append({
                "series_id": f"US_CDC_Notif_{yr}",
                "region": f"美国CDC（{yr}报告）",
                "country": "USA",
                "construct": "Notification",
                "period": "Resurgence_2023_2024",
                "age_band": b_lbl,
                "rate_per_100k": r_not,
            })
            panel_rows.append({
                "series_id": f"US_CDC_Hosp_{yr}",
                "region": f"美国CDC（{yr}住院）",
                "country": "USA",
                "construct": "Hospitalization",
                "period": "Resurgence_2023_2024",
                "age_band": b_lbl,
                "rate_per_100k": r_hosp,
            })

    # (f) Netherlands 2024 (van Roon 2026: 0-5m 573/304, 6-11m 446/92 -> <1y 509.5/198.0; 10-19y 202 notif; >=60y 64 notif)
    # Add Netherlands <1y and 10-19y for international reference
    panel_rows.append({
        "series_id": "NL_2024_Notif", "region": "荷兰全国（2024报告）", "country": "Netherlands",
        "construct": "Notification", "period": "Resurgence_2023_2024", "age_band": "<1岁", "rate_per_100k": 509.5
    })
    panel_rows.append({
        "series_id": "NL_2024_Notif", "region": "荷兰全国（2024报告）", "country": "Netherlands",
        "construct": "Notification", "period": "Resurgence_2023_2024", "age_band": "10～19岁", "rate_per_100k": 202.0
    })
    panel_rows.append({
        "series_id": "NL_2024_Hosp", "region": "荷兰全国（2024住院）", "country": "Netherlands",
        "construct": "Hospitalization", "period": "Resurgence_2023_2024", "age_band": "<1岁", "rate_per_100k": 198.0
    })

    panel_df = pd.DataFrame(panel_rows)
    # Compute within-series relative rate normalized to <1y = 1.00
    lt1_map = panel_df[panel_df["age_band"] == "<1岁"].set_index("series_id")["rate_per_100k"].to_dict()
    panel_df["rr_vs_lt1"] = panel_df["rate_per_100k"] / panel_df["series_id"].map(lt1_map)
    panel_df["log_rr_vs_lt1"] = np.log(panel_df["rr_vs_lt1"])
    panel_df.to_csv(OUT_DIR / "ch4_ma_multitier_age_panel.csv", index=False)

    # Fit Hierarchical / Fixed-Series-Intercept Log-Linear Model comparing Construct × Age
    # Restrict to complete 5-band series (13 complete series: 8 China Notification, 1 China Active Sym,
    # 2 China Active Hosp, 2 US Notification, 2 US Hosp -> 15 complete series, 75 observations)
    comp_ids = panel_df.groupby("series_id")["age_band"].nunique()
    comp_ids = comp_ids[comp_ids == 5].index.tolist()
    mod_df = panel_df[panel_df["series_id"].isin(comp_ids)].copy()
    mod_df["y"] = np.log(mod_df["rate_per_100k"])

    # Collapse construct into 3 epidemiological surveillance tiers:
    #   1) Hospitalization (Yiwu, Yongcheng, US 2023, US 2024)
    #   2) Notification_Baseline (China 2021-22, Hainan 2019/2021)
    #   3) Notification_Resurgence_or_Active (China 2023-24, Hainan 2023-24, US 2023-24, Yiwu Active)
    def map_tier(row):
        if row["construct"] == "Hospitalization":
            return "Population_Hospitalization"
        if row["construct"] == "Active_Symptomatic":
            return "Active_Symptomatic"
        if row["period"] == "Resurgence_2023_2024":
            return "Notification_Resurgence"
        return "Notification_Baseline"

    mod_df["tier_group"] = mod_df.apply(map_tier, axis=1)

    # Map each series to its unique surveillance system (eliminating repeated-year inflation in clustered/collapsed checks)
    def map_system(sid: str) -> str:
        if sid.startswith("CN_Nat_201"):
            return "CN_National_Baseline"
        if sid.startswith("CN_Nat_202"):
            return "CN_National_Resurgence"
        if sid.startswith("CN_Hainan_202"):
            return "CN_Hainan_Resurgence"
        if sid.startswith("US_CDC_Notif_"):
            return "US_CDC_Notif"
        if sid.startswith("US_CDC_Hosp_"):
            return "US_CDC_Hosp"
        if sid.startswith("CN_Yiwu_ActiveHosp"):
            return "CN_Yiwu_Hosp"
        if sid.startswith("CN_Yongcheng_ActiveHosp"):
            return "CN_Yongcheng_Hosp"
        if sid.startswith("CN_Yiwu_ActiveSym"):
            return "CN_Yiwu_ActiveSym"
        return sid

    mod_df["system_id"] = mod_df["series_id"].map(map_system)

    # Map each series/curve to its underlying common surveillance source (G = 5 sources):
    # merges CN_Nat baseline+resurgence, US_CDC notif+hosp, and Yiwu active+hosp
    def map_common_source(sid: str) -> str:
        if sid.startswith("CN_Nat_") or sid.startswith("CN_National_"):
            return "CN_Nat"
        if sid.startswith("CN_Hainan_"):
            return "CN_Hainan"
        if sid.startswith("US_CDC_"):
            return "US_CDC"
        if sid.startswith("CN_Yiwu_"):
            return "Yiwu"
        if sid.startswith("CN_Yongcheng_"):
            return "Yongcheng"
        return sid

    mod_df["common_source"] = mod_df["series_id"].map(map_common_source)
    age_mid_map = {"<1岁": 0.5, "1～4岁": 3.0, "5～9岁": 7.5, "10～19岁": 15.0, "≥20岁": 45.0}
    mod_df["log1p_age"] = np.log1p(mod_df["age_band"].map(age_mid_map).to_numpy(dtype=float))

    # Helper to compute OLS + CR1 cluster-robust covariance (clustered by system_id)
    def ols_with_cr1(X: np.ndarray, y_vec: np.ndarray, clusters: np.ndarray) -> Dict[str, object]:
        n, p = X.shape
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta = XtX_inv @ (X.T @ y_vec)
        resid = y_vec - X @ beta
        rss = float(np.sum(resid ** 2))
        df_res = n - p
        s2 = rss / max(df_res, 1)
        cov_ols = s2 * XtX_inv
        uniq_c = np.unique(clusters)
        G = len(uniq_c)
        meat = np.zeros((p, p), dtype=float)
        for c in uniq_c:
            idx = clusters == c
            sc = X[idx].T @ resid[idx]
            meat += np.outer(sc, sc)
        # CR1 finite-sample adjustment: G/(G-1) * (n-1)/(n-p)
        adj = (G / max(G - 1, 1)) * ((n - 1) / max(df_res, 1))
        cov_cr1 = adj * (XtX_inv @ meat @ XtX_inv)
        return {"beta": beta, "rss": rss, "df_res": df_res, "cov_ols": cov_ols, "cov_cr1": cov_cr1, "G": G}

    def contrast_test(fit: Dict[str, object], c_vec: np.ndarray) -> Dict[str, float]:
        est = float(c_vec @ fit["beta"])
        se_ols = math.sqrt(max(float(c_vec @ fit["cov_ols"] @ c_vec), 1e-18))
        t_ols = est / se_ols
        p_ols = float(2.0 * stats.t.sf(abs(t_ols), fit["df_res"]))
        se_cr1 = math.sqrt(max(float(c_vec @ fit["cov_cr1"] @ c_vec), 1e-18))
        t_cr1 = est / se_cr1
        p_cr1 = float(2.0 * stats.t.sf(abs(t_cr1), max(fit["G"] - 1, 1)))
        return {
            "log_diff": est,
            "rr_ratio": math.exp(est),
            "se_ols": se_ols,
            "t_ols": t_ols,
            "p_ols": p_ols,
            "se_cr1": se_cr1,
            "t_cr1": t_cr1,
            "p_cr1": p_cr1,
            "ci95_ols_lo": math.exp(est - stats.t.ppf(0.975, fit["df_res"]) * se_ols),
            "ci95_ols_hi": math.exp(est + stats.t.ppf(0.975, fit["df_res"]) * se_ols),
            "ci95_cr1_lo": math.exp(est - stats.t.ppf(0.975, max(fit["G"] - 1, 1)) * se_cr1),
            "ci95_cr1_hi": math.exp(est + stats.t.ppf(0.975, max(fit["G"] - 1, 1)) * se_cr1),
        }

    # OLS with series fixed effects (exact within-series estimator eliminating all site-level baseline shifts!)
    # Compare Null model (Series FE + Age FE) vs Full model (Series FE + Age FE + Tier × Age interaction)
    series_dummies = pd.get_dummies(mod_df["series_id"], drop_first=True, dtype=float)
    age_levels = ["1～4岁", "5～9岁", "10～19岁", "≥20岁"]
    age_dummies = pd.DataFrame(
        {f"age_{a}": (mod_df["age_band"] == a).astype(float) for a in age_levels},
        index=mod_df.index,
    )
    X_null = np.column_stack([np.ones(len(mod_df)), series_dummies.to_numpy(), age_dummies.to_numpy()])
    # Interaction: is_hosp * age_a, is_resurg * age_a, is_active * age_a (baseline = Notification_Baseline)
    is_hosp = (mod_df["construct"] == "Hospitalization").astype(float).to_numpy()
    is_resurg = (mod_df["tier_group"] == "Notification_Resurgence").astype(float).to_numpy()
    is_active = (mod_df["tier_group"] == "Active_Symptomatic").astype(float).to_numpy()

    inter_cols = []
    inter_names = []
    for a in age_levels:
        av = (mod_df["age_band"] == a).astype(float).to_numpy()
        inter_cols.append(is_hosp * av)
        inter_names.append(f"Hosp_x_{a}")
        inter_cols.append(is_resurg * av)
        inter_names.append(f"Resurg_x_{a}")
        inter_cols.append(is_active * av)
        inter_names.append(f"Active_x_{a}")
    X_full = np.column_stack([X_null] + inter_cols)
    full_col_names = ["intercept"] + list(series_dummies.columns) + list(age_dummies.columns) + inter_names

    y = mod_df["y"].to_numpy()
    sys_clusters = mod_df["system_id"].to_numpy()
    src_clusters = mod_df["common_source"].to_numpy()
    fit_null = ols_with_cr1(X_null, y, sys_clusters)
    fit_full = ols_with_cr1(X_full, y, sys_clusters)
    fit_full_src5 = ols_with_cr1(X_full, y, src_clusters)
    rss_null = fit_null["rss"]
    rss_full = fit_full["rss"]

    # Full 12-df Tier x Age test
    n_obs = len(y)
    df_null = fit_null["df_res"]
    df_full = fit_full["df_res"]
    df_diff = df_null - df_full
    f_stat = ((rss_null - rss_full) / df_diff) / (rss_full / df_full)
    p_f = float(stats.f.sf(f_stat, df_diff, df_full))
    lrt_chi2 = n_obs * math.log(rss_null / rss_full)
    p_lrt = float(stats.chi2.sf(lrt_chi2, df_diff))

    # Focused 4-df test: Population Hospitalization vs All Non-Hospitalization (Symptomatic/Notification) x Age
    inter_hosp_only = [is_hosp * (mod_df["age_band"] == a).astype(float).to_numpy() for a in age_levels]
    X_hosp_inter = np.column_stack([X_null] + inter_hosp_only)
    fit_hi = ols_with_cr1(X_hosp_inter, y, sys_clusters)
    fit_hi_src5 = ols_with_cr1(X_hosp_inter, y, src_clusters)
    rss_hi = fit_hi["rss"]
    df_hi = fit_hi["df_res"]
    f_hosp_age = ((rss_null - rss_hi) / 4.0) / (rss_hi / df_hi)
    p_f_hosp_age = float(stats.f.sf(f_hosp_age, 4, df_hi))
    lrt_hosp_age = n_obs * math.log(rss_null / rss_hi)
    p_lrt_hosp_age = float(stats.chi2.sf(lrt_hosp_age, 4))

    # Pre-specified directional contrasts in full 21-series model (OLS + system-clustered CR1)
    idx_map = {nm: i for i, nm in enumerate(full_col_names)}

    def _mk_c(pos_nm: str, neg_nm: str | None = None) -> np.ndarray:
        cv = np.zeros(len(full_col_names), dtype=float)
        cv[idx_map[pos_nm]] = 1.0
        if neg_nm is not None:
            cv[idx_map[neg_nm]] = -1.0
        return cv

    # Direct pre-specified contrasts: Hospitalization vs Resurgence Notification at 5-9y and 10-19y
    c_hosp_vs_res_5_9 = contrast_test(fit_full, _mk_c("Hosp_x_5～9岁", "Resurg_x_5～9岁"))
    c_hosp_vs_res_10_19 = contrast_test(fit_full, _mk_c("Hosp_x_10～19岁", "Resurg_x_10～19岁"))
    c_hosp_vs_res_1_4 = contrast_test(fit_full, _mk_c("Hosp_x_1～4岁", "Resurg_x_1～4岁"))
    # Hospitalization vs All Non-Hospitalization (from focused model) at 5-9y & 10-19y
    hi_col_names = ["intercept"] + list(series_dummies.columns) + list(age_dummies.columns) + [f"Hosp_x_{a}" for a in age_levels]
    hi_idx = {nm: i for i, nm in enumerate(hi_col_names)}
    cv_hi_5_9 = np.zeros(len(hi_col_names)); cv_hi_5_9[hi_idx["Hosp_x_5～9岁"]] = 1.0
    cv_hi_10_19 = np.zeros(len(hi_col_names)); cv_hi_10_19[hi_idx["Hosp_x_10～19岁"]] = 1.0
    c_hosp_vs_allnon_5_9 = contrast_test(fit_hi, cv_hi_5_9)
    c_hosp_vs_allnon_10_19 = contrast_test(fit_hi, cv_hi_10_19)

    # 5-common-source CR1 contrasts in full 21-series model (G = 5 sources)
    c_hosp_vs_res_5_9_src5 = contrast_test(fit_full_src5, _mk_c("Hosp_x_5～9岁", "Resurg_x_5～9岁"))
    c_hosp_vs_res_10_19_src5 = contrast_test(fit_full_src5, _mk_c("Hosp_x_10～19岁", "Resurg_x_10～19岁"))
    c_hosp_vs_res_1_4_src5 = contrast_test(fit_full_src5, _mk_c("Hosp_x_1～4岁", "Resurg_x_1～4岁"))
    c_hosp_vs_allnon_5_9_src5 = contrast_test(fit_hi_src5, cv_hi_5_9)
    c_hosp_vs_allnon_10_19_src5 = contrast_test(fit_hi_src5, cv_hi_10_19)

    # Pre-specified linear log-age slope interaction (childhood/adolescent <1y..10-19y AND full 5 bands)
    # Using continuous x = log1p(age_mid): negative slope difference means Hospitalization declines FASTER with age!
    def run_slope_interaction(df_sub: pd.DataFrame, subset_label: str, cluster_col: str = "system_id") -> Dict[str, object]:
        sd = pd.get_dummies(df_sub["series_id"], drop_first=True, dtype=float)
        xa = df_sub["log1p_age"].to_numpy()
        ih = (df_sub["tier_group"] == "Population_Hospitalization").astype(float).to_numpy()
        ir = (df_sub["tier_group"] == "Notification_Resurgence").astype(float).to_numpy()
        ia = (df_sub["tier_group"] == "Active_Symptomatic").astype(float).to_numpy()
        X_sl = np.column_stack([np.ones(len(df_sub)), sd.to_numpy(), xa, ih * xa, ir * xa, ia * xa])
        names_sl = ["intercept"] + list(sd.columns) + ["log1p_age", "Hosp_slope", "Resurg_slope", "Active_slope"]
        fit_sl = ols_with_cr1(X_sl, df_sub["y"].to_numpy(), df_sub[cluster_col].to_numpy())
        im = {nm: i for i, nm in enumerate(names_sl)}
        # Hosp vs Resurg slope diff
        cv_hr = np.zeros(len(names_sl)); cv_hr[im["Hosp_slope"]] = 1.0; cv_hr[im["Resurg_slope"]] = -1.0
        # Hosp vs Active slope diff
        cv_ha = np.zeros(len(names_sl)); cv_ha[im["Hosp_slope"]] = 1.0; cv_ha[im["Active_slope"]] = -1.0
        # Hosp vs Baseline slope diff
        cv_hb = np.zeros(len(names_sl)); cv_hb[im["Hosp_slope"]] = 1.0
        return {
            "subset": subset_label,
            "n_clusters": int(fit_sl["G"]),
            "hosp_vs_resurg_slope": contrast_test(fit_sl, cv_hr),
            "hosp_vs_active_slope": contrast_test(fit_sl, cv_ha),
            "hosp_vs_baseline_slope": contrast_test(fit_sl, cv_hb),
        }

    slope_child_adol_21 = run_slope_interaction(mod_df[mod_df["age_band"] != "≥20岁"].copy(), "21series_lt1_to_19y")
    slope_all5_21 = run_slope_interaction(mod_df.copy(), "21series_all_5bands")
    slope_child_adol_21_src5 = run_slope_interaction(
        mod_df[mod_df["age_band"] != "≥20岁"].copy(), "21series_lt1_to_19y_5sources", cluster_col="common_source"
    )
    slope_all5_21_src5 = run_slope_interaction(
        mod_df.copy(), "21series_all_5bands_5sources", cluster_col="common_source"
    )

    # Collapsed-to-source-by-tier curve sensitivity (M = 8 source-by-tier curves, 40 cells, belonging to 5 common sources)
    # Eliminates repeated-year pseudo-replication (China 2010-2019: 10->1; China/Hainan/US 2023-24: 2->1)
    sys_df = (
        mod_df.groupby(["system_id", "tier_group", "construct", "age_band", "log1p_age"], as_index=False)["log_rr_vs_lt1"]
        .mean()
        .rename(columns={"log_rr_vs_lt1": "y"})
    )
    sys_df["common_source"] = sys_df["system_id"].map(map_common_source)
    sys_dummies = pd.get_dummies(sys_df["system_id"], drop_first=True, dtype=float)
    sys_age_dum = pd.DataFrame(
        {f"age_{a}": (sys_df["age_band"] == a).astype(float) for a in age_levels},
        index=sys_df.index,
    )
    Xs_null = np.column_stack([np.ones(len(sys_df)), sys_dummies.to_numpy(), sys_age_dum.to_numpy()])
    s_hosp = (sys_df["tier_group"] == "Population_Hospitalization").astype(float).to_numpy()
    s_resurg = (sys_df["tier_group"] == "Notification_Resurgence").astype(float).to_numpy()
    s_active = (sys_df["tier_group"] == "Active_Symptomatic").astype(float).to_numpy()
    s_inter_cols, s_inter_names = [], []
    for a in age_levels:
        av = (sys_df["age_band"] == a).astype(float).to_numpy()
        s_inter_cols.extend([s_hosp * av, s_resurg * av, s_active * av])
        s_inter_names.extend([f"Hosp_x_{a}", f"Resurg_x_{a}", f"Active_x_{a}"])
    Xs_full = np.column_stack([Xs_null] + s_inter_cols)
    s_full_names = ["intercept"] + list(sys_dummies.columns) + list(sys_age_dum.columns) + s_inter_names
    ys = sys_df["y"].to_numpy()
    sys_src_clusters = sys_df["common_source"].to_numpy()
    fit_s_null = ols_with_cr1(Xs_null, ys, sys_df["system_id"].to_numpy())
    fit_s_full = ols_with_cr1(Xs_full, ys, sys_df["system_id"].to_numpy())
    fit_s_full_src5 = ols_with_cr1(Xs_full, ys, sys_src_clusters)
    n_sys_obs = len(ys)
    df_s_diff = fit_s_null["df_res"] - fit_s_full["df_res"]
    f_sys_full = ((fit_s_null["rss"] - fit_s_full["rss"]) / df_s_diff) / (fit_s_full["rss"] / fit_s_full["df_res"])
    p_f_sys_full = float(stats.f.sf(f_sys_full, df_s_diff, fit_s_full["df_res"]))
    lrt_sys_full = n_sys_obs * math.log(fit_s_null["rss"] / fit_s_full["rss"])
    p_lrt_sys_full = float(stats.chi2.sf(lrt_sys_full, df_s_diff))

    # Collapsed 4-df Hosp vs All Non-Hosp x Age
    Xs_hi = np.column_stack([Xs_null] + [s_hosp * (sys_df["age_band"] == a).astype(float).to_numpy() for a in age_levels])
    fit_s_hi = ols_with_cr1(Xs_hi, ys, sys_df["system_id"].to_numpy())
    fit_s_hi_src5 = ols_with_cr1(Xs_hi, ys, sys_src_clusters)
    f_sys_hi = ((fit_s_null["rss"] - fit_s_hi["rss"]) / 4.0) / (fit_s_hi["rss"] / fit_s_hi["df_res"])
    p_f_sys_hi = float(stats.f.sf(f_sys_hi, 4, fit_s_hi["df_res"]))
    lrt_sys_hi = n_sys_obs * math.log(fit_s_null["rss"] / fit_s_hi["rss"])
    p_lrt_sys_hi = float(stats.chi2.sf(lrt_sys_hi, 4))

    # Collapsed pre-specified contrasts: Hosp vs Resurg at 5-9y, Hosp vs All Non-Hosp at 5-9y, and linear slope
    s_idx = {nm: i for i, nm in enumerate(s_full_names)}
    cv_s_hr59 = np.zeros(len(s_full_names)); cv_s_hr59[s_idx["Hosp_x_5～9岁"]] = 1.0; cv_s_hr59[s_idx["Resurg_x_5～9岁"]] = -1.0
    cv_s_hr1019 = np.zeros(len(s_full_names)); cv_s_hr1019[s_idx["Hosp_x_10～19岁"]] = 1.0; cv_s_hr1019[s_idx["Resurg_x_10～19岁"]] = -1.0
    c_sys_hosp_vs_res_5_9 = contrast_test(fit_s_full, cv_s_hr59)
    c_sys_hosp_vs_res_10_19 = contrast_test(fit_s_full, cv_s_hr1019)
    c_sys_hosp_vs_res_5_9_src5 = contrast_test(fit_s_full_src5, cv_s_hr59)
    c_sys_hosp_vs_res_10_19_src5 = contrast_test(fit_s_full_src5, cv_s_hr1019)

    s_hi_names = ["intercept"] + list(sys_dummies.columns) + list(sys_age_dum.columns) + [f"Hosp_x_{a}" for a in age_levels]
    s_hi_idx = {nm: i for i, nm in enumerate(s_hi_names)}
    cv_s_all59 = np.zeros(len(s_hi_names)); cv_s_all59[s_hi_idx["Hosp_x_5～9岁"]] = 1.0
    c_sys_hosp_vs_allnon_5_9 = contrast_test(fit_s_hi, cv_s_all59)
    c_sys_hosp_vs_allnon_5_9_src5 = contrast_test(fit_s_hi_src5, cv_s_all59)

    # Collapsed linear log-age slope interaction (childhood/adolescent <1y..10-19y)
    sys_sub_ca = sys_df[sys_df["age_band"] != "≥20岁"].copy()
    sys_sub_ca["series_id"] = sys_sub_ca["system_id"]
    slope_child_adol_8sys = run_slope_interaction(sys_sub_ca, "8systems_lt1_to_19y")
    slope_child_adol_8sys_src5 = run_slope_interaction(sys_sub_ca, "8curves_lt1_to_19y_5sources", cluster_col="common_source")
    sys_all5_tmp = sys_df.copy()
    sys_all5_tmp["series_id"] = sys_all5_tmp["system_id"]
    slope_all5_8sys = run_slope_interaction(sys_all5_tmp, "8systems_all_5bands")
    slope_all5_8sys_src5 = run_slope_interaction(sys_all5_tmp, "8curves_all_5bands_5sources", cluster_col="common_source")

    # Export clean inference sensitivity CSV
    inf_sens_rows = [
        {"model": "Primary_21series_105cells", "test": "Full_Tier_x_Age_12df", "stat_name": "F(12,68)", "stat": f_stat, "p_ols": p_f, "p_cr1": np.nan, "rr_ratio": np.nan, "note": "Includes 10 repeated annual curves of CN National Baseline"},
        {"model": "Primary_21series_105cells", "test": "Hosp_vs_AllNonHosp_x_Age_4df", "stat_name": "F(4,76)", "stat": f_hosp_age, "p_ols": p_f_hosp_age, "p_cr1": np.nan, "rr_ratio": np.nan, "note": "Omnibus curve-shape difference pooling Baseline + Resurgence + Active"},
        {"model": "Primary_21series_105cells", "test": "Contrast_5_9y_Hosp_vs_ResurgNotif", "stat_name": "t", "stat": c_hosp_vs_res_5_9["t_ols"], "p_ols": c_hosp_vs_res_5_9["p_ols"], "p_cr1": c_hosp_vs_res_5_9["p_cr1"], "rr_ratio": c_hosp_vs_res_5_9["rr_ratio"], "note": "Pre-specified directional contrast at 5-9y (CR1 G=8 systems)"},
        {"model": "Primary_21series_105cells", "test": "Contrast_10_19y_Hosp_vs_ResurgNotif", "stat_name": "t", "stat": c_hosp_vs_res_10_19["t_ols"], "p_ols": c_hosp_vs_res_10_19["p_ols"], "p_cr1": c_hosp_vs_res_10_19["p_cr1"], "rr_ratio": c_hosp_vs_res_10_19["rr_ratio"], "note": "Pre-specified directional contrast at 10-19y (CR1 G=8 systems)"},
        {"model": "Primary_21series_105cells", "test": "Contrast_5_9y_Hosp_vs_AllNonHosp", "stat_name": "t", "stat": c_hosp_vs_allnon_5_9["t_ols"], "p_ols": c_hosp_vs_allnon_5_9["p_ols"], "p_cr1": c_hosp_vs_allnon_5_9["p_cr1"], "rr_ratio": c_hosp_vs_allnon_5_9["rr_ratio"], "note": "Pooled non-hosp diluted by 10 China 2010-2019 baseline years"},
        {"model": "Primary_21series_105cells", "test": "Slope_lt1_to_19y_Hosp_vs_ResurgNotif", "stat_name": "t", "stat": slope_child_adol_21["hosp_vs_resurg_slope"]["t_ols"], "p_ols": slope_child_adol_21["hosp_vs_resurg_slope"]["p_ols"], "p_cr1": slope_child_adol_21["hosp_vs_resurg_slope"]["p_cr1"], "rr_ratio": slope_child_adol_21["hosp_vs_resurg_slope"]["log_diff"], "note": "Linear log1p(age) slope difference (negative = Hosp declines faster)"},
        {"model": "Primary_21series_105cells", "test": "Slope_lt1_to_19y_Hosp_vs_ActiveSym", "stat_name": "t", "stat": slope_child_adol_21["hosp_vs_active_slope"]["t_ols"], "p_ols": slope_child_adol_21["hosp_vs_active_slope"]["p_ols"], "p_cr1": slope_child_adol_21["hosp_vs_active_slope"]["p_cr1"], "rr_ratio": slope_child_adol_21["hosp_vs_active_slope"]["log_diff"], "note": "Linear log1p(age) slope difference vs Yiwu active surveillance"},
        {"model": "Collapsed_8systems_40cells", "test": "Full_Tier_x_Age_12df", "stat_name": "F(12,16)", "stat": f_sys_full, "p_ols": p_f_sys_full, "p_cr1": np.nan, "rr_ratio": np.nan, "note": "1 mean curve per unique surveillance system (eliminates repeated-year weighting)"},
        {"model": "Collapsed_8systems_40cells", "test": "Hosp_vs_AllNonHosp_x_Age_4df", "stat_name": "F(4,24)", "stat": f_sys_hi, "p_ols": p_f_sys_hi, "p_cr1": np.nan, "rr_ratio": np.nan, "note": "Collapsed 8-system omnibus Hosp vs Non-Hosp test"},
        {"model": "Collapsed_8systems_40cells", "test": "Contrast_5_9y_Hosp_vs_ResurgNotif", "stat_name": "t", "stat": c_sys_hosp_vs_res_5_9["t_ols"], "p_ols": c_sys_hosp_vs_res_5_9["p_ols"], "p_cr1": c_sys_hosp_vs_res_5_9["p_cr1"], "rr_ratio": c_sys_hosp_vs_res_5_9["rr_ratio"], "note": "Collapsed 8-system 5-9y contrast (3 Hosp systems vs 3 Resurg systems)"},
        {"model": "Collapsed_8systems_40cells", "test": "Contrast_10_19y_Hosp_vs_ResurgNotif", "stat_name": "t", "stat": c_sys_hosp_vs_res_10_19["t_ols"], "p_ols": c_sys_hosp_vs_res_10_19["p_ols"], "p_cr1": c_sys_hosp_vs_res_10_19["p_cr1"], "rr_ratio": c_sys_hosp_vs_res_10_19["rr_ratio"], "note": "Collapsed 8-system 10-19y contrast"},
        {"model": "Collapsed_8systems_40cells", "test": "Contrast_5_9y_Hosp_vs_AllNonHosp", "stat_name": "t", "stat": c_sys_hosp_vs_allnon_5_9["t_ols"], "p_ols": c_sys_hosp_vs_allnon_5_9["p_ols"], "p_cr1": c_sys_hosp_vs_allnon_5_9["p_cr1"], "rr_ratio": c_sys_hosp_vs_allnon_5_9["rr_ratio"], "note": "Collapsed 8-system 5-9y Hosp vs All Non-Hosp (weight 1 each)"},
        {"model": "Collapsed_8systems_40cells", "test": "Slope_lt1_to_19y_Hosp_vs_ResurgNotif", "stat_name": "t", "stat": slope_child_adol_8sys["hosp_vs_resurg_slope"]["t_ols"], "p_ols": slope_child_adol_8sys["hosp_vs_resurg_slope"]["p_ols"], "p_cr1": slope_child_adol_8sys["hosp_vs_resurg_slope"]["p_cr1"], "rr_ratio": slope_child_adol_8sys["hosp_vs_resurg_slope"]["log_diff"], "note": "Collapsed 8-system childhood-adolescent log1p(age) slope difference"},
        {"model": "Collapsed_8systems_40cells", "test": "Slope_lt1_to_19y_Hosp_vs_ActiveSym", "stat_name": "t", "stat": slope_child_adol_8sys["hosp_vs_active_slope"]["t_ols"], "p_ols": slope_child_adol_8sys["hosp_vs_active_slope"]["p_ols"], "p_cr1": slope_child_adol_8sys["hosp_vs_active_slope"]["p_cr1"], "rr_ratio": slope_child_adol_8sys["hosp_vs_active_slope"]["log_diff"], "note": "Collapsed 8-system childhood-adolescent slope vs Yiwu active"},
        {"model": "Primary_21series_105cells_CR1_5sources", "test": "Contrast_5_9y_Hosp_vs_ResurgNotif", "stat_name": "t_cr1", "stat": c_hosp_vs_res_5_9_src5["t_cr1"], "p_ols": c_hosp_vs_res_5_9_src5["p_ols"], "p_cr1": c_hosp_vs_res_5_9_src5["p_cr1"], "rr_ratio": c_hosp_vs_res_5_9_src5["rr_ratio"], "note": "21 series clustered by 5 common sources (CN_Nat, CN_Hainan, US_CDC, Yiwu, Yongcheng)"},
        {"model": "Primary_21series_105cells_CR1_5sources", "test": "Slope_lt1_to_19y_Hosp_vs_ResurgNotif", "stat_name": "t_cr1", "stat": slope_child_adol_21_src5["hosp_vs_resurg_slope"]["t_cr1"], "p_ols": slope_child_adol_21_src5["hosp_vs_resurg_slope"]["p_ols"], "p_cr1": slope_child_adol_21_src5["hosp_vs_resurg_slope"]["p_cr1"], "rr_ratio": slope_child_adol_21_src5["hosp_vs_resurg_slope"]["log_diff"], "note": "21 series childhood-adolescent slope diff clustered by 5 common sources"},
        {"model": "Primary_21series_105cells_CR1_5sources", "test": "Slope_lt1_to_19y_Hosp_vs_ActiveSym", "stat_name": "t_cr1", "stat": slope_child_adol_21_src5["hosp_vs_active_slope"]["t_cr1"], "p_ols": slope_child_adol_21_src5["hosp_vs_active_slope"]["p_ols"], "p_cr1": slope_child_adol_21_src5["hosp_vs_active_slope"]["p_cr1"], "rr_ratio": slope_child_adol_21_src5["hosp_vs_active_slope"]["log_diff"], "note": "21 series childhood-adolescent slope diff vs Yiwu active clustered by 5 common sources"},
        {"model": "Collapsed_8curves_40cells_CR1_5sources", "test": "Contrast_5_9y_Hosp_vs_ResurgNotif", "stat_name": "t_cr1", "stat": c_sys_hosp_vs_res_5_9_src5["t_cr1"], "p_ols": c_sys_hosp_vs_res_5_9_src5["p_ols"], "p_cr1": c_sys_hosp_vs_res_5_9_src5["p_cr1"], "rr_ratio": c_sys_hosp_vs_res_5_9_src5["rr_ratio"], "note": "Collapsed 8 curves (40 cells) clustered by 5 common sources"},
        {"model": "Collapsed_8curves_40cells_CR1_5sources", "test": "Slope_lt1_to_19y_Hosp_vs_ResurgNotif", "stat_name": "t_cr1", "stat": slope_child_adol_8sys_src5["hosp_vs_resurg_slope"]["t_cr1"], "p_ols": slope_child_adol_8sys_src5["hosp_vs_resurg_slope"]["p_ols"], "p_cr1": slope_child_adol_8sys_src5["hosp_vs_resurg_slope"]["p_cr1"], "rr_ratio": slope_child_adol_8sys_src5["hosp_vs_resurg_slope"]["log_diff"], "note": "Collapsed 8 curves childhood-adolescent slope diff clustered by 5 common sources"},
        {"model": "Collapsed_8curves_40cells_CR1_5sources", "test": "Slope_lt1_to_19y_Hosp_vs_ActiveSym", "stat_name": "t_cr1", "stat": slope_child_adol_8sys_src5["hosp_vs_active_slope"]["t_cr1"], "p_ols": slope_child_adol_8sys_src5["hosp_vs_active_slope"]["p_ols"], "p_cr1": slope_child_adol_8sys_src5["hosp_vs_active_slope"]["p_cr1"], "rr_ratio": slope_child_adol_8sys_src5["hosp_vs_active_slope"]["log_diff"], "note": "Collapsed 8 curves childhood-adolescent slope diff vs Yiwu active clustered by 5 common sources"},
    ]
    pd.DataFrame(inf_sens_rows).to_csv(OUT_DIR / "ch4_ma_tier_age_inference_sensitivity.csv", index=False)

    # Summarize geometric mean relative risk (vs <1y = 1.00) and 95% CI by tier_group and age_band
    # Strictly set multi-series ci_lo/ci_hi to NaN when k_s == 1 (never degenerate ci_lo == ci_hi == mean!);
    # report Yiwu's own within-study delta-method 95% CI from published Dai 2024 95% CrIs in separate columns.
    tier_age_summary = []
    for tg in ["Active_Symptomatic", "Notification_Resurgence", "Notification_Baseline", "Population_Hospitalization"]:
        sub_tg = mod_df[mod_df["tier_group"] == tg]
        for b_lbl in ["<1岁", "1～4岁", "5～9岁", "10～19岁", "≥20岁"]:
            vals = sub_tg[sub_tg["age_band"] == b_lbl]["log_rr_vs_lt1"].to_numpy()
            k_s = len(vals)
            mean_l = float(np.mean(vals))
            if k_s > 1:
                se_l = float(np.std(vals, ddof=1) / math.sqrt(k_s))
                tcrit = float(stats.t.ppf(0.975, k_s - 1))
                ci_lo = math.exp(mean_l - tcrit * se_l)
                ci_hi = math.exp(mean_l + tcrit * se_l)
            else:
                ci_lo, ci_hi = np.nan, np.nan
            ws_lo, ws_hi = yw_within_ci[b_lbl] if tg == "Active_Symptomatic" else (np.nan, np.nan)
            tier_age_summary.append({
                "tier_group": tg,
                "age_band": b_lbl,
                "n_series": int(k_s),
                "n_unique_systems": int(sub_tg["system_id"].nunique()),
                "geom_mean_rr_vs_lt1": math.exp(mean_l),
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "within_study_ci_lo": ws_lo,
                "within_study_ci_hi": ws_hi,
                "min_rr": float(np.min(np.exp(vals))),
                "max_rr": float(np.max(np.exp(vals))),
            })
    tier_age_df = pd.DataFrame(tier_age_summary)
    tier_age_df.to_csv(OUT_DIR / "ch4_ma_standardized_age_rr_by_tier.csv", index=False)

    # Specifically quantify Hospitalization vs Resurgence Notification age-ratio divergence in 5-9y & 10-19y
    hosp_5_9 = float(tier_age_df[(tier_age_df["tier_group"] == "Population_Hospitalization") & (tier_age_df["age_band"] == "5～9岁")]["geom_mean_rr_vs_lt1"].iloc[0])
    res_5_9 = float(tier_age_df[(tier_age_df["tier_group"] == "Notification_Resurgence") & (tier_age_df["age_band"] == "5～9岁")]["geom_mean_rr_vs_lt1"].iloc[0])
    base_5_9 = float(tier_age_df[(tier_age_df["tier_group"] == "Notification_Baseline") & (tier_age_df["age_band"] == "5～9岁")]["geom_mean_rr_vs_lt1"].iloc[0])

    # 3. Zhejiang 2.84M <5y birth cohort (Zhu 2026, IJID, Table 3 & Table 4) exact fine-age profile
    zj_cohort = pd.DataFrame([
        ("0～<1.5月龄", 0.75, 342475.23, 135, 39.42, 33.05, 46.66),
        ("1.5～<2.5月龄", 2.0, 225708.50, 193, 85.51, 73.87, 98.46),
        ("2.5～<3.5月龄", 3.0, 233473.54, 224, 95.94, 83.79, 109.36),
        ("3.5～<4.5月龄", 4.0, 225672.60, 217, 96.16, 83.79, 109.84),
        ("4.5～<5.5月龄", 5.0, 233439.67, 125, 53.55, 44.57, 63.80),
        ("5.5～<6.5月龄", 6.0, 225650.77, 77, 34.12, 26.93, 42.65),
        ("6.5～<12.5月龄", 9.5, 1415827.22, 253, 17.87, 15.74, 20.21),
        ("12.5～<19.5月龄", 16.0, 1611022.65, 183, 11.36, 9.77, 13.13),
        ("19.5～<36月龄", 27.75, 3431105.83, 218, 6.35, 5.54, 7.26),
        ("36～<60月龄", 48.0, 3897304.61, 591, 15.16, 13.97, 16.44),
    ], columns=["age_band", "age_mid_m", "person_years", "cases", "rate_per_100k_py", "ci_lo", "ci_hi"])
    zj_cohort.to_csv(OUT_DIR / "ch4_ma_zhejiang_284m_cohort_age.csv", index=False)

    # 4. Chongqing 2013-2024 & Hunan 2010-2025 age-shift confirmation
    cq = pd.read_csv(TABLE_DIR / "ch4_chongqing_pertussis_2013_2024.csv")
    cq_age = cq[cq["metric"] == "age_year_cases"].copy()
    cq_piv = cq_age.pivot(index="year", columns="age_group_raw", values="case_count")
    cq_tot = cq_piv.sum(axis=1)
    cq_lt1_2013_19 = (cq_piv.loc[2013:2019, ["<3\u202fm", "3–6\u202fm", "6\u202fm–1 y"]].sum().sum() / cq_tot.loc[2013:2019].sum()) * 100.0
    cq_lt1_2024 = (cq_piv.loc[2024, ["<3\u202fm", "3–6\u202fm", "6\u202fm–1 y"]].sum() / cq_tot.loc[2024]) * 100.0
    cq_school_2013_19 = (cq_piv.loc[2013:2019, ["5–10 y", "10–18 y"]].sum().sum() / cq_tot.loc[2013:2019].sum()) * 100.0
    cq_school_2024 = (cq_piv.loc[2024, ["5–10 y", "10–18 y"]].sum() / cq_tot.loc[2024]) * 100.0
    cq_adult_2024 = (cq_piv.loc[2024, "≥18 y"] / cq_tot.loc[2024]) * 100.0

    # 5. Tianjin Active Symptom Surveillance 2010-2012 (Huang et al. 2015, Epidemiol Infect, PMID 25286969)
    tj_active = pd.DataFrame([
        (2010, 22.15, 1.85, 11.97),
        (2011, 22.77, 1.23, 18.51),
        (2012, 25.36, 1.27, 19.97),
        ("2010-2012合计", 23.52, 1.45, 16.22),
    ], columns=["year", "active_rate_per_100k", "passive_rate_per_100k", "active_to_passive_ratio"])
    tj_active.to_csv(OUT_DIR / "ch4_ma_tianjin_active_2010_2012.csv", index=False)

    return {
        "n_complete_series": len(comp_ids),
        "n_unique_systems": int(mod_df["system_id"].nunique()),
        "n_common_sources": int(mod_df["common_source"].nunique()),
        "common_sources": sorted(mod_df["common_source"].unique().tolist()),
        "n_observations": int(n_obs),
        "tier_x_age_F": float(f_stat),
        "tier_x_age_df1": int(df_diff),
        "tier_x_age_df2": int(df_full),
        "tier_x_age_p_F": p_f,
        "tier_x_age_LRT_chi2": float(lrt_chi2),
        "tier_x_age_p_LRT": p_lrt,
        "hosp_vs_inc_x_age_F": float(f_hosp_age),
        "hosp_vs_inc_x_age_p_F": p_f_hosp_age,
        "hosp_vs_inc_x_age_LRT_chi2": float(lrt_hosp_age),
        "hosp_vs_inc_x_age_p_LRT": p_lrt_hosp_age,
        "contrast_21ser_hosp_vs_resurg_5_9": c_hosp_vs_res_5_9,
        "contrast_21ser_hosp_vs_resurg_10_19": c_hosp_vs_res_10_19,
        "contrast_21ser_hosp_vs_resurg_1_4": c_hosp_vs_res_1_4,
        "contrast_21ser_hosp_vs_allnon_5_9": c_hosp_vs_allnon_5_9,
        "contrast_21ser_hosp_vs_allnon_10_19": c_hosp_vs_allnon_10_19,
        "slope_21ser_lt1_to_19y": slope_child_adol_21,
        "slope_21ser_all5": slope_all5_21,
        "common_source_cr1_21ser": {
            "n_clusters": int(fit_full_src5["G"]),
            "contrast_hosp_vs_resurg_5_9": c_hosp_vs_res_5_9_src5,
            "contrast_hosp_vs_resurg_10_19": c_hosp_vs_res_10_19_src5,
            "contrast_hosp_vs_resurg_1_4": c_hosp_vs_res_1_4_src5,
            "contrast_hosp_vs_allnon_5_9": c_hosp_vs_allnon_5_9_src5,
            "contrast_hosp_vs_allnon_10_19": c_hosp_vs_allnon_10_19_src5,
            "slope_lt1_to_19y": slope_child_adol_21_src5,
            "slope_all5": slope_all5_21_src5,
        },
        "collapsed_8sys": {
            "n_systems": int(sys_df["system_id"].nunique()),
            "n_common_sources": int(sys_df["common_source"].nunique()),
            "n_observations": int(n_sys_obs),
            "tier_x_age_F": float(f_sys_full),
            "tier_x_age_df1": int(df_s_diff),
            "tier_x_age_df2": int(fit_s_full["df_res"]),
            "tier_x_age_p_F": p_f_sys_full,
            "tier_x_age_LRT_chi2": float(lrt_sys_full),
            "tier_x_age_p_LRT": p_lrt_sys_full,
            "hosp_vs_allnon_x_age_F": float(f_sys_hi),
            "hosp_vs_allnon_x_age_df2": int(fit_s_hi["df_res"]),
            "hosp_vs_allnon_x_age_p_F": p_f_sys_hi,
            "hosp_vs_allnon_x_age_LRT_chi2": float(lrt_sys_hi),
            "hosp_vs_allnon_x_age_p_LRT": p_lrt_sys_hi,
            "contrast_hosp_vs_resurg_5_9": c_sys_hosp_vs_res_5_9,
            "contrast_hosp_vs_resurg_10_19": c_sys_hosp_vs_res_10_19,
            "contrast_hosp_vs_allnon_5_9": c_sys_hosp_vs_allnon_5_9,
            "slope_lt1_to_19y": slope_child_adol_8sys,
            "slope_all5": slope_all5_8sys,
            "common_source_cr1_5clusters": {
                "n_clusters": int(fit_s_full_src5["G"]),
                "contrast_hosp_vs_resurg_5_9": c_sys_hosp_vs_res_5_9_src5,
                "contrast_hosp_vs_resurg_10_19": c_sys_hosp_vs_res_10_19_src5,
                "contrast_hosp_vs_allnon_5_9": c_sys_hosp_vs_allnon_5_9_src5,
                "slope_lt1_to_19y": slope_child_adol_8sys_src5,
                "slope_all5": slope_all5_8sys_src5,
            },
        },
        "yiwu_active_within_study_ci": {
            b: {"ci_lo": (None if np.isnan(v[0]) else float(v[0])), "ci_hi": (None if np.isnan(v[1]) else float(v[1]))}
            for b, v in yw_within_ci.items()
        },
        "rr_5_9_hospitalization": hosp_5_9,
        "rr_5_9_notif_resurgence": res_5_9,
        "rr_5_9_notif_baseline": base_5_9,
        "resurg_vs_hosp_5_9_ratio": res_5_9 / hosp_5_9,
        "national_2024_vs_2021_expansion": expansion_2024_vs_2021,
        "national_2024_vs_2015_2019_expansion": expansion_2024_vs_2015_2019,
        "national_2024_peak_6y_cases": peak_6y_2024,
        "national_2021_6y_cases": peak_6y_2021,
        "national_2024_adult_total": int(adult24_total),
        "national_2024_adult_30_39_cases": int(adult24_30_39),
        "national_2024_adult_30_39_share_pct": adult24_30_39 / adult24_total * 100.0,
        "chongqing_lt1_2013_19_pct": float(cq_lt1_2013_19),
        "chongqing_lt1_2024_pct": float(cq_lt1_2024),
        "chongqing_school_2013_19_pct": float(cq_school_2013_19),
        "chongqing_school_2024_pct": float(cq_school_2024),
        "chongqing_adult_2024_pct": float(cq_adult_2024),
        "chongqing_total_2024": int(cq_tot.loc[2024]),
        "tianjin_2010_2012_active_rate": 23.52,
        "tianjin_2010_2012_passive_rate": 1.45,
        "tianjin_overall_underreporting_fold": 16.22,
        "tianjin_15_69y_underreporting_fold": 43.08,
        "tianjin_misdiagnosis_pct": 94.69,
    }


# ---------------------------------------------------------------------------
# Module M-B: Multi-Province Infant Hospitalization & ICU Risk Decomposition
# ---------------------------------------------------------------------------
def run_module_mb() -> Dict[str, object]:
    # 1. China 9-Province (East/Central/West) 2-11m infant cohort (Li Lingjun 2026, n=11,611)
    # Exact counts from Tables 1-3 of 225_li2026infant_hospitalization.pdf
    p9_region = pd.DataFrame([
        ("东部（浙/粤/鲁）", "East", 3680, 2221, 56, 1.00, 1.00, 1.00),
        ("中部（皖/豫/湘）", "Central", 3245, 2151, 42, 1.34, 1.21, 1.48),
        ("西部（川/黔/新）", "West", 4686, 3275, 79, 1.58, 1.44, 1.74),
    ], columns=["region_cn", "region_en", "n_cases", "n_hosp", "n_icu", "adj_or_hosp", "adj_or_lo", "adj_or_hi"])

    for col_k, prefix in [("n_hosp", "hosp"), ("n_icu", "icu")]:
        res = [wilson_ci(r[col_k], r["n_cases"]) for _, r in p9_region.iterrows()]
        p9_region[f"{prefix}_pct"] = [x[0] * 100.0 for x in res]
        p9_region[f"{prefix}_lo_pct"] = [x[1] * 100.0 for x in res]
        p9_region[f"{prefix}_hi_pct"] = [x[2] * 100.0 for x in res]
    # Conditional ICU | Hospitalized
    cond_res = [wilson_ci(r["n_icu"], r["n_hosp"]) for _, r in p9_region.iterrows()]
    p9_region["icu_given_hosp_pct"] = [x[0] * 100.0 for x in cond_res]
    p9_region["icu_given_hosp_lo_pct"] = [x[1] * 100.0 for x in cond_res]
    p9_region["icu_given_hosp_hi_pct"] = [x[2] * 100.0 for x in cond_res]
    p9_region.to_csv(OUT_DIR / "ch4_mb_9prov_region_gradient.csv", index=False)

    # Formal chi-square & Cochran-Armitage trend tests for East -> Central -> West
    chi2_reg_hosp, p_reg_hosp, _, _ = stats.chi2_contingency(
        np.column_stack([p9_region["n_hosp"], p9_region["n_cases"] - p9_region["n_hosp"]])
    )
    z_reg_hosp, p_z_reg_hosp = cochran_armitage_trend(p9_region["n_hosp"], p9_region["n_cases"], np.array([0, 1, 2]))

    chi2_reg_icu, p_reg_icu, _, _ = stats.chi2_contingency(
        np.column_stack([p9_region["n_icu"], p9_region["n_cases"] - p9_region["n_icu"]])
    )
    chi2_reg_cond_icu, p_reg_cond_icu, _, _ = stats.chi2_contingency(
        np.column_stack([p9_region["n_icu"], p9_region["n_hosp"] - p9_region["n_icu"]])
    )

    # 2. Vaccine dose-response (0, 1, 2, 3 doses) in 9-province n=11,611 infants
    p9_dose = pd.DataFrame([
        (0, "0剂次", 6302, 4498, 151),
        (1, "1剂次", 2461, 1612, 18),
        (2, "2剂次", 1049, 589, 3),
        (3, "3剂次", 1799, 948, 5),
    ], columns=["doses", "dose_lbl", "n_cases", "n_hosp", "n_icu"])
    for col_k, prefix in [("n_hosp", "hosp"), ("n_icu", "icu")]:
        res = [wilson_ci(r[col_k], r["n_cases"]) for _, r in p9_dose.iterrows()]
        p9_dose[f"{prefix}_pct"] = [x[0] * 100.0 for x in res]
        p9_dose[f"{prefix}_lo_pct"] = [x[1] * 100.0 for x in res]
        p9_dose[f"{prefix}_hi_pct"] = [x[2] * 100.0 for x in res]
    cond_d = [wilson_ci(r["n_icu"], r["n_hosp"]) for _, r in p9_dose.iterrows()]
    p9_dose["icu_given_hosp_pct"] = [x[0] * 100.0 for x in cond_d]
    p9_dose["icu_given_hosp_lo_pct"] = [x[1] * 100.0 for x in cond_d]
    p9_dose["icu_given_hosp_hi_pct"] = [x[2] * 100.0 for x in cond_d]
    p9_dose.to_csv(OUT_DIR / "ch4_mb_9prov_dose_response.csv", index=False)

    # Exact logistic dose-response GLM on 9-province infant cohort
    X_dose = np.column_stack([np.ones(4), p9_dose["doses"].to_numpy()])
    glm_hosp_dose = fit_binomial_glm_logit(X_dose, p9_dose["n_hosp"].to_numpy(), p9_dose["n_cases"].to_numpy())
    glm_icu_dose = fit_binomial_glm_logit(X_dose, p9_dose["n_icu"].to_numpy(), p9_dose["n_cases"].to_numpy())
    glm_cond_dose = fit_binomial_glm_logit(X_dose, p9_dose["n_icu"].to_numpy(), p9_dose["n_hosp"].to_numpy())

    z_dose_hosp, p_dose_hosp = cochran_armitage_trend(p9_dose["n_hosp"], p9_dose["n_cases"], p9_dose["doses"])
    z_dose_icu, p_dose_icu = cochran_armitage_trend(p9_dose["n_icu"], p9_dose["n_cases"], p9_dose["doses"])
    z_dose_cond, p_dose_cond = cochran_armitage_trend(p9_dose["n_icu"], p9_dose["n_hosp"], p9_dose["doses"])

    # PR for 0 doses vs 3 doses on ICU & conditional ICU|Hosp
    pr_icu_0v3, pr_icu_0v3_lo, pr_icu_0v3_hi = pr_ci(151, 6302, 5, 1799)
    pr_cond_0v3, pr_cond_0v3_lo, pr_cond_0v3_hi = pr_ci(151, 4498, 5, 948)

    # 3. Age-gradient across Chinese & international infant cohorts (unified plotdata)
    # Cohorts:
    #  - China 9-Province NNDRS (2024-2025, n=11,611): 2-6m (6123/8964, ICU 167), 7-11m (1524/2647, ICU 10)
    #  - China 5-Center PCR-confirmed (2024, n=1,427 infants): 0-2m (227/426, ICU 32), 3-6m (253/763, ICU 11), 7-11m (37/238, ICU 1)
    #  - Hubei 3-Hospital PCR-confirmed (2023-2025, n=342 known): 0-2m (48/90), 3-11m (39/252)
    #  - Yiwu Active Community (2021-2022): <3m 63.1% (51.5-86.1), 3-11m 22.5%
    #  - Netherlands 2024 (van Roon 2026): 0-5m (250/471 = 53.1%), 6-11m (76/367 = 20.7%)
    #  - US CDC 2024 Provisional: <6m 33.4%, 6-11m 11.2%
    infant_cohorts = pd.DataFrame([
        ("中国9省监测（2024—2025，n=11 611）", "Passive_NNDRS", "2～6月龄", 4.0, 8964, 6123, 167),
        ("中国9省监测（2024—2025，n=11 611）", "Passive_NNDRS", "7～11月龄", 9.0, 2647, 1524, 10),
        ("中国五地哨点（2024，n=1 427）", "Hospital_Confirmed", "0～2月龄", 1.5, 426, 227, 32),
        ("中国五地哨点（2024，n=1 427）", "Hospital_Confirmed", "3～6月龄", 4.5, 763, 253, 11),
        ("中国五地哨点（2024，n=1 427）", "Hospital_Confirmed", "7～11月龄", 9.0, 238, 37, 1),
        ("中国湖北三院（2023—2025，n=342）", "Hospital_Confirmed", "0～2月龄", 1.5, 90, 48, np.nan),
        ("中国湖北三院（2023—2025，n=342）", "Hospital_Confirmed", "3～11月龄", 7.0, 252, 39, np.nan),
        ("荷兰全国监测（2024，n=838）", "National_Europe", "0～5月龄", 2.5, 471, 250, np.nan),
        ("荷兰全国监测（2024，n=838）", "National_Europe", "6～11月龄", 8.5, 367, 76, np.nan),
    ], columns=["cohort", "entry_tier", "age_band", "age_mid_m", "n_cases", "n_hosp", "n_icu"])

    h_ci = [wilson_ci(r["n_hosp"], r["n_cases"]) for _, r in infant_cohorts.iterrows()]
    infant_cohorts["hosp_pct"] = [x[0] * 100.0 for x in h_ci]
    infant_cohorts["hosp_lo_pct"] = [x[1] * 100.0 for x in h_ci]
    infant_cohorts["hosp_hi_pct"] = [x[2] * 100.0 for x in h_ci]
    infant_cohorts["icu_pct"] = np.where(infant_cohorts["n_icu"].notna(),
                                         infant_cohorts["n_icu"] / infant_cohorts["n_cases"] * 100.0, np.nan)
    infant_cohorts["icu_given_hosp_pct"] = np.where(infant_cohorts["n_icu"].notna(),
                                                    infant_cohorts["n_icu"] / infant_cohorts["n_hosp"] * 100.0, np.nan)
    infant_cohorts.to_csv(OUT_DIR / "ch4_mb_infant_hosp_icu_multicohort.csv", index=False)

    # Random-effects logit meta-analysis across China infant cohorts (early <3m vs mid/late 3-11m; overall <1y)
    # Overall <1y across 5 Chinese entry cohorts (9-prov East, Central, West; 5-center; Hubei)
    meta_china_lt1 = dl_random_effects_logit(
        np.array([2221, 2151, 3275, 517, 87], dtype=float),
        np.array([3680, 3245, 4686, 1427, 342], dtype=float),
    )
    meta_china_9prov = dl_random_effects_logit(
        np.array([2221, 2151, 3275], dtype=float),
        np.array([3680, 3245, 4686], dtype=float),
    )
    meta_china_hosp_pcr = dl_random_effects_logit(
        np.array([517, 87], dtype=float),
        np.array([1427, 342], dtype=float),
    )
    meta_china_lt3m = dl_random_effects_logit(
        np.array([227, 48], dtype=float),
        np.array([426, 90], dtype=float),
    )

    return {
        "p9_total_n": 11611,
        "p9_total_hosp": 7647,
        "p9_total_hosp_pct": 7647 / 11611 * 100.0,
        "p9_total_icu": 177,
        "p9_total_icu_pct": 177 / 11611 * 100.0,
        "p9_total_cond_icu_pct": 177 / 7647 * 100.0,
        "p9_region_hosp_chi2": float(chi2_reg_hosp),
        "p9_region_hosp_p": float(p_reg_hosp),
        "p9_region_hosp_trend_Z": float(z_reg_hosp),
        "p9_region_hosp_trend_p": float(p_z_reg_hosp),
        "p9_region_icu_chi2": float(chi2_reg_icu),
        "p9_region_icu_p": float(p_reg_icu),
        "p9_region_cond_icu_chi2": float(chi2_reg_cond_icu),
        "p9_region_cond_icu_p": float(p_reg_cond_icu),
        "p9_west_to_central_hosp_rr": (3275 / 4686) / (2151 / 3245),
        "p9_west_to_east_hosp_rr": (3275 / 4686) / (2221 / 3680),
        "p9_central_to_east_hosp_rr": (2151 / 3245) / (2221 / 3680),
        "p9_dose_hosp_or_per_dose": float(math.exp(glm_hosp_dose["beta"][1])),
        "p9_dose_hosp_or_lo": float(math.exp(glm_hosp_dose["beta"][1] - Z_975 * glm_hosp_dose["se"][1])),
        "p9_dose_hosp_or_hi": float(math.exp(glm_hosp_dose["beta"][1] + Z_975 * glm_hosp_dose["se"][1])),
        "p9_dose_hosp_trend_Z": float(z_dose_hosp),
        "p9_dose_hosp_trend_p": float(p_dose_hosp),
        "p9_dose_icu_or_per_dose": float(math.exp(glm_icu_dose["beta"][1])),
        "p9_dose_icu_or_lo": float(math.exp(glm_icu_dose["beta"][1] - Z_975 * glm_icu_dose["se"][1])),
        "p9_dose_icu_or_hi": float(math.exp(glm_icu_dose["beta"][1] + Z_975 * glm_icu_dose["se"][1])),
        "p9_dose_icu_trend_Z": float(z_dose_icu),
        "p9_dose_icu_trend_p": float(p_dose_icu),
        "p9_dose_cond_icu_or_per_dose": float(math.exp(glm_cond_dose["beta"][1])),
        "p9_dose_cond_icu_or_lo": float(math.exp(glm_cond_dose["beta"][1] - Z_975 * glm_cond_dose["se"][1])),
        "p9_dose_cond_icu_or_hi": float(math.exp(glm_cond_dose["beta"][1] + Z_975 * glm_cond_dose["se"][1])),
        "p9_dose_cond_icu_trend_Z": float(z_dose_cond),
        "p9_dose_cond_icu_trend_p": float(p_dose_cond),
        "p9_icu_pr_0_vs_3_doses": float(pr_icu_0v3),
        "p9_icu_pr_0_vs_3_lo": float(pr_icu_0v3_lo),
        "p9_icu_pr_0_vs_3_hi": float(pr_icu_0v3_hi),
        "p9_cond_icu_pr_0_vs_3_doses": float(pr_cond_0v3),
        "p9_cond_icu_pr_0_vs_3_lo": float(pr_cond_0v3_lo),
        "p9_cond_icu_pr_0_vs_3_hi": float(pr_cond_0v3_hi),
        "meta_china_lt1_all5": meta_china_lt1,
        "meta_china_9prov_3reg": meta_china_9prov,
        "meta_china_hosp_pcr": meta_china_hosp_pcr,
        "meta_china_lt3m_2hosp": meta_china_lt3m,
    }


# ---------------------------------------------------------------------------
# Module M-C: Atypical-Symptom Filtering & East-Central-West Post-Stratified
#             National Tier-3 Hospitalization Model
# ---------------------------------------------------------------------------
def run_module_mc() -> Dict[str, object]:
    # 1. Atypical-Symptom Filtering Submodel from Li Jie et al. 2025 (Chin J Epidemiol, 038_li2025activesurveillance.pdf Table 2)
    # Exact counts among 400 lab-confirmed active surveillance cases across Yiwu + Yongcheng
    atyp_df = pd.DataFrame([
        ("<3月龄", 0.125, 23, 22, 1, 65),
        ("3～11月龄", 0.625, 50, 37, 13, 165),
        ("1～4岁", 2.5, 119, 87, 32, 465),
        ("5～9岁", 7.0, 158, 121, 37, 415),
        ("10～14岁", 12.0, 17, 14, 3, 42),
        ("20～59岁", 39.5, 30, 17, 13, 228),
        ("≥60岁", 67.5, 3, 2, 1, 31),
    ], columns=["age_band", "age_mid_y", "n_pos", "n_typical", "n_atypical", "n_screened"])

    atyp_ci = [wilson_ci(r["n_atypical"], r["n_pos"]) for _, r in atyp_df.iterrows()]
    atyp_df["atypical_pct"] = [x[0] * 100.0 for x in atyp_ci]
    atyp_df["atypical_lo_pct"] = [x[1] * 100.0 for x in atyp_ci]
    atyp_df["atypical_hi_pct"] = [x[2] * 100.0 for x in atyp_ci]
    pos_ci = [wilson_ci(r["n_pos"], r["n_screened"]) for _, r in atyp_df.iterrows()]
    atyp_df["positivity_pct"] = [x[0] * 100.0 for x in pos_ci]
    atyp_df.to_csv(OUT_DIR / "ch4_mc_atypical_symptom_age.csv", index=False)

    # Logistic regression of P(Atypical | Lab+) on log1p(age_mid_y)
    x_logage = np.log1p(atyp_df["age_mid_y"].to_numpy())
    X_atyp = np.column_stack([np.ones(len(atyp_df)), x_logage])
    glm_atyp = fit_binomial_glm_logit(X_atyp, atyp_df["n_atypical"].to_numpy(), atyp_df["n_pos"].to_numpy())
    X_null = np.ones((len(atyp_df), 1))
    glm_atyp_null = fit_binomial_glm_logit(X_null, atyp_df["n_atypical"].to_numpy(), atyp_df["n_pos"].to_numpy())
    lrt_atyp = 2.0 * (glm_atyp["ll"] - glm_atyp_null["ll"])
    p_lrt_atyp = float(stats.chi2.sf(lrt_atyp, 1))
    z_atyp, p_z_atyp = cochran_armitage_trend(
        atyp_df["n_atypical"].to_numpy(), atyp_df["n_pos"].to_numpy(), np.arange(len(atyp_df))
    )
    # Direct Fisher/OR comparing adults (>=20y: 14/33 = 42.42%) vs <3m infants (1/23 = 4.35%)
    or_adult_vs_lt3m, p_fisher_adult_lt3m = stats.fisher_exact([[14, 19], [1, 22]])
    pr_adult_vs_lt3m, pr_al_lo, pr_al_hi = pr_ci(14, 33, 1, 23)

    # 2. East-Central-West Post-Stratified National Hospitalization Projection (2024 UN WPP Population)
    # Weights strictly following China Health Statistics Yearbook (11 East / 8 Central / 12 West) & 7th National Census (2020):
    #   East (10 East 563.72M + Liaoning 42.59M) = 606.31M -> 43.007%
    #   Central (6 Central 364.69M + Jilin 24.07M + Heilongjiang 31.85M) = 420.62M -> 29.836%
    #   West (12 West 382.85M) = 382.85M -> 27.157%
    w_east, w_central, w_west = 0.4301, 0.2984, 0.2715

    # Extract exact Yiwu (East) & Yongcheng (Central) 8-group counts & effective populations
    # Infant sub-groups directly from Dai 2025 printed Table 2 (p. 358):
    #   Yiwu: 0-2m (11 / 3200.76 eff_pop), 3-11m (14 / 8383.24 eff_pop)
    #   Yongcheng: 0-2m (5 / 2711.81 eff_pop), 3-11m (15 / 6504.95 eff_pop)
    dai_hosp = pd.read_csv(TABLE_DIR / "ch7_dai2025_two_city_hospitalization.csv")
    pop101_2024 = load_wpp2024_single_age(2024)
    pop8_2024 = np.array([
        pop101_2024[0] * 0.25,
        pop101_2024[0] * 0.75,
        pop101_2024[1:5].sum(),
        pop101_2024[5:10].sum(),
        pop101_2024[10:18].sum(),
        pop101_2024[18:40].sum(),
        pop101_2024[40:65].sum(),
        pop101_2024[65:].sum(),
    ])
    age8_labels = ["0～2月龄", "3～11月龄", "1～4岁", "5～9岁", "10～17岁", "18～39岁", "40～64岁", "≥65岁"]

    def city_8grp_counts_eff(city: str) -> Tuple[np.ndarray, np.ndarray]:
        csub = dai_hosp[dai_hosp["site"].str.startswith(city)].set_index("age_group")
        eff = (csub["resident_population_n"] * csub["coverage_percent"] / 100.0).to_dict()
        cas = csub["confirmed_cases_n"].to_dict()
        if city == "Yiwu":
            c_0_2, e_0_2 = 11.0, 3836.0 * 0.8344
            c_3_11 = 5.0 + 6.0 + 3.0 + 0.0
            e_3_11 = 1151.0 * 0.8657 + 1141.0 * 0.8267 + 1159.0 * 0.8235 + 6451.0 * 0.8509
        else:
            c_0_2, e_0_2 = 5.0, 3193.0 * 0.8493
            c_3_11 = 4.0 + 5.0 + 2.0 + 4.0
            e_3_11 = 844.0 * 0.8824 + 927.0 * 0.7442 + 891.0 * 0.8605 + 5138.0 * 0.8376

        # Exact integer cross-triangulation from Dai 2025 (Table 3) + Li Jie 2025 (Chin J Epidemiol p. 1046):
        # Among 118 confirmed hospitalizations across Yiwu+Yongcheng:
        #   <1y = 45 (38.14%), 1-4y = 33 (27.97%), 5-9y = 36 (30.51%),
        #   10-14y = 2 (1.69%), 15-19y = 0 (0.00%), >=20y = 2 (1.69%).
        # Since 1y+2-3y = 17 and 4-5y = 29, exact split is 4y = 16/29 (55.17%) and 5y = 13/29 (44.83%).
        # Since 5-9y = 36, 6-9y = 23/25 (92.00%), 10-17y = 2/25 (8.00%), 18-19y = 0/25 (0.00%).
        f_4y_case = 16.0 / 29.0
        f_5y_case = 13.0 / 29.0
        f_6_9_case = 23.0 / 25.0
        f_10_17_case = 2.0 / 25.0
        f_18_19_case = 0.0

        f_6_9 = pop101_2024[6:10].sum() / pop101_2024[6:20].sum()
        f_10_17 = pop101_2024[10:18].sum() / pop101_2024[6:20].sum()
        f_18_19 = pop101_2024[18:20].sum() / pop101_2024[6:20].sum()
        f_20_39 = pop101_2024[20:40].sum() / pop101_2024[20:60].sum()
        f_40_59 = pop101_2024[40:60].sum() / pop101_2024[20:60].sum()
        f_60_64 = pop101_2024[60:65].sum() / pop101_2024[60:].sum()
        f_65p = pop101_2024[65:].sum() / pop101_2024[60:].sum()

        counts = np.array([
            c_0_2,
            c_3_11,
            cas["1 y"] + cas["2–3 y"] + f_4y_case * cas["4–5 y"],
            f_5y_case * cas["4–5 y"] + f_6_9_case * cas["6–19 y"],
            f_10_17_case * cas["6–19 y"],
            f_18_19_case * cas["6–19 y"] + f_20_39 * cas["20–59 y"],
            f_40_59 * cas["20–59 y"] + f_60_64 * cas["60 y+"],
            f_65p * cas["60 y+"],
        ], dtype=float)
        effs = np.array([
            e_0_2,
            e_3_11,
            eff["1 y"] + eff["2–3 y"] + 0.5 * eff["4–5 y"],
            0.5 * eff["4–5 y"] + f_6_9 * eff["6–19 y"],
            f_10_17 * eff["6–19 y"],
            f_18_19 * eff["6–19 y"] + f_20_39 * eff["20–59 y"],
            f_40_59 * eff["20–59 y"] + f_60_64 * eff["60 y+"],
            f_65p * eff["60 y+"],
        ], dtype=float)
        return counts, effs

    c_east, e_east = city_8grp_counts_eff("Yiwu")
    c_cent, e_cent = city_8grp_counts_eff("Yongcheng")

    # 9-province empirical West-to-Central relative hospitalization risk:
    p_w = 3275.0 / 4686.0
    p_c = 2151.0 / 3245.0
    rr_w_c_point = p_w / p_c
    se_log_rr_wc = math.sqrt((1.0 - p_w) / 3275.0 + (1.0 - p_c) / 2151.0)

    rng = np.random.default_rng(RNG_SEED)
    n_mc = 10000
    # Exact Gamma(k, 1) for positive count strata; for zero-count strata (e.g. adult zero cells),
    # draw from Gamma(0.05, 1) only on sparse cells or use exact Poisson-Gamma posterior on pooled >=18y
    # Here we preserve exact per-cell Gamma(k, 1) for k>0 and weak Empirical-Bayes shrinkage alpha=0.05 for k=0
    lam_east = np.zeros((n_mc, 8))
    lam_cent = np.zeros((n_mc, 8))
    for i in range(8):
        lam_east[:, i] = (rng.gamma(c_east[i], 1.0, size=n_mc) if c_east[i] > 0 else rng.gamma(0.05, 1.0, size=n_mc)) / e_east[i]
        lam_cent[:, i] = (rng.gamma(c_cent[i], 1.0, size=n_mc) if c_cent[i] > 0 else rng.gamma(0.05, 1.0, size=n_mc)) / e_cent[i]

    # Sample West/Central multiplier: main scenario = empirical RR (1.0543, log-normal sampling SE);
    # sensitivity low = 1.00 (West equals Central); sensitivity high = 1.1791 (West/Central adj-OR ratio)
    mult_wc_main = np.exp(rng.normal(math.log(rr_w_c_point), se_log_rr_wc, size=n_mc))
    lam_west_main = lam_cent * mult_wc_main[:, None]
    lam_west_low = lam_cent * 1.00
    lam_west_high = lam_cent * (1.58 / 1.34)

    # Post-stratified national rate per person-year
    lam_nat_main = w_east * lam_east + w_central * lam_cent + w_west * lam_west_main
    lam_nat_low = w_east * lam_east + w_central * lam_cent + w_west * lam_west_low
    lam_nat_high = w_east * lam_east + w_central * lam_cent + w_west * lam_west_high
    # Unadjusted raw 2-city pooled benchmark
    lam_raw2 = (rng.gamma(c_east + c_cent + 0.5, 1.0, size=(n_mc, 8))) / (e_east + e_cent)[None, :]

    # Convert to national annual hospitalizations (10,000s = 万例)
    hosp_main = lam_nat_main * pop8_2024[None, :] / 1e4
    hosp_low = lam_nat_low * pop8_2024[None, :] / 1e4
    hosp_high = lam_nat_high * pop8_2024[None, :] / 1e4
    hosp_raw2 = lam_raw2 * pop8_2024[None, :] / 1e4

    # Point estimates (using exact MLE counts/eff without +0.5 prior)
    pt_east = c_east / e_east
    pt_cent = c_cent / e_cent
    pt_west_main = pt_cent * rr_w_c_point
    pt_nat_main = w_east * pt_east + w_central * pt_cent + w_west * pt_west_main
    pt_nat_low = w_east * pt_east + w_central * pt_cent + w_west * pt_cent
    pt_nat_high = w_east * pt_east + w_central * pt_cent + w_west * (pt_cent * (1.58 / 1.34))
    pt_raw2 = (c_east + c_cent) / (e_east + e_cent)

    post_rows = []
    tot_pt_main = float(np.sum(pt_nat_main * pop8_2024) / 1e4)
    for i, lbl in enumerate(age8_labels):
        pt_m = float(pt_nat_main[i] * pop8_2024[i] / 1e4)
        lo_m, hi_m = np.percentile(hosp_main[:, i], [2.5, 97.5])
        pt_r2 = float(pt_raw2[i] * pop8_2024[i] / 1e4)
        post_rows.append({
            "age_group": lbl,
            "pop_2024_10k": pop8_2024[i] / 1e4,
            "rate_east_yiwu_100k": pt_east[i] * 1e5,
            "rate_central_yc_100k": pt_cent[i] * 1e5,
            "rate_west_scaled_100k": pt_west_main[i] * 1e5,
            "rate_poststrat_100k": pt_nat_main[i] * 1e5,
            "rate_raw2city_100k": pt_raw2[i] * 1e5,
            "hosp_poststrat_10k": pt_m,
            "hosp_poststrat_lo_10k": float(lo_m),
            "hosp_poststrat_hi_10k": float(hi_m),
            "share_poststrat_pct": pt_m / tot_pt_main * 100.0,
            "hosp_raw2city_10k": pt_r2,
        })
    post_df = pd.DataFrame(post_rows)
    post_df.to_csv(OUT_DIR / "ch4_mc_poststrat_national_hosp_8groups.csv", index=False)

    tot_main_draws = np.sum(hosp_main, axis=1)
    tot_low_draws = np.sum(hosp_low, axis=1)
    tot_high_draws = np.sum(hosp_high, axis=1)
    tot_raw2_draws = np.sum(hosp_raw2, axis=1)
    lt1_main_draws = hosp_main[:, 0] + hosp_main[:, 1]

    # Regional share of national post-stratified hospitalizations
    east_hosp_pt = float(np.sum(w_east * pt_east * pop8_2024) / 1e4)
    cent_hosp_pt = float(np.sum(w_central * pt_cent * pop8_2024) / 1e4)
    west_hosp_pt = float(np.sum(w_west * pt_west_main * pop8_2024) / 1e4)

    # Comprehensive Regional Extrapolation Sensitivity Analysis (Issue 3):
    # Explicitly vary West rate assumption from conservative lower bound (West = East Yiwu rate)
    # and RR_W/C in [0.50, 1.50], plus imputing Yongcheng's zero count in >=65y with East/pooled rate,
    # and separately report <1y infant-only regional share (the age window directly supported by 9-province data).
    pt_cent_imp65 = pt_cent.copy()
    pt_cent_imp65[7] = pt_raw2[7]  # pooled 2-city rate for >=65y instead of 0.0
    reg_sens_specs = [
        ("west_equals_east_yiwu", "西部等同东部义乌水平（保守下界）", np.nan, pt_east, pt_cent),
        ("rr_wc_0.50", "西部 = 0.50 × 中部永城", 0.50, pt_cent * 0.50, pt_cent),
        ("rr_wc_0.75", "西部 = 0.75 × 中部永城", 0.75, pt_cent * 0.75, pt_cent),
        ("rr_wc_1.00", "西部 = 1.00 × 中部永城（无西部溢价）", 1.00, pt_cent * 1.00, pt_cent),
        ("rr_wc_main_1.0543", "主推算（西部 = 1.0543 × 中部永城）", rr_w_c_point, pt_west_main, pt_cent),
        ("rr_wc_adjOR_1.1791", "调整OR比值（西部 = 1.1791 × 中部永城）", 1.58 / 1.34, pt_cent * (1.58 / 1.34), pt_cent),
        ("rr_wc_1.50", "西部 = 1.50 × 中部永城（保守上界）", 1.50, pt_cent * 1.50, pt_cent),
        ("rr_wc_main_ge65_imputed", "主推算 + 永城≥65岁零值替换为两市合并率", rr_w_c_point, pt_cent_imp65 * rr_w_c_point, pt_cent_imp65),
    ]
    reg_sens_rows = []
    for skey, slbl, rr_val, pt_w_sc, pt_c_sc in reg_sens_specs:
        e_vec = w_east * pt_east * pop8_2024 / 1e4
        c_vec = w_central * pt_c_sc * pop8_2024 / 1e4
        w_vec = w_west * pt_w_sc * pop8_2024 / 1e4
        tot_sc = float((e_vec + c_vec + w_vec).sum())
        e_sc, c_sc, w_sc = float(e_vec.sum()), float(c_vec.sum()), float(w_vec.sum())
        lt1_e, lt1_c, lt1_w = float(e_vec[:2].sum()), float(c_vec[:2].sum()), float(w_vec[:2].sum())
        lt1_tot = lt1_e + lt1_c + lt1_w
        lt1_rate = lt1_tot * 1e4 / float(pop8_2024[:2].sum()) * 1e5
        c19_e, c19_c, c19_w = float(e_vec[2:4].sum()), float(c_vec[2:4].sum()), float(w_vec[2:4].sum())
        c19_tot = c19_e + c19_c + c19_w
        reg_sens_rows.append({
            "scenario_key": skey,
            "scenario_cn": slbl,
            "rr_w_c": (None if np.isnan(rr_val) else float(rr_val)),
            "total_hosp_10k": tot_sc,
            "east_hosp_10k": e_sc,
            "central_hosp_10k": c_sc,
            "west_hosp_10k": w_sc,
            "east_share_pct": e_sc / tot_sc * 100.0,
            "central_share_pct": c_sc / tot_sc * 100.0,
            "west_share_pct": w_sc / tot_sc * 100.0,
            "central_west_share_pct": (c_sc + w_sc) / tot_sc * 100.0,
            "lt1_hosp_10k": lt1_tot,
            "lt1_rate_100k": lt1_rate,
            "lt1_share_of_total_pct": lt1_tot / tot_sc * 100.0,
            "lt1_central_west_share_pct": (lt1_c + lt1_w) / lt1_tot * 100.0,
            "child_1_9y_central_west_share_pct": (c19_c + c19_w) / c19_tot * 100.0,
        })
    reg_sens_df = pd.DataFrame(reg_sens_rows)
    reg_sens_df.to_csv(OUT_DIR / "ch4_mc_regional_extrapolation_sensitivity.csv", index=False)

    return {
        "atypical_n_pos": 400,
        "atypical_n_atyp": 100,
        "atypical_overall_pct": 25.0,
        "atypical_lt3m_pct": 1.0 / 23.0 * 100.0,
        "atypical_20_59y_pct": 13.0 / 30.0 * 100.0,
        "atypical_adult_all_pct": 14.0 / 33.0 * 100.0,
        "atypical_glm_logage_beta": float(glm_atyp["beta"][1]),
        "atypical_glm_logage_se": float(glm_atyp["se"][1]),
        "atypical_glm_logage_p": float(glm_atyp["pval"][1]),
        "atypical_glm_lrt_chi2": float(lrt_atyp),
        "atypical_glm_lrt_p": p_lrt_atyp,
        "atypical_trend_Z": float(z_atyp),
        "atypical_trend_p": float(p_z_atyp),
        "atypical_adult_vs_lt3m_OR": float(or_adult_vs_lt3m),
        "atypical_adult_vs_lt3m_fisher_p": float(p_fisher_adult_lt3m),
        "atypical_adult_vs_lt3m_PR": float(pr_adult_vs_lt3m),
        "atypical_adult_vs_lt3m_PR_lo": float(pr_al_lo),
        "atypical_adult_vs_lt3m_PR_hi": float(pr_al_hi),
        "poststrat_weights": {"East": w_east, "Central": w_central, "West": w_west},
        "west_to_central_rr": float(rr_w_c_point),
        "national_hosp_poststrat_main_10k": tot_pt_main,
        "national_hosp_poststrat_main_lo_10k": float(np.percentile(tot_main_draws, 2.5)),
        "national_hosp_poststrat_main_hi_10k": float(np.percentile(tot_main_draws, 97.5)),
        "national_hosp_poststrat_low_10k": float(np.sum(pt_nat_low * pop8_2024) / 1e4),
        "national_hosp_poststrat_high_10k": float(np.sum(pt_nat_high * pop8_2024) / 1e4),
        "national_hosp_raw2city_10k": float(np.sum(pt_raw2 * pop8_2024) / 1e4),
        "national_hosp_poststrat_vs_raw2_ratio": tot_pt_main / float(np.sum(pt_raw2 * pop8_2024) / 1e4),
        "national_hosp_lt1_poststrat_10k": float((pt_nat_main[0] * pop8_2024[0] + pt_nat_main[1] * pop8_2024[1]) / 1e4),
        "national_hosp_lt1_poststrat_lo_10k": float(np.percentile(lt1_main_draws, 2.5)),
        "national_hosp_lt1_poststrat_hi_10k": float(np.percentile(lt1_main_draws, 97.5)),
        "national_hosp_lt1_share_pct": float((pt_nat_main[0] * pop8_2024[0] + pt_nat_main[1] * pop8_2024[1]) / 1e4 / tot_pt_main * 100.0),
        "regional_hosp_10k": {"East": east_hosp_pt, "Central": cent_hosp_pt, "West": west_hosp_pt},
        "regional_hosp_share_pct": {
            "East": east_hosp_pt / tot_pt_main * 100.0,
            "Central": cent_hosp_pt / tot_pt_main * 100.0,
            "West": west_hosp_pt / tot_pt_main * 100.0,
            "Central_plus_West": (cent_hosp_pt + west_hosp_pt) / tot_pt_main * 100.0,
        },
        "regional_extrapolation_sensitivity": reg_sens_rows,
    }


# ---------------------------------------------------------------------------
# Module M-D: China-International Hospitalization, U-Shaped Severity &
#             Capture-Recapture Underreporting Benchmark Synthesis
# ---------------------------------------------------------------------------
def run_module_md() -> Dict[str, object]:
    # 1. International infant (<1y / <6m) population hospitalization benchmarks
    intl_infant_hosp = pd.DataFrame([
        ("中国·义乌（主动，0～2m，2021—22）", "China", "0–2m", 343.67, 171.56, 614.92, "Dai 2025"),
        ("中国·永城（主动，0～2m，2021—22）", "China", "0–2m", 184.38, 59.87, 430.28, "Dai 2025"),
        ("中国·两市合并（主动，<1岁，2021—22）", "China", "<1y", 216.34, 157.80, 289.49, "Dai 2025"),
        ("荷兰全国（复燃，0～5m，2024）", "Europe", "0–5m", 304.0, np.nan, np.nan, "van Roon 2026"),
        ("荷兰全国（复燃，6～11m，2024）", "Europe", "6–11m", 92.0, np.nan, np.nan, "van Roon 2026"),
        ("澳大利亚（全国，<2m，2013—17）", "Oceania", "<2m", 143.2, np.nan, np.nan, "Marshall 2022"),
        ("澳大利亚（全国，2～3m，2013—17）", "Oceania", "2–3m", 137.8, np.nan, np.nan, "Marshall 2022"),
        ("德国（捕获再捕获，<1岁，2013—15）", "Europe", "<1y", 52.0, np.nan, np.nan, "Schielke 2018"),
        ("欧洲6国PERTINENT（主动，<1岁，2015—18）", "Europe", "<1y", 42.9, 12.9, 87.6, "Merdrignac 2021"),
        ("美国CDC（复燃，<6m，2024）", "Americas", "<6m", 28.52, np.nan, np.nan, "US CDC 2025"),
    ], columns=["site_label", "region_grp", "age_window", "hosp_rate_100k", "range_lo", "range_hi", "source"])
    intl_infant_hosp.to_csv(OUT_DIR / "ch4_md_intl_infant_hosp_benchmarks.csv", index=False)

    # 2. US CDC 2023 & 2024 U-shaped conditional hospitalization profile
    us_u_curve = pd.DataFrame([
        ("<6月龄", 0.25, 24.6, 24.0, 85.4, 33.4),
        ("6～11月龄", 0.75, 21.7, 7.3, 62.4, 11.2),
        ("1～6岁", 3.5, 9.2, 3.6, 28.7, 3.5),
        ("7～10岁", 8.5, 4.5, 1.3, 30.7, 1.4),
        ("11～19岁", 15.0, 3.8, 1.2, 39.5, 1.1),
        ("≥20岁", 45.0, 0.8, 10.6, 2.4, 10.3),
    ], columns=["age_band", "age_mid_y", "inc_2023", "hosp_pct_2023", "inc_2024", "hosp_pct_2024"])
    us_u_curve.to_csv(OUT_DIR / "ch4_md_us_cdc_ushaped_hosp.csv", index=False)

    # 3. Capture-Recapture & Active-vs-Passive Underreporting Benchmark Table
    underrep_df = pd.DataFrame([
        ("中国·天津社区（2010—2012）", "全人群主动症状监测 vs 医院被动报告", 16.22, "23.52 vs 1.45/10万；首诊误诊94.69%", "Huang 2015"),
        ("中国·天津社区（2010—2012）", "15～69岁主动症状监测 vs 医院被动报告", 43.08, "青少年与成人漏报最剧烈", "Huang 2015"),
        ("德国全国（2013—2015）", "<1岁婴儿百日咳住院捕获-再捕获", 1.64, "39%住院婴儿未向法定系统报告（52/10万）", "Schielke 2018"),
        ("加拿大安大略（2006—2015）", "<1岁住院/就诊病例捕获-再捕获", 2.70, "63%未上报公共卫生信息系统", "Crowcroft 2018"),
        ("加拿大安大略（2006—2015）", "≥1岁住院/就诊病例捕获-再捕获", 9.09, "89%未上报公共卫生信息系统", "Crowcroft 2018"),
        ("荷兰全国（1996—2014）", "<2岁百日咳死亡捕获-再捕获", 2.00, "估算16例 vs 通报8例/死因登记13例（1.2～2.0倍）", "van der Maas 2017"),
        ("荷兰全国（1996—2014）", "≥2岁百日咳死亡捕获-再捕获", 13.00, "估算26例 vs 死因登记2例/通报8例（3～13倍）", "van der Maas 2017"),
        ("中国·重庆单院PICU vs 全国（2013—2019）", "<120日龄重症死亡单院 vs 全国法定报告", 1.36, "单院PICU死亡15例 > 同期全国法定报告11例", "CPI 2026 / Liu 2020"),
    ], columns=["setting", "comparison", "underreporting_multiplier", "notes", "source"])
    underrep_df.to_csv(OUT_DIR / "ch4_md_underreporting_benchmarks.csv", index=False)

    return {
        "us_2024_adult_vs_adolescent_hosp_ratio": 10.3 / 1.1,
        "nl_2023_24_elderly_death_share_pct": 4.0 / 10.0 * 100.0,
        "germany_infant_hosp_underrep_pct": 39.0,
        "ontario_infant_underrep_pct": 63.0,
        "ontario_ge1y_underrep_pct": 89.0,
    }


def main() -> None:
    res_ma = run_module_ma()
    res_mb = run_module_mb()
    res_mc = run_module_mc()
    res_md = run_module_md()

    summary = {
        "module_ma_multitier_age_model": res_ma,
        "module_mb_infant_hosp_icu_model": res_mb,
        "module_mc_atypical_and_poststrat": res_mc,
        "module_md_intl_underreporting": res_md,
    }
    with open(OUT_DIR / "ch4_multicenter_burden_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Mirror core summary tables to data/tables/
    for fname in [
        "ch4_ma_standardized_age_rr_by_tier.csv",
        "ch4_mb_9prov_region_gradient.csv",
        "ch4_mb_9prov_dose_response.csv",
        "ch4_mc_poststrat_national_hosp_8groups.csv",
        "ch4_mc_atypical_symptom_age.csv",
    ]:
        df = pd.read_csv(OUT_DIR / fname)
        df.to_csv(TABLE_DIR / fname, index=False)

    print("=== MODULE M-A: Multi-Tier Hierarchical Log-Linear Model ===")
    print(f"Complete series: {res_ma['n_complete_series']} ({res_ma['n_unique_systems']} unique systems, N={res_ma['n_observations']} cells)")
    print(f"Tier x Age Interaction (21 series): F({res_ma['tier_x_age_df1']},{res_ma['tier_x_age_df2']}) = {res_ma['tier_x_age_F']:.2f}, P = {res_ma['tier_x_age_p_F']:.3e}; LRT chi2 = {res_ma['tier_x_age_LRT_chi2']:.2f}, P = {res_ma['tier_x_age_p_LRT']:.3e}")
    print(f"Hosp vs All Non-Hosp x Age (21 series): F(4,76) = {res_ma['hosp_vs_inc_x_age_F']:.2f}, P = {res_ma['hosp_vs_inc_x_age_p_F']:.4f}; LRT = {res_ma['hosp_vs_inc_x_age_LRT_chi2']:.2f}, P = {res_ma['hosp_vs_inc_x_age_p_LRT']:.4f}")
    c59 = res_ma["contrast_21ser_hosp_vs_resurg_5_9"]
    c59_s5 = res_ma["common_source_cr1_21ser"]["contrast_hosp_vs_resurg_5_9"]
    print(f"Pre-specified 5-9y Hosp vs Resurg (21 series): RR ratio = {c59['rr_ratio']:.4f}, OLS P={c59['p_ols']:.4e}, CR1(G=8) P={c59['p_cr1']:.4e}, CR1(G=5 sources)={c59_s5['ci95_cr1_lo']:.4f}-{c59_s5['ci95_cr1_hi']:.4f} (P={c59_s5['p_cr1']:.4f})")
    c8 = res_ma["collapsed_8sys"]
    c8_s5 = c8["common_source_cr1_5clusters"]["contrast_hosp_vs_resurg_5_9"]
    print(f"Collapsed 8 source-by-tier curves (40 cells, 5 common sources): Tier x Age F({c8['tier_x_age_df1']},{c8['tier_x_age_df2']})={c8['tier_x_age_F']:.2f} (P={c8['tier_x_age_p_F']:.4e}), Hosp vs AllNon F(4,{c8['hosp_vs_allnon_x_age_df2']})={c8['hosp_vs_allnon_x_age_F']:.2f} (P={c8['hosp_vs_allnon_x_age_p_F']:.4f}), 5-9y Hosp vs Resurg RR={c8['contrast_hosp_vs_resurg_5_9']['rr_ratio']:.4f} (OLS P={c8['contrast_hosp_vs_resurg_5_9']['p_ols']:.4f}, CR1 G=8 P={c8['contrast_hosp_vs_resurg_5_9']['p_cr1']:.4f}, CR1 G=5={c8_s5['ci95_cr1_lo']:.4f}-{c8_s5['ci95_cr1_hi']:.4f} P={c8_s5['p_cr1']:.4f})")
    print(f"Standardized 5-9y RR (vs <1y=1): Hospitalization = {res_ma['rr_5_9_hospitalization']:.4f}, Baseline Notif = {res_ma['rr_5_9_notif_baseline']:.4f}, Resurgence Notif = {res_ma['rr_5_9_notif_resurgence']:.4f} (Resurg/Hosp = {res_ma['resurg_vs_hosp_5_9_ratio']:.1f}x)")
    print("China 2024 vs 2021 expansion fold:")
    for b, d in res_ma["national_2024_vs_2021_expansion"].items():
        print(f"  {b}: {d['rate_2021']:.3f} -> {d['rate_2024']:.3f}/100k ({d['fold_2024_vs_2021']:.1f}x)")
    print(f"China 2024 6y peak = {res_ma['national_2024_peak_6y_cases']} (vs 2021 {res_ma['national_2021_6y_cases']}); Adults 30-39y = {res_ma['national_2024_adult_30_39_cases']}/{res_ma['national_2024_adult_total']} ({res_ma['national_2024_adult_30_39_share_pct']:.1f}%)")
    print(f"Chongqing shift: <1y {res_ma['chongqing_lt1_2013_19_pct']:.1f}% -> {res_ma['chongqing_lt1_2024_pct']:.1f}%, 5-18y {res_ma['chongqing_school_2013_19_pct']:.1f}% -> {res_ma['chongqing_school_2024_pct']:.1f}%")

    print("\n=== MODULE M-B: 9-Province + Multi-Center Infant Risk Decomposition ===")
    print(f"9-Prov (n=11,611): Hosp {res_mb['p9_total_hosp_pct']:.2f}%, ICU {res_mb['p9_total_icu_pct']:.2f}%, ICU|Hosp {res_mb['p9_total_cond_icu_pct']:.2f}%")
    print(f"East->Central->West divergence: Hosp chi2={res_mb['p9_region_hosp_chi2']:.2f} (P={res_mb['p9_region_hosp_p']:.2e}, Z={res_mb['p9_region_hosp_trend_Z']:.2f}) vs ICU chi2={res_mb['p9_region_icu_chi2']:.2f} (P={res_mb['p9_region_icu_p']:.3f})")
    print(f"Dose-response (0->3 doses): Hosp OR/dose={res_mb['p9_dose_hosp_or_per_dose']:.3f} ({res_mb['p9_dose_hosp_or_lo']:.3f}-{res_mb['p9_dose_hosp_or_hi']:.3f}, Z={res_mb['p9_dose_hosp_trend_Z']:.2f}); ICU OR/dose={res_mb['p9_dose_icu_or_per_dose']:.3f} ({res_mb['p9_dose_icu_or_lo']:.3f}-{res_mb['p9_dose_icu_or_hi']:.3f}, Z={res_mb['p9_dose_icu_trend_Z']:.2f}); ICU|Hosp OR/dose={res_mb['p9_dose_cond_icu_or_per_dose']:.3f} (0v3 PR={res_mb['p9_cond_icu_pr_0_vs_3_doses']:.2f})")
    print(f"Meta-analysis <1y Hosp: 9-prov 3-region pooled={res_mb['meta_china_9prov_3reg']['pooled_pct']:.1f}% (I2={res_mb['meta_china_9prov_3reg']['I2_pct']:.1f}%); 2 tertiary hosp PCR pooled={res_mb['meta_china_hosp_pcr']['pooled_pct']:.1f}%; <3m pooled={res_mb['meta_china_lt3m_2hosp']['pooled_pct']:.1f}%")

    print("\n=== MODULE M-C: Atypical Symptom Filtering & 3-Region Post-Stratified National Hospitalizations ===")
    print(f"Atypical symptom proportion: <3m {res_mc['atypical_lt3m_pct']:.2f}% -> 20-59y {res_mc['atypical_20_59y_pct']:.2f}% (log-age LRT chi2={res_mc['atypical_glm_lrt_chi2']:.2f}, P={res_mc['atypical_glm_lrt_p']:.4f}; adult vs <3m OR={res_mc['atypical_adult_vs_lt3m_OR']:.2f}, Fisher P={res_mc['atypical_adult_vs_lt3m_fisher_p']:.4f})")
    print(f"3-Region Post-Stratified National Hospitalization (2024 WPP pop): {res_mc['national_hosp_poststrat_main_10k']:.2f}万 (95% UI {res_mc['national_hosp_poststrat_main_lo_10k']:.2f}-{res_mc['national_hosp_poststrat_main_hi_10k']:.2f}万) [sensitivity {res_mc['national_hosp_poststrat_low_10k']:.2f}-{res_mc['national_hosp_poststrat_high_10k']:.2f}万] vs Raw 2-City {res_mc['national_hosp_raw2city_10k']:.2f}万 ({res_mc['national_hosp_poststrat_vs_raw2_ratio']:.2f}x)")
    print(f"  <1y infant hospitalizations: {res_mc['national_hosp_lt1_poststrat_10k']:.2f}万 (95% UI {res_mc['national_hosp_lt1_poststrat_lo_10k']:.2f}-{res_mc['national_hosp_lt1_poststrat_hi_10k']:.2f}万, {res_mc['national_hosp_lt1_share_pct']:.2f}%)")
    print(f"  Regional shares: East {res_mc['regional_hosp_10k']['East']:.2f}万 ({res_mc['regional_hosp_share_pct']['East']:.1f}%), Central {res_mc['regional_hosp_10k']['Central']:.2f}万 ({res_mc['regional_hosp_share_pct']['Central']:.1f}%), West {res_mc['regional_hosp_10k']['West']:.2f}万 ({res_mc['regional_hosp_share_pct']['West']:.1f}%), Central+West {res_mc['regional_hosp_share_pct']['Central_plus_West']:.2f}%")
    print("  Regional extrapolation sensitivity:")
    for row in res_mc["regional_extrapolation_sensitivity"]:
        print(f"    {row['scenario_key']:26s}: total={row['total_hosp_10k']:.2f}万, C+W={row['central_west_share_pct']:.2f}%, <1y C+W={row['lt1_central_west_share_pct']:.2f}%, 1-9y C+W={row['child_1_9y_central_west_share_pct']:.2f}%")


if __name__ == "__main__":
    main()
