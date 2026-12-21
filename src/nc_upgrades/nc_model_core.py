#!/usr/bin/env python3
"""
Shared Mechanistic, Serodynamic & Generative-Likelihood Core for NC Quantitative Upgrades.

Self-contained inside `src/nc_upgrades/` so zero files or bytecode caches are ever written
to `src/core/` or `results/dynamic_burden/`.

Implements:
  1. Read-only data loaders for China UN WPP 2024 demography (2003–2050 + single-age 0..100
     extended cleanly through 2033), reciprocal 4-setting Prem 2021 contact matrices,
     ECDC Model-4 & Serion-2008 multi-cutoff daily antibody kernels (5, 40, 80, 100 IU/mL),
     vaccine-induced anti-PT IgG decay kernels, 32 empirical serology strata, and 192 monthly
     statutory surveillance notifications (2010–2025).
  2. Numba-accelerated RK4 8-age-group SVEIARS–SIRWS ODE kernel supporting both historical
     (1955–2025) dynamics and prospective 2025–2032 immunization schedule switching
     (S0: 3-4-5-18m DTaP + 6y DT vs S1: 2-4-6-18m DTaP + 6y DTaP school-entry booster).
  3. Exact 163-node Lagrangian birth-cohort daily convolution AND Eulerian fixed-age daily
     convolution (for non-equilibrium cohort-aging bias benchmarking).
  4. Exact closed-form Aumann–Shapley 4-way Dynamic Time-Varying PPV decomposition:
       PPV(a, t; c) -> {recent_inf_<1y, residual_inf_1_10y, immune_boost_W_to_R, assay_bg_b0}.
  5. Principled Generative Joint Log-Likelihood:
       - Negative Binomial (NB2) monthly notification likelihood with analytic-gradient
         monotone 4-era diagnostic capture rho(t) (strictly constant after May 2024).
       - Overdispersed Beta-Binomial cross-period serology likelihood across 32 strata.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numba as nb
import numpy as np
import pandas as pd
import yaml
from scipy import optimize, special, stats

ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".bp_serology_root").is_file())
TABLES = ROOT / "data/tables"
FUSION_DIR = ROOT / "results/fusion"
MC_DIR = ROOT / "results/multicenter_burden"
SHARED_CN = ROOT / "data/surveillance/unified"
UNIFIED_MONTHLY_CSV = SHARED_CN / "china_pertussis_monthly_2010_2025_unified.csv"
UNIFIED_AGE5_CSV = SHARED_CN / "china_pertussis_age_year_2010_2024_5bands.csv"
UNIFIED_AGE8_CSV = SHARED_CN / "china_pertussis_age_year_2010_2024_8groups.csv"
UNIFIED_AGE19_CSV = SHARED_CN / "china_pertussis_age_year_2004_2025_19groups.csv"
UNIFIED_RECON_CSV = SHARED_CN / "china_pertussis_surveillance_reconciliation_2004_2025.csv"
FULLTEXT_SERO_CSV = TABLES / "nc_china_fulltext_serology_2015_2025.csv"
SHANDONG_SERIAL_CSV = TABLES / "nc_china_shandong_serial_2017_2024.csv"
VAX_AUDIT_CSV = TABLES / "nc_china_vaccine_age_confounding_audit.csv"
S16_CFG = ROOT / "data/demography_contact"
WPP_SINGLE_AGE_CSV = S16_CFG / "china_single_age_source.csv"

NC_OUT_DIR = ROOT / "results/nc_upgrades"
NC_OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_KEYS = [
    "infant_0_2m", "infant_3_11m", "child_1_4y", "child_5_9y",
    "adolescent_10_17y", "young_adult_18_39y", "middle_adult_40_64y", "elderly_65plus",
]
AGE_LABELS_EN = [
    "0-2m", "3-11m", "1-4y", "5-9y",
    "10-17y", "18-39y", "40-64y", ">=65y",
]
N_AGE = 8

AGE_BIN_EDGES = np.array([0.0, 0.25, 1.0, 5.0, 10.0, 18.0, 40.0, 65.0, 101.0], dtype=np.float64)
AGE_DUR_YR = np.array([0.25, 0.75, 4.0, 5.0, 8.0, 22.0, 25.0, 15.0], dtype=np.float64)
AGE_DUR_D = AGE_DUR_YR * 365.25
AGING_RATE = 1.0 / AGE_DUR_D

# Biological constants (shared across Ch4/Ch7 SVEIARS-SIRWS kernel)
SIGMA = 1.0 / 9.0
GAMMA_I = 1.0 / 24.0
GAMMA_A = 1.0 / 17.3
RHO_A_BASE = 0.35
VE_SUS = 0.15
VE_SYM = 0.8670588235
VE_INF = 0.25
W_VAX = 1.0 / 798.0
ETA_BOOST_BASE = 0.70
S_W_BASE = 0.35

# Origins: 0=S, 1=V1_rec, 2=V1_wan, 3=V2_rec, 4=V2_wan, 5=V3_rec, 6=V3_wan
THETA_ORIG = np.array([0.0, 0.45, 0.45 * 0.35, 0.75, 0.75 * 0.35, 1.0, 0.35], dtype=np.float64)
SUS_ORIG = 1.0 - VE_SUS * THETA_ORIG
INF_ORIG = 1.0 - VE_INF * THETA_ORIG
P_SYM_0 = np.array([0.75, 0.65, 0.45, 0.40, 0.28, 0.20, 0.18, 0.25], dtype=np.float64)
P_SYM_8x7 = np.clip(P_SYM_0[:, None] * (1.0 - VE_SYM * THETA_ORIG[None, :]), 0.0, 1.0)

# Pre-2025 Schedule S0: 3-4-5-18m DTaP + 6y DT (no pertussis component at 6y)
VAX_COV_S0 = np.array([0.0, 0.865485, 0.90896, 0.84968, 0.66196, 0.20, 0.12, 0.08], dtype=np.float64)
TGT_DIST_S0 = np.zeros((8, 7), dtype=np.float64)
TGT_DIST_S0[1, 1], TGT_DIST_S0[1, 3], TGT_DIST_S0[1, 5] = 0.25, 0.35, 0.40
TGT_DIST_S0[2, 5], TGT_DIST_S0[2, 6] = 0.65, 0.35
TGT_DIST_S0[3, 5], TGT_DIST_S0[3, 6] = 0.50, 0.50
TGT_DIST_S0[4, 5], TGT_DIST_S0[4, 6] = 0.30, 0.70
TGT_DIST_S0[5, 5], TGT_DIST_S0[5, 6] = 0.10, 0.90
TGT_DIST_S0[6, 5], TGT_DIST_S0[6, 6] = 0.05, 0.95
TGT_DIST_S0[7, 5], TGT_DIST_S0[7, 6] = 0.03, 0.97

# Post-2025 Schedule S1: 2-4-6-18m DTaP + 6y DTaP booster (effective Jan 1, 2025)
#   - 0-2m (a=0): VAX_COV_S1[0]=0.0 (no target-relaxation double-counting); Dose-1 advancement
#     from 3m to 2m is driven solely by explicit fl_2m with a 14-day post-Dose-1 immune lag
#     (protected fraction 0.92 * 16/90 = 0.1636 of 0-2m person-time).
#   - 3-11m (a=1): modest 2-4-6m timeliness gain (vcov=0.88; 0.15 V1_rec, 0.35 V2_rec, 0.50 V3_rec).
#   - Ages >=1y (a>=2): identical to S0 so 6y booster protection enters solely via explicit
#     age-6 cohort flow in 5-9y (a=3) into temporary V_bster (idx 30, 2.18y -> V3_wan) and V3_rec,
#     propagating naturally into 10-17y via demographic cohort aging (zero premature leakage).
VAX_COV_S1 = VAX_COV_S0.copy()
VAX_COV_S1[1] = 0.8800
TGT_DIST_S1 = TGT_DIST_S0.copy()
TGT_DIST_S1[1, 1], TGT_DIST_S1[1, 3], TGT_DIST_S1[1, 5] = 0.15, 0.35, 0.50

SEAS_AMP = 0.2993511246984506
SEAS_PHASE = 155.33919112558587
IMPORT_RATE_PER_100K_YR = 0.20
IMPORT_AGE_W = np.array([0.02, 0.05, 0.12, 0.13, 0.20, 0.23, 0.16, 0.09], dtype=np.float64)
B0_DEFAULT = 0.0025

STUDY_SURVEY_YEAR = {
    "Yao2017_CQ": 2015.50,
    "Zhang2022_SX": 2017.50,
    "Chen2022_JSA": 2019.50,
    "Zhang2025_SD_Serial": 2019.80,
    "Sun2024_JS": 2020.80,
    "Liu2024_HZ": 2023.75,
    "Xu2026_JS6": 2024.35,
    "Yuan2026_WJ": 2024.55,
    "Liu2026_HN": 2024.55,
    "Zhang2026_SD6": 2024.92,
    "Li2025_BJ8": 2024.96,
}

SERO_AGE_BOUNDS = {
    "JS_2019_22_5_9": (5.0, 10.0),
    "JS_2019_22_10_14": (10.0, 15.0),
    "JS_2019_22_15p": (15.0, 101.0),
    "SX_2017_18_39": (18.0, 40.0),
    "SX_2017_40_59": (40.0, 60.0),
    "CQ_2015_5_6": (5.0, 7.0),
    "CQ_2015_7_14": (7.0, 15.0),
    "CQ_2015_15_19": (15.0, 20.0),
    "CQ_2015_20p": (20.0, 101.0),
    "JSA_2018_21_15_19": (15.0, 20.0),
    "JSA_2018_21_20_39": (20.0, 40.0),
    "JSA_2018_21_40p": (40.0, 101.0),
    "HZ_2023_5_9": (5.0, 10.0),
    "HZ_2023_10_19": (10.0, 20.0),
    "HZ_2023_20_39": (20.0, 40.0),
    "HZ_2023_40_49": (40.0, 50.0),
    "HZ_2023_50p": (50.0, 101.0),
    "SD_2018_21_ge3": (3.0, 101.0),
    "JS6_2024_5_9": (5.0, 10.0),
    "JS6_2024_10_14": (10.0, 15.0),
    "JS6_2024_15_19": (15.0, 20.0),
    "JS6_2024_20_39": (20.0, 40.0),
    "JS6_2024_40_49": (40.0, 50.0),
    "JS6_2024_50p": (50.0, 101.0),
    "SD6_2024_all": (0.0, 101.0),
    "BJ8_2024_25_all": (0.0, 101.0),
    "WJ_2024_6_9": (6.0, 10.0),
    "WJ_2024_10_14": (10.0, 15.0),
    "WJ_2024_15_19": (15.0, 20.0),
    "WJ_2024_20_39": (20.0, 40.0),
    "WJ_2024_40p": (40.0, 101.0),
    "HN_2024_ge3": (3.0, 101.0),
}


def build_cohort_age_grid(kernel_len: int = 3653) -> Dict[str, np.ndarray]:
    """Build 163-node Lagrangian birth-cohort quadrature grid & lag-segment lookup tables."""
    x_list, ai_list, sf_list = [], [], []
    for m in range(12):
        x_list.append((m + 0.5) / 12.0)
        ai_list.append(0)
        sf_list.append(1.0 / 12.0)
    for k in range(1, 18):
        for q in range(4):
            x_list.append(k + (q + 0.5) / 4.0)
            ai_list.append(k)
            sf_list.append(0.25)
    for k in range(18, 101):
        x_list.append(k + 0.5)
        ai_list.append(k)
        sf_list.append(1.0)

    x_nodes = np.array(x_list, dtype=np.float64)
    age_int = np.array(ai_list, dtype=np.int64)
    sub_frac = np.array(sf_list, dtype=np.float64)
    n_nodes = len(x_nodes)

    seg_a = np.zeros((n_nodes, 8), dtype=np.int64)
    seg_lo = np.zeros((n_nodes, 8), dtype=np.int64)
    seg_hi = np.zeros((n_nodes, 8), dtype=np.int64)
    seg_n = np.zeros(n_nodes, dtype=np.int64)

    def _age_to_bin(val: float) -> int:
        for a in range(8):
            if AGE_BIN_EDGES[a] <= val < AGE_BIN_EDGES[a + 1]:
                return a
        return 7

    for i, x in enumerate(x_nodes):
        max_tau = min(kernel_len - 1, int(math.floor(x * 365.25)))
        cur_a = _age_to_bin(x)
        cur_lo = 0
        s_cnt = 0
        for tau in range(1, max_tau + 1):
            a_p = _age_to_bin(x - tau / 365.25)
            if a_p != cur_a:
                seg_a[i, s_cnt] = cur_a
                seg_lo[i, s_cnt] = cur_lo
                seg_hi[i, s_cnt] = tau
                s_cnt += 1
                cur_a = a_p
                cur_lo = tau
        seg_a[i, s_cnt] = cur_a
        seg_lo[i, s_cnt] = cur_lo
        seg_hi[i, s_cnt] = max_tau + 1
        seg_n[i] = s_cnt + 1

    return {
        "x_nodes": x_nodes,
        "age_int": age_int,
        "sub_frac": sub_frac,
        "seg_a": seg_a,
        "seg_lo": seg_lo,
        "seg_hi": seg_hi,
        "seg_n": seg_n,
    }


def make_interval_node_weights(
    cohort_grid: Dict[str, np.ndarray],
    p101: np.ndarray,
    age_lo: float,
    age_hi: float,
) -> np.ndarray:
    x = cohort_grid["x_nodes"]
    mask = (x >= age_lo) & (x < age_hi)
    w = np.where(mask, p101[cohort_grid["age_int"]] * cohort_grid["sub_frac"], 0.0)
    tot = float(w.sum())
    assert tot > 0.0, f"Zero population weight for interval [{age_lo}, {age_hi})"
    return w / tot


def make_age8_node_weight_matrix(
    cohort_grid: Dict[str, np.ndarray],
    p101: np.ndarray,
) -> np.ndarray:
    W = np.zeros((N_AGE, len(cohort_grid["x_nodes"])), dtype=np.float64)
    for a in range(N_AGE):
        W[a] = make_interval_node_weights(
            cohort_grid, p101, float(AGE_BIN_EDGES[a]), float(AGE_BIN_EDGES[a + 1])
        )
    return W


def balance_reciprocity(C: np.ndarray, pop: np.ndarray) -> np.ndarray:
    tot = pop[:, None] * C
    sym = 0.5 * (tot + tot.T)
    return sym / pop[:, None]


def load_wpp2024_single_age(year: int) -> np.ndarray:
    wpp = pd.read_csv(WPP_SINGLE_AGE_CSV)
    sub = wpp[(wpp["Time"] == year) & (wpp["Variant"] == "Medium")].copy()
    sub["age"] = pd.to_numeric(sub["AgeGrpStart"], errors="coerce")
    arr = np.zeros(101, dtype=np.float64)
    for _, r in sub.dropna(subset=["age"]).iterrows():
        a = int(r["age"])
        if 0 <= a <= 100:
            arr[a] = float(r["PopTotal"]) * 1000.0
    return arr


def build_extended_single_age_2010_2033(demo: Dict[str, object]) -> Dict[int, np.ndarray]:
    """Load UN WPP 2024 single-age populations (2010-2025) and project 2026-2033
    by advancing single-year birth cohorts and matching UN WPP 2024 8-group totals."""
    wpp_101 = {yr: load_wpp2024_single_age(yr) for yr in range(2010, 2026)}
    yrs_arr = demo["years"]
    pop_by_yr = demo["pop_by_yr"]
    births_by_yr = demo["births_by_yr"]

    prev = wpp_101[2025].copy()
    for yr in range(2026, 2034):
        idx = int(np.where(yrs_arr == yr)[0][0])
        p8_tgt = pop_by_yr[idx]
        b_yr = births_by_yr[idx]
        nxt = np.zeros(101, dtype=np.float64)
        nxt[0] = b_yr
        nxt[1:100] = prev[0:99]
        nxt[100] = prev[99] + 0.82 * prev[100]
        # Re-scale each block to exact UN WPP 8-age-group trajectory in country_profiles.yaml
        nxt[0] = p8_tgt[0] + p8_tgt[1]
        for sl, tgt in [
            (slice(1, 5), p8_tgt[2]),
            (slice(5, 10), p8_tgt[3]),
            (slice(10, 18), p8_tgt[4]),
            (slice(18, 40), p8_tgt[5]),
            (slice(40, 65), p8_tgt[6]),
            (slice(65, 101), p8_tgt[7]),
        ]:
            s_cur = float(nxt[sl].sum())
            if s_cur > 0.0:
                nxt[sl] *= tgt / s_cur
        wpp_101[yr] = nxt
        prev = nxt
    return wpp_101


def wpp_to_8groups(p101: np.ndarray) -> np.ndarray:
    return np.array([
        0.25 * p101[0],
        0.75 * p101[0],
        p101[1:5].sum(),
        p101[5:10].sum(),
        p101[10:18].sum(),
        p101[18:40].sum(),
        p101[40:65].sum(),
        p101[65:].sum(),
    ], dtype=np.float64)


def load_china_demography_and_contacts() -> Dict[str, object]:
    with (S16_CFG / "country_profiles.yaml").open("r", encoding="utf-8") as f:
        chn = yaml.safe_load(f)["China"]

    pop_2024 = np.array([float(chn["population"][k]) for k in AGE_KEYS], dtype=np.float64)
    dt = chn["demography_trajectory"]
    years = np.array(dt["years"], dtype=np.int64)
    pop_by_yr = np.zeros((len(years), N_AGE), dtype=np.float64)
    births_by_yr = np.zeros(len(years), dtype=np.float64)
    for i, yr in enumerate(years):
        for a, k in enumerate(AGE_KEYS):
            yr_dict = dt["population_by_year"][k]
            pop_by_yr[i, a] = float(yr_dict.get(int(yr), yr_dict.get(str(yr))))
        births_by_yr[i] = float(dt["births_by_year"].get(int(yr), dt["births_by_year"].get(str(yr))))

    C_all = balance_reciprocity(np.array(chn["contact_matrix"], dtype=np.float64), pop_2024)

    prem = pd.read_csv(TABLES / "ch7_prem2021_china_contact_matrix.csv")
    prem_ids = [
        "m00_01", "m02_03", "m04_05", "m06_11",
        "y01_02", "y03_04", "y05_06", "y07_09",
        "y10_14", "y15_19", "y20_39", "y40_plus",
    ]
    W_map = np.zeros((N_AGE, 12), dtype=np.float64)
    W_map[0, 0], W_map[0, 1] = 2.0 / 3.0, 1.0 / 3.0
    W_map[1, 1], W_map[1, 2], W_map[1, 3] = 1.0 / 9.0, 2.0 / 9.0, 6.0 / 9.0
    W_map[2, 4], W_map[2, 5] = 0.5, 0.5
    W_map[3, 6], W_map[3, 7] = 0.4, 0.6
    W_map[4, 8], W_map[4, 9] = 5.0 / 8.0, 3.0 / 8.0
    W_map[5, 9], W_map[5, 10] = 2.0 / 22.0, 20.0 / 22.0
    W_map[6, 11] = 1.0
    W_map[7, 11] = 1.0

    w_4064 = pop_2024[6] / (pop_2024[6] + pop_2024[7])
    M_col = np.zeros((12, N_AGE), dtype=np.float64)
    M_col[0, 0] = 1.0
    M_col[1, 0], M_col[1, 1] = 0.5, 0.5
    M_col[2, 1] = 1.0
    M_col[3, 1] = 1.0
    M_col[4, 2] = 1.0
    M_col[5, 2] = 1.0
    M_col[6, 3] = 1.0
    M_col[7, 3] = 1.0
    M_col[8, 4] = 1.0
    M_col[9, 4], M_col[9, 5] = 0.6, 0.4
    M_col[10, 5] = 1.0
    M_col[11, 6], M_col[11, 7] = w_4064, 1.0 - w_4064

    setting_raw = {}
    for st in ["home", "school", "work", "other"]:
        sub = prem[prem["setting"] == st].pivot(index="age_id_from", columns="age_id_to", values="contact_rate")
        P12 = sub.loc[prem_ids, prem_ids].to_numpy(dtype=np.float64)
        setting_raw[st] = balance_reciprocity(W_map @ P12 @ M_col, pop_2024)

    C_sum_raw = sum(setting_raw.values())
    C_set = {}
    for st in ["home", "school", "work", "other"]:
        share = np.divide(setting_raw[st], np.maximum(C_sum_raw, 1e-12))
        C_set[st] = balance_reciprocity(C_all * share, pop_2024)
    C_set["other"] = balance_reciprocity(
        np.maximum(C_all - (C_set["home"] + C_set["school"] + C_set["work"]), 0.0),
        pop_2024,
    )

    tau_unvac = P_SYM_0 * (1.0 / GAMMA_I) + (1.0 - P_SYM_0) * RHO_A_BASE * (1.0 / GAMMA_A)
    r0_per_beta = float(np.max(np.abs(np.linalg.eigvals(C_all * tau_unvac[None, :]))))

    return {
        "years": years,
        "pop_by_yr": pop_by_yr,
        "births_by_yr": births_by_yr,
        "pop_2024": pop_2024,
        "C_all": C_all,
        "C_home": C_set["home"],
        "C_school": C_set["school"],
        "C_work_other": C_set["work"] + C_set["other"],
        "r0_per_beta": r0_per_beta,
    }


def load_daily_antibody_kernels() -> Dict[str, object]:
    """Load daily ECDC Model-4 & Serion-2008 antibody exceedance kernels at 5, 40, 80, 100 IU/mL,
    plus acellular DTaP vaccine-induced anti-PT IgG decay kernels for prospective OSSE."""
    ecdc = pd.read_csv(TABLES / "ch4_ecdc_model4_response_categories.csv").sort_values(
        "days_since_source_model_origin"
    )
    days = ecdc["days_since_source_model_origin"].to_numpy(dtype=np.float64)
    p40 = 1.0 - ecdc["p_le40"].to_numpy(dtype=np.float64)
    p80 = ecdc["p_gt80_le100"].to_numpy(dtype=np.float64) + ecdc["p_gt100"].to_numpy(dtype=np.float64)
    p100 = ecdc["p_gt100"].to_numpy(dtype=np.float64)

    # Derive >=5 IU/mL tail directly from ECDC Model-4 median & 95% response quantiles
    med = np.maximum(ecdc["concentration_median"].to_numpy(dtype=np.float64), 1e-4)
    q025 = np.maximum(ecdc["concentration_p025"].to_numpy(dtype=np.float64), 1e-5)
    q975 = np.maximum(ecdc["concentration_p975"].to_numpy(dtype=np.float64), 1e-3)
    mu_ln = np.log(med)
    sig_ln = np.maximum((np.log(q975) - np.log(q025)) / (2.0 * 1.959963984540054), 0.25)
    p5_raw = 1.0 - stats.norm.cdf((math.log(5.0) - mu_ln) / sig_ln)
    p5 = np.clip(np.maximum(p5_raw, p40), 0.0, 1.0)
    p5[0] = 0.0

    grid_d = np.arange(0, 3653, dtype=np.float64)
    k5 = np.interp(grid_d, days, p5)
    k40 = np.interp(grid_d, days, p40)
    k80 = np.interp(grid_d, days, p80)
    k100 = np.interp(grid_d, days, p100)
    mu_daily = np.interp(grid_d, days, mu_ln)
    sig_daily = np.interp(grid_d, days, sig_ln)

    with (FUSION_DIR / "ch4_m2_summary_metrics.json").open("r", encoding="utf-8") as f:
        m2_sum = json.load(f)
    serion_ratio = float(m2_sum["kernels"]["serion_100_scale_ratio"])

    # Serion-2008 scaled kernels preserve strict cutoff ordering 1 >= k5_s >= k40_s >= k80_s >= k100_s
    k100_s = k100 * serion_ratio
    k80_s = k80 * serion_ratio
    k40_s = k40 * serion_ratio
    # For >=5 IU/mL low threshold, assay scale shift corresponds to delta_ln derived from 100 IU/mL tail
    k5_s = np.clip(np.maximum(k5 * (0.65 + 0.35 * serion_ratio), k40_s), 0.0, 1.0)

    # Empirically calibrated acellular DTaP booster anti-PT IgG decay kernel K_vax(tau):
    # Least-squares power-law fit to multi-cohort human booster kinetics:
    #   - 1-month peak GMC ~133 IU/mL (Quadracel 4-6y FDA 120.7; Versteegen 2021 EBioMedicine 7-10y 147 IU/mL)
    #   - Post-4th-dose Euroimmun China persistence (Li et al. 2025 Beijing Table 4: <1y 27.9, 1y 13.9, 2y 8.8 IU/mL)
    #   - 2-3y decay ratios (~3.5% and ~2.0% of peak, Madhi et al.) & >12m >=100 tail -> 0 (Hallander 2009; Guiso 2011)
    # Yields A=334.4 IU/mL, alpha=1.024, tau0=18.93 d, sig_vax=0.85 (mean >=100 dwell 0.171 yr, >=40 0.510 yr).
    rise_v = 1.0 - np.exp(-grid_d / 7.0)
    mu_vax = np.log(334.37) - 1.024 * np.log1p(grid_d / 18.93)
    sig_vax = 0.85
    kv100 = rise_v * (1.0 - stats.norm.cdf((math.log(100.0) - mu_vax) / sig_vax))
    kv80 = rise_v * (1.0 - stats.norm.cdf((math.log(80.0) - mu_vax) / sig_vax))
    kv40 = rise_v * (1.0 - stats.norm.cdf((math.log(40.0) - mu_vax) / sig_vax))
    kv5 = rise_v * (1.0 - stats.norm.cdf((math.log(5.0) - mu_vax) / sig_vax))
    kv100[0] = kv80[0] = kv40[0] = kv5[0] = 0.0

    nom_dict = {5: k5, 40: k40, 80: k80, 100: k100}
    ser_dict = {5: k5_s, 40: k40_s, 80: k80_s, 100: k100_s}
    vax_dict = {5: kv5, 40: kv40, 80: kv80, 100: kv100}

    return {
        "serion_ratio": serion_ratio,
        "nominal_ecdc": nom_dict,
        "serion_2008_scaled": ser_dict,
        "serion_2008": ser_dict,  # convenient alias
        "dtap_vaccine_pt": vax_dict,
        "ecdc_mu_ln_daily": mu_daily,
        "ecdc_sig_ln_daily": sig_daily,
        "vax_mu_ln_daily": mu_vax,
        "vax_sig_ln": sig_vax,
        "omega_yr": {
            "nominal_ecdc": {c: float(v.sum() / 365.25) for c, v in nom_dict.items()},
            "serion_2008_scaled": {c: float(v.sum() / 365.25) for c, v in ser_dict.items()},
            "serion_2008": {c: float(v.sum() / 365.25) for c, v in ser_dict.items()},
            "dtap_vaccine_pt": {c: float(v.sum() / 365.25) for c, v in vax_dict.items()},
        },
        "omega_lt1y_yr": {
            "nominal_ecdc": {c: float(v[:365].sum() / 365.25) for c, v in nom_dict.items()},
            "serion_2008_scaled": {c: float(v[:365].sum() / 365.25) for c, v in ser_dict.items()},
            "serion_2008": {c: float(v[:365].sum() / 365.25) for c, v in ser_dict.items()},
        },
    }


def _build_legacy32_sero_records(
    cohort_grid: Dict[str, np.ndarray],
    wpp_101: Dict[int, np.ndarray],
) -> List[Dict[str, object]]:
    sero_df = pd.read_csv(FUSION_DIR / "ch4_m2_serology_inputs_audit.csv")
    w_cols = [f"w_{k}" for k in AGE_KEYS]
    recs: List[Dict[str, object]] = []
    for _, r in sero_df.iterrows():
        oid = str(r["obs_id"])
        sid = str(r["study_id"])
        s_yr = float(STUDY_SURVEY_YEAR[sid])
        wpp_yr = min(max(int(math.floor(s_yr)), 2010), 2025)
        age_lo, age_hi = SERO_AGE_BOUNDS[oid]
        node_w = make_interval_node_weights(cohort_grid, wpp_101[wpp_yr], age_lo, age_hi)
        recs.append({
            "obs_id": oid,
            "study_id": sid,
            "province": "China_mixed",
            "assay_family": "Mixed_WHO_IU",
            "era": str(r["era"]),
            "survey_yr": s_yr,
            "wpp_yr": wpp_yr,
            "age_lo": age_lo,
            "age_hi": age_hi,
            "cutoff": int(r["cutoff_iu_ml"]),
            "k_pos": float(r["k_pos"]),
            "n_tot": float(r["n_tot"]),
            "obs_pct": float(r["obs_pos_pct"]),
            "prov_to_nat_inc_ratio": 1.0,
            "is_shandong_serial": sid in ("Zhang2025_SD_Serial", "Zhang2026_SD6"),
            "weights": r[w_cols].to_numpy(dtype=np.float64),
            "node_weights": node_w,
            "strict_age_matched": bool(r["strict_age_matched"]),
        })
    return recs


def _build_fulltext_sero_records(
    cohort_grid: Dict[str, np.ndarray],
    wpp_101: Dict[int, np.ndarray],
) -> List[Dict[str, object]]:
    """Load the 107 exact-integer full-text vaccine-screened serology strata (N = 41,965)."""
    if not FULLTEXT_SERO_CSV.is_file():
        raise FileNotFoundError(
            f"Missing curated full-text serology table: {FULLTEXT_SERO_CSV}. "
            "Run `python3 src/nc_upgrades/u00_curate_fulltext_serology.py` first."
        )
    sero_df = pd.read_csv(FULLTEXT_SERO_CSV)
    w_cols = [f"w_{k}" for k in AGE_KEYS]
    recs: List[Dict[str, object]] = []
    for _, r in sero_df.iterrows():
        s_yr = float(r["mid_year"])
        wpp_yr = min(max(int(round(s_yr)), 2010), 2025)
        age_lo = float(r["age_lo_yr"])
        age_hi = min(101.0, float(int(r["age_hi_incl_yr"]) + 1))
        node_w = make_interval_node_weights(cohort_grid, wpp_101[wpp_yr], age_lo, age_hi)
        w8 = r[w_cols].to_numpy(dtype=np.float64)
        recs.append({
            "obs_id": str(r["obs_id"]),
            "study_id": str(r["study_id"]),
            "province": str(r["province"]),
            "assay_family": str(r["assay_family"]),
            "era": str(r["era"]),
            "survey_yr": s_yr,
            "wpp_yr": wpp_yr,
            "age_lo": age_lo,
            "age_hi": age_hi,
            "age_label_raw": str(r["age_label_raw"]),
            "cutoff": int(r["cutoff_iu_ml"]),
            "k_pos": float(int(r["k_pos"])),
            "n_tot": float(int(r["n_tot"])),
            "obs_pct": float(r["obs_pos_pct"]),
            "prov_to_nat_inc_ratio": float(r["prov_to_nat_inc_ratio"]),
            "is_shandong_serial": bool(r["is_shandong_serial"]),
            "weights": w8,
            "node_weights": node_w,
            "strict_age_matched": bool(np.max(w8) > 0.999),
        })
    return recs


def _load_age8_notifications_2010_2025(
    wpp_101: Dict[int, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 2010–2025 annual 8-age-group statutory cases (16 x 8) and 5-band exact cases (16 x 5).
    2010–2024 come directly from `china_pertussis_age_year_2010_2024_8groups.csv`;
    2025 comes from finalized 19-group NNDRS counts (`33,364` cases) mapped consistently."""
    g8_df = pd.read_csv(UNIFIED_AGE8_CSV).sort_values(["year", "order"])
    years_16 = np.arange(2010, 2026, dtype=np.int64)
    cases_8 = np.zeros((16, 8), dtype=np.float64)
    for idx_y, yr in enumerate(range(2010, 2025)):
        sub = g8_df[g8_df["year"] == yr].sort_values("order")
        cases_8[idx_y] = sub["cases"].to_numpy(dtype=np.float64)

    g19_df = pd.read_csv(UNIFIED_AGE19_CSV)
    s24 = g19_df[(g19_df["year"] == 2024) & (g19_df["age_group"] != "unknown")].set_index("age_group")["cases"]
    s25 = g19_df[(g19_df["year"] == 2025) & (g19_df["age_group"] != "unknown")].set_index("age_group")["cases"]

    # Map 2025 19-groups -> 8 model groups preserving exact 2024 within-bracket single-age hazard ratios + WPP 2025 demography
    c24_8 = cases_8[14]  # 2024 8-group exact reference
    p24 = wpp_101[2024]
    p25 = wpp_101[2025]

    # Split 0-1y (ages 0 and 1) into 0-2m, 3-11m, and 1y
    c24_1y = c24_8[2] - float(s24["2-4"])
    r02_24 = c24_8[0] / max(0.25 * p24[0], 1.0)
    r311_24 = c24_8[1] / max(0.75 * p24[0], 1.0)
    r1y_24 = max(c24_1y, 1.0) / max(p24[1], 1.0)
    w_01 = np.array([r02_24 * 0.25 * p25[0], r311_24 * 0.75 * p25[0], r1y_24 * p25[1]])
    w_01 /= np.sum(w_01)
    c25_01 = float(s25["0-1"]) * w_01

    # Split 15-19y into 15-17y and 18-19y using WPP 2025 single-age weights
    f_15_17 = float(p25[15:18].sum() / max(p25[15:20].sum(), 1.0))
    c25_15_17 = float(s25["15-19"]) * f_15_17
    c25_18_19 = float(s25["15-19"]) * (1.0 - f_15_17)

    cases_8[15, 0] = c25_01[0]
    cases_8[15, 1] = c25_01[1]
    cases_8[15, 2] = c25_01[2] + float(s25["2-4"])
    cases_8[15, 3] = float(s25["5-9"])
    cases_8[15, 4] = float(s25["10-14"]) + c25_15_17
    cases_8[15, 5] = c25_18_19 + float(s25[["20-24", "25-29", "30-34", "35-39"]].sum())
    cases_8[15, 6] = float(s25[["40-44", "45-49", "50-54", "55-59", "60-64"]].sum())
    cases_8[15, 7] = float(s25[["65-69", "70-74", "75-79", "80-84", "85+"]].sum())

    # Exact 5-band cases (0-4y, 5-9y, 10-19y, 20-59y, >=60y) with ZERO sub-bracket splitting across 2010-2025
    cases_5 = np.zeros((16, 5), dtype=np.float64)
    for idx_y, yr in enumerate(range(2010, 2026)):
        sy = g19_df[(g19_df["year"] == yr) & (g19_df["age_group"] != "unknown")].set_index("age_group")["cases"]
        cases_5[idx_y, 0] = float(sy[["0-1", "2-4"]].sum())
        cases_5[idx_y, 1] = float(sy["5-9"])
        cases_5[idx_y, 2] = float(sy[["10-14", "15-19"]].sum())
        cases_5[idx_y, 3] = float(
            sy[["20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59"]].sum()
        )
        cases_5[idx_y, 4] = float(sy[["60-64", "65-69", "70-74", "75-79", "80-84", "85+"]].sum())

    return years_16, cases_8, cases_5


def load_empirical_targets(
    demo: Optional[Dict[str, object]] = None,
    *,
    use_fulltext_serology: bool = True,
) -> Dict[str, object]:
    if demo is None:
        demo = load_china_demography_and_contacts()
    cohort_grid = build_cohort_age_grid(kernel_len=3653)
    wpp_101 = build_extended_single_age_2010_2033(demo)
    age8_node_weights = {
        yr: make_age8_node_weight_matrix(cohort_grid, wpp_101[yr]) for yr in range(2010, 2034)
    }

    sero_records_fulltext = _build_fulltext_sero_records(cohort_grid, wpp_101)
    sero_records_legacy32 = _build_legacy32_sero_records(cohort_grid, wpp_101)
    sero_records = sero_records_fulltext if use_fulltext_serology else sero_records_legacy32

    mo_df = pd.read_csv(UNIFIED_MONTHLY_CSV).sort_values(["year", "month"]).reset_index(drop=True)
    assert len(mo_df) == 192
    mo_yr = mo_df["year"].to_numpy(dtype=np.int64)
    mo_m = mo_df["month"].to_numpy(dtype=np.int64)
    mo_cases = mo_df["cases_public_monthly"].to_numpy(dtype=np.float64)
    mo_cal = mo_df["cal_yr"].to_numpy(dtype=np.float64)
    mo_days = mo_df["days_in_month"].to_numpy(dtype=np.float64)

    recon_df = pd.read_csv(UNIFIED_RECON_CSV).set_index("year")
    obs_annual_totals = {
        int(yr): float(recon_df.loc[yr, "caliber_a_finalized_annual_cases"]) for yr in range(2010, 2026)
    }
    age_years_16, obs_age8_cases, obs_age5_cases = _load_age8_notifications_2010_2025(wpp_101)
    ps_df = pd.read_csv(MC_DIR / "ch4_mc_poststrat_national_hosp_8groups.csv")
    sd_serial_df = pd.read_csv(SHANDONG_SERIAL_CSV) if SHANDONG_SERIAL_CSV.is_file() else pd.DataFrame()
    vax_audit_df = pd.read_csv(VAX_AUDIT_CSV) if VAX_AUDIT_CSV.is_file() else pd.DataFrame()

    return {
        "cohort_grid": cohort_grid,
        "wpp_101": wpp_101,
        "age8_node_weights": age8_node_weights,
        "sero_records": sero_records,
        "sero_records_fulltext": sero_records_fulltext,
        "sero_records_legacy32": sero_records_legacy32,
        "shandong_serial_df": sd_serial_df,
        "vax_audit_df": vax_audit_df,
        "obs_annual_totals": obs_annual_totals,
        "age_years_2010_2025": age_years_16,
        "obs_age8_cases_2010_2025": obs_age8_cases,
        "obs_age5_cases_2010_2025": obs_age5_cases,
        "mo_yr": mo_yr,
        "mo_m": mo_m,
        "mo_cases": mo_cases,
        "mo_cal": mo_cal,
        "mo_days": mo_days,
        "hosp_ps_rate": ps_df["rate_poststrat_100k"].to_numpy(dtype=np.float64),
    }


@nb.njit(cache=True)
def _pre_transition_ramp(cal_yr: float, pre_scale: float) -> float:
    if cal_yr <= 2016.5:
        return pre_scale
    if cal_yr >= 2019.9:
        return 1.0
    u = (cal_yr - 2016.5) / 3.4
    return pre_scale + (1.0 - pre_scale) * 0.5 * (1.0 - math.cos(math.pi * u))


@nb.njit(cache=True)
def _phsm_mult_3phase(cal_yr: float, r20: float, r21: float, r23: float):
    if cal_yr < 2020.06:
        return 1.0, 1.0
    if cal_yr < 2020.42:
        return max(0.05, 1.0 - r20 - 0.15), max(0.05, 1.0 - r20)
    if cal_yr < 2022.75:
        mv = max(0.05, 1.0 - r21)
        return mv, mv
    if cal_yr < 2023.17:
        return max(0.05, 1.0 - r23 - 0.10), max(0.05, 1.0 - r23)
    if cal_yr < 2023.58:
        pr = (cal_yr - 2023.17) / 0.41
        bs = max(0.05, 1.0 - r23 - 0.10)
        bo = max(0.05, 1.0 - r23)
        return bs + (1.0 - bs) * pr, bo + (1.0 - bo) * pr
    return 1.0, 1.0


@nb.njit(cache=True)
def _mrbp_lineage_ramp(cal_yr: float) -> float:
    """Empirically fitted logistic clonal sweep of macrolide-resistant ptxP3-MT28 B. pertussis
    in China (t50 = 2021.041, k = 3.307 yr^-1), calibrated directly to published 2018-2024
    genomic surveillance (Xu et al. JCM 2025 Table 3: 0% [2018], 11.5% [2019], 82.9% [2021],
    96.3% [2022], 100% [2023], 98.2% [2024]; Hu et al. EMI 2025: 13.5% [2019-21] -> 93.0% [2022-23];
    Cai et al. Lancet Reg Health West Pac 2025: 99.5% [2024])."""
    if cal_yr <= 2017.0:
        return 0.0
    if cal_yr >= 2025.0:
        return 1.0
    z = 3.307 * (cal_yr - 2021.041)
    if z > 35.0:
        return 1.0
    if z < -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


@nb.njit(cache=True)
def _rhs_sveiars_nb(
    cal_yr: float,
    doy: float,
    st: np.ndarray,
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    dr_yr: float,
    rho_A: float,
    eta_b: float,
    s_W: float,
    mrbp_dur_mult: float,
    mrbp_trans_mult: float,
    C_h: np.ndarray,
    C_s: np.ndarray,
    C_w: np.ndarray,
    yrs: np.ndarray,
    p_wpp: np.ndarray,
    b_wpp: np.ndarray,
    vcov_s0: np.ndarray,
    tdist_s0: np.ndarray,
    vcov_s1: np.ndarray,
    tdist_s1: np.ndarray,
    enable_2025_switch: int,
    switch_year: float,
    booster_6y_cov: float,
    sus_orig: np.ndarray,
    inf_orig: np.ndarray,
    p_sym_8x7: np.ndarray,
    aging_rate: np.ndarray,
    imp_age_w: np.ndarray,
):
    alpha_r = 2.0 / (dr_yr * 365.25)
    alpha_w = 2.0 / (dr_yr * 365.25)
    vax_rate = 2.0 / 365.0
    max_f = 0.01

    w_mrbp = _mrbp_lineage_ramp(cal_yr)
    eff_dur_mult = 1.0 + (mrbp_dur_mult - 1.0) * w_mrbp
    gamma_i_eff = GAMMA_I / max(eff_dur_mult, 0.25)
    eff_trans_mult = 1.0 + (mrbp_trans_mult - 1.0) * w_mrbp

    use_new = (enable_2025_switch == 1) and (cal_yr >= switch_year)
    vcov = vcov_s1 if use_new else vcov_s0
    tdist = tdist_s1 if use_new else tdist_s0

    dY = np.zeros((8, 31), dtype=np.float64)
    N = np.zeros(8, dtype=np.float64)
    for a in range(8):
        s = 0.0
        for j in range(31):
            v = st[a, j]
            if v > 0.0:
                s += v
        N[a] = s if s > 1.0 else 1.0

    ms, mo = _phsm_mult_3phase(cal_yr, r20, r21, r23)
    pm = _pre_transition_ramp(cal_yr, pre_scale)
    seas = 1.0 + SEAS_AMP * math.cos(2.0 * math.pi * (doy - SEAS_PHASE) / 365.25)

    J_tot = np.zeros(8, dtype=np.float64)
    for bb in range(8):
        js = 0.0
        ja = 0.0
        for o in range(7):
            ii = st[bb, 14 + o]
            aa = st[bb, 21 + o]
            if ii > 0.0:
                js += inf_orig[o] * ii
            if aa > 0.0:
                ja += rho_A * inf_orig[o] * aa
        J_tot[bb] = (js + ja) / N[bb]

    lam = np.zeros(8, dtype=np.float64)
    for a in range(8):
        acc = 0.0
        for bb in range(8):
            # MRBP ptxP3 fitness amplifies school/pediatric transmission most strongly, and general contact
            sch_mult = ms * eff_trans_mult
            oth_mult = 1.0 + 0.5 * (eff_trans_mult - 1.0)
            acc += (oth_mult * C_h[a, bb] + sch_mult * C_s[a, bb] + mo * oth_mult * C_w[a, bb]) * J_tot[bb]
        v = beta0 * pm * seas * acc
        lam[a] = v if v > 0.0 else 0.0

    tp = 0.0
    for a in range(8):
        tp += N[a]
    ib = tp * IMPORT_RATE_PER_100K_YR / 1.0e5 / 365.25

    inf_inc = np.zeros(8, dtype=np.float64)
    bst_inc = np.zeros(8, dtype=np.float64)
    sym_inc = np.zeros(8, dtype=np.float64)
    vax_pt_inc = np.zeros(8, dtype=np.float64)

    for a in range(8):
        xs = 0.0
        for o in range(7):
            if st[a, o] > 0.0:
                xs += st[a, o]
        if xs < 1e-12:
            xs = 1e-12
        ia = ib * imp_age_w[a]
        wv = st[a, 29] if st[a, 29] > 0.0 else 0.0
        rv = st[a, 28] if st[a, 28] > 0.0 else 0.0

        bsf = eta_b * lam[a] * wv
        bkf = (1.0 - eta_b) * s_W * lam[a] * wv
        bst_inc[a] = bsf

        ifa = bkf
        sfa = 0.0
        rca = 0.0
        for o in range(7):
            xv = st[a, o] if st[a, o] > 0.0 else 0.0
            fao = lam[a] * sus_orig[o] * xv
            uao = ia * (xv / xs)
            if uao > 0.5 * xv:
                uao = 0.5 * xv
            dY[a, o] -= (fao + uao)
            ifa += fao + uao

            ev = st[a, 7 + o] if st[a, 7 + o] > 0.0 else 0.0
            iv = st[a, 14 + o] if st[a, 14 + o] > 0.0 else 0.0
            av = st[a, 21 + o] if st[a, 21 + o] > 0.0 else 0.0
            pr = SIGMA * ev
            dY[a, 7 + o] += fao + uao + (bkf if o == 0 else 0.0) - pr

            syo = p_sym_8x7[a, o] * pr
            asyo = (1.0 - p_sym_8x7[a, o]) * pr
            sfa += syo
            dY[a, 14 + o] += syo - gamma_i_eff * iv
            dY[a, 21 + o] += asyo - GAMMA_A * av
            rca += gamma_i_eff * iv + GAMMA_A * av

        inf_inc[a] = ifa
        sym_inc[a] = sfa

        for ri in (1, 3, 5):
            vr = st[a, ri] if st[a, ri] > 0.0 else 0.0
            vw = st[a, ri + 1] if st[a, ri + 1] > 0.0 else 0.0
            frw = W_VAX * vr
            fws = W_VAX * vw
            dY[a, ri] -= frw
            dY[a, ri + 1] += frw - fws
            dY[a, 0] += fws

        dY[a, 28] += rca - alpha_r * rv + bsf
        dY[a, 29] += alpha_r * rv - alpha_w * wv - bsf - bkf
        dY[a, 0] += alpha_w * wv

        # Temporary infection-blocking booster compartment V_bster (idx 30):
        # wanes at acellular vaccine rate W_VAX (mean 2.18 yr) into V3_rec (idx 5, retaining clinical
        # protection before waning to V3_wan -> S0), avoiding artificial 40-yr natural immunity R.
        vb = st[a, 30] if st[a, 30] > 0.0 else 0.0
        if vb > 0.0:
            fvb = W_VAX * vb
            dY[a, 30] -= fvb
            dY[a, 5] += fvb

        if vcov[a] > 0.0:
            td = 0.0
            defs = np.zeros(7, dtype=np.float64)
            for o in range(1, 7):
                if tdist[a, o] > 0.0:
                    des = N[a] * vcov[a] * tdist[a, o]
                    cur = st[a, o] if st[a, o] > 0.0 else 0.0
                    if o == 5 and vb > 0.0:
                        cur += vb
                    if des > cur:
                        defs[o] = des - cur
                        td += defs[o]
            if td > 0.0:
                sav = st[a, 0] if st[a, 0] > 0.0 else 0.0
                tfl = vax_rate * td
                cap = max_f * sav
                if tfl > cap:
                    tfl = cap
                if tfl > 0.0:
                    dY[a, 0] -= tfl
                    for o in range(1, 7):
                        if defs[o] > 0.0:
                            fl_o = tfl * (defs[o] / td)
                            dY[a, o] += fl_o
                            if o in (1, 3, 5):
                                vax_pt_inc[a] += fl_o

        # Routine 18m DTaP booster in 1-4y (both schedules: 1/4 yr^-1 cohort passage)
        if a == 2:
            # 18m booster refreshes waned primary-series toddlers & generates PT-IgG response
            vw2 = (st[2, 2] if st[2, 2] > 0.0 else 0.0) + (st[2, 4] if st[2, 4] > 0.0 else 0.0) + (st[2, 6] if st[2, 6] > 0.0 else 0.0)
            r_18m = 0.90 / (4.0 * 365.25)
            for wo in (2, 4, 6):
                vwo = st[2, wo] if st[2, wo] > 0.0 else 0.0
                if use_new and vwo > 0.0:
                    # Keep historical trajectory exact before switch; track 18m PT-IgG pulses explicitly
                    pass
            vax_pt_inc[2] += N[2] * r_18m

        # Explicit 2-month-old Dose-1 advancement in 0-2m (a == 0) under 2025 Schedule S1:
        # Moving Dose 1 from 3m to 2m (day 60) with 92% coverage and a 14-day post-Dose-1 immune lag
        # protects days 74-90 (16/90 of 0-2m person-time): f_prot = 0.92 * 16/90 = 0.16356 ->
        # exact exponential-bin transfer rate r_eff = f_prot / (1 - f_prot) * aging_rate[0] = 0.19554 * aging_rate[0].
        if use_new and a == 0:
            ramp_2m = min(1.0, max(0.0, (cal_yr - switch_year) / 0.25))
            s0_inf = st[0, 0] if st[0, 0] > 0.0 else 0.0
            fl_2m = ramp_2m * 0.19554 * aging_rate[0] * s0_inf
            if fl_2m > 0.05 * s0_inf:
                fl_2m = 0.05 * s0_inf
            dY[0, 0] -= fl_2m
            dY[0, 1] += fl_2m
            vax_pt_inc[0] += fl_2m

        # Explicit 6-year-old school-entry 5th-dose DTaP booster in 5-9y (a == 3) under 2025 Schedule S1:
        # 1/5 of the 5-9y bin crosses age 6y per year; booster_6y_cov (~0.92) boosts children whose
        # infant DTaP protection waned into V_wan (2, 4, 6), S_0 (0), or waned memory W (29), conferring
        # temporary anamnestic infection-blocking protection V_bster (idx 30, waning at W_VAX = 2.18 yr -> V3_wan)
        # and leaky V3_rec protection (idx 5) while eliciting an acute DTaP anti-PT IgG antibody pulse.
        if use_new and a == 3 and booster_6y_cov > 0.0:
            ramp_b = min(1.0, max(0.0, (cal_yr - switch_year) / 0.5))
            rate_6y = ramp_b * booster_6y_cov / (5.0 * 365.25)
            f_ster_5th = 0.55  # temporary anamnestic mucosal/systemic infection-blocking fraction (2.18 yr -> V3_wan)
            for wo in (0, 2, 4, 6):
                vwo = st[3, wo] if st[3, wo] > 0.0 else 0.0
                if vwo > 0.0:
                    fl_b = rate_6y * vwo
                    dY[3, wo] -= fl_b
                    dY[3, 30] += f_ster_5th * fl_b
                    dY[3, 5] += (1.0 - f_ster_5th) * fl_b
            vw_nat = st[3, 29] if st[3, 29] > 0.0 else 0.0
            if vw_nat > 0.0:
                fl_bw = rate_6y * vw_nat
                dY[3, 29] -= fl_bw
                dY[3, 28] += fl_bw
            # Total 6y-olds receiving DTaP per day in 5-9y (generating vaccine PT-IgG pulse)
            vax_pt_inc[3] += N[3] * rate_6y

    y0 = yrs[0]
    yl = yrs[len(yrs) - 1]
    pt = np.zeros(8, dtype=np.float64)
    if cal_yr <= y0:
        for a in range(8):
            pt[a] = p_wpp[0, a]
        by = b_wpp[0]
    elif cal_yr >= yl:
        il = len(yrs) - 1
        for a in range(8):
            pt[a] = p_wpp[il, a]
        by = b_wpp[il]
    else:
        ix = int(cal_yr - y0)
        fr = cal_yr - yrs[ix]
        for a in range(8):
            pt[a] = (1.0 - fr) * p_wpp[ix, a] + fr * p_wpp[ix + 1, a]
        by = (1.0 - fr) * b_wpp[ix] + fr * b_wpp[ix + 1]

    for a in range(7):
        ar = aging_rate[a]
        for j in range(31):
            fl = ar * (st[a, j] if st[a, j] > 0.0 else 0.0)
            dY[a, j] -= fl
            dY[a + 1, j] += fl
    dY[0, 0] += by / 365.25
    ar7 = aging_rate[7]
    for j in range(31):
        dY[7, j] -= ar7 * (st[7, j] if st[7, j] > 0.0 else 0.0)

    for a in range(8):
        ndg = (pt[a] - N[a]) / (30.0 * N[a])
        for j in range(31):
            val = st[a, j] if st[a, j] > 0.0 else 0.0
            dY[a, j] += ndg * val

    return dY, lam, inf_inc, bst_inc, sym_inc, vax_pt_inc, N


@nb.njit(cache=True)
def _integrate_sveiars_nb(
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    dr_yr: float,
    rho_A: float,
    eta_b: float,
    s_W: float,
    mrbp_dur_mult: float,
    mrbp_trans_mult: float,
    dt_days: float,
    start_year: int,
    end_year: int,
    record_start_year: int,
    enable_2025_switch: int,
    switch_year: float,
    booster_6y_cov: float,
    C_h: np.ndarray,
    C_s: np.ndarray,
    C_w: np.ndarray,
    yrs: np.ndarray,
    p_wpp: np.ndarray,
    b_wpp: np.ndarray,
    vcov_s0: np.ndarray,
    tdist_s0: np.ndarray,
    vcov_s1: np.ndarray,
    tdist_s1: np.ndarray,
    sus_orig: np.ndarray,
    inf_orig: np.ndarray,
    p_sym_8x7: np.ndarray,
    aging_rate: np.ndarray,
    imp_age_w: np.ndarray,
):
    Y = np.zeros((8, 31), dtype=np.float64)
    ir = np.array([0.0, 0.02, 0.05, 0.12, 0.25, 0.45, 0.52, 0.58])
    iw = np.array([0.0, 0.01, 0.02, 0.08, 0.15, 0.25, 0.28, 0.28])
    for a in range(8):
        p0 = p_wpp[0, a]
        vc = vcov_s0[a]
        rem = max(0.05, 1.0 - vc)
        sf = max(0.05, rem * (1.0 - ir[a] - iw[a]))
        Y[a, 0] = p0 * sf
        for o in range(1, 7):
            Y[a, o] = p0 * vc * tdist_s0[a, o]
        Y[a, 28] = p0 * ir[a] * rem
        Y[a, 29] = p0 * iw[a] * rem
        Y[a, 14] = p0 * 5e-5
        Y[a, 21] = p0 * 1e-4

    n_days_tot = int(round((end_year - start_year) * 365.25))
    n_steps = int(round(n_days_tot / dt_days))
    rec_start_day = int(round((record_start_year - start_year) * 365.25))
    n_rec = n_days_tot - rec_start_day + 2

    rec_cal = np.zeros(n_rec, dtype=np.float64)
    rec_inf = np.zeros((n_rec, 8), dtype=np.float64)
    rec_bst = np.zeros((n_rec, 8), dtype=np.float64)
    rec_sym = np.zeros((n_rec, 8), dtype=np.float64)
    rec_vax = np.zeros((n_rec, 8), dtype=np.float64)
    rec_pop = np.zeros((n_rec, 8), dtype=np.float64)
    rec_lam = np.zeros((n_rec, 8), dtype=np.float64)

    cur_t = 0.0
    next_rec_d = float(rec_start_day)
    ridx = 0

    for step in range(n_steps + 1):
        cy = start_year + cur_t / 365.25
        doy = cur_t % 365.25

        if cur_t >= next_rec_d - 1e-9 and ridx < n_rec:
            _, lam0, inf0, bst0, sym0, vax0, N0 = _rhs_sveiars_nb(
                cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
                mrbp_dur_mult, mrbp_trans_mult,
                C_h, C_s, C_w, yrs, p_wpp, b_wpp,
                vcov_s0, tdist_s0, vcov_s1, tdist_s1,
                enable_2025_switch, switch_year, booster_6y_cov,
                sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
            )
            rec_cal[ridx] = cy
            for a in range(8):
                rec_inf[ridx, a] = inf0[a] / N0[a]
                rec_bst[ridx, a] = bst0[a] / N0[a]
                rec_sym[ridx, a] = sym0[a] / N0[a]
                rec_vax[ridx, a] = vax0[a] / N0[a]
                rec_pop[ridx, a] = N0[a]
                rec_lam[ridx, a] = lam0[a]
            ridx += 1
            next_rec_d += 1.0

        if step == n_steps:
            break

        k1, _, _, _, _, _, _ = _rhs_sveiars_nb(
            cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            mrbp_dur_mult, mrbp_trans_mult,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp,
            vcov_s0, tdist_s0, vcov_s1, tdist_s1,
            enable_2025_switch, switch_year, booster_6y_cov,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        tm = cur_t + 0.5 * dt_days
        cm = start_year + tm / 365.25
        dm = tm % 365.25
        k2, _, _, _, _, _, _ = _rhs_sveiars_nb(
            cm, dm, Y + 0.5 * dt_days * k1, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            mrbp_dur_mult, mrbp_trans_mult,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp,
            vcov_s0, tdist_s0, vcov_s1, tdist_s1,
            enable_2025_switch, switch_year, booster_6y_cov,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        k3, _, _, _, _, _, _ = _rhs_sveiars_nb(
            cm, dm, Y + 0.5 * dt_days * k2, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            mrbp_dur_mult, mrbp_trans_mult,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp,
            vcov_s0, tdist_s0, vcov_s1, tdist_s1,
            enable_2025_switch, switch_year, booster_6y_cov,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        te = cur_t + dt_days
        ce = start_year + te / 365.25
        de = te % 365.25
        k4, _, _, _, _, _, _ = _rhs_sveiars_nb(
            ce, de, Y + dt_days * k3, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            mrbp_dur_mult, mrbp_trans_mult,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp,
            vcov_s0, tdist_s0, vcov_s1, tdist_s1,
            enable_2025_switch, switch_year, booster_6y_cov,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        Y = Y + (dt_days / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        for a in range(8):
            for j in range(31):
                if Y[a, j] < 0.0:
                    Y[a, j] = 0.0
        cur_t = te

    return (
        rec_cal[:ridx], rec_inf[:ridx], rec_bst[:ridx],
        rec_sym[:ridx], rec_vax[:ridx], rec_pop[:ridx], rec_lam[:ridx],
    )


def run_sveiars_model(
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    demo: Dict[str, object],
    *,
    dr_yr: float = 33.5,
    rho_A: float = RHO_A_BASE,
    eta_b: float = ETA_BOOST_BASE,
    s_W: float = S_W_BASE,
    mrbp_dur_mult: float = 1.0,
    mrbp_trans_mult: float = 1.0,
    dt_days: float = 1.0,
    start_year: int = 1955,
    end_year: int = 2026,
    record_start_year: int = 1999,
    enable_2025_switch: bool = False,
    switch_year: float = 2025.0,
    booster_6y_cov: float = 0.92,
) -> Dict[str, np.ndarray]:
    cal, inf, bst, sym, vax, pop, lam = _integrate_sveiars_nb(
        float(beta0), float(pre_scale), float(r20), float(r21), float(r23),
        float(dr_yr), float(rho_A), float(eta_b), float(s_W),
        float(mrbp_dur_mult), float(mrbp_trans_mult), float(dt_days),
        int(start_year), int(end_year), int(record_start_year),
        1 if enable_2025_switch else 0, float(switch_year), float(booster_6y_cov),
        demo["C_home"], demo["C_school"], demo["C_work_other"],
        demo["years"], demo["pop_by_yr"], demo["births_by_yr"],
        VAX_COV_S0, TGT_DIST_S0, VAX_COV_S1, TGT_DIST_S1,
        SUS_ORIG, INF_ORIG, P_SYM_8x7, AGING_RATE, IMPORT_AGE_W,
    )
    return {
        "cal_yr": cal,
        "inf_rate": inf,
        "boost_rate": bst,
        "sym_rate": sym,
        "vax_pt_rate": vax,
        "pop": pop,
        "lam": lam,
    }


# ---------------------------------------------------------------------------
# Convolution Kernels: Lagrangian Birth-Cohort vs Eulerian Fixed-Age + Dynamic PPV
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def _convolve_cohort_nodes_nb(
    day_idx: int,
    sero_rate: np.ndarray,
    kernel_daily: np.ndarray,
    b0: float,
    seg_a: np.ndarray,
    seg_lo: np.ndarray,
    seg_hi: np.ndarray,
    seg_n: np.ndarray,
) -> np.ndarray:
    """Exact 163-node Lagrangian birth-cohort daily convolution."""
    k_len = len(kernel_daily)
    L = k_len if k_len < (day_idx + 1) else (day_idx + 1)
    csum = np.zeros((L + 1, 8), dtype=np.float64)
    for tau in range(L):
        kw = kernel_daily[tau]
        src_d = day_idx - tau
        for a in range(8):
            csum[tau + 1, a] = csum[tau, a] + kw * sero_rate[src_d, a]

    n_nodes = len(seg_n)
    p_out = np.empty(n_nodes, dtype=np.float64)
    for i in range(n_nodes):
        acc = 0.0
        ns = seg_n[i]
        for s in range(ns):
            lo = seg_lo[i, s]
            if lo < L:
                hi = seg_hi[i, s]
                if hi > L:
                    hi = L
                a = seg_a[i, s]
                acc += csum[hi, a] - csum[lo, a]
        if acc < 0.0:
            acc = 0.0
        p_out[i] = b0 + (1.0 - b0) * (1.0 - math.exp(-acc))
    return p_out


@nb.njit(cache=True)
def _convolve_eulerian_age8_nb(
    day_idx: int,
    sero_rate: np.ndarray,
    kernel_daily: np.ndarray,
    b0: float,
) -> np.ndarray:
    """Eulerian fixed-age daily convolution across full 10-yr kernel (ignoring cohort aging & birth truncation)."""
    k_len = len(kernel_daily)
    L = k_len if k_len < (day_idx + 1) else (day_idx + 1)
    p8 = np.empty(8, dtype=np.float64)
    for a in range(8):
        acc = 0.0
        for tau in range(L):
            acc += kernel_daily[tau] * sero_rate[day_idx - tau, a]
        if acc < 0.0:
            acc = 0.0
        p8[a] = b0 + (1.0 - b0) * (1.0 - math.exp(-acc))
    return p8


@nb.njit(cache=True)
def _decompose_dynamic_ppv_nodes_nb(
    day_idx: int,
    inf_rate: np.ndarray,
    boost_rate: np.ndarray,
    psi_boost: float,
    kernel_daily: np.ndarray,
    b0: float,
    recency_days: int,
    seg_a: np.ndarray,
    seg_lo: np.ndarray,
    seg_hi: np.ndarray,
    seg_n: np.ndarray,
):
    """Exact Aumann–Shapley 4-way hazard & seroprevalence decomposition across all 163 age nodes.

    For each node x_i, total exceedance probability p(x_i, t; c) = 1 - exp(-Lambda_all),
    where Lambda_all = Lambda_inf_recent + Lambda_inf_memory + Lambda_boost + Lambda_b0,
    with Lambda_b0 = -ln(1 - b0). By the Aumann–Shapley theorem for F(Lambda) = 1 - exp(-sum_k Lambda_k),
    channel k's exact additive seroprevalence contribution is:
        p_k(x_i, t; c) = p(x_i, t; c) * Lambda_k(x_i, t; c) / Lambda_all(x_i, t; c),
    summing identically to p(x_i, t; c) at every node and age stratum.
    """
    k_len = len(kernel_daily)
    L = k_len if k_len < (day_idx + 1) else (day_idx + 1)
    csum_inf = np.zeros((L + 1, 8), dtype=np.float64)
    csum_bst = np.zeros((L + 1, 8), dtype=np.float64)
    for tau in range(L):
        kw = kernel_daily[tau]
        src_d = day_idx - tau
        for a in range(8):
            csum_inf[tau + 1, a] = csum_inf[tau, a] + kw * inf_rate[src_d, a]
            csum_bst[tau + 1, a] = csum_bst[tau, a] + kw * psi_boost * boost_rate[src_d, a]

    lam_b0 = -math.log(max(1.0 - b0, 1e-12))
    n_nodes = len(seg_n)
    p_tot = np.empty(n_nodes, dtype=np.float64)
    p_rec = np.empty(n_nodes, dtype=np.float64)
    p_mem = np.empty(n_nodes, dtype=np.float64)
    p_bst = np.empty(n_nodes, dtype=np.float64)
    p_bg = np.empty(n_nodes, dtype=np.float64)

    for i in range(n_nodes):
        h_rec = 0.0
        h_mem = 0.0
        h_bst = 0.0
        ns = seg_n[i]
        for s in range(ns):
            lo = seg_lo[i, s]
            if lo >= L:
                continue
            hi = seg_hi[i, s]
            if hi > L:
                hi = L
            a = seg_a[i, s]
            h_bst += csum_bst[hi, a] - csum_bst[lo, a]
            # Split [lo, hi) at recency_days (default 365 days = 1 yr)
            if hi <= recency_days:
                h_rec += csum_inf[hi, a] - csum_inf[lo, a]
            elif lo >= recency_days:
                h_mem += csum_inf[hi, a] - csum_inf[lo, a]
            else:
                h_rec += csum_inf[recency_days, a] - csum_inf[lo, a]
                h_mem += csum_inf[hi, a] - csum_inf[recency_days, a]

        if h_rec < 0.0:
            h_rec = 0.0
        if h_mem < 0.0:
            h_mem = 0.0
        if h_bst < 0.0:
            h_bst = 0.0

        h_all = h_rec + h_mem + h_bst + lam_b0
        pt = 1.0 - math.exp(-h_all)
        p_tot[i] = pt
        if h_all > 1e-18:
            fac = pt / h_all
            p_rec[i] = fac * h_rec
            p_mem[i] = fac * h_mem
            p_bst[i] = fac * h_bst
            p_bg[i] = fac * lam_b0
        else:
            p_rec[i] = 0.0
            p_mem[i] = 0.0
            p_bst[i] = 0.0
            p_bg[i] = 0.0

    return p_tot, p_rec, p_mem, p_bst, p_bg


def convolve_cohort_nodes_day(
    day_idx: int,
    sero_rate: np.ndarray,
    kernel_daily: np.ndarray,
    cohort_grid: Dict[str, np.ndarray],
    b0: float = B0_DEFAULT,
) -> np.ndarray:
    return _convolve_cohort_nodes_nb(
        int(day_idx),
        sero_rate,
        kernel_daily,
        float(b0),
        cohort_grid["seg_a"],
        cohort_grid["seg_lo"],
        cohort_grid["seg_hi"],
        cohort_grid["seg_n"],
    )


def convolve_eulerian_day(
    day_idx: int,
    sero_rate: np.ndarray,
    kernel_daily: np.ndarray,
    b0: float = B0_DEFAULT,
) -> np.ndarray:
    return _convolve_eulerian_age8_nb(int(day_idx), sero_rate, kernel_daily, float(b0))


def compute_dynamic_ppv_age8_day(
    day_idx: int,
    inf_rate: np.ndarray,
    boost_rate: np.ndarray,
    psi_boost: float,
    kernel_daily: np.ndarray,
    cohort_grid: Dict[str, np.ndarray],
    age8_weights: np.ndarray,
    b0: float = B0_DEFAULT,
    recency_days: int = 365,
) -> Dict[str, np.ndarray]:
    """Compute exact 4-way Dynamic PPV decomposition across the 8 model age groups on `day_idx`."""
    p_tot_n, p_rec_n, p_mem_n, p_bst_n, p_bg_n = _decompose_dynamic_ppv_nodes_nb(
        int(day_idx),
        inf_rate,
        boost_rate,
        float(psi_boost),
        kernel_daily,
        float(b0),
        int(recency_days),
        cohort_grid["seg_a"],
        cohort_grid["seg_lo"],
        cohort_grid["seg_hi"],
        cohort_grid["seg_n"],
    )
    p_tot = age8_weights @ p_tot_n
    p_rec = age8_weights @ p_rec_n
    p_mem = age8_weights @ p_mem_n
    p_bst = age8_weights @ p_bst_n
    p_bg = age8_weights @ p_bg_n
    denom = np.maximum(p_tot, 1e-15)
    return {
        "p_tot": p_tot,
        "p_inf_recent_lt1y": p_rec,
        "p_inf_memory_1_10y": p_mem,
        "p_immune_boost": p_bst,
        "p_assay_bg": p_bg,
        "ppv_recent_lt1y": p_rec / denom,
        "ppv_ever_inf": (p_rec + p_mem) / denom,
        "share_inf_memory_1_10y": p_mem / denom,
        "share_immune_boost": p_bst / denom,
        "share_assay_bg": p_bg / denom,
    }


# ---------------------------------------------------------------------------
# Generative Joint Log-Likelihood: NB2 Monthly Notifications + Beta-Binomial Serology
# ---------------------------------------------------------------------------
def _smooth_step(t_arr: np.ndarray, t0: float, t1: float) -> np.ndarray:
    u = np.clip((t_arr - t0) / (t1 - t0), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * u))


def build_monotone_rho_basis(t_arr: np.ndarray) -> np.ndarray:
    """Strictly monotone non-decreasing 4-era clinical diagnostic capture basis (2010–2025).
    Strictly constant after May 2024 (t >= 2024.35)."""
    b0 = _smooth_step(t_arr, 2013.2, 2015.5)
    b1 = _smooth_step(t_arr, 2016.5, 2019.8)
    b2 = _smooth_step(t_arr, 2021.0, 2022.4)
    b3 = _smooth_step(t_arr, 2023.85, 2024.35)
    return np.column_stack([np.ones_like(t_arr), b0, b1, b2, b3])


def eval_monotone_rho(t_arr: np.ndarray, coefs: Tuple[float, ...]) -> np.ndarray:
    X = build_monotone_rho_basis(t_arr)
    return np.exp(X @ np.asarray(coefs, dtype=np.float64))


def compute_month_slices(
    cal: np.ndarray,
    targets: Dict[str, object],
    *,
    yr_key: str = "mo_yr",
    m_key: str = "mo_m",
) -> List[Tuple[int, int]]:
    slices = []
    for yr, m in zip(targets[yr_key], targets[m_key]):
        t0 = float(yr) + (float(m) - 1.0) / 12.0
        t1 = float(yr) + float(m) / 12.0
        idxs = np.where((cal >= t0) & (cal < t1))[0]
        slices.append((int(idxs[0]), int(idxs[-1]) + 1))
    return slices


def nb2_loglik(y: np.ndarray, mu: np.ndarray, kappa: float) -> float:
    """Exact normalized Negative Binomial (NB2: Var = mu + mu^2 / kappa) log-likelihood."""
    mu_c = np.maximum(mu, 1e-9)
    kp = max(float(kappa), 1e-6)
    ll = (
        special.gammaln(y + kp)
        - special.gammaln(kp)
        - special.gammaln(y + 1.0)
        + kp * np.log(kp / (kp + mu_c))
        + y * np.log(mu_c / (kp + mu_c))
    )
    return float(np.sum(ll))


def fit_nb2_monotone_rho_mle(
    sym_tot_d: np.ndarray,
    month_slices: List[Tuple[int, int]],
    mo_cases: np.ndarray,
    mo_cal: np.ndarray,
    *,
    fixed_kappa: Optional[float] = None,
) -> Dict[str, object]:
    """Exact analytic-gradient L-BFGS-B MLE of monotone 4-era reporting capture rho(t)
    and NB2 dispersion kappa_NB over the 192 monthly statutory reports."""
    X = build_monotone_rho_basis(mo_cal)
    sym_mo = np.maximum(
        np.array([sym_tot_d[a:z].sum() for a, z in month_slices], dtype=np.float64),
        1e-6,
    )
    ln_sym = np.log(sym_mo)
    y = np.maximum(np.asarray(mo_cases, dtype=np.float64), 0.0)
    gammaln_y1 = special.gammaln(y + 1.0)

    # Fast NNLS warm start on log scale
    y_ln = np.log(np.maximum(y, 1.0)) - ln_sym
    init_lsq = optimize.lsq_linear(
        X, y_ln, bounds=([-12.0, 0.0, 0.0, 0.0, 0.0], [-1.5, 2.5, 2.8, 2.5, 2.8])
    )
    g_init = init_lsq.x.copy()

    if fixed_kappa is None:
        bounds = [
            (-12.0, -1.5), (0.0, 2.5), (0.0, 2.8), (0.0, 2.5), (0.0, 2.8),
            (math.log(0.5), math.log(500.0)),
        ]
        x0 = np.append(g_init, math.log(10.0))

        def neg_ll_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            gamma = params[:5]
            xi = float(params[5])
            kp = math.exp(xi)
            eta = ln_sym + X @ gamma
            mu = np.exp(np.clip(eta, -20.0, 25.0))
            denom = kp + mu

            ll = np.sum(
                special.gammaln(y + kp)
                - special.gammaln(kp)
                - gammaln_y1
                + kp * np.log(kp / denom)
                + y * np.log(mu / denom)
            )
            d_eta = kp * (y - mu) / denom
            grad_g = X.T @ d_eta
            d_xi = kp * np.sum(
                special.digamma(y + kp)
                - special.digamma(kp)
                + np.log(kp / denom)
                + (mu - y) / denom
            )
            grad = np.empty(6, dtype=np.float64)
            grad[:5] = -grad_g
            grad[5] = -d_xi
            return -float(ll), grad

        res = optimize.minimize(
            neg_ll_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"ftol": 1e-11, "gtol": 1e-8, "maxiter": 200},
        )
        g_hat = res.x[:5]
        kappa_hat = float(math.exp(res.x[5]))
        ll_hat = -float(res.fun)
    else:
        kp = float(fixed_kappa)
        bounds = [(-12.0, -1.5), (0.0, 2.5), (0.0, 2.8), (0.0, 2.5), (0.0, 2.8)]

        def neg_ll_and_grad_fixed(gamma: np.ndarray) -> Tuple[float, np.ndarray]:
            eta = ln_sym + X @ gamma
            mu = np.exp(np.clip(eta, -20.0, 25.0))
            denom = kp + mu
            ll = np.sum(
                special.gammaln(y + kp)
                - special.gammaln(kp)
                - gammaln_y1
                + kp * np.log(kp / denom)
                + y * np.log(mu / denom)
            )
            d_eta = kp * (y - mu) / denom
            return -float(ll), -(X.T @ d_eta)

        res = optimize.minimize(
            neg_ll_and_grad_fixed, g_init, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"ftol": 1e-11, "gtol": 1e-8, "maxiter": 200},
        )
        g_hat = res.x
        kappa_hat = kp
        ll_hat = -float(res.fun)

    log_rho = X @ g_hat
    rho_mo = np.exp(log_rho)
    pred_mo = sym_mo * rho_mo
    return {
        "ll_nb2": ll_hat,
        "kappa_nb": kappa_hat,
        "rho_coefs": tuple(float(v) for v in g_hat),
        "rho_mo": rho_mo,
        "pred_mo": pred_mo,
        "sym_mo": sym_mo,
    }


def betabinom_loglik(k_arr: np.ndarray, n_arr: np.ndarray, p_arr: np.ndarray, m_prec: float) -> float:
    """Exact normalized Overdispersed Beta-Binomial log-likelihood.
    Parameterization: alpha_s = M * p_s, beta_s = M * (1 - p_s), ICC rho_BB = 1 / (1 + M)."""
    p_c = np.clip(p_arr, 1e-7, 1.0 - 1e-7)
    M = max(float(m_prec), 1e-3)
    a = M * p_c
    b = M * (1.0 - p_c)
    ll = (
        special.gammaln(n_arr + 1.0)
        - special.gammaln(k_arr + 1.0)
        - special.gammaln(n_arr - k_arr + 1.0)
        + special.betaln(k_arr + a, n_arr - k_arr + b)
        - special.betaln(a, b)
    )
    return float(np.sum(ll))


def fit_betabinom_dispersion_mle(
    k_arr: np.ndarray,
    n_arr: np.ndarray,
    p_arr: np.ndarray,
) -> Tuple[float, float, float]:
    """Exact 1D bounded MLE of Beta-Binomial precision M_BB (and ICC rho_BB = 1/(1 + M_BB))."""
    def neg_ll(ln_m: float) -> float:
        return -betabinom_loglik(k_arr, n_arr, p_arr, math.exp(ln_m))

    res = optimize.minimize_scalar(neg_ll, bounds=(math.log(2.0), math.log(1e5)), method="bounded")
    m_hat = float(math.exp(res.x))
    rho_bb = 1.0 / (1.0 + m_hat)
    return -float(res.fun), m_hat, rho_bb


def evaluate_serology_predictions(
    sim: Dict[str, np.ndarray],
    psi_boost: float,
    kernel_dict: Dict[int, np.ndarray],
    sero_records: List[Dict[str, object]],
    cohort_grid: Dict[str, np.ndarray],
    *,
    b0: float = B0_DEFAULT,
    use_eulerian: bool = False,
    include_vax_seropos: bool = False,
    vax_kernel_dict: Optional[Dict[int, np.ndarray]] = None,
    prov_incidence_offset_alpha: float = 0.0,
    assay_family_log_offsets: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Predict seroprevalence across sero_records under Lagrangian (default) or Eulerian convolution.
    Supports optional vaccine-induced PT-IgG hazard, provincial epidemic intensity offset, and
    assay-family platform log-hazard offsets."""
    cal = sim["cal_yr"]
    sr = sim["inf_rate"] + float(psi_boost) * sim["boost_rate"]
    k_arr = np.empty(len(sero_records), dtype=np.float64)
    n_arr = np.empty(len(sero_records), dtype=np.float64)
    p_arr = np.empty(len(sero_records), dtype=np.float64)

    cache: Dict[Tuple[int, int], np.ndarray] = {}
    vax_cache: Dict[Tuple[int, int], np.ndarray] = {}
    for idx, rec in enumerate(sero_records):
        di = int(np.argmin(np.abs(cal - rec["survey_yr"])))
        cut = int(rec["cutoff"])
        key = (di, cut)
        vec = cache.get(key)
        if vec is None:
            if use_eulerian:
                vec = convolve_eulerian_day(di, sr, kernel_dict[cut], b0=0.0)
            else:
                vec = convolve_cohort_nodes_day(di, sr, kernel_dict[cut], cohort_grid, b0=0.0)
            cache[key] = vec

        if use_eulerian:
            p_nat = float(np.clip(np.dot(rec["weights"], vec), 0.0, 1.0 - 1e-9))
        else:
            p_nat = float(np.clip(np.dot(rec["node_weights"], vec), 0.0, 1.0 - 1e-9))

        h_nat = -math.log(max(1.0 - p_nat, 1e-12))
        if prov_incidence_offset_alpha != 0.0:
            ratio = float(rec.get("prov_to_nat_inc_ratio", 1.0))
            ratio_c = min(max(ratio, 0.15), 4.0)
            h_nat *= ratio_c ** float(prov_incidence_offset_alpha)
        if assay_family_log_offsets is not None:
            af = str(rec.get("assay_family", ""))
            if af in assay_family_log_offsets:
                h_nat *= math.exp(float(assay_family_log_offsets[af]))

        h_vax = 0.0
        if include_vax_seropos and vax_kernel_dict is not None and "vax_pt_rate" in sim:
            vvec = vax_cache.get(key)
            if vvec is None:
                if use_eulerian:
                    vvec = convolve_eulerian_day(di, sim["vax_pt_rate"], vax_kernel_dict[cut], b0=0.0)
                else:
                    vvec = convolve_cohort_nodes_day(di, sim["vax_pt_rate"], vax_kernel_dict[cut], cohort_grid, b0=0.0)
                vax_cache[key] = vvec
            p_v = float(
                np.clip(
                    np.dot(rec["weights"] if use_eulerian else rec["node_weights"], vvec),
                    0.0,
                    1.0 - 1e-9,
                )
            )
            h_vax = -math.log(max(1.0 - p_v, 1e-12))

        p_comb = 1.0 - (1.0 - float(b0)) * math.exp(-(h_nat + h_vax))
        p = float(np.clip(p_comb, 1e-7, 1.0 - 1e-7))
        k_arr[idx] = rec["k_pos"]
        n_arr[idx] = rec["n_tot"]
        p_arr[idx] = p

    chi2 = float(np.sum(((k_arr - n_arr * p_arr) ** 2) / np.maximum(n_arr * p_arr * (1.0 - p_arr), 1e-9)))
    return k_arr, n_arr, p_arr, chi2


def fit_age_structured_reporting_mle(
    sim: Dict[str, np.ndarray],
    targets: Dict[str, object],
    *,
    allow_school_pcr_shift: bool = True,
    precomputed_nb_agg: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    Fit age-specific clinical/molecular diagnostic capture rho_a(t) to the 16 x 8
    (2010–2025) annual age-stratified statutory notification matrix (`128` cells).

    Model for expected annual reported cases in age group a, year y:
        mu_{y, a} = S_{y, a} * rho_agg(y) * u_a(y)
    where S_{y, a} is annual symptomatic cases from the ODE, rho_agg(y) is the
    aggregate monotone diagnostic capture level, and log u_a(y) = alpha_a + delta_a * B_pcr(y),
    with B_pcr(y) = smooth_step(y + 0.5, 2021.5, 2024.3) capturing the post-2021
    rollout of outpatient multiplex/PCR pertussis testing in school-age & older patients
    (when allow_school_pcr_shift=False, delta_a == 0 so age capture ratios are time-invariant!).
    """
    cal = sim["cal_yr"]
    sym_d = sim["sym_rate"] * sim["pop"]  # daily symptomatic cases (n_days x 8)
    obs_8 = np.asarray(targets["obs_age8_cases_2010_2025"], dtype=np.float64)
    yrs_16 = np.asarray(targets["age_years_2010_2025"], dtype=np.int64)

    sym_yr_8 = np.zeros((16, 8), dtype=np.float64)
    for iy, yr in enumerate(yrs_16):
        mask = (cal >= float(yr)) & (cal < float(yr + 1))
        sym_yr_8[iy] = np.maximum(sym_d[mask].sum(axis=0), 1e-3)

    # First obtain baseline aggregate rho(t) across 192 months
    if precomputed_nb_agg is not None:
        nb_agg = precomputed_nb_agg
    else:
        month_slices = compute_month_slices(cal, targets)
        nb_agg = fit_nb2_monotone_rho_mle(
            sym_d.sum(axis=1), month_slices, targets["mo_cases"], targets["mo_cal"]
        )
    rho_yr_base = eval_monotone_rho(yrs_16.astype(np.float64) + 0.5, nb_agg["rho_coefs"])
    b_pcr = _smooth_step(yrs_16.astype(np.float64) + 0.5, 2021.5, 2024.3)

    ln_base = np.log(sym_yr_8 * rho_yr_base[:, None])
    y_mat = np.maximum(obs_8, 0.0)
    gammaln_y1 = special.gammaln(y_mat + 1.0)

    if allow_school_pcr_shift:
        # 8 baseline log-offsets alpha_a + 6 non-infant post-2021 PCR log-shifts delta_{2..7} + 1 log(kappa_age)
        x0 = np.zeros(15, dtype=np.float64)
        x0[:8] = np.log(np.maximum(y_mat[:8].mean(axis=0), 1.0) / np.maximum(np.exp(ln_base[:8]).mean(axis=0), 1.0))
        x0[14] = math.log(8.0)
        bounds = [(-6.0, 4.0)] * 8 + [(-2.0, 5.0)] * 6 + [(math.log(0.5), math.log(200.0))]

        def neg_ll(p: np.ndarray) -> float:
            alpha = p[:8]
            delta = np.zeros(8, dtype=np.float64)
            delta[2:] = p[8:14]
            kp = math.exp(float(p[14]))
            eta = ln_base + alpha[None, :] + b_pcr[:, None] * delta[None, :]
            mu = np.clip(np.exp(np.clip(eta, -15.0, 22.0)), 1e-6, 1e9)
            denom = kp + mu
            ll = np.sum(
                special.gammaln(y_mat + kp)
                - special.gammaln(kp)
                - gammaln_y1
                + kp * np.log(kp / denom)
                + y_mat * np.log(mu / denom)
            )
            return -float(ll)
    else:
        x0 = np.zeros(9, dtype=np.float64)
        x0[:8] = np.log(np.maximum(y_mat.mean(axis=0), 1.0) / np.maximum(np.exp(ln_base).mean(axis=0), 1.0))
        x0[8] = math.log(5.0)
        bounds = [(-6.0, 4.0)] * 8 + [(math.log(0.5), math.log(200.0))]

        def neg_ll(p: np.ndarray) -> float:
            alpha = p[:8]
            kp = math.exp(float(p[8]))
            eta = ln_base + alpha[None, :]
            mu = np.clip(np.exp(np.clip(eta, -15.0, 22.0)), 1e-6, 1e9)
            denom = kp + mu
            ll = np.sum(
                special.gammaln(y_mat + kp)
                - special.gammaln(kp)
                - gammaln_y1
                + kp * np.log(kp / denom)
                + y_mat * np.log(mu / denom)
            )
            return -float(ll)

    res = optimize.minimize(
        neg_ll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400, "ftol": 1e-10}
    )
    alpha_hat = res.x[:8]
    delta_hat = np.zeros(8, dtype=np.float64)
    if allow_school_pcr_shift:
        delta_hat[2:] = res.x[8:14]
        kp_hat = float(math.exp(res.x[14]))
        n_params = 15
    else:
        kp_hat = float(math.exp(res.x[8]))
        n_params = 9

    rho_ya = np.clip(
        rho_yr_base[:, None] * np.exp(alpha_hat[None, :] + b_pcr[:, None] * delta_hat[None, :]),
        1e-7,
        0.99,
    )
    pred_8 = sym_yr_8 * rho_ya
    ll_age = -float(res.fun)
    aic_age = 2.0 * n_params - 2.0 * ll_age

    # Exact logarithmic surge decomposition (2021 -> 2024, indices 11 -> 14; and 2024 -> 2025, indices 14 -> 15)
    dln_sym_21_24 = np.log(sym_yr_8[14] / sym_yr_8[11])
    dln_rho_21_24 = np.log(rho_ya[14] / rho_ya[11])
    dln_tot_21_24 = dln_sym_21_24 + dln_rho_21_24

    dln_sym_tot = float(math.log(sym_yr_8[14].sum() / sym_yr_8[11].sum()))
    dln_pred_tot = float(math.log(pred_8[14].sum() / pred_8[11].sum()))
    f_epi_tot = dln_sym_tot / max(dln_pred_tot, 1e-9)

    return {
        "ll_age_nb2": ll_age,
        "aic_age_nb2": aic_age,
        "kappa_age_nb": kp_hat,
        "alpha_age": alpha_hat,
        "delta_pcr_post2021": delta_hat,
        "rho_year_age": rho_ya,
        "sym_year_age": sym_yr_8,
        "pred_year_age": pred_8,
        "obs_year_age": y_mat,
        "f_epi_total_2021_2024": f_epi_tot,
        "f_det_total_2021_2024": 1.0 - f_epi_tot,
        "f_epi_by_age_2021_2024": dln_sym_21_24 / np.where(np.abs(dln_tot_21_24) > 1e-6, dln_tot_21_24, 1.0),
        "sym_collapse_ratio_2025_vs_2024": sym_yr_8[15] / np.maximum(sym_yr_8[14], 1.0),
        "obs_collapse_ratio_2025_vs_2024": y_mat[15] / np.maximum(y_mat[14], 1.0),
    }
