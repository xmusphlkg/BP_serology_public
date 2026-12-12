#!/usr/bin/env python3
"""
Chapter 4 Module 4 (Production V2): Unified 8-Age-Group Retrospective SVEIARS–Antibody
Convolution Dynamic Disease Burden & Transmission Attribution Pipeline (2015–2025).

Directly aligned to the thesis's unified 8-age-group SVEIARS biological kernel
shared with Chapter 7 (section 7.1.2) and VE/waning-anchored to Chapter 6:
  - Identical 8 age groups, UN WPP 2024 China annual demography (2003-2026),
    reciprocal Prem 2021 China 8x8 contact matrix decomposed into 4 settings
    (home, school, work, other), natural history (1/sigma=9.0 d, 1/gamma_I=24.0 d,
    1/gamma_A=17.3 d, rho_A=0.35), 4-parameter leaky aP vaccine efficacy
    (VE_sus=0.15, VE_sym=0.867, VE_inf=0.25, VE_dur=0.0; Erlang-2 waning 2x798 d),
    routine childhood vaccination relaxation operator (rate 2.0/yr, cap 0.01/d),
    SIRWS natural immunity (baseline D_R=33.5 yr, eta=0.70, s_W=0.35), China
    seasonality (amp 0.2994, phase 155.3 d), and importation (0.20/100k/yr).
  - Pre-pandemic monotone biological transition ramp (2016.5 -> 2019.9, pre_scale -> 1.0,
    strictly 1.0 after 2019.9; zero post-2019 exogenous transmission drift) capturing
    China's post-switch aP school-cohort maturation and macrolide-resistant lineage rise.
  - Exact empirical 3-phase China COVID-19 PHSM & exit-wave calendar (aligned with Ch2):
      Phase I  (Jan 23 - May 31, 2020): strict nationwide lockdown + school closure (r20)
      Phase II (Jun 2020 - Sep 2022): dynamic zero-COVID light non-home precautions (r21)
      Phase III(Oct 2022 - Feb 2023): late-2022 Omicron lockdowns + exit wave (r23),
                                       linearly releasing Mar - Jul 2023 to full contact (1, 1).
  - Jointly calibrated to BOTH:
      (A) 32 non-overlapping Chinese multi-province serology strata (2015-2025) via exact
          daily ECDC Model-4 continuous Volterra antibody convolution K_c(tau), AND
      (B) 132 monthly China statutory surveillance observations (Jan 2015 - Dec 2025) via a
          parsimonious strictly monotone non-decreasing 3-era clinical reporting capture curve
          rho(t) (2016-2019 awareness/PCR, 2021-2022 COVID PCR spillover, Dec 2023-Apr 2024
          updated national clinical guideline & multiplex PCR/T-NGS rollout; strictly fixed
          constant from mid-2024 through end-2025 so 2025 collapse is 100% endogenous).
  - Dual dynamically compatible kinetics regimes + structural mismatch diagnostic:
      (1) ch7_baseline_serion2008: D_R=33.5 yr + Serion 2008 scaled kernel (psi_boost=1)
      (2) long_immunity_nominal_ecdc: D_R=80.0 yr + Nominal ECDC kernel (psi_boost=0)
      (3) mismatch_dr33_nominal_ecdc: D_R=33.5 yr forced onto Nominal ECDC kernel.

Outputs saved to results/dynamic_burden/
"""
from __future__ import annotations

import calendar
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numba as nb
import numpy as np
import pandas as pd
import yaml
from scipy import optimize

ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".bp_serology_root").is_file())
TABLES = ROOT / "data/tables"
FUSION_DIR = ROOT / "results/fusion"
MC_DIR = ROOT / "results/multicenter_burden"
SHARED_CN = ROOT / "data/surveillance/unified"
UNIFIED_MONTHLY_CSV = SHARED_CN / "china_pertussis_monthly_2010_2025_unified.csv"
UNIFIED_AGE5_CSV = SHARED_CN / "china_pertussis_age_year_2010_2024_5bands.csv"
UNIFIED_AGE8_CSV = SHARED_CN / "china_pertussis_age_year_2010_2024_8groups.csv"
UNIFIED_RECON_CSV = SHARED_CN / "china_pertussis_surveillance_reconciliation_2004_2025.csv"
S16_CFG = ROOT / "data/demography_contact"
WPP_SINGLE_AGE_CSV = (
    ROOT / "data/demography_contact/china_single_age_source.csv"
)
OUT_DIR = ROOT / "results/dynamic_burden"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_KEYS = [
    "infant_0_2m", "infant_3_11m", "child_1_4y", "child_5_9y",
    "adolescent_10_17y", "young_adult_18_39y", "middle_adult_40_64y", "elderly_65plus",
]
AGE_CN = [
    "0～2月龄", "3～11月龄", "1～4岁", "5～9岁",
    "10～17岁", "18～39岁", "40～64岁", "≥65岁",
]
N_AGE = 8

AGE_DUR_YR = np.array([0.25, 0.75, 4.0, 5.0, 8.0, 22.0, 25.0, 15.0], dtype=np.float64)
AGE_DUR_D = AGE_DUR_YR * 365.25
AGING_RATE = 1.0 / AGE_DUR_D

# Exact Chapter 7 SVEIARS biological kernel constants
SIGMA = 1.0 / 9.0
GAMMA_I = 1.0 / 24.0
GAMMA_A = 1.0 / 17.3
RHO_A_BASE = 0.35
VE_SUS = 0.15
VE_SYM = 0.8670588235  # 1 - (1-0.15)(1-0.8670588) = 0.887 (exact Ch7 & aligned to Ch6 1-yr VE 89.1%)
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

# Exact Chapter 7 China routine vaccination profile
VAX_COV_CHN = np.array([0.0, 0.865485, 0.90896, 0.84968, 0.66196, 0.20, 0.12, 0.08], dtype=np.float64)
TGT_DIST = np.zeros((8, 7), dtype=np.float64)
TGT_DIST[1, 1], TGT_DIST[1, 3], TGT_DIST[1, 5] = 0.25, 0.35, 0.40
TGT_DIST[2, 5], TGT_DIST[2, 6] = 0.65, 0.35
TGT_DIST[3, 5], TGT_DIST[3, 6] = 0.50, 0.50
TGT_DIST[4, 5], TGT_DIST[4, 6] = 0.30, 0.70
TGT_DIST[5, 5], TGT_DIST[5, 6] = 0.10, 0.90
TGT_DIST[6, 5], TGT_DIST[6, 6] = 0.05, 0.95
TGT_DIST[7, 5], TGT_DIST[7, 6] = 0.03, 0.97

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

# Exact continuous age intervals [age_lo, age_hi) (in completed years) for all 32 serology records
# Verified directly against age_label_raw & weight_scheme in ch4_m2_serology_inputs_audit.csv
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

AGE_BIN_EDGES = np.array([0.0, 0.25, 1.0, 5.0, 10.0, 18.0, 40.0, 65.0, 101.0], dtype=np.float64)


def build_cohort_age_grid(kernel_len: int = 3653) -> Dict[str, np.ndarray]:
    """Build exact Lagrangian birth-cohort quadrature grid & precomputed lag-segment map.

    Grid resolution (163 nodes covering [0, 101) yr):
      - <1y   (age 0):     12 monthly midpoints (0.5/12 .. 11.5/12) -> exact 0-2m (3) & 3-11m (9)
      - 1-17y (ages 1-17):  4 quarterly midpoints per year (k + 0.125, 0.375, 0.625, 0.875)
      - >=18y (ages 18-100): 1 yearly midpoint per year (k + 0.5)
    For every node x_i and lag tau in [0, min(kernel_len-1, floor(365.25 * x_i))],
    past age x_past = x_i - tau/365.25 >= 0 is mapped to its exact model age bin a_past in 0..7.
    Zero exposure is accumulated before birth (x_past < 0).
    """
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
    """Population-weighted node vector over [age_lo, age_hi) using UN WPP single-age population."""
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
    """(8, N_nodes) population-weight matrix mapping cohort nodes onto the 8 model age groups."""
    W = np.zeros((N_AGE, len(cohort_grid["x_nodes"])), dtype=np.float64)
    for a in range(N_AGE):
        W[a] = make_interval_node_weights(cohort_grid, p101, float(AGE_BIN_EDGES[a]), float(AGE_BIN_EDGES[a + 1]))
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
    assert np.max(np.abs((C_set["home"] + C_set["school"] + C_set["work"] + C_set["other"]) - C_all)) < 1e-10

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
    ecdc = pd.read_csv(TABLES / "ch4_ecdc_model4_response_categories.csv").sort_values(
        "days_since_source_model_origin"
    )
    days = ecdc["days_since_source_model_origin"].to_numpy(dtype=np.float64)
    p40 = 1.0 - ecdc["p_le40"].to_numpy(dtype=np.float64)
    p80 = ecdc["p_gt80_le100"].to_numpy(dtype=np.float64) + ecdc["p_gt100"].to_numpy(dtype=np.float64)
    p100 = ecdc["p_gt100"].to_numpy(dtype=np.float64)

    grid_d = np.arange(0, 3653, dtype=np.float64)
    k40 = np.interp(grid_d, days, p40)
    k80 = np.interp(grid_d, days, p80)
    k100 = np.interp(grid_d, days, p100)

    with (FUSION_DIR / "ch4_m2_summary_metrics.json").open("r", encoding="utf-8") as f:
        m2_sum = json.load(f)
    serion_ratio = float(m2_sum["kernels"]["serion_100_scale_ratio"])

    return {
        "serion_ratio": serion_ratio,
        "nominal_ecdc": {40: k40, 80: k80, 100: k100},
        "serion_2008_scaled": {40: k40 * serion_ratio, 80: k80 * serion_ratio, 100: k100 * serion_ratio},
        "omega_yr": {
            "nominal_ecdc": {40: float(k40.sum() / 365.25), 80: float(k80.sum() / 365.25), 100: float(k100.sum() / 365.25)},
            "serion_2008_scaled": {
                40: float((k40 * serion_ratio).sum() / 365.25),
                80: float((k80 * serion_ratio).sum() / 365.25),
                100: float((k100 * serion_ratio).sum() / 365.25),
            },
        },
    }


def load_empirical_targets() -> Dict[str, object]:
    cohort_grid = build_cohort_age_grid(kernel_len=3653)
    wpp_101 = {yr: load_wpp2024_single_age(yr) for yr in range(2010, 2026)}
    age8_node_weights = {yr: make_age8_node_weight_matrix(cohort_grid, wpp_101[yr]) for yr in range(2010, 2026)}

    sero_df = pd.read_csv(FUSION_DIR / "ch4_m2_serology_inputs_audit.csv")
    w_cols = [f"w_{k}" for k in AGE_KEYS]
    sero_records = []
    for _, r in sero_df.iterrows():
        oid = str(r["obs_id"])
        sid = str(r["study_id"])
        s_yr = float(STUDY_SURVEY_YEAR[sid])
        wpp_yr = min(max(int(math.floor(s_yr)), 2010), 2025)
        age_lo, age_hi = SERO_AGE_BOUNDS[oid]
        node_w = make_interval_node_weights(cohort_grid, wpp_101[wpp_yr], age_lo, age_hi)
        sero_records.append({
            "obs_id": oid,
            "study_id": sid,
            "era": str(r["era"]),
            "survey_yr": s_yr,
            "wpp_yr": wpp_yr,
            "age_lo": age_lo,
            "age_hi": age_hi,
            "cutoff": int(r["cutoff_iu_ml"]),
            "k_pos": float(r["k_pos"]),
            "n_tot": float(r["n_tot"]),
            "obs_pct": float(r["obs_pos_pct"]),
            "weights": r[w_cols].to_numpy(dtype=np.float64),
            "node_weights": node_w,
            "strict_age_matched": bool(r["strict_age_matched"]),
        })

    # 192 monthly China statutory surveillance records (Jan 2010 - Dec 2025, Caliber B: public monthly, aligned with Ch2)
    mo_df = pd.read_csv(UNIFIED_MONTHLY_CSV).sort_values(["year", "month"]).reset_index(drop=True)
    assert len(mo_df) == 192
    mo_yr = mo_df["year"].to_numpy(dtype=np.int64)
    mo_m = mo_df["month"].to_numpy(dtype=np.int64)
    mo_cases = mo_df["cases_public_monthly"].to_numpy(dtype=np.float64)
    mo_cal = mo_df["cal_yr"].to_numpy(dtype=np.float64)
    mo_days = mo_df["days_in_month"].to_numpy(dtype=np.float64)

    # 180 monthly NNDRS onset-date records (Jan 2010 - Dec 2024) for monthly caliber sensitivity check
    dyn_df = mo_df[mo_df["year"] <= 2024].sort_values(["year", "month"]).reset_index(drop=True)
    assert len(dyn_df) == 180 and dyn_df["cases_nndrs_monthly"].notna().all()
    dyn_mo_yr = dyn_df["year"].to_numpy(dtype=np.int64)
    dyn_mo_m = dyn_df["month"].to_numpy(dtype=np.int64)
    dyn_mo_cases = dyn_df["cases_nndrs_monthly"].to_numpy(dtype=np.float64)
    dyn_mo_cal = dyn_df["cal_yr"].to_numpy(dtype=np.float64)
    dyn_mo_days = dyn_df["days_in_month"].to_numpy(dtype=np.float64)

    # Caliber A: Finalized annual totals (2010-2024 merged PHSDC+NNDRS + 2025 NDCPA finalized 33,364; NEVER mixed with monthly sums!)
    recon_df = pd.read_csv(UNIFIED_RECON_CSV).set_index("year")
    obs_annual_totals = {int(yr): float(recon_df.loc[yr, "caliber_a_finalized_annual_cases"]) for yr in range(2010, 2026)}

    # Caliber A: Exact UN WPP 2024 standardized 5-band & 8-group age counts (2010-2024)
    m5_df = pd.read_csv(UNIFIED_AGE5_CSV)
    m8_df = pd.read_csv(UNIFIED_AGE8_CSV)
    band5_order = ["<1岁", "1～4岁", "5～9岁", "10～19岁", "≥20岁"]

    wpp_8 = {yr: wpp_to_8groups(wpp_101[yr]) for yr in range(2010, 2026)}
    wpp_5 = {}
    for yr in range(2010, 2026):
        p101 = wpp_101[yr]
        wpp_5[yr] = np.array([
            p101[0], p101[1:5].sum(), p101[5:10].sum(), p101[10:20].sum(), p101[20:].sum()
        ], dtype=np.float64)

    age_2010_2024_8 = {}
    age_2010_2024_5 = {}
    for yr in range(2010, 2025):
        s8 = m8_df[m8_df["year"] == yr].sort_values("order")
        age_2010_2024_8[yr] = s8["cases"].to_numpy(dtype=np.float64)
        s5 = m5_df[m5_df["year"] == yr].set_index("age_band")
        age_2010_2024_5[yr] = np.array([float(s5.loc[b, "cases"]) for b in band5_order], dtype=np.float64)

    obs_2024_monthly = mo_cases[mo_yr == 2024]
    obs_2025_monthly = mo_cases[mo_yr == 2025]

    ps_df = pd.read_csv(MC_DIR / "ch4_mc_poststrat_national_hosp_8groups.csv")
    pyr_df = pd.read_csv(FUSION_DIR / "ch4_m2_surveillance_pyramid_8groups.csv")

    return {
        "cohort_grid": cohort_grid,
        "wpp_101": wpp_101,
        "age8_node_weights": age8_node_weights,
        "sero_records": sero_records,
        "obs_annual_totals": obs_annual_totals,
        "mo_yr": mo_yr,
        "mo_m": mo_m,
        "mo_cases": mo_cases,
        "mo_cal": mo_cal,
        "mo_days": mo_days,
        "dyn_mo_yr": dyn_mo_yr,
        "dyn_mo_m": dyn_mo_m,
        "dyn_mo_cases": dyn_mo_cases,
        "dyn_mo_cal": dyn_mo_cal,
        "dyn_mo_days": dyn_mo_days,
        "age_2021_2024_8": age_2010_2024_8,
        "age_2021_2024_5": age_2010_2024_5,
        "wpp_8": wpp_8,
        "wpp_5": wpp_5,
        "obs_2024_monthly": obs_2024_monthly,
        "obs_2025_monthly": obs_2025_monthly,
        "hosp_ps_rate": ps_df["rate_poststrat_100k"].to_numpy(dtype=np.float64),
        "yiwu_sym_rate": pyr_df["sym_yiwu_obs_per100k"].to_numpy(dtype=np.float64),
    }


@nb.njit(cache=True)
def _pre_transition_ramp(cal_yr: float, pre_scale: float) -> float:
    """Monotone pre-COVID biological transition (2016.5 -> 2019.9): aP school-cohort & MRBP accumulation.
    Strictly pre_scale before 2016.5 and strictly 1.0 after 2019.9 (zero post-2019 exogenous drift)."""
    if cal_yr <= 2016.5:
        return pre_scale
    if cal_yr >= 2019.9:
        return 1.0
    u = (cal_yr - 2016.5) / 3.4
    return pre_scale + (1.0 - pre_scale) * 0.5 * (1.0 - math.cos(math.pi * u))


@nb.njit(cache=True)
def _phsm_mult_3phase(cal_yr: float, r20: float, r21: float, r23: float):
    """Exact empirical 3-phase China COVID-19 PHSM & exit-wave calendar (aligned with Ch2):
      Phase I  (2020.06 - 2020.42, Jan 23 - May 31, 2020): strict nationwide lockdown + school closure
      Phase II (2020.42 - 2022.75, Jun 2020 - Sep 2022): dynamic zero-COVID light non-home precautions
      Phase III(2022.75 - 2023.17, Oct 2022 - Feb 2023): late-2022 Omicron lockdowns + exit wave
      Ramp     (2023.17 - 2023.58, Mar - Jul 2023): gradual normalization to full contact (1.0, 1.0).
    """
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
def _rhs_unified_nb(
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
    C_h: np.ndarray,
    C_s: np.ndarray,
    C_w: np.ndarray,
    yrs: np.ndarray,
    p_wpp: np.ndarray,
    b_wpp: np.ndarray,
    vcov: np.ndarray,
    tdist: np.ndarray,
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

    dY = np.zeros((8, 30), dtype=np.float64)
    N = np.zeros(8, dtype=np.float64)
    for a in range(8):
        s = 0.0
        for j in range(30):
            v = st[a, j]
            if v > 0.0:
                s += v
        N[a] = s if s > 1.0 else 1.0

    ms, mo = _phsm_mult_3phase(cal_yr, r20, r21, r23)
    pm = _pre_transition_ramp(cal_yr, pre_scale)
    seas = 1.0 + SEAS_AMP * math.cos(2.0 * math.pi * (doy - SEAS_PHASE) / 365.25)

    J_sym = np.zeros(8, dtype=np.float64)
    J_asym = np.zeros(8, dtype=np.float64)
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
        J_sym[bb] = js / N[bb]
        J_asym[bb] = ja / N[bb]
        J_tot[bb] = J_sym[bb] + J_asym[bb]

    lam = np.zeros(8, dtype=np.float64)
    for a in range(8):
        acc = 0.0
        for bb in range(8):
            acc += (C_h[a, bb] + ms * C_s[a, bb] + mo * C_w[a, bb]) * J_tot[bb]
        v = beta0 * pm * seas * acc
        lam[a] = v if v > 0.0 else 0.0

    tp = 0.0
    for a in range(8):
        tp += N[a]
    ib = tp * IMPORT_RATE_PER_100K_YR / 1.0e5 / 365.25

    inf_inc = np.zeros(8, dtype=np.float64)
    bst_inc = np.zeros(8, dtype=np.float64)
    sym_inc = np.zeros(8, dtype=np.float64)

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
            dY[a, 14 + o] += syo - GAMMA_I * iv
            dY[a, 21 + o] += asyo - GAMMA_A * av
            rca += GAMMA_I * iv + GAMMA_A * av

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

        if vcov[a] > 0.0:
            td = 0.0
            defs = np.zeros(7, dtype=np.float64)
            for o in range(1, 7):
                if tdist[a, o] > 0.0:
                    des = N[a] * vcov[a] * tdist[a, o]
                    cur = st[a, o] if st[a, o] > 0.0 else 0.0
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
                            dY[a, o] += tfl * (defs[o] / td)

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
        for j in range(30):
            fl = ar * (st[a, j] if st[a, j] > 0.0 else 0.0)
            dY[a, j] -= fl
            dY[a + 1, j] += fl
    dY[0, 0] += by / 365.25
    ar7 = aging_rate[7]
    for j in range(30):
        dY[7, j] -= ar7 * (st[7, j] if st[7, j] > 0.0 else 0.0)

    for a in range(8):
        ndg = (pt[a] - N[a]) / (30.0 * N[a])
        for j in range(30):
            val = st[a, j] if st[a, j] > 0.0 else 0.0
            dY[a, j] += ndg * val

    return dY, lam, inf_inc, bst_inc, sym_inc, N, J_sym, J_asym


@nb.njit(cache=True)
def _integrate_unified_nb(
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    dr_yr: float,
    rho_A: float,
    eta_b: float,
    s_W: float,
    dt_days: float,
    start_year: int,
    end_year: int,
    record_start_year: int,
    C_h: np.ndarray,
    C_s: np.ndarray,
    C_w: np.ndarray,
    yrs: np.ndarray,
    p_wpp: np.ndarray,
    b_wpp: np.ndarray,
    vcov: np.ndarray,
    tdist: np.ndarray,
    sus_orig: np.ndarray,
    inf_orig: np.ndarray,
    p_sym_8x7: np.ndarray,
    aging_rate: np.ndarray,
    imp_age_w: np.ndarray,
):
    Y = np.zeros((8, 30), dtype=np.float64)
    ir = np.array([0.0, 0.02, 0.05, 0.12, 0.25, 0.45, 0.52, 0.58])
    iw = np.array([0.0, 0.01, 0.02, 0.08, 0.15, 0.25, 0.28, 0.28])
    for a in range(8):
        p0 = p_wpp[0, a]
        vc = vcov[a]
        rem = max(0.05, 1.0 - vc)
        sf = max(0.05, rem * (1.0 - ir[a] - iw[a]))
        Y[a, 0] = p0 * sf
        for o in range(1, 7):
            Y[a, o] = p0 * vc * tdist[a, o]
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
    rec_pop = np.zeros((n_rec, 8), dtype=np.float64)
    rec_lam = np.zeros((n_rec, 8), dtype=np.float64)
    rec_Js = np.zeros((n_rec, 8), dtype=np.float64)
    rec_Ja = np.zeros((n_rec, 8), dtype=np.float64)

    snap_targets = np.array([2019.5, 2020.25, 2021.5, 2022.9, 2024.45, 2025.5])
    snaps = np.zeros((6, 8, 30), dtype=np.float64)
    snap_done = np.zeros(6, dtype=np.int64)

    cur_t = 0.0
    next_rec_d = float(rec_start_day)
    ridx = 0

    for step in range(n_steps + 1):
        cy = start_year + cur_t / 365.25
        doy = cur_t % 365.25

        if cur_t >= next_rec_d - 1e-9 and ridx < n_rec:
            _, lam0, inf0, bst0, sym0, N0, Js0, Ja0 = _rhs_unified_nb(
                cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
                C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov, tdist,
                sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
            )
            rec_cal[ridx] = cy
            for a in range(8):
                rec_inf[ridx, a] = inf0[a] / N0[a]
                rec_bst[ridx, a] = bst0[a] / N0[a]
                rec_sym[ridx, a] = sym0[a] / N0[a]
                rec_pop[ridx, a] = N0[a]
                rec_lam[ridx, a] = lam0[a]
                rec_Js[ridx, a] = Js0[a]
                rec_Ja[ridx, a] = Ja0[a]
            for si in range(6):
                if snap_done[si] == 0 and cy >= snap_targets[si]:
                    snaps[si] = Y.copy()
                    snap_done[si] = 1
            ridx += 1
            next_rec_d += 1.0

        if step == n_steps:
            break

        k1, _, _, _, _, _, _, _ = _rhs_unified_nb(
            cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov, tdist,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        tm = cur_t + 0.5 * dt_days
        cm = start_year + tm / 365.25
        dm = tm % 365.25
        k2, _, _, _, _, _, _, _ = _rhs_unified_nb(
            cm, dm, Y + 0.5 * dt_days * k1, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov, tdist,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        k3, _, _, _, _, _, _, _ = _rhs_unified_nb(
            cm, dm, Y + 0.5 * dt_days * k2, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov, tdist,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        te = cur_t + dt_days
        ce = start_year + te / 365.25
        de = te % 365.25
        k4, _, _, _, _, _, _, _ = _rhs_unified_nb(
            ce, de, Y + dt_days * k3, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov, tdist,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        Y = Y + (dt_days / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        for a in range(8):
            for j in range(30):
                if Y[a, j] < 0.0:
                    Y[a, j] = 0.0
        cur_t = te

    return (
        rec_cal[:ridx], rec_inf[:ridx], rec_bst[:ridx], rec_sym[:ridx],
        rec_pop[:ridx], rec_lam[:ridx], rec_Js[:ridx], rec_Ja[:ridx], snaps,
    )


def run_unified_model(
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
    dt_days: float = 1.0,
) -> Dict[str, object]:
    cal, inf, bst, sym, pop, lam, Js, Ja, snaps = _integrate_unified_nb(
        float(beta0), float(pre_scale), float(r20), float(r21), float(r23),
        float(dr_yr), float(rho_A), float(eta_b), float(s_W), float(dt_days),
        1955, 2026, 1999,
        demo["C_home"], demo["C_school"], demo["C_work_other"],
        demo["years"], demo["pop_by_yr"], demo["births_by_yr"],
        VAX_COV_CHN, TGT_DIST, SUS_ORIG, INF_ORIG, P_SYM_8x7, AGING_RATE, IMPORT_AGE_W,
    )
    return {
        "cal_yr": cal, "inf_rate": inf, "boost_rate": bst, "sym_rate": sym,
        "pop": pop, "lam": lam, "J_sym": Js, "J_asym": Ja,
        "snapshots": {
            "2019_base": snaps[0], "2020_lockdown": snaps[1], "2021_phsm": snaps[2],
            "2022_omicron": snaps[3], "2024_peak": snaps[4], "2025_trough": snaps[5],
        },
    }


def _smooth_step(t_arr: np.ndarray, t0: float, t1: float) -> np.ndarray:
    u = np.clip((t_arr - t0) / (t1 - t0), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * u))


def build_monotone_rho_basis(t_arr: np.ndarray) -> np.ndarray:
    """Strictly monotone non-decreasing 4-era clinical diagnostic capture basis (2010–2025):
      Era 1 (2013.2 -> 2015.5): post-wP/aP transition diagnostic awareness & sentinel expansion
      Era 2 (2016.5 -> 2019.8): pre-COVID pediatric PCR adoption
      Era 3 (2021.0 -> 2022.4): COVID-era hospital PCR infrastructure spillover
      Era 4 (2023.85 -> 2024.35): Dec 2023 clinical guideline (2023 edition) & multiplex PCR rollout
      Post-2024.35 -> 2025.99: strictly constant (2025 trough is 100% endogenous).
    """
    b0 = _smooth_step(t_arr, 2013.2, 2015.5)
    b1 = _smooth_step(t_arr, 2016.5, 2019.8)
    b2 = _smooth_step(t_arr, 2021.0, 2022.4)
    b3 = _smooth_step(t_arr, 2023.85, 2024.35)
    return np.column_stack([np.ones_like(t_arr), b0, b1, b2, b3])


def eval_monotone_rho(t_arr: np.ndarray, coefs: Tuple[float, ...]) -> np.ndarray:
    X = build_monotone_rho_basis(t_arr)
    return np.exp(X @ np.array(coefs, dtype=np.float64))


def fit_monotone_rho_profile(
    sym_tot_d: np.ndarray,
    month_slices: List[Tuple[int, int]],
    targets: Dict[str, object],
    *,
    mo_yr_override: np.ndarray | None = None,
    mo_cases_override: np.ndarray | None = None,
    mo_cal_override: np.ndarray | None = None,
) -> Tuple[float, Tuple[float, float, float, float, float], np.ndarray]:
    """Exact globally optimal bounded NNLS fit of monotone 4-era clinical capture rho(t)."""
    mo_yr = targets["mo_yr"] if mo_yr_override is None else mo_yr_override
    mo_cases = targets["mo_cases"] if mo_cases_override is None else mo_cases_override
    mo_cal = targets["mo_cal"] if mo_cal_override is None else mo_cal_override
    X_mon = build_monotone_rho_basis(mo_cal)

    sym_mo = np.array([sym_tot_d[a:z].sum() for a, z in month_slices], dtype=np.float64)
    y = np.log(np.maximum(mo_cases, 1.0)) - np.log(np.maximum(sym_mo, 1.0))
    res = optimize.lsq_linear(X_mon, y, bounds=([-12.0, 0.0, 0.0, 0.0, 0.0], [-2.0, 2.0, 2.2, 1.8, 2.2]))
    c0, d0, d1, d2, d3 = [float(v) for v in res.x]
    log_rho = X_mon @ res.x
    err = log_rho - y
    pred_mo = sym_mo * np.exp(log_rho)
    ann_err = 0.0
    for yr in np.unique(mo_yr):
        mk = mo_yr == yr
        ann_err += (math.log(max(float(pred_mo[mk].sum()), 1.0)) - math.log(max(float(mo_cases[mk].sum()), 1.0))) ** 2
    scale_fac = 132.0 / float(len(mo_cases))
    loss_mo = scale_fac * (0.5 * float(np.sum((err / 0.35) ** 2)) + 3.0 * ann_err / (0.20 ** 2))
    return loss_mo, (c0, d0, d1, d2, d3), pred_mo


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
    """Exact Lagrangian birth-cohort antibody convolution across all age quadrature nodes.

    At lag tau in [0, min(T_K, floor(365.25 * x_i))], past age x_past = x_i - tau/365.25 >= 0
    is mapped to its historical model age bin a_past; exposure before birth (x_past < 0) is strictly zero.
    Prefix-sum decomposition evaluates all 163 age nodes to machine precision in O(L*8 + N_nodes*4).
    """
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


def convolve_seroprev_day(
    day_idx: int,
    sero_rate: np.ndarray,
    kernel_daily: np.ndarray,
    cohort_grid: Dict[str, np.ndarray],
    age8_weights: np.ndarray,
    b0: float = B0_DEFAULT,
) -> np.ndarray:
    """Population-weighted birth-cohort seroprevalence for each of the 8 model age groups."""
    p_nodes = convolve_cohort_nodes_day(day_idx, sero_rate, kernel_daily, cohort_grid, b0=b0)
    return age8_weights @ p_nodes


def convolve_seroprev_series(
    cal_yr: np.ndarray,
    sero_rate: np.ndarray,
    kernel_daily: np.ndarray,
    cohort_grid: Dict[str, np.ndarray],
    age8_node_weights: Dict[int, np.ndarray],
    b0: float = B0_DEFAULT,
    stride: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    n = sero_rate.shape[0]
    idxs = np.arange(0, n, stride)
    out = np.zeros((len(idxs), N_AGE), dtype=np.float64)
    for k, d in enumerate(idxs):
        yr_key = min(max(int(math.floor(float(cal_yr[d]))), 2010), 2025)
        out[k] = convolve_seroprev_day(int(d), sero_rate, kernel_daily, cohort_grid, age8_node_weights[yr_key], b0=b0)
    return idxs, out


def compute_ngm_elasticity(
    state: np.ndarray,
    beta0: float,
    pre_scale: float,
    cal_yr: float,
    r20: float,
    r21: float,
    r23: float,
    demo: Dict[str, object],
    *,
    rho_A: float = RHO_A_BASE,
    eta_b: float = ETA_BOOST_BASE,
    s_W: float = S_W_BASE,
) -> Dict[str, object]:
    st = np.maximum(state, 0.0)
    N = np.maximum(st.sum(axis=1), 1.0)
    ms, mo = _phsm_mult_3phase(cal_yr, r20, r21, r23)
    pm = _pre_transition_ramp(cal_yr, pre_scale)
    C_t = demo["C_home"] + ms * demo["C_school"] + mo * demo["C_work_other"]

    S_eff = np.zeros(N_AGE, dtype=np.float64)
    tau_I = np.zeros(N_AGE, dtype=np.float64)
    tau_A = np.zeros(N_AGE, dtype=np.float64)

    for a in range(N_AGE):
        w_orig = st[a, 0:7] * SUS_ORIG
        w_brk = (1.0 - eta_b) * s_W * st[a, 29]
        tot_sus = float(w_orig.sum() + w_brk)
        S_eff[a] = tot_sus / N[a]
        if tot_sus > 1e-12:
            pi_o = w_orig / tot_sus
            pi_o[0] += w_brk / tot_sus
        else:
            pi_o = np.zeros(7); pi_o[0] = 1.0
        tau_I[a] = float(np.sum(pi_o * INF_ORIG * P_SYM_8x7[a] * (1.0 / GAMMA_I)))
        tau_A[a] = float(np.sum(pi_o * INF_ORIG * (1.0 - P_SYM_8x7[a]) * rho_A * (1.0 / GAMMA_A)))

    b_eff = beta0 * pm
    K_I = b_eff * (S_eff[:, None] * C_t) * tau_I[None, :]
    K_A = b_eff * (S_eff[:, None] * C_t) * tau_A[None, :]
    K_tot = K_I + K_A

    eigvals, eigvecs_r = np.linalg.eig(K_tot)
    idx_max = int(np.argmax(np.real(eigvals)))
    Re = float(np.real(eigvals[idx_max]))
    u = np.abs(np.real(eigvecs_r[:, idx_max]))
    _, eigvecs_l = np.linalg.eig(K_tot.T)
    idx_l = int(np.argmax(np.real(np.linalg.eigvals(K_tot.T))))
    v = np.abs(np.real(eigvecs_l[:, idx_l]))
    v = v / float(np.dot(v, u))

    E_tot = (v[:, None] * K_tot * u[None, :]) / max(Re, 1e-12)
    E_I = (v[:, None] * K_I * u[None, :]) / max(Re, 1e-12)
    E_A = (v[:, None] * K_A * u[None, :]) / max(Re, 1e-12)

    return {
        "Re": Re,
        "E_tot": E_tot,
        "E_I": E_I,
        "E_A": E_A,
        "source_share_tot_pct": E_tot.sum(axis=0) * 100.0,
        "source_share_sym_pct": E_I.sum(axis=0) * 100.0,
        "source_share_asym_pct": E_A.sum(axis=0) * 100.0,
        "asym_total_Re_share_pct": float(E_A.sum() * 100.0),
        "school_5_17_Re_share_pct": float(E_tot[:, [3, 4]].sum() * 100.0),
        "adult_18p_Re_share_pct": float(E_tot[:, [5, 6, 7]].sum() * 100.0),
    }


def compute_dynamic_waifw(
    sim: Dict[str, object],
    r20: float,
    r21: float,
    r23: float,
    demo: Dict[str, object],
    phase_windows: List[Tuple[str, str, float, float]],
) -> pd.DataFrame:
    cal = sim["cal_yr"]
    Js = sim["J_sym"]
    Ja = sim["J_asym"]
    rows = []

    for ph_key, ph_cn, y0, y1 in phase_windows:
        mask = (cal >= y0) & (cal < y1)
        idxs = np.where(mask)[0]
        foi_sym_02 = np.zeros(N_AGE, dtype=np.float64)
        foi_asym_02 = np.zeros(N_AGE, dtype=np.float64)
        foi_sym_311 = np.zeros(N_AGE, dtype=np.float64)
        foi_asym_311 = np.zeros(N_AGE, dtype=np.float64)
        for d in idxs:
            ms, mo = _phsm_mult_3phase(float(cal[d]), r20, r21, r23)
            C_t = demo["C_home"] + ms * demo["C_school"] + mo * demo["C_work_other"]
            foi_sym_02 += C_t[0] * Js[d]
            foi_asym_02 += C_t[0] * Ja[d]
            foi_sym_311 += C_t[1] * Js[d]
            foi_asym_311 += C_t[1] * Ja[d]

        tot_02 = float((foi_sym_02 + foi_asym_02).sum())
        tot_311 = float((foi_sym_311 + foi_asym_311).sum())
        for grp_lbl, fs, fa, tot in [
            ("0～2月龄", foi_sym_02, foi_asym_02, tot_02),
            ("3～11月龄", foi_sym_311, foi_asym_311, tot_311),
        ]:
            sh_tot = (fs + fa) / max(tot, 1e-15) * 100.0
            sh_sym = fs / max(tot, 1e-15) * 100.0
            sh_asym = fa / max(tot, 1e-15) * 100.0
            rows.append({
                "phase_key": ph_key,
                "phase_cn": ph_cn,
                "infant_group": grp_lbl,
                "source_infant_lt1_pct": float(sh_tot[0] + sh_tot[1]),
                "source_child_1_4_pct": float(sh_tot[2]),
                "source_school_5_9_pct": float(sh_tot[3]),
                "source_adol_10_17_pct": float(sh_tot[4]),
                "source_sibling_1_17_pct": float(sh_tot[2] + sh_tot[3] + sh_tot[4]),
                "source_adult_18_39_pct": float(sh_tot[5]),
                "source_adult_40_64_pct": float(sh_tot[6]),
                "source_elderly_65p_pct": float(sh_tot[7]),
                "source_adult_18p_pct": float(sh_tot[5] + sh_tot[6] + sh_tot[7]),
                "asym_channel_pct": float(sh_asym.sum()),
                "sym_channel_pct": float(sh_sym.sum()),
                "adult_asym_share_of_total_pct": float(sh_asym[5:].sum()),
                "sibling_asym_share_of_total_pct": float(sh_asym[2:5].sum()),
            })
    return pd.DataFrame(rows)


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


def calibrate_regime(
    name: str,
    kin: str,
    dr_yr: float,
    psi_boost: float,
    init_list: List[np.ndarray],
    demo: Dict[str, object],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    month_slices: List[Tuple[int, int]],
    *,
    is_mismatch: bool = False,
    mo_prefix: str = "mo",
) -> Dict[str, object]:
    """Multi-start joint calibration to 32 serology strata + 192 monthly China statutory reports (2010–2025)."""
    mo_yr_use = targets[f"{mo_prefix}_yr"]
    mo_m_use = targets[f"{mo_prefix}_m"]
    mo_cases_use = targets[f"{mo_prefix}_cases"]
    mo_cal_use = targets[f"{mo_prefix}_cal"]
    mo_days_use = targets[f"{mo_prefix}_days"]

    cohort_grid = targets["cohort_grid"]
    age8_node_weights = targets["age8_node_weights"]

    def unpack(th: np.ndarray) -> Tuple[float, float, float, float, float]:
        b = math.exp(float(np.clip(th[0], -4.5, -2.4)))
        pre_s = 0.80 + 0.20 / (1.0 + math.exp(-float(np.clip(th[1], -6.0, 6.0))))  # [0.80, 1.00]
        r20 = 0.30 + 0.32 / (1.0 + math.exp(-float(np.clip(th[2], -6.0, 6.0))))    # [0.30, 0.62]
        r21 = 0.01 + 0.17 / (1.0 + math.exp(-float(np.clip(th[3], -6.0, 6.0))))    # [0.01, 0.18]
        r23 = 0.20 + 0.35 / (1.0 + math.exp(-float(np.clip(th[4], -6.0, 6.0))))    # [0.20, 0.55]
        return b, pre_s, r20, r21, r23

    def obj(th: np.ndarray) -> float:
        b, pre_s, r20, r21, r23 = unpack(th)
        sim = run_unified_model(b, pre_s, r20, r21, r23, demo, dr_yr=dr_yr)
        cal = sim["cal_yr"]
        sr = sim["inf_rate"] + psi_boost * sim["boost_rate"]
        ll_sero = 0.0
        cache_nodes: Dict[Tuple[int, int], np.ndarray] = {}
        for rec in targets["sero_records"]:
            di = int(np.argmin(np.abs(cal - rec["survey_yr"])))
            key = (di, rec["cutoff"])
            p_nodes = cache_nodes.get(key)
            if p_nodes is None:
                p_nodes = convolve_cohort_nodes_day(di, sr, kernels[kin][rec["cutoff"]], cohort_grid, b0=B0_DEFAULT)
                cache_nodes[key] = p_nodes
            p = float(np.clip(np.dot(rec["node_weights"], p_nodes), 1e-9, 1.0 - 1e-9))
            ll_sero += rec["k_pos"] * math.log(p) + (rec["n_tot"] - rec["k_pos"]) * math.log(1.0 - p)

        sym_tot_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        loss_mo, _, _ = fit_monotone_rho_profile(
            sym_tot_d, month_slices, targets,
            mo_yr_override=mo_yr_use, mo_cases_override=mo_cases_use, mo_cal_override=mo_cal_use,
        )

        # Physical consistency guard: infant 2021->2024 epidemic rebound bounded so infant diagnostic expansion >= ~1.8x
        m21 = (cal >= 2021.0) & (cal < 2022.0)
        m24 = (cal >= 2024.0) & (cal < 2025.0)
        s21_inf = (sim["sym_rate"][m21, :2] * sim["pop"][m21, :2]).sum() / sim["pop"][m21, :2].sum()
        s24_inf = (sim["sym_rate"][m24, :2] * sim["pop"][m24, :2]).sum() / sim["pop"][m24, :2].sum()
        fe_inf = s24_inf / max(s21_inf, 1e-12)
        pen = 0.0
        if fe_inf > 13.5:
            pen += ((fe_inf - 13.5) / 1.5) ** 2
        w_mo = 0.25 if is_mismatch else 0.35
        return -(ll_sero / 5.5) + w_mo * loss_mo + 2.0 * pen

    import time as _time
    _t0 = _time.time()
    best_res = None
    for idx_s, x0 in enumerate(init_list):
        res = optimize.minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 160, "xatol": 2e-3, "fatol": 5e-3})
        print(f"  [{name}] start {idx_s+1}/{len(init_list)}: fun={res.fun:.2f}, nit={res.nit}, success={res.success}", flush=True)
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    print(f"  Calibrated {name} in {_time.time() - _t0:.1f}s (nit={best_res.nit}, nfev={best_res.nfev}, fun={best_res.fun:.2f})", flush=True)

    b, pre_s, r20, r21, r23 = unpack(best_res.x)
    sim = run_unified_model(b, pre_s, r20, r21, r23, demo, dr_yr=dr_yr)
    cal = sim["cal_yr"]
    sr = sim["inf_rate"] + psi_boost * sim["boost_rate"]

    ll, chi2 = 0.0, 0.0
    sero_fit_rows = []
    cache_nodes_fit: Dict[Tuple[int, int], np.ndarray] = {}
    for rec in targets["sero_records"]:
        di = int(np.argmin(np.abs(cal - rec["survey_yr"])))
        key = (di, rec["cutoff"])
        p_nodes = cache_nodes_fit.get(key)
        if p_nodes is None:
            p_nodes = convolve_cohort_nodes_day(di, sr, kernels[kin][rec["cutoff"]], cohort_grid, b0=B0_DEFAULT)
            cache_nodes_fit[key] = p_nodes
        p = float(np.clip(np.dot(rec["node_weights"], p_nodes), 1e-9, 1.0 - 1e-9))
        ll += rec["k_pos"] * math.log(p) + (rec["n_tot"] - rec["k_pos"]) * math.log(1.0 - p)
        chi2 += ((rec["k_pos"] - rec["n_tot"] * p) ** 2) / (rec["n_tot"] * p * (1.0 - p))
        sero_fit_rows.append({
            "regime": name, "obs_id": rec["obs_id"], "survey_yr": rec["survey_yr"],
            "age_lo": rec["age_lo"], "age_hi": rec["age_hi"],
            "era": rec["era"], "cutoff": rec["cutoff"],
            "obs_pct": rec["obs_pct"], "pred_pct": p * 100.0,
        })

    sym_tot_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
    _, rho_coefs, pred_mo = fit_monotone_rho_profile(
        sym_tot_d, month_slices, targets,
        mo_yr_override=mo_yr_use, mo_cases_override=mo_cases_use, mo_cal_override=mo_cal_use,
    )
    mo_cases = mo_cases_use
    mo_yr = mo_yr_use
    mo_m = mo_m_use
    mo_cal = mo_cal_use
    mo_days = mo_days_use
    corr_log_mo = float(np.corrcoef(np.log1p(mo_cases), np.log1p(pred_mo))[0, 1])
    rmse_log_mo = float(np.sqrt(np.mean((np.log(np.maximum(pred_mo, 1.0)) - np.log(np.maximum(mo_cases, 1.0))) ** 2)))
    rho_mo = eval_monotone_rho(mo_cal, rho_coefs)

    # Anchor 3-region post-stratified hospitalization risk per symptomatic case to 2019 baseline
    m19 = (cal >= 2019.0) & (cal < 2020.0)
    sym_rate_19_age = (sim["sym_rate"][m19] * sim["pop"][m19]).sum(axis=0) / sim["pop"][m19].mean(axis=0) * 1e5
    hosp_per_sym_ratio = targets["hosp_ps_rate"] / np.maximum(sym_rate_19_age, 1e-6)

    # Monthly 192-row observed vs fitted statutory reporting + upper burden rates
    om100 = kernels["omega_yr"][kin][100]
    k100_csum = np.zeros(len(kernels[kin][100]) + 1, dtype=np.float64)
    k100_csum[1:] = np.cumsum(kernels[kin][100])
    node_max_tau = np.minimum(len(kernels[kin][100]) - 1, np.floor(cohort_grid["x_nodes"] * 365.25).astype(np.int64))
    om100_eff_nodes = k100_csum[node_max_tau + 1] / 365.25

    monthly_rows = []
    for k_mo, (a_idx, z_idx) in enumerate(month_slices):
        p_m = sim["pop"][a_idx:z_idx].mean(axis=0)
        pop_tot = float(p_m.sum())
        d_m = float(mo_days[k_mo])
        ann_fac = (365.25 / d_m) * 1e5 / pop_tot
        inf_m = float((sim["inf_rate"][a_idx:z_idx] * sim["pop"][a_idx:z_idx]).sum())
        sero_m = float((sr[a_idx:z_idx] * sim["pop"][a_idx:z_idx]).sum())
        sym_m = float((sim["sym_rate"][a_idx:z_idx] * sim["pop"][a_idx:z_idx]).sum())
        hosp_m = float((sim["sym_rate"][a_idx:z_idx] * sim["pop"][a_idx:z_idx] * hosp_per_sym_ratio[None, :]).sum())
        di_m = int((a_idx + z_idx) // 2)
        yr_m = min(max(int(mo_yr[k_mo]), 2010), 2025)
        p100_m = convolve_seroprev_day(di_m, sr, kernels[kin][100], cohort_grid, age8_node_weights[yr_m])
        l_inv_m = -np.log(np.clip((1.0 - p100_m) / (1.0 - B0_DEFAULT), 1e-9, 1.0)) / om100
        stat_inv_m = float(np.dot(p_m / pop_tot, (1.0 - np.exp(-l_inv_m)) * 1e5))
        monthly_rows.append({
            "regime": name,
            "year": int(mo_yr[k_mo]),
            "month": int(mo_m[k_mo]),
            "cal_yr": float(mo_cal[k_mo]),
            "days_in_month": d_m,
            "pop_total_10k": pop_tot / 1e4,
            "obs_cases": float(mo_cases[k_mo]),
            "pred_cases": float(pred_mo[k_mo]),
            "obs_ann_rate_100k": float(mo_cases[k_mo]) * ann_fac,
            "pred_ann_rate_100k": float(pred_mo[k_mo]) * ann_fac,
            "inf_ann_rate_100k": inf_m * ann_fac,
            "sero_ann_rate_100k": sero_m * ann_fac,
            "sym_ann_rate_100k": sym_m * ann_fac,
            "hosp_ann_rate_100k": hosp_m * ann_fac,
            "static_inv_rate_100k": stat_inv_m,
            "rho_pct": float(rho_mo[k_mo] * 100.0),
        })
    monthly_df = pd.DataFrame(monthly_rows)

    ann_rows = []
    ann_by_yr = {}
    for yr in range(2010, 2026):
        mk = (cal >= yr) & (cal < yr + 1.0)
        m_yr = mo_yr == yr
        pop_a = sim["pop"][mk].mean(axis=0)
        inf_a = (sim["inf_rate"][mk] * sim["pop"][mk]).sum(axis=0)
        bst_a = (sim["boost_rate"][mk] * sim["pop"][mk]).sum(axis=0)
        sym_a = (sim["sym_rate"][mk] * sim["pop"][mk]).sum(axis=0)
        hosp_a = sym_a * hosp_per_sym_ratio
        ann_by_yr[yr] = {"pop": pop_a, "inf": inf_a, "bst": bst_a, "sym": sym_a, "hosp": hosp_a}

        di_mid = int(np.argmin(np.abs(cal - (yr + 0.5))))
        p100_dyn = convolve_seroprev_day(di_mid, sr, kernels[kin][100], cohort_grid, age8_node_weights[yr])
        # Standard static Eq. (4.6) naive inversion using full 10-year Omega(100)
        lam_static_inv = -np.log(np.clip((1.0 - p100_dyn) / (1.0 - B0_DEFAULT), 1e-9, 1.0)) / om100
        # Diagnostic: age-truncated Omega_eff(a, 100) and >=10y pure non-equilibrium lag ratio
        om100_eff_age8 = age8_node_weights[yr] @ om100_eff_nodes
        lam_static_inv_trunc = -np.log(np.clip((1.0 - p100_dyn) / (1.0 - B0_DEFAULT), 1e-9, 1.0)) / om100_eff_age8
        true_sero_rate_all = float((inf_a.sum() + psi_boost * bst_a.sum()) / pop_a.sum() * 1e5)
        static_inv_rate_all = float(np.dot(pop_a / pop_a.sum(), (1.0 - np.exp(-lam_static_inv)) * 1e5))
        static_inv_rate_trunc_all = float(np.dot(pop_a / pop_a.sum(), (1.0 - np.exp(-lam_static_inv_trunc)) * 1e5))
        true_sero_ge10 = float((inf_a[4:].sum() + psi_boost * bst_a[4:].sum()) / pop_a[4:].sum() * 1e5)
        static_inv_ge10 = float(np.dot(pop_a[4:] / pop_a[4:].sum(), (1.0 - np.exp(-lam_static_inv[4:])) * 1e5))
        true_sero_5_9 = float((inf_a[3] + psi_boost * bst_a[3]) / pop_a[3] * 1e5)
        stat_inv_5_9 = float((1.0 - math.exp(-lam_static_inv[3])) * 1e5)
        true_sero_18_39 = float((inf_a[5] + psi_boost * bst_a[5]) / pop_a[5] * 1e5)
        stat_inv_18_39 = float((1.0 - math.exp(-lam_static_inv[5])) * 1e5)

        has_mo = bool(np.any(m_yr))
        obs_mo_sum = float(mo_cases[m_yr].sum() / 1e4) if has_mo else np.nan
        pred_mo_sum = float(pred_mo[m_yr].sum() / 1e4) if has_mo else np.nan
        rho_eff = float(pred_mo[m_yr].sum() / max(sym_a.sum(), 1.0) * 100.0) if has_mo else float(eval_monotone_rho(np.array([yr + 0.5]), rho_coefs)[0] * 100.0)

        ann_rows.append({
            "regime": name, "year": yr,
            "pop_total_10k": float(pop_a.sum() / 1e4),
            "inf_total_10k": float(inf_a.sum() / 1e4),
            "boost_total_10k": float(bst_a.sum() / 1e4),
            "sero_events_total_10k": float((inf_a.sum() + psi_boost * bst_a.sum()) / 1e4),
            "sym_total_10k": float(sym_a.sum() / 1e4),
            "hosp_poststrat_10k": float(hosp_a.sum() / 1e4),
            "hosp_infant_lt1_10k": float((hosp_a[0] + hosp_a[1]) / 1e4),
            "obs_reported_10k": float(targets["obs_annual_totals"][yr] / 1e4),
            "obs_monthly_sum_10k": obs_mo_sum,
            "pred_reported_10k": pred_mo_sum,
            "rho_effective_pct": rho_eff,
            "true_sero_rate_all_100k": true_sero_rate_all,
            "static_inv_rate_all_100k": static_inv_rate_all,
            "dilution_ratio_static_over_true": static_inv_rate_all / max(true_sero_rate_all, 1e-6),
            "dilution_ratio_trunc_omega": static_inv_rate_trunc_all / max(true_sero_rate_all, 1e-6),
            "dilution_ratio_ge10_pure_lag": static_inv_ge10 / max(true_sero_ge10, 1e-6),
            "true_sero_5_9_100k": true_sero_5_9,
            "static_inv_5_9_100k": stat_inv_5_9,
            "true_sero_18_39_100k": true_sero_18_39,
            "static_inv_18_39_100k": stat_inv_18_39,
            "p100_convolved_all_pct": float(np.dot(pop_a / pop_a.sum(), p100_dyn) * 100.0),
            "p100_convolved_5_9_pct": float(p100_dyn[3] * 100.0),
            "p100_convolved_18_39_pct": float(p100_dyn[5] * 100.0),
        })

    # Exact 2021 -> 2024 log-additive decomposition on 5 standard bands + All ages
    decomp_5_rows = []
    bands_5 = [("<1岁", [0, 1]), ("1～4岁", [2]), ("5～9岁", [3]), ("10～19岁", [4]), ("≥20岁", [5, 6, 7])]
    for b_idx, (b_lbl, grp_idxs) in enumerate(bands_5):
        obs_r21 = float(targets["age_2021_2024_5"][2021][b_idx] / targets["wpp_5"][2021][b_idx] * 1e5)
        obs_r24 = float(targets["age_2021_2024_5"][2024][b_idx] / targets["wpp_5"][2024][b_idx] * 1e5)
        f_obs = obs_r24 / obs_r21
        sym_r21 = float(ann_by_yr[2021]["sym"][grp_idxs].sum() / ann_by_yr[2021]["pop"][grp_idxs].sum() * 1e5)
        sym_r24 = float(ann_by_yr[2024]["sym"][grp_idxs].sum() / ann_by_yr[2024]["pop"][grp_idxs].sum() * 1e5)
        f_epi = sym_r24 / max(sym_r21, 1e-9)
        f_det = f_obs / max(f_epi, 1e-9)
        log_obs = math.log(f_obs)
        log_epi = math.log(f_epi)
        log_det = math.log(f_det)
        decomp_5_rows.append({
            "regime": name, "age_band": b_lbl,
            "obs_rate_2021_100k": obs_r21, "obs_rate_2024_100k": obs_r24,
            "sym_rate_2021_100k": sym_r21, "sym_rate_2024_100k": sym_r24,
            "F_obs": f_obs, "F_epi": f_epi, "F_det": f_det,
            "log_F_obs": log_obs, "log_F_epi": log_epi, "log_F_det": log_det,
            "epi_log_share_pct": log_epi / log_obs * 100.0,
            "det_log_share_pct": log_det / log_obs * 100.0,
            "implied_rho_2021_pct": obs_r21 / max(sym_r21, 1e-9) * 100.0,
            "implied_rho_2024_pct": obs_r24 / max(sym_r24, 1e-9) * 100.0,
        })

    obs_tot_21 = targets["obs_annual_totals"][2021] / targets["wpp_5"][2021].sum() * 1e5
    obs_tot_24 = targets["obs_annual_totals"][2024] / targets["wpp_5"][2024].sum() * 1e5
    sym_tot_21 = ann_by_yr[2021]["sym"].sum() / ann_by_yr[2021]["pop"].sum() * 1e5
    sym_tot_24 = ann_by_yr[2024]["sym"].sum() / ann_by_yr[2024]["pop"].sum() * 1e5
    f_obs_all = obs_tot_24 / obs_tot_21
    f_epi_all = sym_tot_24 / sym_tot_21
    f_det_all = f_obs_all / f_epi_all
    decomp_5_rows.append({
        "regime": name, "age_band": "全人群合计",
        "obs_rate_2021_100k": obs_tot_21, "obs_rate_2024_100k": obs_tot_24,
        "sym_rate_2021_100k": sym_tot_21, "sym_rate_2024_100k": sym_tot_24,
        "F_obs": f_obs_all, "F_epi": f_epi_all, "F_det": f_det_all,
        "log_F_obs": math.log(f_obs_all), "log_F_epi": math.log(f_epi_all), "log_F_det": math.log(f_det_all),
        "epi_log_share_pct": math.log(f_epi_all) / math.log(f_obs_all) * 100.0,
        "det_log_share_pct": math.log(f_det_all) / math.log(f_obs_all) * 100.0,
        "implied_rho_2021_pct": obs_tot_21 / sym_tot_21 * 100.0,
        "implied_rho_2024_pct": obs_tot_24 / sym_tot_24 * 100.0,
    })

    phase_windows = [
        ("2019_base", "2019常态期", 2019.0, 2020.0),
        ("2020_lockdown", "2020严格封控期", 2020.08, 2020.42),
        ("2021_22_phsm", "2021—2022疫情抑降期", 2021.0, 2023.0),
        ("2024_resurg", "2024学龄复燃峰年", 2024.0, 2025.0),
        ("2025_trough", "2025耗竭回落期", 2025.0, 2026.0),
    ]
    waifw_df = compute_dynamic_waifw(sim, r20, r21, r23, demo, phase_windows)
    waifw_df["regime"] = name

    ngm_phases = {}
    for ph_k, ph_yr in [("2019_base", 2019.5), ("2020_lockdown", 2020.25), ("2021_phsm", 2021.5), ("2024_peak", 2024.45), ("2025_trough", 2025.5)]:
        ngm_phases[ph_k] = compute_ngm_elasticity(sim["snapshots"][ph_k], b, pre_s, ph_yr, r20, r21, r23, demo)

    m24 = (cal >= 2024.0) & (cal < 2025.0)
    peak_month_24 = 1.0 + int(np.argmax((sim["sym_rate"][m24] * sim["pop"][m24]).sum(axis=1))) / 30.4375

    return {
        "name": name, "kinetics": kin, "dr_yr": dr_yr, "psi_boost": psi_boost,
        "beta0": b, "R0": b * demo["r0_per_beta"], "pre_scale": pre_s,
        "r20": r20, "r21": r21, "r23": r23,
        "rho_coefs": rho_coefs,
        "rho10_pct": math.exp(rho_coefs[0]) * 100.0,
        "rho_mult_13_15": math.exp(rho_coefs[1]),
        "rho_mult_16_19": math.exp(rho_coefs[2]),
        "rho_mult_21_22": math.exp(rho_coefs[3]),
        "rho_mult_23_24": math.exp(rho_coefs[4]),
        "rho24_pct": math.exp(sum(rho_coefs)) * 100.0,
        "ll_sero": ll, "chi2_sero": chi2, "phi_sero": max(chi2 / 27.0, 1.0),
        "n_months_fit": int(len(mo_cases)),
        "corr_log_mo": corr_log_mo, "rmse_log_mo": rmse_log_mo,
        "peak_month_24": peak_month_24,
        "ann_df": pd.DataFrame(ann_rows),
        "monthly_df": monthly_df,
        "decomp_df": pd.DataFrame(decomp_5_rows),
        "waifw_df": waifw_df,
        "sero_fit_df": pd.DataFrame(sero_fit_rows),
        "ngm_phases": ngm_phases,
        "sim": sim,
        "ann_by_yr": ann_by_yr,
    }


def run_uncertainty_lhs(
    base_res: Dict[str, object],
    demo: Dict[str, object],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    month_slices: List[Tuple[int, int]],
    n_draws: int = 120,
    seed: int = 20261201,
) -> Dict[str, object]:
    """Correlated LHS uncertainty propagation over (beta0, pre_scale, r20, r21, r23, rho_A, eta_b, b0)."""
    rng = np.random.default_rng(seed)
    kin = base_res["kinetics"]
    dr_yr = base_res["dr_yr"]
    psi_b = base_res["psi_boost"]

    def lhs_u(k: int) -> np.ndarray:
        return rng.permutation((np.arange(n_draws) + rng.random(n_draws)) / n_draws)

    b_mult = np.exp((lhs_u(0) - 0.5) * 0.22)
    pre_arr = np.clip(base_res["pre_scale"] + (lhs_u(1) - 0.5) * 0.06, 0.80, 1.00)
    r20_arr = np.clip(base_res["r20"] + (lhs_u(2) - 0.5) * 0.12, 0.25, 0.65)
    r21_arr = np.clip(base_res["r21"] + (lhs_u(3) - 0.5) * 0.05, 0.01, 0.20)
    r23_arr = np.clip(base_res["r23"] + (lhs_u(4) - 0.5) * 0.10, 0.18, 0.58)
    rho_arr = 0.15 + lhs_u(5) * 0.35
    eta_arr = 0.50 + lhs_u(6) * 0.35
    b0_arr = lhs_u(7) * 0.008

    yrs_list = list(range(2010, 2026))
    inf_mat = np.zeros((n_draws, len(yrs_list)))
    sero_mat = np.zeros((n_draws, len(yrs_list)))
    sym_mat = np.zeros((n_draws, len(yrs_list)))
    hosp_mat = np.zeros((n_draws, len(yrs_list)))
    rep_mo_mat = np.zeros((n_draws, len(month_slices)))
    dil_24 = np.zeros(n_draws)
    f_epi_5 = np.zeros((n_draws, 6))
    f_det_5 = np.zeros((n_draws, 6))
    waifw_sib_ph = np.zeros((n_draws, 5))
    waifw_ad_ph = np.zeros((n_draws, 5))

    bands_5 = [[0, 1], [2], [3], [4], [5, 6, 7]]
    obs_f5 = np.array([
        (targets["age_2021_2024_5"][2024][i] / targets["wpp_5"][2024][i])
        / (targets["age_2021_2024_5"][2021][i] / targets["wpp_5"][2021][i])
        for i in range(5)
    ])
    obs_f_all = (targets["obs_annual_totals"][2024] / targets["wpp_5"][2024].sum()) / (
        targets["obs_annual_totals"][2021] / targets["wpp_5"][2021].sum()
    )
    phase_windows = [
        ("2019_base", "2019", 2019.0, 2020.0),
        ("2020_lockdown", "2020L", 2020.08, 2020.42),
        ("2021_22_phsm", "21-22", 2021.0, 2023.0),
        ("2024_resurg", "2024", 2024.0, 2025.0),
        ("2025_trough", "2025", 2025.0, 2026.0),
    ]
    rho_mo_base = eval_monotone_rho(targets["mo_cal"], base_res["rho_coefs"])
    mo_days = targets["mo_days"]

    for d in range(n_draws):
        sim = run_unified_model(
            base_res["beta0"] * b_mult[d], pre_arr[d], r20_arr[d], r21_arr[d], r23_arr[d], demo,
            dr_yr=dr_yr, rho_A=rho_arr[d], eta_b=eta_arr[d],
        )
        cal = sim["cal_yr"]
        sr = sim["inf_rate"] + psi_b * sim["boost_rate"]

        m19 = (cal >= 2019.0) & (cal < 2020.0)
        sym_r19 = (sim["sym_rate"][m19] * sim["pop"][m19]).sum(axis=0) / sim["pop"][m19].mean(axis=0) * 1e5
        h_ratio = targets["hosp_ps_rate"] / np.maximum(sym_r19, 1e-6)

        sym_tot_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        for k_mo, (a_idx, z_idx) in enumerate(month_slices):
            pop_tot = float(sim["pop"][a_idx:z_idx].mean(axis=0).sum())
            rep_mo_mat[d, k_mo] = (sym_tot_d[a_idx:z_idx].sum() * rho_mo_base[k_mo]) / pop_tot * (365.25 / mo_days[k_mo]) * 1e5

        sym_yr_age = {}
        pop_yr_age = {}
        for yi, yr in enumerate(yrs_list):
            mk = (cal >= yr) & (cal < yr + 1.0)
            p_a = sim["pop"][mk].mean(axis=0)
            i_a = (sim["inf_rate"][mk] * sim["pop"][mk]).sum(axis=0)
            b_a = (sim["boost_rate"][mk] * sim["pop"][mk]).sum(axis=0)
            s_a = (sim["sym_rate"][mk] * sim["pop"][mk]).sum(axis=0)
            inf_mat[d, yi] = i_a.sum() / 1e4
            sero_mat[d, yi] = (i_a.sum() + psi_b * b_a.sum()) / 1e4
            sym_mat[d, yi] = s_a.sum() / 1e4
            hosp_mat[d, yi] = (s_a * h_ratio).sum() / 1e4
            sym_yr_age[yr] = s_a
            pop_yr_age[yr] = p_a
            if yr == 2024:
                di24 = int(np.argmin(np.abs(cal - 2024.5)))
                p100 = convolve_seroprev_day(
                    di24, sr, kernels[kin][100],
                    targets["cohort_grid"], targets["age8_node_weights"][2024], b0=b0_arr[d],
                )
                om100 = kernels["omega_yr"][kin][100]
                l_inv = -np.log(np.clip((1.0 - p100) / (1.0 - b0_arr[d]), 1e-9, 1.0)) / om100
                tr_r = (i_a.sum() + psi_b * b_a.sum()) / p_a.sum() * 1e5
                st_r = float(np.dot(p_a / p_a.sum(), (1.0 - np.exp(-l_inv)) * 1e5))
                dil_24[d] = st_r / max(tr_r, 1e-6)

        for bi, gidxs in enumerate(bands_5):
            sr21 = sym_yr_age[2021][gidxs].sum() / pop_yr_age[2021][gidxs].sum()
            sr24 = sym_yr_age[2024][gidxs].sum() / pop_yr_age[2024][gidxs].sum()
            fe = sr24 / max(sr21, 1e-12)
            f_epi_5[d, bi] = fe
            f_det_5[d, bi] = obs_f5[bi] / max(fe, 1e-12)
        fe_all = (sym_yr_age[2024].sum() / pop_yr_age[2024].sum()) / (sym_yr_age[2021].sum() / pop_yr_age[2021].sum())
        f_epi_5[d, 5] = fe_all
        f_det_5[d, 5] = obs_f_all / max(fe_all, 1e-12)

        wdf = compute_dynamic_waifw(sim, r20_arr[d], r21_arr[d], r23_arr[d], demo, phase_windows)
        w02 = wdf[wdf["infant_group"] == "0～2月龄"].reset_index(drop=True)
        waifw_sib_ph[d] = w02["source_sibling_1_17_pct"].to_numpy()
        waifw_ad_ph[d] = w02["source_adult_18p_pct"].to_numpy()

    return {
        "years": yrs_list,
        "inf_lo": np.percentile(inf_mat, 2.5, axis=0),
        "inf_hi": np.percentile(inf_mat, 97.5, axis=0),
        "sero_lo": np.percentile(sero_mat, 2.5, axis=0),
        "sero_hi": np.percentile(sero_mat, 97.5, axis=0),
        "sym_lo": np.percentile(sym_mat, 2.5, axis=0),
        "sym_hi": np.percentile(sym_mat, 97.5, axis=0),
        "hosp_lo": np.percentile(hosp_mat, 2.5, axis=0),
        "hosp_hi": np.percentile(hosp_mat, 97.5, axis=0),
        "rep_mo_lo": np.percentile(rep_mo_mat, 2.5, axis=0),
        "rep_mo_hi": np.percentile(rep_mo_mat, 97.5, axis=0),
        "dil_24_ci": np.percentile(dil_24, [2.5, 97.5]).tolist(),
        "f_epi_lo": np.percentile(f_epi_5, 2.5, axis=0),
        "f_epi_hi": np.percentile(f_epi_5, 97.5, axis=0),
        "f_det_lo": np.percentile(f_det_5, 2.5, axis=0),
        "f_det_hi": np.percentile(f_det_5, 97.5, axis=0),
        "waifw_sib_lo": np.percentile(waifw_sib_ph, 2.5, axis=0),
        "waifw_sib_hi": np.percentile(waifw_sib_ph, 97.5, axis=0),
        "waifw_ad_lo": np.percentile(waifw_ad_ph, 2.5, axis=0),
        "waifw_ad_hi": np.percentile(waifw_ad_ph, 97.5, axis=0),
    }


def main() -> None:
    demo = load_china_demography_and_contacts()
    kernels = load_daily_antibody_kernels()
    targets = load_empirical_targets()

    sim0 = run_unified_model(0.050, 0.90, 0.45, 0.12, 0.45, demo, dr_yr=33.5)
    month_slices = compute_month_slices(sim0["cal_yr"], targets, yr_key="mo_yr", m_key="mo_m")
    dyn_month_slices = compute_month_slices(sim0["cal_yr"], targets, yr_key="dyn_mo_yr", m_key="dyn_mo_m")
    print("Numba JIT ready.", flush=True)

    # 1. Multi-start joint calibration for both compatible regimes (192 mo, 2010-2025)
    #    + structural mismatch diagnostic + 180-mo NNDRS onset-date caliber sensitivity
    res_ser33 = calibrate_regime(
        "ch7_baseline_serion2008", "serion_2008_scaled", 33.5, 1.0,
        [np.array([-2.95, 0.0, -0.4, 1.0, 0.8]), np.array([-3.0, 0.0, 0.3, -1.2, 0.4])],
        demo, kernels, targets, month_slices,
    )
    res_nom80 = calibrate_regime(
        "long_immunity_nominal_ecdc", "nominal_ecdc", 80.0, 0.0,
        [np.array([-2.65, 0.0, -1.2, 1.5, 0.8]), np.array([-2.70, 0.0, -1.5, 1.5, 0.6])],
        demo, kernels, targets, month_slices,
    )
    res_nom33_diag = calibrate_regime(
        "mismatch_dr33_nominal_ecdc", "nominal_ecdc", 33.5, 1.0,
        [np.array([-4.1, 0.0, 0.2, -1.0, 0.2])],
        demo, kernels, targets, month_slices, is_mismatch=True,
    )
    res_nndrs_sens = calibrate_regime(
        "nndrs_onset_180mo_serion2008", "serion_2008_scaled", 33.5, 1.0,
        [np.array([-2.95, 0.0, -0.4, 1.0, 0.8])],
        demo, kernels, targets, dyn_month_slices, mo_prefix="dyn_mo",
    )

    for r in [res_ser33, res_nom80, res_nom33_diag, res_nndrs_sens]:
        a19 = r["ann_df"].set_index("year").loc[2019]
        a24 = r["ann_df"].set_index("year").loc[2024]
        a25 = r["ann_df"].set_index("year").loc[2025]
        print(
            f"\n[{r['name']}] beta0={r['beta0']:.5f} (R0={r['R0']:.2f}, pre_s={r['pre_scale']:.3f}), "
            f"r20={r['r20']:.3f}, r21={r['r21']:.3f}, r23={r['r23']:.3f} | "
            f"chi2={r['chi2_sero']:.1f} (phi={r['phi_sero']:.2f}) | {r['n_months_fit']}mo log-r={r['corr_log_mo']:.4f} (RMSE={r['rmse_log_mo']:.3f}) | pk24=m{r['peak_month_24']:.1f}",
            flush=True,
        )
        print(
            f"  rho10={r['rho10_pct']:.3f}%, 13->15 x{r['rho_mult_13_15']:.2f}, 16->19 x{r['rho_mult_16_19']:.2f}, 21->22 x{r['rho_mult_21_22']:.2f}, 23->24 x{r['rho_mult_23_24']:.2f} -> rho24={r['rho24_pct']:.2f}% (24->25 FIXED)",
            flush=True,
        )
        print(
            f"  2019: inf={a19['inf_total_10k']:.1f}w, bst={a19['boost_total_10k']:.1f}w, sym={a19['sym_total_10k']:.1f}w, hosp={a19['hosp_poststrat_10k']:.2f}w, pred_rep={a19['pred_reported_10k']:.2f}w (obs_mo {a19['obs_monthly_sum_10k']:.2f}w, ann_fin {a19['obs_reported_10k']:.2f}w)",
            flush=True,
        )
        print(
            f"  2024: inf={a24['inf_total_10k']:.1f}w ({a24['inf_total_10k']/a19['inf_total_10k']:.2f}x 2019), "
            f"sym={a24['sym_total_10k']:.1f}w, hosp={a24['hosp_poststrat_10k']:.2f}w, "
            f"pred_rep={a24['pred_reported_10k']:.2f}w (obs_mo {a24['obs_monthly_sum_10k']:.2f}w, ann_fin {a24['obs_reported_10k']:.2f}w), "
            f"static_inv/true={a24['dilution_ratio_static_over_true']:.3f}",
            flush=True,
        )
        print(
            f"  2025: inf={a25['inf_total_10k']:.1f}w ({a25['inf_total_10k']/a24['inf_total_10k']:.2f}x 2024), "
            f"hosp={a25['hosp_poststrat_10k']:.2f}w, pred_rep={a25['pred_reported_10k']:.2f}w (obs_mo {a25['obs_monthly_sum_10k']:.2f}w, ann_fin {a25['obs_reported_10k']:.2f}w)",
            flush=True,
        )
        print(r["decomp_df"][["age_band", "F_obs", "F_epi", "F_det", "epi_log_share_pct", "det_log_share_pct", "implied_rho_2024_pct"]].to_string(index=False))

    # 2. Time-step convergence check (dt=1.0 d vs dt=0.5 d)
    sim_half = run_unified_model(
        res_ser33["beta0"], res_ser33["pre_scale"], res_ser33["r20"], res_ser33["r21"], res_ser33["r23"],
        demo, dr_yr=33.5, dt_days=0.5,
    )
    inf_1d = res_ser33["sim"]["inf_rate"]
    inf_05d = sim_half["inf_rate"][: len(inf_1d)]
    max_rel_dt_diff = float(np.max(np.abs(inf_1d - inf_05d) / np.maximum(inf_05d, 1e-10)))
    print(f"\nRK4 step-size check (dt=1.0 vs 0.5 d): max relative diff = {max_rel_dt_diff:.2e}", flush=True)

    # 3. Correlated LHS Uncertainty Propagation (120 draws x 2 compatible regimes)
    print("Running correlated LHS uncertainty propagation (120 draws x 2 regimes)...", flush=True)
    lhs_ser33 = run_uncertainty_lhs(res_ser33, demo, kernels, targets, month_slices, n_draws=120, seed=20261201)
    lhs_nom80 = run_uncertainty_lhs(res_nom80, demo, kernels, targets, month_slices, n_draws=120, seed=20261202)

    for res_obj, lhs_obj in [(res_ser33, lhs_ser33), (res_nom80, lhs_nom80)]:
        res_obj["ann_df"]["inf_lo_10k"] = lhs_obj["inf_lo"]
        res_obj["ann_df"]["inf_hi_10k"] = lhs_obj["inf_hi"]
        res_obj["ann_df"]["sero_lo_10k"] = lhs_obj["sero_lo"]
        res_obj["ann_df"]["sero_hi_10k"] = lhs_obj["sero_hi"]
        res_obj["ann_df"]["sym_lo_10k"] = lhs_obj["sym_lo"]
        res_obj["ann_df"]["sym_hi_10k"] = lhs_obj["sym_hi"]
        res_obj["ann_df"]["hosp_lo_10k"] = lhs_obj["hosp_lo"]
        res_obj["ann_df"]["hosp_hi_10k"] = lhs_obj["hosp_hi"]
        res_obj["monthly_df"]["pred_ann_rate_lo_100k"] = lhs_obj["rep_mo_lo"]
        res_obj["monthly_df"]["pred_ann_rate_hi_100k"] = lhs_obj["rep_mo_hi"]
        res_obj["decomp_df"]["F_epi_lo"] = lhs_obj["f_epi_lo"]
        res_obj["decomp_df"]["F_epi_hi"] = lhs_obj["f_epi_hi"]
        res_obj["decomp_df"]["F_det_lo"] = lhs_obj["f_det_lo"]
        res_obj["decomp_df"]["F_det_hi"] = lhs_obj["f_det_hi"]

    # 4. Mechanistic sensitivity sweep: rho_A & SIRWS eta
    sens_rows = []
    phase_windows = [
        ("2019_base", "2019常态期", 2019.0, 2020.0),
        ("2020_lockdown", "2020严格封控期", 2020.08, 2020.42),
        ("2021_22_phsm", "2021—2022疫情抑降期", 2021.0, 2023.0),
        ("2024_resurg", "2024学龄复燃峰年", 2024.0, 2025.0),
        ("2025_trough", "2025耗竭回落期", 2025.0, 2026.0),
    ]
    for rho_val in [0.10, 0.15, 0.25, 0.35, 0.50]:
        sim_s = run_unified_model(
            res_ser33["beta0"], res_ser33["pre_scale"], res_ser33["r20"], res_ser33["r21"], res_ser33["r23"],
            demo, dr_yr=33.5, rho_A=rho_val, eta_b=0.70,
        )
        wdf = compute_dynamic_waifw(sim_s, res_ser33["r20"], res_ser33["r21"], res_ser33["r23"], demo, phase_windows)
        ngm19 = compute_ngm_elasticity(
            sim_s["snapshots"]["2019_base"], res_ser33["beta0"], res_ser33["pre_scale"], 2019.5,
            res_ser33["r20"], res_ser33["r21"], res_ser33["r23"], demo, rho_A=rho_val,
        )
        w02_19 = wdf[(wdf["infant_group"] == "0～2月龄") & (wdf["phase_key"] == "2019_base")].iloc[0]
        w02_20 = wdf[(wdf["infant_group"] == "0～2月龄") & (wdf["phase_key"] == "2020_lockdown")].iloc[0]
        w02_24 = wdf[(wdf["infant_group"] == "0～2月龄") & (wdf["phase_key"] == "2024_resurg")].iloc[0]
        sens_rows.append({
            "sweep": "rho_A", "param_value": rho_val,
            "Re_2019": ngm19["Re"],
            "asym_Re_share_pct": ngm19["asym_total_Re_share_pct"],
            "adult_Re_share_pct": ngm19["adult_18p_Re_share_pct"],
            "waifw_adult_2019_pct": w02_19["source_adult_18p_pct"],
            "waifw_adult_2020L_pct": w02_20["source_adult_18p_pct"],
            "waifw_adult_2024_pct": w02_24["source_adult_18p_pct"],
            "waifw_sib_2019_pct": w02_19["source_sibling_1_17_pct"],
            "waifw_sib_2020L_pct": w02_20["source_sibling_1_17_pct"],
            "waifw_sib_2024_pct": w02_24["source_sibling_1_17_pct"],
        })

    for eta_val in [0.0, 0.35, 0.70, 0.90]:
        sim_e = run_unified_model(
            res_ser33["beta0"], res_ser33["pre_scale"], res_ser33["r20"], res_ser33["r21"], res_ser33["r23"],
            demo, dr_yr=33.5, rho_A=0.35, eta_b=eta_val,
        )
        cal = sim_e["cal_yr"]
        m19 = (cal >= 2019.0) & (cal < 2020.0)
        m24 = (cal >= 2024.0) & (cal < 2025.0)
        inf19_tot = float((sim_e["inf_rate"][m19] * sim_e["pop"][m19]).sum() / 1e4)
        inf24_tot = float((sim_e["inf_rate"][m24] * sim_e["pop"][m24]).sum() / 1e4)
        bst19_tot = float((sim_e["boost_rate"][m19] * sim_e["pop"][m19]).sum() / 1e4)
        ngm19 = compute_ngm_elasticity(
            sim_e["snapshots"]["2019_base"], res_ser33["beta0"], res_ser33["pre_scale"], 2019.5,
            res_ser33["r20"], res_ser33["r21"], res_ser33["r23"], demo, eta_b=eta_val,
        )
        sens_rows.append({
            "sweep": "eta_boost", "param_value": eta_val,
            "Re_2019": ngm19["Re"],
            "asym_Re_share_pct": ngm19["asym_total_Re_share_pct"],
            "adult_Re_share_pct": ngm19["adult_18p_Re_share_pct"],
            "inf_2019_10k": inf19_tot, "inf_2024_10k": inf24_tot, "boost_2019_10k": bst19_tot,
            "adult_R_plus_W_2019_pct": float((sim_e["snapshots"]["2019_base"][5, 28] + sim_e["snapshots"]["2019_base"][5, 29]) / sim_e["snapshots"]["2019_base"][5].sum() * 100.0),
        })

    # 5. Export clean CSVs
    ann_all = pd.concat([res_ser33["ann_df"], res_nom80["ann_df"], res_nom33_diag["ann_df"], res_nndrs_sens["ann_df"]], ignore_index=True)
    ann_all.to_csv(OUT_DIR / "ch4_m4_annual_burden_trajectories.csv", index=False)

    mo_all = pd.concat([res_ser33["monthly_df"], res_nom80["monthly_df"]], ignore_index=True)
    mo_all.to_csv(OUT_DIR / "ch4_m4_monthly_reporting_fit_2010_2025.csv", index=False)
    mo_all[mo_all["year"] >= 2015].to_csv(OUT_DIR / "ch4_m4_monthly_reporting_fit_2015_2025.csv", index=False)

    decomp_all = pd.concat([res_ser33["decomp_df"], res_nom80["decomp_df"]], ignore_index=True)
    decomp_all.to_csv(OUT_DIR / "ch4_m4_surge_decomposition_2021_2024.csv", index=False)

    waifw_all = pd.concat([res_ser33["waifw_df"], res_nom80["waifw_df"]], ignore_index=True)
    waifw_all.to_csv(OUT_DIR / "ch4_m4_dynamic_waifw_phases.csv", index=False)

    wk_rows = []
    for res_obj in [res_ser33, res_nom80]:
        sim = res_obj["sim"]
        cal = sim["cal_yr"]
        sr = sim["inf_rate"] + res_obj["psi_boost"] * sim["boost_rate"]
        kin = res_obj["kinetics"]
        om100 = kernels["omega_yr"][kin][100]
        m19 = (cal >= 2019.0) & (cal < 2020.0)
        sym_r19 = (sim["sym_rate"][m19] * sim["pop"][m19]).sum(axis=0) / sim["pop"][m19].mean(axis=0) * 1e5
        h_ratio = targets["hosp_ps_rate"] / np.maximum(sym_r19, 1e-6)
        idxs, p100_seq = convolve_seroprev_series(
            cal, sr, kernels[kin][100],
            targets["cohort_grid"], targets["age8_node_weights"], b0=B0_DEFAULT, stride=7,
        )
        rho_wk = eval_monotone_rho(cal[idxs], res_obj["rho_coefs"])
        for k, d in enumerate(idxs):
            if cal[d] < 2010.0:
                continue
            p_a = sim["pop"][d]
            pop_tot = float(p_a.sum())
            inf_ann_rate = float((sim["inf_rate"][d] * p_a).sum() / pop_tot * 365.25 * 1e5)
            sero_ann_rate = float((sr[d] * p_a).sum() / pop_tot * 365.25 * 1e5)
            sym_ann_rate = float((sim["sym_rate"][d] * p_a).sum() / pop_tot * 365.25 * 1e5)
            hosp_ann_rate = float((sim["sym_rate"][d] * p_a * h_ratio).sum() / pop_tot * 365.25 * 1e5)
            pred_rep_rate = sym_ann_rate * float(rho_wk[k])
            l_inv = -np.log(np.clip((1.0 - p100_seq[k]) / (1.0 - B0_DEFAULT), 1e-9, 1.0)) / om100
            stat_inv_rate = float(np.dot(p_a / pop_tot, (1.0 - np.exp(-l_inv)) * 1e5))
            wk_rows.append({
                "regime": res_obj["name"], "cal_yr": float(cal[d]),
                "inf_ann_rate_100k": inf_ann_rate,
                "sero_event_ann_rate_100k": sero_ann_rate,
                "static_inv_rate_100k": stat_inv_rate,
                "sym_ann_rate_100k": sym_ann_rate,
                "hosp_ann_rate_100k": hosp_ann_rate,
                "pred_rep_ann_rate_100k": pred_rep_rate,
                "p100_all_pct": float(np.dot(p_a / pop_tot, p100_seq[k]) * 100.0),
            })
    wk_df_out = pd.DataFrame(wk_rows)
    wk_df_out.to_csv(OUT_DIR / "ch4_m4_weekly_trajectories_2010_2025.csv", index=False)
    wk_df_out[wk_df_out["cal_yr"] >= 2015.0].to_csv(OUT_DIR / "ch4_m4_weekly_trajectories_2015_2025.csv", index=False)

    ngm_rows = []
    for res_obj in [res_ser33, res_nom80]:
        for ph_k, ph_cn in [("2019_base", "2019常态期"), ("2020_lockdown", "2020封控期"), ("2024_peak", "2024复燃峰期"), ("2025_trough", "2025回落期")]:
            ng = res_obj["ngm_phases"][ph_k]
            for a in range(N_AGE):
                ngm_rows.append({
                    "regime": res_obj["name"], "phase_key": ph_k, "phase_cn": ph_cn,
                    "age_idx": a, "age_key": AGE_KEYS[a], "age_cn": AGE_CN[a],
                    "Re_phase": ng["Re"],
                    "source_share_tot_pct": float(ng["source_share_tot_pct"][a]),
                    "source_share_sym_pct": float(ng["source_share_sym_pct"][a]),
                    "source_share_asym_pct": float(ng["source_share_asym_pct"][a]),
                })
    pd.DataFrame(ngm_rows).to_csv(OUT_DIR / "ch4_m4_ngm_elasticity_by_age.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "ch4_m4_mechanistic_sensitivity.csv", index=False)
    pd.concat([res_ser33["sero_fit_df"], res_nom80["sero_fit_df"]], ignore_index=True).to_csv(
        OUT_DIR / "ch4_m4_serology_convolved_fit.csv", index=False
    )

    pd.DataFrame(demo["C_home"], index=AGE_KEYS, columns=AGE_KEYS).to_csv(OUT_DIR / "ch4_m4_C_home.csv")
    pd.DataFrame(demo["C_school"], index=AGE_KEYS, columns=AGE_KEYS).to_csv(OUT_DIR / "ch4_m4_C_school.csv")
    pd.DataFrame(demo["C_work_other"], index=AGE_KEYS, columns=AGE_KEYS).to_csv(OUT_DIR / "ch4_m4_C_work_other.csv")
    wpp_export = pd.DataFrame(demo["pop_by_yr"], columns=AGE_KEYS)
    wpp_export.insert(0, "year", demo["years"])
    wpp_export["births"] = demo["births_by_yr"]
    wpp_export.to_csv(OUT_DIR / "ch4_m4_wpp_demography.csv", index=False)

    wpp101_rows = []
    for yr in range(2010, 2026):
        row_d = {"year": yr}
        p101 = targets["wpp_101"][yr]
        for a_i in range(101):
            row_d[f"age_{a_i}"] = float(p101[a_i])
        wpp101_rows.append(row_d)
    pd.DataFrame(wpp101_rows).to_csv(OUT_DIR / "ch4_m4_wpp_single_age_2010_2025.csv", index=False)

    sero_bounds_rows = [
        {
            "obs_id": rec["obs_id"], "study_id": rec["study_id"],
            "survey_yr": rec["survey_yr"], "wpp_yr": rec["wpp_yr"],
            "age_lo": rec["age_lo"], "age_hi": rec["age_hi"],
            "cutoff": rec["cutoff"], "k_pos": rec["k_pos"], "n_tot": rec["n_tot"],
        }
        for rec in targets["sero_records"]
    ]
    pd.DataFrame(sero_bounds_rows).to_csv(OUT_DIR / "ch4_m4_serology_age_bounds_audit.csv", index=False)

    summary = {
        "model_architecture": "Unified 8-age-group single-strain retrospective SVEIARS–Lagrangian birth-cohort antibody convolution jointly fitted to 32 Chinese serology strata and 192 monthly statutory reports (2010–2025)",
        "convolution_scheme": "Exact Lagrangian birth-cohort tracking (163 age quadrature nodes: 12 monthly <1y, 4 quarterly/yr 1-17y, 1 yearly 18-100y; strict birth lower bound tau <= floor(365.25*x), zero pre-birth exposure; survey-year UN WPP single-age weights)",
        "rk4_dt_convergence_max_rel_diff": max_rel_dt_diff,
        "regimes": {},
        "lhs_uncertainty": {
            "ch7_baseline_serion2008": {
                "dil_24_ci95": lhs_ser33["dil_24_ci"],
                "waifw_02m_sib_lo": lhs_ser33["waifw_sib_lo"].tolist(),
                "waifw_02m_sib_hi": lhs_ser33["waifw_sib_hi"].tolist(),
                "waifw_02m_ad_lo": lhs_ser33["waifw_ad_lo"].tolist(),
                "waifw_02m_ad_hi": lhs_ser33["waifw_ad_hi"].tolist(),
            },
            "long_immunity_nominal_ecdc": {
                "dil_24_ci95": lhs_nom80["dil_24_ci"],
                "waifw_02m_sib_lo": lhs_nom80["waifw_sib_lo"].tolist(),
                "waifw_02m_sib_hi": lhs_nom80["waifw_sib_hi"].tolist(),
                "waifw_02m_ad_lo": lhs_nom80["waifw_ad_lo"].tolist(),
                "waifw_02m_ad_hi": lhs_nom80["waifw_ad_hi"].tolist(),
            },
        },
    }
    for r in [res_ser33, res_nom80, res_nom33_diag, res_nndrs_sens]:
        summary["regimes"][r["name"]] = {
            "kinetics": r["kinetics"], "dr_yr": r["dr_yr"], "psi_boost": r["psi_boost"],
            "beta0": r["beta0"], "R0": r["R0"], "pre_scale": r["pre_scale"],
            "r20": r["r20"], "r21": r["r21"], "r23": r["r23"],
            "rho_coefs": list(r["rho_coefs"]),
            "rho10_pct": r["rho10_pct"],
            "rho_mult_13_15": r["rho_mult_13_15"],
            "rho_mult_16_19": r["rho_mult_16_19"],
            "rho_mult_21_22": r["rho_mult_21_22"],
            "rho_mult_23_24": r["rho_mult_23_24"],
            "rho24_pct": r["rho24_pct"],
            "ll_sero": r["ll_sero"], "chi2_sero": r["chi2_sero"], "phi_sero": r["phi_sero"],
            "n_months_fit": r["n_months_fit"],
            "corr_log_mo": r["corr_log_mo"], "rmse_log_mo": r["rmse_log_mo"],
            "peak_month_24": r["peak_month_24"],
            "ngm_2019": {
                "Re": r["ngm_phases"]["2019_base"]["Re"],
                "asym_share_pct": r["ngm_phases"]["2019_base"]["asym_total_Re_share_pct"],
                "school_5_17_share_pct": r["ngm_phases"]["2019_base"]["school_5_17_Re_share_pct"],
                "adult_18p_share_pct": r["ngm_phases"]["2019_base"]["adult_18p_Re_share_pct"],
            },
            "ngm_2024_peak": {
                "Re": r["ngm_phases"]["2024_peak"]["Re"],
                "asym_share_pct": r["ngm_phases"]["2024_peak"]["asym_total_Re_share_pct"],
                "school_5_17_share_pct": r["ngm_phases"]["2024_peak"]["school_5_17_Re_share_pct"],
                "adult_18p_share_pct": r["ngm_phases"]["2024_peak"]["adult_18p_Re_share_pct"],
            },
        }
    with (OUT_DIR / "ch4_m4_summary_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    decomp_all.to_csv(TABLES / "ch4_m4_surge_decomposition_2021_2024.csv", index=False)
    ann_all.to_csv(TABLES / "ch4_m4_annual_burden_trajectories.csv", index=False)
    waifw_all.to_csv(TABLES / "ch4_m4_dynamic_waifw_phases.csv", index=False)
    pd.DataFrame(ngm_rows).to_csv(TABLES / "ch4_m4_ngm_elasticity_by_age.csv", index=False)

    print("\n=== DONE! Summary saved to", OUT_DIR, "===", flush=True)


if __name__ == "__main__":
    main()
