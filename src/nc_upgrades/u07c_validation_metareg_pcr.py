#!/usr/bin/env python3
"""
NC Upgrade Module 7C (`u07c_validation_metareg_pcr.py`):
Workstream 3 — Rigorous Reviewer-Proof Validation, Empirical PPV, PCR-Constrained Attribution,
2025 Testing-Fatigue Counterfactuals, and Fixed-Cutoff / Continuous-Year Meta-Regression.

Standalone, reproducible script implementing five quantitative analyses without modifying any
existing core or u00–u06 scripts:

  1. Strict Shandong Leave-One-Province-Out (LOPO) Validation Across ALL 9 Confidence-Ridge Cells
     (excluding BOTH Shandong's 40 serology strata AND Shandong's exact monthly statutory case
     notifications from China's national time series) + Comparison Against 3 Simple Baselines
     (constant non-Shandong mean, age-specific non-Shandong mean, and last-year persistence),
     plus exact Wilson 95% CIs for crude and UN WPP 2024 age-standardized annual trajectories.
       -> `results/nc_upgrades/u07c_strict_shandong_lopo.csv`
       -> `results/nc_upgrades/u07c_strict_shandong_lopo_annual.csv`
       -> `results/nc_upgrades/u07c_shandong_baseline_comparison.csv`

  2. Direct Empirical Dynamic PPV_recent & Exact Cross-Sectional CIs from Individual-Level
     PIENTER-Corona Longitudinal Data (`020_gaasbeek2026antibody_source_data.xlsx`):
       - Exact disambiguation of duplicate `'April 2023'` label in `Figure 3` (asserted 0.0
         max absolute difference against `Supplemental Figure 3` across all 106 rows).
       - Strictly comparable 6-month lookback across all 4 waves (Apr 2023, Nov 2023, Apr 2024,
         Oct 2024) and 12-month lookback across all 3 full-history waves (Nov 2023, Apr 2024,
         Oct 2024) at >=50 and >=100 IU/mL, >=3x and >=4x rise criteria, stratified overall,
         vaccine-screened >=6y (excluding 2–5y preschool booster), <19y, 6–18y, and >=19y, with
         exact Wilson 95% CIs and two-sided Fisher exact tests.
       - Anti-PT IgA (>=1.6 IU/mL) confirmation among IgG seroconverters in `Supplemental Figure 3`.
       - Direct wave-by-wave comparison against our frozen-immunology Netherlands transfer model's
         predicted infection-only PPV_recent and total-seroconversion PPV_{seroconv,<W}.
       - Exact survey-weighted seroprevalence & 95% CIs from `Figure 4` plus exact Wilson and
         Clopper-Pearson 95% CIs for 3/25 (12.0%) peak seroconverters remaining >=100 IU/mL
         and 1/9 (11.1%) US adolescents.
       -> `results/nc_upgrades/u07c_pienter_empirical_ppv.csv`
       -> `results/nc_upgrades/u07c_pienter_fig4_exact_cis.csv`

  3. PCR-Volume-Constrained Simultaneous 3-Stream Surge Attribution (`M1`, `M2`, `M3`):
       - Constrains 2024/2021 school-age PCR capture fold-increase rho_{5-9y}(2024)/rho_{5-9y}(2021)
         (and sensitivity capping all non-infant ages vs 5–9y only) to observed hospital molecular
         testing volume expansions (Table S16: Jinan 4.9x, Beijing Children's Hospital 11.5x;
         sensitivity range 4.9x, 5x, 8x, 11.5x, 15x vs unconstrained ~21x), re-optimizing all
         5 transmission parameters + all 3 likelihood streams simultaneously.
       -> `results/nc_upgrades/u07c_pcr_volume_constrained_mrbp.csv`

  4. 2025 Testing-Fatigue / Non-Constant Post-May-2024 Reporting Counterfactuals:
       - Forward counterfactuals at Rank-1 MLE and M1/M2/M3 for 2025 reporting changes of
         {-50%, -25%, 0%, +25%} relative to May 2024, contrasted against no-susceptible-exhaustion
         counterfactuals and exact inverse reporting drops required without susceptible exhaustion
         to match observed collapses in China (-93.0%), the Netherlands (-98.2%), and Japan (-94.2%).
       -> `results/nc_upgrades/u07c_testing_fatigue_2025_counterfactual.csv`

  5. Fixed-Cutoff & Continuous-Year 3-Level Mixed-Effects Probit Meta-Regression:
       - Reuses `fit_three_level_mixed_meta` and the exact 60-study / 644-stratum Chinese dataset
         from `src/core/ch4_expansion_analysis.py`.
       - Evaluates (a) fixed cutoff ==100 IU/mL (N=166, 26 studies; 6-permutation Shapley without
         cutoff), (b) fixed cutoff ==40 IU/mL (N=155, 22 studies) and 40–50 IU/mL (N=168, 24 studies),
         and (c) full 644 strata with continuous calendar year + epidemic wave / spline replacing
         4 coarse eras, reporting every block's share of BOTH explainable marginal variance (R_m^2)
         AND total variance (including residual random-effects and sampling variance shares).
       -> `results/nc_upgrades/u07c_metareg_fixed_cutoff_year.csv`

  Combined structured summary:
       -> `results/nc_upgrades/u07c_summary.json`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numba as nb
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

# Avoid writing stray bytecode into src/core
sys.dont_write_bytecode = True

ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".bp_serology_root").is_file())
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SRC_DIR / "core") not in sys.path:
    sys.path.insert(0, str(SRC_DIR / "core"))

from nc_upgrades import nc_model_core as core  # noqa: E402
from nc_upgrades import u02_orthogonal_grid_scan as u02  # noqa: E402
from nc_upgrades import u05_external_validation as u05  # noqa: E402
import ch4_expansion_analysis as ch4_exp  # noqa: E402

TABLES = ROOT / "data/tables"
ARCH_DIR = ROOT / "references/primary_archives"
PROV_MONTHLY_CSV = ROOT / "data/surveillance/raw_national/百日咳_2000-2024_月度观测数据.csv"
GAASBEEK_XLSX = ARCH_DIR / "020_gaasbeek2026antibody_source_data.xlsx"
OUT_DIR = ROOT / "results/nc_upgrades"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SHANDONG_POP_MILLIONS = 101.53  # 2020 Seventh National Census / NBS (matches u00)
Z_975 = float(stats.norm.ppf(0.975))


# =============================================================================
# Shared Exact Statistical Utilities
# =============================================================================
def wilson_ci_pct(k: float, n: float, z: float = Z_975) -> Tuple[float, float, float]:
    """Exact Wilson score proportion and 95% CI in percent [0, 100]."""
    if n <= 0.0:
        return 0.0, 0.0, 0.0
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n))
    return (
        100.0 * p,
        max(0.0, 100.0 * (center - half)),
        min(100.0, 100.0 * (center + half)),
    )


def clopper_pearson_ci_pct(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact Clopper-Pearson binomial 95% CI in percent [0, 100]."""
    if n <= 0:
        return 0.0, 0.0
    lo = 0.0 if k <= 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return 100.0 * lo, 100.0 * hi


def age_std_dobson_wilson_ci_pct(
    k_vec: np.ndarray, n_vec: np.ndarray, w_vec: np.ndarray
) -> Tuple[float, float, float, float]:
    """Age-standardized rate (%), normal SE (%), and Dobson/Newcombe weighted Wilson 95% CI (%)."""
    w = np.asarray(w_vec, dtype=np.float64)
    w = w / float(w.sum())
    k = np.asarray(k_vec, dtype=np.float64)
    n = np.asarray(n_vec, dtype=np.float64)
    p = k / np.maximum(n, 1.0)
    p_std = float(np.dot(w, p))
    se_std = math.sqrt(float(np.sum((w ** 2) * p * (1.0 - p) / np.maximum(n, 1.0))))
    lo_sq = 0.0
    hi_sq = 0.0
    for wi, ki, ni in zip(w, k, n):
        pi_pct, li_pct, ui_pct = wilson_ci_pct(float(ki), float(ni))
        lo_sq += (wi * (pi_pct - li_pct)) ** 2
        hi_sq += (wi * (ui_pct - pi_pct)) ** 2
    p_std_pct = 100.0 * p_std
    ci_lo = max(0.0, p_std_pct - math.sqrt(lo_sq))
    ci_hi = min(100.0, p_std_pct + math.sqrt(hi_sq))
    return p_std_pct, 100.0 * se_std, ci_lo, ci_hi


def safe_fit_stats(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    """Compute MAE, RMSE, bias, Pearson r, Spearman rho with NaN-free handling for constant predictors."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    if np.std(yp) > 1e-10 and np.std(yt) > 1e-10 and len(yt) >= 3:
        r_p = float(np.corrcoef(yt, yp)[0, 1])
        r_s = float(stats.spearmanr(yt, yp).statistic)
        if not np.isfinite(r_p):
            r_p = 0.0
        if not np.isfinite(r_s):
            r_s = 0.0
        corr_def = True
    else:
        r_p = 0.0
        r_s = 0.0
        corr_def = False
    return {
        "mae_pct": round(mae, 4),
        "rmse_pct": round(rmse, 4),
        "bias_pct": round(bias, 4),
        "pearson_r": round(r_p, 4),
        "spearman_rho": round(r_s, 4),
        "corr_defined": bool(corr_def),
        "obs_mean_pct": round(float(np.mean(yt)), 4),
        "pred_mean_pct": round(float(np.mean(yp)), 4),
        "n_eval": int(len(yt)),
    }


# =============================================================================
# 5-Way Dynamic PPV Decomposition (Splitting Recent vs Residual Immune Boosting)
# =============================================================================
@nb.njit(cache=True)
def _decompose_dynamic_ppv_5way_nodes_nb(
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
    """Exact 5-way Aumann-Shapley decomposition separating BOTH infection AND immune boosting
    into recent (< recency_days) vs residual (>= recency_days) windows plus assay background:
        p_tot = p_inf_rec + p_inf_mem + p_bst_rec + p_bst_mem + p_bg
    so that:
        PPV_inf_only   = p_inf_rec / p_tot
        PPV_seroconv   = (p_inf_rec + p_bst_rec) / p_tot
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
    p_inf_rec = np.empty(n_nodes, dtype=np.float64)
    p_inf_mem = np.empty(n_nodes, dtype=np.float64)
    p_bst_rec = np.empty(n_nodes, dtype=np.float64)
    p_bst_mem = np.empty(n_nodes, dtype=np.float64)
    p_bg = np.empty(n_nodes, dtype=np.float64)

    for i in range(n_nodes):
        h_ir = 0.0
        h_im = 0.0
        h_br = 0.0
        h_bm = 0.0
        ns = seg_n[i]
        for s in range(ns):
            lo = seg_lo[i, s]
            if lo >= L:
                continue
            hi = seg_hi[i, s]
            if hi > L:
                hi = L
            a = seg_a[i, s]
            if hi <= recency_days:
                h_ir += csum_inf[hi, a] - csum_inf[lo, a]
                h_br += csum_bst[hi, a] - csum_bst[lo, a]
            elif lo >= recency_days:
                h_im += csum_inf[hi, a] - csum_inf[lo, a]
                h_bm += csum_bst[hi, a] - csum_bst[lo, a]
            else:
                h_ir += csum_inf[recency_days, a] - csum_inf[lo, a]
                h_im += csum_inf[hi, a] - csum_inf[recency_days, a]
                h_br += csum_bst[recency_days, a] - csum_bst[lo, a]
                h_bm += csum_bst[hi, a] - csum_bst[recency_days, a]

        if h_ir < 0.0:
            h_ir = 0.0
        if h_im < 0.0:
            h_im = 0.0
        if h_br < 0.0:
            h_br = 0.0
        if h_bm < 0.0:
            h_bm = 0.0

        h_all = h_ir + h_im + h_br + h_bm + lam_b0
        pt = 1.0 - math.exp(-h_all)
        p_tot[i] = pt
        if h_all > 1e-18:
            fac = pt / h_all
            p_inf_rec[i] = fac * h_ir
            p_inf_mem[i] = fac * h_im
            p_bst_rec[i] = fac * h_br
            p_bst_mem[i] = fac * h_bm
            p_bg[i] = fac * lam_b0
        else:
            p_inf_rec[i] = 0.0
            p_inf_mem[i] = 0.0
            p_bst_rec[i] = 0.0
            p_bst_mem[i] = 0.0
            p_bg[i] = 0.0

    return p_tot, p_inf_rec, p_inf_mem, p_bst_rec, p_bst_mem, p_bg


# =============================================================================
# Worker State for Parallel LOPO & PCR-Constrained 3-Stream Optimization
# =============================================================================
_W_DEMO = None
_W_KERNELS = None
_W_TARGETS = None
_W_MS1 = None
_W_MS2 = None
_W_MO_CASES_NO_SD = None
_W_NON_SD_POP_FRAC = None


def build_shandong_excluded_monthly_series(
    demo: Dict[str, object], targets: Dict[str, object]
) -> Tuple[np.ndarray, float, Dict[str, object]]:
    """Construct exact Shandong-excluded national monthly notification series (192 months, 2010–2025).
    - 2010–2024 (180 months): subtract exact monthly Shandong CDC notifications from
      `百日咳_2000-2024_月度观测数据.csv` (verified 0 missing months and 0 months exceeding national total).
    - 2025 (12 months): subtract Shandong's exact 2024 annual share (19,434 / 494,321 = 3.9315%).
    - Also returns non-Shandong China population fraction (1 - 101.53M / pop_2024_M = 0.92847).
    """
    df_p = pd.read_csv(PROV_MONTHLY_CSV)
    sd_p = df_p[(df_p["地区"] == "山东") & (df_p["年份"] >= 2010) & (df_p["年份"] <= 2024)].copy()
    assert len(sd_p) == 180, f"Expected 180 Shandong monthly records (2010-2024), got {len(sd_p)}"
    sd_lookup = {
        (int(r["年份"]), int(r["月份"])): float(r["报告病例数（例）"])
        for _, r in sd_p.iterrows()
    }

    mo_yr = targets["mo_yr"]
    mo_m = targets["mo_m"]
    mo_cases = np.asarray(targets["mo_cases"], dtype=np.float64)

    sd_2024_tot = sum(sd_lookup[(2024, m)] for m in range(1, 13))
    nat_2024_tot = float(mo_cases[mo_yr == 2024].sum())
    sd_share_2024 = sd_2024_tot / nat_2024_tot

    sd_mo = np.zeros(len(mo_cases), dtype=np.float64)
    for i, (yr, m) in enumerate(zip(mo_yr, mo_m)):
        y_i, m_i = int(yr), int(m)
        if y_i <= 2024:
            sd_mo[i] = sd_lookup[(y_i, m_i)]
        else:
            sd_mo[i] = round(mo_cases[i] * sd_share_2024)

    assert np.all(sd_mo <= mo_cases + 1e-9), "Shandong monthly cases exceeded national total!"
    mo_cases_no_sd = np.maximum(0.0, mo_cases - sd_mo)

    pop_cn_m = float(demo["pop_2024"].sum()) / 1e6
    non_sd_pop_frac = 1.0 - SHANDONG_POP_MILLIONS / pop_cn_m

    annual_audit = []
    for yr in range(2010, 2026):
        mk = mo_yr == yr
        n_tot = float(mo_cases[mk].sum())
        s_tot = float(sd_mo[mk].sum())
        annual_audit.append({
            "year": int(yr),
            "nat_cases_monthly_sum": int(round(n_tot)),
            "shandong_cases_subtracted": int(round(s_tot)),
            "non_shandong_cases": int(round(n_tot - s_tot)),
            "shandong_share_pct": round(100.0 * s_tot / max(n_tot, 1.0), 2),
            "source": "exact_monthly_provincial_csv" if yr <= 2024 else "scaled_by_2024_exact_share",
        })

    # Cross-check against nc_china_fulltext_serology_2015_2025.csv 2017–2024 Shandong incidence
    ft_df = pd.read_csv(core.FULLTEXT_SERO_CSV)
    sd_ft = ft_df[ft_df["is_shandong_serial"]].copy()
    sd_ft["yr_int"] = sd_ft["mid_year"].astype(int)
    sd_inc_table = (
        sd_ft.groupby("yr_int")[["prov_reported_inc_per_100k", "nat_reported_inc_per_100k", "prov_to_nat_inc_ratio"]]
        .first()
        .reset_index()
        .to_dict(orient="records")
    )

    meta = {
        "shandong_pop_millions": SHANDONG_POP_MILLIONS,
        "china_pop_2024_millions": round(pop_cn_m, 3),
        "shandong_pop_share_pct": round(100.0 * SHANDONG_POP_MILLIONS / pop_cn_m, 3),
        "non_shandong_pop_frac": round(non_sd_pop_frac, 6),
        "shandong_2024_cases_exact": int(round(sd_2024_tot)),
        "shandong_2024_share_of_nat_pct": round(100.0 * sd_share_2024, 3),
        "shandong_2010_2024_share_min_max_pct": [
            round(min(r["shandong_share_pct"] for r in annual_audit if r["year"] <= 2024), 2),
            round(max(r["shandong_share_pct"] for r in annual_audit if r["year"] <= 2024), 2),
        ],
        "shandong_2010_2024_share_median_pct": round(
            float(np.median([r["shandong_share_pct"] for r in annual_audit if r["year"] <= 2024])), 2
        ),
        "annual_subtraction_audit": annual_audit,
        "shandong_2017_2024_serology_table_incidence": sd_inc_table,
    }
    return mo_cases_no_sd, non_sd_pop_frac, meta


def _init_u07c_worker() -> None:
    global _W_DEMO, _W_KERNELS, _W_TARGETS, _W_MS1, _W_MS2, _W_MO_CASES_NO_SD, _W_NON_SD_POP_FRAC
    _W_DEMO = core.load_china_demography_and_contacts()
    _W_KERNELS = core.load_daily_antibody_kernels()
    _W_TARGETS = core.load_empirical_targets(_W_DEMO, use_fulltext_serology=True)
    sim1 = core.run_sveiars_model(0.050, 0.90, 0.45, 0.15, 0.50, _W_DEMO, dr_yr=33.5, dt_days=1.0)
    sim2 = core.run_sveiars_model(0.050, 0.90, 0.45, 0.15, 0.50, _W_DEMO, dr_yr=33.5, dt_days=2.0)
    _W_MS1 = core.compute_month_slices(sim1["cal_yr"], _W_TARGETS)
    _W_MS2 = core.compute_month_slices(sim2["cal_yr"], _W_TARGETS)
    _W_MO_CASES_NO_SD, _W_NON_SD_POP_FRAC, _ = build_shandong_excluded_monthly_series(_W_DEMO, _W_TARGETS)


# =============================================================================
# ANALYSIS 1: Strict Shandong LOPO Validation Across ALL 9 Ridge Cells + Baselines
# =============================================================================
def _fit_lopo_cell_worker(args: Tuple[Dict[str, object], bool, int]) -> Dict[str, object]:
    """Fit 5D transmission model on 110 non-Shandong serology strata + either:
      - exclude_sd_notif=False: original LOPO (192 full national monthly notifications)
      - exclude_sd_notif=True:  strict LOPO (192 Shandong-excluded monthly notifications,
                                with non-Shandong population rescaling)
    and evaluate strictly out-of-sample on all 40 held-out Shandong serial strata."""
    ridge_row, exclude_sd_notif, maxiter = args
    dr_yr = float(ridge_row["dr_yr"])
    eta_b = float(ridge_row["eta"])
    psi_b = float(ridge_row["psi_boost"])
    kernel_name = str(ridge_row["kernel"])
    k_dict = _W_KERNELS[kernel_name]
    cohort_grid = _W_TARGETS["cohort_grid"]
    all_recs = _W_TARGETS["sero_records"]
    train_recs = [r for r in all_recs if not bool(r.get("is_shandong_serial", False))]
    sd_recs = [r for r in all_recs if bool(r.get("is_shandong_serial", False))]

    y_mo = _W_MO_CASES_NO_SD if exclude_sd_notif else _W_TARGETS["mo_cases"]
    pop_scale = float(_W_NON_SD_POP_FRAC) if exclude_sd_notif else 1.0
    mode_lbl = "strict_sero_and_notif_lopo" if exclude_sd_notif else "original_sero_only_lopo"

    seed_bank = u02._build_seed_bank()
    seed_bank.append(
        u02.pack_5d(
            float(ridge_row["beta0"]),
            float(ridge_row["pre_scale"]),
            float(ridge_row["r20"]),
            float(ridge_row["r21"]),
            float(ridge_row["r23"]),
        )
    )

    def neg_ll_train(th: np.ndarray, dt_days: float) -> float:
        b, pre_s, r20, r21, r23 = u02.unpack_5d(th)
        s = core.run_sveiars_model(b, pre_s, r20, r21, r23, _W_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=dt_days)
        sym_d = pop_scale * (s["sym_rate"] * s["pop"]).sum(axis=1)
        ms = _W_MS2 if dt_days > 1.5 else _W_MS1
        nbf = core.fit_nb2_monotone_rho_mle(sym_d, ms, y_mo, _W_TARGETS["mo_cal"], fixed_kappa=None)
        ka, na, pa, _ = core.evaluate_serology_predictions(s, psi_b, k_dict, train_recs, cohort_grid)
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(nbf["ll_nb2"] + ll_bb)

    scored = sorted([(neg_ll_train(x0, 2.0), x0) for x0 in seed_bank], key=lambda z: z[0])
    best_x = scored[0][1].copy()
    best_val = scored[0][0]
    for rank_i in range(2):
        x_init = scored[rank_i][1].copy()
        sx = np.tile(x_init, (6, 1))
        for j, stp in enumerate([0.07, 0.35, 0.35, 0.40, 0.40]):
            sx[j + 1, j] += stp
        n_it = maxiter if rank_i == 0 else max(55, maxiter // 2)
        res = optimize.minimize(
            neg_ll_train, x_init, args=(2.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": n_it, "xatol": 2.0e-3, "fatol": 2.5e-2},
        )
        if res.fun < best_val:
            best_val = float(res.fun)
            best_x = res.x.copy()

    fine_sx = np.tile(best_x, (6, 1))
    for j, stp in enumerate([0.025, 0.12, 0.12, 0.15, 0.15]):
        fine_sx[j + 1, j] += stp
    res_fine = optimize.minimize(
        neg_ll_train, best_x, args=(1.0,), method="Nelder-Mead",
        options={"initial_simplex": fine_sx, "maxiter": 40, "xatol": 1.2e-3, "fatol": 1.5e-2},
    )

    b, pre_s, r20, r21, r23 = u02.unpack_5d(res_fine.x)
    sim_lopo = core.run_sveiars_model(b, pre_s, r20, r21, r23, _W_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0)
    sym_d = pop_scale * (sim_lopo["sym_rate"] * sim_lopo["pop"]).sum(axis=1)
    nb_tr = core.fit_nb2_monotone_rho_mle(sym_d, _W_MS1, y_mo, _W_TARGETS["mo_cal"], fixed_kappa=None)
    ka_tr, na_tr, pa_tr, _ = core.evaluate_serology_predictions(sim_lopo, psi_b, k_dict, train_recs, cohort_grid)
    ll_bb_tr, m_bb_tr, _ = core.fit_betabinom_dispersion_mle(ka_tr, na_tr, pa_tr)

    # Profile provincial incidence offset strictly on 110 non-Shandong training strata
    def _neg_prov_train(alpha_val: float) -> float:
        ka, na, pa, _ = core.evaluate_serology_predictions(
            sim_lopo, psi_b, k_dict, train_recs, cohort_grid,
            b0=core.B0_DEFAULT, prov_incidence_offset_alpha=float(alpha_val),
        )
        ll_v, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -ll_v

    res_a = optimize.minimize_scalar(_neg_prov_train, bounds=(0.0, 1.0), method="bounded")
    alpha_prov_lopo = float(res_a.x)
    ka_tr_p, na_tr_p, pa_tr_p, _ = core.evaluate_serology_predictions(
        sim_lopo, psi_b, k_dict, train_recs, cohort_grid,
        b0=core.B0_DEFAULT, prov_incidence_offset_alpha=alpha_prov_lopo,
    )
    _, m_bb_tr_prov, _ = core.fit_betabinom_dispersion_mle(ka_tr_p, na_tr_p, pa_tr_p)

    # Strictly out-of-sample predictions on the 40 held-out Shandong strata
    k_sd, n_sd, p_sd_oos, chi2_sd_oos = core.evaluate_serology_predictions(
        sim_lopo, psi_b, k_dict, sd_recs, cohort_grid, b0=core.B0_DEFAULT
    )
    _, _, p_sd_oos_prov, chi2_sd_oos_prov = core.evaluate_serology_predictions(
        sim_lopo, psi_b, k_dict, sd_recs, cohort_grid,
        b0=core.B0_DEFAULT, prov_incidence_offset_alpha=alpha_prov_lopo,
    )
    ll_sd40_oos = core.betabinom_loglik(k_sd, n_sd, p_sd_oos, m_bb_tr)
    ll_sd40_oos_prov = core.betabinom_loglik(k_sd, n_sd, p_sd_oos_prov, m_bb_tr_prov)

    dyn = u02._compute_hysteresis_and_ppv_metrics(sim_lopo, psi_b, k_dict, _W_TARGETS)

    return {
        "mode": mode_lbl,
        "exclude_sd_notif": bool(exclude_sd_notif),
        "rank_profiled": int(ridge_row["rank_profiled"]),
        "dr_yr": dr_yr,
        "eta": eta_b,
        "psi_boost": psi_b,
        "kernel": kernel_name,
        "beta0": b,
        "R0": b * float(_W_DEMO["r0_per_beta"]),
        "pre_scale": pre_s,
        "r20": r20,
        "r21": r21,
        "r23": r23,
        "ll_nb2_train": float(nb_tr["ll_nb2"]),
        "kappa_nb_train": float(nb_tr["kappa_nb"]),
        "rho24_train_pct": math.exp(sum(nb_tr["rho_coefs"])) * 100.0,
        "ll_bb_train_110": float(ll_bb_tr),
        "m_bb_train_110": float(m_bb_tr),
        "alpha_prov_train_110": alpha_prov_lopo,
        "ll_bb_sd40_oos": float(ll_sd40_oos),
        "ll_bb_sd40_oos_prov_offset": float(ll_sd40_oos_prov),
        "chi2_sd40_oos": float(chi2_sd_oos),
        "chi2_sd40_oos_prov_offset": float(chi2_sd_oos_prov),
        "inf_2024_millions": round(float(dyn["inf_2024_10k"]) / 100.0, 3),
        "collapse_2025_over_2024": round(float(dyn["collapse_2025_over_2024"]), 4),
        "hysteresis_D_2021": round(float(dyn["hysteresis_D_2021_trough"]), 3),
        "hysteresis_D_2024": round(float(dyn["hysteresis_D_2024_peak"]), 3),
        "hysteresis_D_2025": round(float(dyn["hysteresis_D_2025_hangover"]), 3),
        "ppv_18_39y_swing": round(float(dyn["ppv_18_39y_peak_to_trough_fold"]), 2),
        "p_sd_oos": p_sd_oos.tolist(),
        "p_sd_oos_prov": p_sd_oos_prov.tolist(),
    }


def run_analysis_1_strict_shandong_lopo(
    demo: Dict[str, object],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    ridge_df: pd.DataFrame,
    *,
    n_workers: int = 12,
    maxiter: int = 85,
) -> Dict[str, object]:
    print("\n=== [Analysis 1] Strict Shandong LOPO Validation (All 9 Ridge Cells) + Baselines ===", flush=True)
    t0 = time.time()
    mo_cases_no_sd, non_sd_pop_frac, sd_notif_meta = build_shandong_excluded_monthly_series(demo, targets)

    all_recs = targets["sero_records"]
    sd_recs = [r for r in all_recs if bool(r.get("is_shandong_serial", False))]
    assert len(sd_recs) == 40
    n_ridge = len(ridge_df)
    assert n_ridge == 9, f"Expected 9 confidence-ridge cells, got {n_ridge}"

    # UN WPP 2024 >=3y age-standardization weights for Shandong's 5 age bands
    p2024 = targets["wpp_101"][2024]
    ge3_tot = float(p2024[3:].sum())
    wpp_w = {
        "3-5y": float(p2024[3:6].sum() / ge3_tot),
        "6-12y": float(p2024[6:13].sum() / ge3_tot),
        "13-16y": float(p2024[13:17].sum() / ge3_tot),
        "17-19y": float(p2024[17:20].sum() / ge3_tot),
        ">=20y": float(p2024[20:].sum() / ge3_tot),
    }

    # Build 40-stratum ground-truth metadata
    sd_meta_rows = []
    for i, rec in enumerate(sd_recs):
        yr_int = int(math.floor(float(rec["survey_yr"])))
        albl = str(rec["age_label_raw"])
        sd_meta_rows.append({
            "idx": i,
            "obs_id": str(rec["obs_id"]),
            "year_int": yr_int,
            "age_label_raw": albl,
            "wpp_w": wpp_w[albl],
            "k_pos": int(round(float(rec["k_pos"]))),
            "n_tot": int(round(float(rec["n_tot"]))),
            "obs_pct": float(rec["obs_pct"]),
        })
    sd_meta = pd.DataFrame(sd_meta_rows)
    years_8 = sorted(sd_meta["year_int"].unique())
    idx_612_2020 = int(sd_meta[(sd_meta["year_int"] == 2020) & (sd_meta["age_label_raw"] == "6-12y")]["idx"].iloc[0])
    idx_612_2024 = int(sd_meta[(sd_meta["year_int"] == 2024) & (sd_meta["age_label_raw"] == "6-12y")]["idx"].iloc[0])
    obs_612_20 = float(sd_meta.loc[idx_612_2020, "obs_pct"])
    obs_612_24 = float(sd_meta.loc[idx_612_2024, "obs_pct"])
    obs_612_surge = obs_612_24 / max(obs_612_20, 1e-6)

    def _agg_annual_from_40(p40_pct: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        crude = np.zeros(len(years_8), dtype=np.float64)
        agestd = np.zeros(len(years_8), dtype=np.float64)
        for yi, yr in enumerate(years_8):
            g = sd_meta[sd_meta["year_int"] == yr]
            idxs = g["idx"].to_numpy()
            nw = g["n_tot"].to_numpy(dtype=np.float64)
            ws = g["wpp_w"].to_numpy(dtype=np.float64)
            ws /= float(ws.sum())
            crude[yi] = float(np.average(p40_pct[idxs], weights=nw))
            agestd[yi] = float(np.dot(ws, p40_pct[idxs]))
        return crude, agestd

    obs_40 = sd_meta["obs_pct"].to_numpy(dtype=np.float64)
    obs_crude_8, obs_agestd_8 = _agg_annual_from_40(obs_40)

    # Full-sample (in-sample) predictions across all 9 ridge cells
    ridge_recs = ridge_df.sort_values("rank_profiled").to_dict(orient="records")
    full_p_mat = np.zeros((n_ridge, 40), dtype=np.float64)
    full_cell_rows = []
    for mi, row in enumerate(ridge_recs):
        sim_f = core.run_sveiars_model(
            float(row["beta0"]), float(row["pre_scale"]),
            float(row["r20"]), float(row["r21"]), float(row["r23"]),
            demo, dr_yr=float(row["dr_yr"]), eta_b=float(row["eta"]), dt_days=1.0,
        )
        k_s, n_s, p_s, chi2_s = core.evaluate_serology_predictions(
            sim_f, float(row["psi_boost"]), kernels[str(row["kernel"])], sd_recs, targets["cohort_grid"]
        )
        p_pct = p_s * 100.0
        full_p_mat[mi] = p_pct
        c_p, a_p = _agg_annual_from_40(p_pct)
        st40 = safe_fit_stats(obs_40, p_pct)
        stc = safe_fit_stats(obs_crude_8, c_p)
        sta = safe_fit_stats(obs_agestd_8, a_p)
        ll_sd_f = core.betabinom_loglik(k_s, n_s, p_s, float(row["m_bb"]))
        full_cell_rows.append({
            "mode": "full_sample_insample",
            "exclude_sd_notif": False,
            "rank_profiled": int(row["rank_profiled"]),
            "dr_yr": float(row["dr_yr"]),
            "eta": float(row["eta"]),
            "psi_boost": float(row["psi_boost"]),
            "kernel": str(row["kernel"]),
            "beta0": float(row["beta0"]),
            "R0": float(row["R0"]),
            "pre_scale": float(row["pre_scale"]),
            "r20": float(row["r20"]),
            "r21": float(row["r21"]),
            "r23": float(row["r23"]),
            "ll_nb2_train": float(row["ll_nb2_profiled"]),
            "kappa_nb_train": float(row["kappa_nb"]),
            "rho24_train_pct": float(row["rho24_pct"]),
            "ll_bb_train_110": float(row["ll_bb_profiled"]),
            "m_bb_train_110": float(row["m_bb"]),
            "alpha_prov_train_110": float(row["prov_offset_alpha_hat"]),
            "ll_bb_sd40_oos": float(ll_sd_f),
            "ll_bb_sd40_oos_prov_offset": float(ll_sd_f),
            "chi2_sd40_oos": float(chi2_s),
            "chi2_sd40_oos_prov_offset": float(chi2_s),
            "mae_40strata_pct": st40["mae_pct"],
            "rmse_40strata_pct": st40["rmse_pct"],
            "bias_40strata_pct": st40["bias_pct"],
            "pearson_r_40strata": st40["pearson_r"],
            "spearman_rho_40strata": st40["spearman_rho"],
            "mae_ann_crude_pct": stc["mae_pct"],
            "rmse_ann_crude_pct": stc["rmse_pct"],
            "bias_ann_crude_pct": stc["bias_pct"],
            "pearson_r_ann_crude": stc["pearson_r"],
            "spearman_rho_ann_crude": stc["spearman_rho"],
            "mae_ann_agestd_pct": sta["mae_pct"],
            "rmse_ann_agestd_pct": sta["rmse_pct"],
            "bias_ann_agestd_pct": sta["bias_pct"],
            "pearson_r_ann_agestd": sta["pearson_r"],
            "spearman_rho_ann_agestd": sta["spearman_rho"],
            "obs_6_12y_surge_2024_over_2020": round(obs_612_surge, 3),
            "pred_6_12y_2020_pct": round(float(p_pct[idx_612_2020]), 3),
            "pred_6_12y_2024_pct": round(float(p_pct[idx_612_2024]), 3),
            "pred_6_12y_surge_2024_over_2020": round(float(p_pct[idx_612_2024] / max(p_pct[idx_612_2020], 1e-6)), 3),
            "inf_2024_millions": round(float(row["inf_2024_10k"]) / 100.0, 3),
            "collapse_2025_over_2024": round(float(row["collapse_2025_over_2024"]), 4),
            "hysteresis_D_2021": round(float(row["hysteresis_D_2021_trough"]), 3),
            "hysteresis_D_2024": round(float(row["hysteresis_D_2024_peak"]), 3),
            "hysteresis_D_2025": round(float(row["hysteresis_D_2025_hangover"]), 3),
            "ppv_18_39y_swing": round(float(row["ppv_18_39y_peak_to_trough_fold"]), 2),
        })

    # Run BOTH Original LOPO (all 9 ridge cells) AND Strict LOPO (all 9 ridge cells) in parallel
    tasks = []
    for excl in (False, True):
        for row in ridge_recs:
            tasks.append((row, excl, maxiter))

    nw = min(n_workers, len(tasks))
    print(f"  Optimizing {len(tasks)} LOPO 5D cells (9 original + 9 strict notification-excluded) on {nw} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=nw, initializer=_init_u07c_worker) as ex:
        lopo_raw = list(ex.map(_fit_lopo_cell_worker, tasks))

    orig_res = [r for r in lopo_raw if not r["exclude_sd_notif"]]
    strict_res = [r for r in lopo_raw if r["exclude_sd_notif"]]
    orig_res.sort(key=lambda r: r["rank_profiled"])
    strict_res.sort(key=lambda r: r["rank_profiled"])

    orig_p_mat = np.array([r["p_sd_oos"] for r in orig_res], dtype=np.float64) * 100.0
    strict_p_mat = np.array([r["p_sd_oos"] for r in strict_res], dtype=np.float64) * 100.0
    strict_p_prov_mat = np.array([r["p_sd_oos_prov"] for r in strict_res], dtype=np.float64) * 100.0

    lopo_cell_rows = list(full_cell_rows)
    for res_list, p_mat in ((orig_res, orig_p_mat), (strict_res, strict_p_mat)):
        for mi, res in enumerate(res_list):
            p_pct = p_mat[mi]
            c_p, a_p = _agg_annual_from_40(p_pct)
            st40 = safe_fit_stats(obs_40, p_pct)
            stc = safe_fit_stats(obs_crude_8, c_p)
            sta = safe_fit_stats(obs_agestd_8, a_p)
            clean_r = {k: v for k, v in res.items() if k not in ("p_sd_oos", "p_sd_oos_prov")}
            clean_r.update({
                "mae_40strata_pct": st40["mae_pct"],
                "rmse_40strata_pct": st40["rmse_pct"],
                "bias_40strata_pct": st40["bias_pct"],
                "pearson_r_40strata": st40["pearson_r"],
                "spearman_rho_40strata": st40["spearman_rho"],
                "mae_ann_crude_pct": stc["mae_pct"],
                "rmse_ann_crude_pct": stc["rmse_pct"],
                "bias_ann_crude_pct": stc["bias_pct"],
                "pearson_r_ann_crude": stc["pearson_r"],
                "spearman_rho_ann_crude": stc["spearman_rho"],
                "mae_ann_agestd_pct": sta["mae_pct"],
                "rmse_ann_agestd_pct": sta["rmse_pct"],
                "bias_ann_agestd_pct": sta["bias_pct"],
                "pearson_r_ann_agestd": sta["pearson_r"],
                "spearman_rho_ann_agestd": sta["spearman_rho"],
                "obs_6_12y_surge_2024_over_2020": round(obs_612_surge, 3),
                "pred_6_12y_2020_pct": round(float(p_pct[idx_612_2020]), 3),
                "pred_6_12y_2024_pct": round(float(p_pct[idx_612_2024]), 3),
                "pred_6_12y_surge_2024_over_2020": round(float(p_pct[idx_612_2024] / max(p_pct[idx_612_2020], 1e-6)), 3),
            })
            lopo_cell_rows.append(clean_r)

    lopo_cells_df = pd.DataFrame(lopo_cell_rows)
    lopo_cells_df.to_csv(OUT_DIR / "u07c_strict_shandong_lopo.csv", index=False)

    # Annual 2017–2024 trajectories with exact Wilson 95% CIs (crude & WPP2024 age-standardized) + 9-cell ridge bands
    ann_rows = []
    for yi, yr in enumerate(years_8):
        g = sd_meta[sd_meta["year_int"] == yr]
        idxs = g["idx"].to_numpy()
        k_vec = g["k_pos"].to_numpy(dtype=np.float64)
        n_vec = g["n_tot"].to_numpy(dtype=np.float64)
        w_vec = g["wpp_w"].to_numpy(dtype=np.float64)
        w_vec = w_vec / float(w_vec.sum())

        k_tot = int(k_vec.sum())
        n_tot = int(n_vec.sum())
        crude_obs, crude_lo, crude_hi = wilson_ci_pct(k_tot, n_tot)
        std_obs, std_se, std_lo, std_hi = age_std_dobson_wilson_ci_pct(k_vec, n_vec, w_vec)

        orig_c_m = [float(np.average(orig_p_mat[m, idxs], weights=n_vec)) for m in range(n_ridge)]
        orig_a_m = [float(np.dot(w_vec, orig_p_mat[m, idxs])) for m in range(n_ridge)]
        strict_c_m = [float(np.average(strict_p_mat[m, idxs], weights=n_vec)) for m in range(n_ridge)]
        strict_cp_m = [float(np.average(strict_p_prov_mat[m, idxs], weights=n_vec)) for m in range(n_ridge)]
        strict_a_m = [float(np.dot(w_vec, strict_p_mat[m, idxs])) for m in range(n_ridge)]
        strict_ap_m = [float(np.dot(w_vec, strict_p_prov_mat[m, idxs])) for m in range(n_ridge)]

        g612 = g[g["age_label_raw"] == "6-12y"].iloc[0]
        i612 = int(g612["idx"])
        o612, o612_lo, o612_hi = wilson_ci_pct(float(g612["k_pos"]), float(g612["n_tot"]))

        ann_rows.append({
            "year": int(yr),
            "k_pos_ge3y": k_tot,
            "n_tot_ge3y": n_tot,
            "obs_crude_ge100_pct": round(crude_obs, 4),
            "obs_crude_wilson_lo_pct": round(crude_lo, 4),
            "obs_crude_wilson_hi_pct": round(crude_hi, 4),
            "pred_orig_lopo_r1_crude_pct": round(orig_c_m[0], 4),
            "pred_orig_lopo_ridge9_crude_lo_pct": round(min(orig_c_m), 4),
            "pred_orig_lopo_ridge9_crude_hi_pct": round(max(orig_c_m), 4),
            "pred_strict_lopo_r1_crude_pct": round(strict_c_m[0], 4),
            "pred_strict_lopo_ridge9_crude_lo_pct": round(min(strict_c_m), 4),
            "pred_strict_lopo_ridge9_crude_hi_pct": round(max(strict_c_m), 4),
            "pred_strict_lopo_prov_r1_crude_pct": round(strict_cp_m[0], 4),
            "pred_strict_lopo_prov_ridge9_crude_lo_pct": round(min(strict_cp_m), 4),
            "pred_strict_lopo_prov_ridge9_crude_hi_pct": round(max(strict_cp_m), 4),
            "obs_wpp2024_agestd_ge100_pct": round(std_obs, 4),
            "obs_wpp2024_agestd_se_pct": round(std_se, 4),
            "obs_wpp2024_agestd_wilson_lo_pct": round(std_lo, 4),
            "obs_wpp2024_agestd_wilson_hi_pct": round(std_hi, 4),
            "pred_orig_lopo_r1_agestd_pct": round(orig_a_m[0], 4),
            "pred_orig_lopo_ridge9_agestd_lo_pct": round(min(orig_a_m), 4),
            "pred_orig_lopo_ridge9_agestd_hi_pct": round(max(orig_a_m), 4),
            "pred_strict_lopo_r1_agestd_pct": round(strict_a_m[0], 4),
            "pred_strict_lopo_ridge9_agestd_lo_pct": round(min(strict_a_m), 4),
            "pred_strict_lopo_ridge9_agestd_hi_pct": round(max(strict_a_m), 4),
            "pred_strict_lopo_prov_r1_agestd_pct": round(strict_ap_m[0], 4),
            "obs_6_12y_pct": round(o612, 4),
            "obs_6_12y_wilson_lo_pct": round(o612_lo, 4),
            "obs_6_12y_wilson_hi_pct": round(o612_hi, 4),
            "pred_strict_lopo_r1_6_12y_pct": round(float(strict_p_mat[0, i612]), 4),
            "pred_strict_lopo_ridge9_6_12y_lo_pct": round(float(strict_p_mat[:, i612].min()), 4),
            "pred_strict_lopo_ridge9_6_12y_hi_pct": round(float(strict_p_mat[:, i612].max()), 4),
        })
    ann_df = pd.DataFrame(ann_rows)
    ann_df.to_csv(OUT_DIR / "u07c_strict_shandong_lopo_annual.csv", index=False)

    # Construct 3 Simple Baselines (zero Shandong leakage for Baselines 1 & 2)
    ft_df = pd.read_csv(core.FULLTEXT_SERO_CSV)
    nsd100 = ft_df[(~ft_df["is_shandong_serial"]) & (ft_df["cutoff_iu_ml"] == 100)].copy()
    b1_const_pct = float(100.0 * nsd100["k_pos"].sum() / nsd100["n_tot"].sum())

    # Baseline 2: Age-group-specific non-Shandong pooled >=100 IU/mL mean (overlap-weighted & midpoint)
    sd_band_bounds = {
        "3-5y": (3, 5), "6-12y": (6, 12), "13-16y": (13, 16), "17-19y": (17, 19), ">=20y": (20, 100)
    }
    b2_overlap_map: Dict[str, float] = {}
    b2_mid_map: Dict[str, float] = {}
    nsd100["age_mid"] = 0.5 * (nsd100["age_lo_yr"] + np.minimum(nsd100["age_hi_incl_yr"], 85))
    for lbl, (lo, hi) in sd_band_bounds.items():
        k_acc, n_acc = 0.0, 0.0
        for _, r in nsd100.iterrows():
            r_lo, r_hi = int(r["age_lo_yr"]), int(r["age_hi_incl_yr"])
            ov = max(0, min(r_hi, hi) - max(r_lo, lo) + 1)
            span = max(1, r_hi - r_lo + 1)
            if ov > 0:
                w = ov / span
                k_acc += w * float(r["k_pos"])
                n_acc += w * float(r["n_tot"])
        b2_overlap_map[lbl] = 100.0 * k_acc / max(n_acc, 1.0)
        sub_m = nsd100[(nsd100["age_mid"] >= lo) & (nsd100["age_mid"] <= hi + 0.999)]
        b2_mid_map[lbl] = 100.0 * float(sub_m["k_pos"].sum()) / max(float(sub_m["n_tot"].sum()), 1.0)

    p_b1_40 = np.full(40, b1_const_pct, dtype=np.float64)
    p_b2_ov_40 = np.array([b2_overlap_map[lbl] for lbl in sd_meta["age_label_raw"]], dtype=np.float64)
    p_b2_mid_40 = np.array([b2_mid_map[lbl] for lbl in sd_meta["age_label_raw"]], dtype=np.float64)

    # Baseline 3: Last-year persistence (for 2018-2024: 35 strata and 7 annual values)
    mask_18_24 = (sd_meta["year_int"] >= 2018).to_numpy()
    obs_lookup = {
        (int(r["year_int"]), str(r["age_label_raw"])): float(r["obs_pct"])
        for _, r in sd_meta.iterrows()
    }
    p_b3_35 = np.array(
        [obs_lookup[(int(r["year_int"]) - 1, str(r["age_label_raw"]))] for _, r in sd_meta[mask_18_24].iterrows()],
        dtype=np.float64,
    )
    p_b3_crude_7 = obs_crude_8[:-1]
    p_b3_agestd_7 = obs_agestd_8[:-1]

    models_40 = [
        ("Full_Sample_Rank1_MLE", "In-sample calibration (150 strata + full monthly)", full_p_mat[0]),
        ("Original_LOPO_Rank1", "Serology-only LOPO (110 non-SD strata + full monthly), Rank 1", orig_p_mat[0]),
        ("Original_LOPO_Ridge9_Mean", "Serology-only LOPO, 9-cell ridge mean", orig_p_mat.mean(axis=0)),
        ("Strict_LOPO_NoSDNotif_Rank1", "Strict LOPO (excl. BOTH SD serology & SD notifications), Rank 1", strict_p_mat[0]),
        ("Strict_LOPO_NoSDNotif_Ridge9_Mean", "Strict LOPO (excl. BOTH SD serology & SD notifications), 9-cell ridge mean", strict_p_mat.mean(axis=0)),
        ("Strict_LOPO_NoSDNotif_ProvOffset_Rank1", "Strict LOPO + non-SD-fitted provincial offset alpha, Rank 1", strict_p_prov_mat[0]),
        ("Baseline1_Constant_NonSD_Pooled", f"Constant non-SD pooled >=100 IU/mL mean ({b1_const_pct:.2f}%)", p_b1_40),
        ("Baseline2_AgeSpecific_NonSD_Overlap", "Age-specific non-SD pooled >=100 IU/mL mean (interval overlap)", p_b2_ov_40),
        ("Baseline2b_AgeSpecific_NonSD_Midpoint", "Age-specific non-SD pooled >=100 IU/mL mean (midpoint)", p_b2_mid_40),
    ]

    comp_rows = []
    for m_id, m_desc, p40 in models_40:
        c8, a8 = _agg_annual_from_40(p40)
        for scope, yt, yp in [
            ("strata_40_2017_2024", obs_40, p40),
            ("strata_35_2018_2024", obs_40[mask_18_24], p40[mask_18_24]),
            ("annual_crude_8yr_2017_2024", obs_crude_8, c8),
            ("annual_crude_7yr_2018_2024", obs_crude_8[1:], c8[1:]),
            ("annual_agestd_8yr_2017_2024", obs_agestd_8, a8),
            ("annual_agestd_7yr_2018_2024", obs_agestd_8[1:], a8[1:]),
        ]:
            st = safe_fit_stats(yt, yp)
            comp_rows.append({"model_id": m_id, "description": m_desc, "eval_scope": scope, **st})

    # Add Baseline 3 (Last-year persistence, 2018–2024)
    for scope, yt, yp in [
        ("strata_35_2018_2024", obs_40[mask_18_24], p_b3_35),
        ("annual_crude_7yr_2018_2024", obs_crude_8[1:], p_b3_crude_7),
        ("annual_agestd_7yr_2018_2024", obs_agestd_8[1:], p_b3_agestd_7),
    ]:
        st = safe_fit_stats(yt, yp)
        comp_rows.append({
            "model_id": "Baseline3_LastYear_Persistence",
            "description": "Last-year observed Shandong persistence (year t-1 -> year t, 2018–2024)",
            "eval_scope": scope,
            **st,
        })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "u07c_shandong_baseline_comparison.csv", index=False)

    # Summary statistics across all 9 ridge cells for both LOPO modes
    s_sub = lopo_cells_df[lopo_cells_df["mode"] == "strict_sero_and_notif_lopo"]
    o_sub = lopo_cells_df[lopo_cells_df["mode"] == "original_sero_only_lopo"]
    print(
        f"  Done in {time.time() - t0:.1f}s | Strict LOPO Rank-1 annual crude MAE={s_sub.iloc[0]['mae_ann_crude_pct']:.3f}pp "
        f"(r={s_sub.iloc[0]['pearson_r_ann_crude']:.3f}), age-std MAE={s_sub.iloc[0]['mae_ann_agestd_pct']:.3f}pp, "
        f"6-12y surge={s_sub.iloc[0]['pred_6_12y_surge_2024_over_2020']:.2f}x (obs {obs_612_surge:.2f}x)",
        flush=True,
    )

    return {
        "shandong_notification_exclusion": sd_notif_meta,
        "non_shandong_baseline_values": {
            "n_non_sd_ge100_strata": int(len(nsd100)),
            "n_non_sd_ge100_subjects": int(nsd100["n_tot"].sum()),
            "k_non_sd_ge100_pos": int(nsd100["k_pos"].sum()),
            "baseline1_constant_pooled_pct": round(b1_const_pct, 4),
            "baseline2_overlap_by_band_pct": {k: round(v, 4) for k, v in b2_overlap_map.items()},
            "baseline2b_midpoint_by_band_pct": {k: round(v, 4) for k, v in b2_mid_map.items()},
        },
        "ridge9_summary": {
            "original_lopo_9cell_ranges": {
                "mae_40strata_pct": [round(float(o_sub["mae_40strata_pct"].min()), 3), round(float(o_sub["mae_40strata_pct"].max()), 3)],
                "mae_ann_crude_pct": [round(float(o_sub["mae_ann_crude_pct"].min()), 3), round(float(o_sub["mae_ann_crude_pct"].max()), 3)],
                "pearson_r_ann_crude": [round(float(o_sub["pearson_r_ann_crude"].min()), 3), round(float(o_sub["pearson_r_ann_crude"].max()), 3)],
                "mae_ann_agestd_pct": [round(float(o_sub["mae_ann_agestd_pct"].min()), 3), round(float(o_sub["mae_ann_agestd_pct"].max()), 3)],
                "pred_6_12y_surge_2024_over_2020": [round(float(o_sub["pred_6_12y_surge_2024_over_2020"].min()), 2), round(float(o_sub["pred_6_12y_surge_2024_over_2020"].max()), 2)],
                "ll_bb_sd40_oos": [round(float(o_sub["ll_bb_sd40_oos"].min()), 2), round(float(o_sub["ll_bb_sd40_oos"].max()), 2)],
            },
            "strict_lopo_9cell_ranges": {
                "mae_40strata_pct": [round(float(s_sub["mae_40strata_pct"].min()), 3), round(float(s_sub["mae_40strata_pct"].max()), 3)],
                "mae_ann_crude_pct": [round(float(s_sub["mae_ann_crude_pct"].min()), 3), round(float(s_sub["mae_ann_crude_pct"].max()), 3)],
                "pearson_r_ann_crude": [round(float(s_sub["pearson_r_ann_crude"].min()), 3), round(float(s_sub["pearson_r_ann_crude"].max()), 3)],
                "mae_ann_agestd_pct": [round(float(s_sub["mae_ann_agestd_pct"].min()), 3), round(float(s_sub["mae_ann_agestd_pct"].max()), 3)],
                "pred_6_12y_surge_2024_over_2020": [round(float(s_sub["pred_6_12y_surge_2024_over_2020"].min()), 2), round(float(s_sub["pred_6_12y_surge_2024_over_2020"].max()), 2)],
                "ll_bb_sd40_oos": [round(float(s_sub["ll_bb_sd40_oos"].min()), 2), round(float(s_sub["ll_bb_sd40_oos"].max()), 2)],
                "R0_strict_lopo": [round(float(s_sub["R0"].min()), 2), round(float(s_sub["R0"].max()), 2)],
                "inf_2024_millions": [round(float(s_sub["inf_2024_millions"].min()), 2), round(float(s_sub["inf_2024_millions"].max()), 2)],
                "collapse_2025_over_2024": [round(float(s_sub["collapse_2025_over_2024"].min()), 4), round(float(s_sub["collapse_2025_over_2024"].max()), 4)],
            },
        },
        "baseline_comparison_table": comp_rows,
        "annual_2017_2024_trajectories": ann_rows,
    }


# =============================================================================
# ANALYSIS 2: Direct Empirical PIENTER-Corona PPV_recent & Exact Fig. 4 CIs
# =============================================================================
def run_analysis_2_pienter_empirical_ppv(
    ridge_df: pd.DataFrame,
    *,
    n_workers: int = 12,
) -> Dict[str, object]:
    print("\n=== [Analysis 2] Empirical PIENTER-Corona Individual-Level PPV & Exact Fig. 4 CIs ===", flush=True)
    t0 = time.time()

    # 1. Load Gaasbeek et al. (2026) Source Data workbook
    f3 = pd.read_excel(GAASBEEK_XLSX, sheet_name="Figure 3")
    f4 = pd.read_excel(GAASBEEK_XLSX, sheet_name="Figure 4")
    sf3 = pd.read_excel(GAASBEEK_XLSX, sheet_name="Supplemental Figure 3")
    f6 = pd.read_excel(GAASBEEK_XLSX, sheet_name="Figure 6")

    sub3 = f3[["PTX_IgG", "age_group", "sampling_round", "Individual"]].dropna(subset=["Individual"]).copy()
    sub3["Individual"] = sub3["Individual"].astype(int)
    sub3["PTX_IgG"] = pd.to_numeric(sub3["PTX_IgG"], errors="raise")
    sub3["occ"] = sub3.groupby(["Individual", "sampling_round"]).cumcount()
    sub3["round"] = np.where(
        (sub3["sampling_round"] == "April 2023") & (sub3["occ"] == 1),
        "April 2024",
        sub3["sampling_round"],
    )

    # Assert exact 0.0 max absolute difference against Supplemental Figure 3 (all 106 rows including April 2024!)
    m_sf = sf3.merge(
        sub3[["Individual", "round", "PTX_IgG", "age_group"]],
        left_on=["Samplecode", "Sampling_round"],
        right_on=["Individual", "round"],
        how="left",
        suffixes=("_sf3", "_f3"),
    )
    assert int(m_sf["PTX_IgG_f3"].isna().sum()) == 0, "Missing SF3 match in disambiguated Figure 3!"
    max_abs_diff_all = float((m_sf["PTX_IgG_sf3"] - m_sf["PTX_IgG_f3"]).abs().max())
    m_apr24 = m_sf[m_sf["Sampling_round"] == "April 2024"]
    max_abs_diff_apr24 = float((m_apr24["PTX_IgG_sf3"] - m_apr24["PTX_IgG_f3"]).abs().max())
    assert max_abs_diff_all == 0.0, f"Expected 0.0 max diff vs SF3, got {max_abs_diff_all}"
    assert max_abs_diff_apr24 == 0.0, f"Expected 0.0 max diff for April 2024 vs SF3, got {max_abs_diff_apr24}"

    waves = ["November 2022", "April 2023", "November 2023", "April 2024", "October 2024"]
    wave_dates = {
        "November 2022": 2022.88,
        "April 2023": 2023.30,
        "November 2023": 2023.90,
        "April 2024": 2024.30,
        "October 2024": 2024.80,
    }
    piv = sub3.pivot(index=["Individual", "age_group"], columns="round", values="PTX_IgG")[waves].reset_index()
    assert len(piv) == 418

    # 2. Fit our frozen-immunology Netherlands transfer model across all 6 unique (D_R, eta_b) pairs in China's 9-cell ridge
    nld_mo_df = pd.read_csv(TABLES / "nc_extval_netherlands_rivm_monthly_2010_2025.csv")
    train_mo = nld_mo_df[nld_mo_df["is_training_2010_2024"]].copy()
    y_mo = train_mo["rivm_monthly_cases"].to_numpy(dtype=np.float64)

    nld_demo = u05.build_netherlands_demography_and_contacts()
    vcov_nld, tdist_nld = u05.build_netherlands_vax_arrays()
    kernels_obj = core.load_daily_antibody_kernels()
    k_nld_by_name = u05.build_netherlands_50_and_100_kernels_by_name(kernels_obj)
    cohort_grid = core.build_cohort_age_grid(kernel_len=len(k_nld_by_name["serion_2008"][100]))

    sim_ref1 = u05.run_netherlands_model(
        0.055, 0.45, 0.35, 0.25, nld_demo, vcov_nld, tdist_nld, dr_yr=50.0, eta_b=0.8, dt_days=1.0
    )
    cal1 = sim_ref1["cal_yr"]
    mo_slices = []
    for _, mr in train_mo.iterrows():
        t0_m = float(mr["year"]) + (float(mr["month"]) - 1.0) / 12.0
        t1_m = float(mr["year"]) + float(mr["month"]) / 12.0
        idx = np.where((cal1 >= t0_m) & (cal1 < t1_m))[0]
        mo_slices.append((int(idx[0]), int(idx[-1]) + 1))

    unique_dr_eta = sorted({(float(r["dr_yr"]), float(r["eta"])) for _, r in ridge_df.iterrows()})
    nld_tasks = [
        (dr_v, eta_v, nld_demo, vcov_nld, tdist_nld, mo_slices, y_mo)
        for (dr_v, eta_v) in unique_dr_eta
    ]
    fitted_nld: Dict[Tuple[float, float], Dict[str, object]] = {}
    with ProcessPoolExecutor(max_workers=min(n_workers, len(nld_tasks))) as pool:
        for key, res_dict in pool.map(u05._fit_single_nld_cell, nld_tasks):
            fitted_nld[key] = res_dict

    # Node weights matching PIENTER-Corona strata
    p101_nld = nld_demo["p101_2024"]
    nld_age_w = {
        "All_2_87y": core.make_interval_node_weights(cohort_grid, p101_nld, 2.0, 88.0),
        "Excl_2_5y_ge6y": core.make_interval_node_weights(cohort_grid, p101_nld, 6.0, 88.0),
        "Children_lt19y": core.make_interval_node_weights(cohort_grid, p101_nld, 2.0, 19.0),
        "School_6_18y": core.make_interval_node_weights(cohort_grid, p101_nld, 6.0, 19.0),
        "Adults_ge19y": core.make_interval_node_weights(cohort_grid, p101_nld, 19.0, 88.0),
    }

    # Precompute frozen-immunology Netherlands model PPV predictions across all 9 ridge cells
    # Key: (wave, cutoff, recency_days, age_stratum) -> dict of Rank1 & ridge [lo, hi]
    ridge_sorted = ridge_df.sort_values("rank_profiled").to_dict(orient="records")
    model_ppv_lookup: Dict[Tuple[str, int, int, str], Dict[str, float]] = {}
    for w_name in waves[1:]:
        w_t = wave_dates[w_name]
        for cut in (50, 100):
            for rec_d in (183, 365):
                per_age_inf = {ak: [] for ak in nld_age_w}
                per_age_sc = {ak: [] for ak in nld_age_w}
                per_age_ptot = {ak: [] for ak in nld_age_w}
                for r in ridge_sorted:
                    dr_v, eta_v, psi_v = float(r["dr_yr"]), float(r["eta"]), float(r["psi_boost"])
                    k_name = str(r.get("kernel", "serion_2008"))
                    k_vec = k_nld_by_name[k_name][cut]
                    sim = fitted_nld[(dr_v, eta_v)]["sim"]
                    d_idx = int(np.argmin(np.abs(sim["cal_yr"] - w_t)))
                    p_tot, p_ir, _, p_br, _, _ = _decompose_dynamic_ppv_5way_nodes_nb(
                        d_idx, sim["inf_rate"], sim["boost_rate"], psi_v, k_vec,
                        core.B0_DEFAULT, rec_d,
                        cohort_grid["seg_a"], cohort_grid["seg_lo"], cohort_grid["seg_hi"], cohort_grid["seg_n"],
                    )
                    for ak, w_node in nld_age_w.items():
                        pt = max(float(np.dot(w_node, p_tot)), 1e-12)
                        pir = float(np.dot(w_node, p_ir))
                        pbr = float(np.dot(w_node, p_br))
                        per_age_ptot[ak].append(100.0 * pt)
                        per_age_inf[ak].append(100.0 * pir / pt)
                        per_age_sc[ak].append(100.0 * (pir + pbr) / pt)
                for ak in nld_age_w:
                    model_ppv_lookup[(w_name, cut, rec_d, ak)] = {
                        "model_r1_seropos_pct": round(per_age_ptot[ak][0], 3),
                        "model_r1_ppv_inf_only_pct": round(per_age_inf[ak][0], 3),
                        "model_ridge_lo_ppv_inf_only_pct": round(min(per_age_inf[ak]), 3),
                        "model_ridge_hi_ppv_inf_only_pct": round(max(per_age_inf[ak]), 3),
                        "model_r1_ppv_total_seroconv_pct": round(per_age_sc[ak][0], 3),
                        "model_ridge_lo_ppv_total_seroconv_pct": round(min(per_age_sc[ak]), 3),
                        "model_ridge_hi_ppv_total_seroconv_pct": round(max(per_age_sc[ak]), 3),
                    }

    # 3. Direct empirical PPV across waves, cutoffs, lookbacks (6m & 12m), fold criteria (>=3x & >=4x), & age strata
    age_masks = {
        "All_2_87y": piv["age_group"].notna(),
        "Excl_2_5y_ge6y": piv["age_group"] != "2-5",
        "Children_lt19y": piv["age_group"].isin(["2-5", "6-12", "13-18"]),
        "School_6_18y": piv["age_group"].isin(["6-12", "13-18"]),
        "Adults_ge19y": piv["age_group"].isin(["19-39", "40-59", "60+"]),
    }

    ppv_rows = []
    # 6-month lookback (4 waves: Apr 2023, Nov 2023, Apr 2024, Oct 2024)
    for ak, mask in age_masks.items():
        sub_g = piv[mask]
        for cut in (50, 100):
            for fold in (3.0, 4.0):
                # Store counts per wave for Fisher exact comparisons
                counts_by_w = {}
                for wi in range(1, 5):
                    w_cur, w_prev = waves[wi], waves[wi - 1]
                    s = sub_g.dropna(subset=[w_cur, w_prev])
                    pos = s[s[w_cur] >= float(cut)]
                    rec = pos[(pos[w_cur] / pos[w_prev]) >= fold]
                    counts_by_w[w_cur] = (len(rec), len(pos), len(s))

                k_ref, n_ref, _ = counts_by_w["April 2023"]
                for wi in range(1, 5):
                    w_cur = waves[wi]
                    k_rec, n_pos, n_tested = counts_by_w[w_cur]
                    sp_pct, sp_lo, sp_hi = wilson_ci_pct(n_pos, n_tested)
                    ppv_pct, ppv_lo, ppv_hi = wilson_ci_pct(k_rec, n_pos)
                    if w_cur == "April 2023" or n_pos == 0 or n_ref == 0:
                        f_or, f_p = 1.0, 1.0
                    else:
                        f_or_raw, f_p = stats.fisher_exact([[k_rec, n_pos - k_rec], [k_ref, n_ref - k_ref]])
                        f_or = float(f_or_raw) if np.isfinite(f_or_raw) else -1.0
                        f_p = float(f_p)
                    mp = model_ppv_lookup[(w_cur, cut, 183, ak)]
                    ppv_rows.append({
                        "lookback_window": "6m_prev_wave",
                        "recency_days": 183,
                        "fold_criterion": f">={int(fold)}x",
                        "cutoff_iu_ml": cut,
                        "age_stratum": ak,
                        "wave": w_cur,
                        "sampling_date": wave_dates[w_cur],
                        "n_tested_with_history": int(n_tested),
                        "n_seropos": int(n_pos),
                        "seropos_pct": round(sp_pct, 3),
                        "seropos_wilson_lo_pct": round(sp_lo, 3),
                        "seropos_wilson_hi_pct": round(sp_hi, 3),
                        "k_recent_seroconv": int(k_rec),
                        "emp_ppv_pct": round(ppv_pct, 3),
                        "emp_ppv_wilson_lo_pct": round(ppv_lo, 3),
                        "emp_ppv_wilson_hi_pct": round(ppv_hi, 3),
                        "fisher_ref_wave": "April 2023",
                        "fisher_or_vs_ref": round(f_or, 4),
                        "fisher_p_vs_ref": float(f_p),
                        **mp,
                    })

        # 12-month lookback (3 waves with full 12m history: Nov 2023, Apr 2024, Oct 2024)
        for cut in (50, 100):
            for fold in (3.0, 4.0):
                counts_12m = {}
                for wi in range(2, 5):
                    w_cur, w_prev, w_prev2 = waves[wi], waves[wi - 1], waves[wi - 2]
                    s = sub_g.dropna(subset=[w_cur, w_prev, w_prev2])
                    pos = s[s[w_cur] >= float(cut)]
                    cond_step1 = (pos[w_cur] / pos[w_prev]) >= fold
                    cond_step2 = ((pos[w_prev] / pos[w_prev2]) >= fold) & (pos[w_prev] >= 20.0)
                    rec = pos[cond_step1 | cond_step2]
                    counts_12m[w_cur] = (len(rec), len(pos), len(s))

                k_ref, n_ref, _ = counts_12m["November 2023"]
                for wi in range(2, 5):
                    w_cur = waves[wi]
                    k_rec, n_pos, n_tested = counts_12m[w_cur]
                    sp_pct, sp_lo, sp_hi = wilson_ci_pct(n_pos, n_tested)
                    ppv_pct, ppv_lo, ppv_hi = wilson_ci_pct(k_rec, n_pos)
                    if w_cur == "November 2023" or n_pos == 0 or n_ref == 0:
                        f_or, f_p = 1.0, 1.0
                    else:
                        f_or_raw, f_p = stats.fisher_exact([[k_rec, n_pos - k_rec], [k_ref, n_ref - k_ref]])
                        f_or = float(f_or_raw) if np.isfinite(f_or_raw) else -1.0
                        f_p = float(f_p)
                    mp = model_ppv_lookup[(w_cur, cut, 365, ak)]
                    ppv_rows.append({
                        "lookback_window": "12m_two_waves",
                        "recency_days": 365,
                        "fold_criterion": f">={int(fold)}x",
                        "cutoff_iu_ml": cut,
                        "age_stratum": ak,
                        "wave": w_cur,
                        "sampling_date": wave_dates[w_cur],
                        "n_tested_with_history": int(n_tested),
                        "n_seropos": int(n_pos),
                        "seropos_pct": round(sp_pct, 3),
                        "seropos_wilson_lo_pct": round(sp_lo, 3),
                        "seropos_wilson_hi_pct": round(sp_hi, 3),
                        "k_recent_seroconv": int(k_rec),
                        "emp_ppv_pct": round(ppv_pct, 3),
                        "emp_ppv_wilson_lo_pct": round(ppv_lo, 3),
                        "emp_ppv_wilson_hi_pct": round(ppv_hi, 3),
                        "fisher_ref_wave": "November 2023",
                        "fisher_or_vs_ref": round(f_or, 4),
                        "fisher_p_vs_ref": float(f_p),
                        **mp,
                    })

    ppv_df = pd.DataFrame(ppv_rows)
    ppv_df.to_csv(OUT_DIR / "u07c_pienter_empirical_ppv.csv", index=False)

    # 4. Supplemental Figure 3 IgA confirmation & Peak seroconverter decay (3/25) + Figure 6 summary
    sf_piv = sf3.pivot(index="Samplecode", columns="Sampling_round", values=["PTX_IgG", "PTX_IgA"])
    g_n = sf_piv[("PTX_IgG", "November 2023")]
    g_a = sf_piv[("PTX_IgG", "April 2024")]
    g_o = sf_piv[("PTX_IgG", "October 2024")]
    a_n = sf_piv[("PTX_IgA", "November 2023")]
    a_a = sf_piv[("PTX_IgA", "April 2024")]
    a_o = sf_piv[("PTX_IgA", "October 2024")]

    sc_apr4 = (g_a / g_n >= 4.0) & (g_a >= 20.0)
    sc_oct4 = (g_o / g_a >= 4.0) & (g_o >= 20.0)
    k_iga_apr = int((a_a[sc_apr4] >= 1.6).sum())
    n_iga_apr = int(sc_apr4.sum())
    k_iga_oct = int((a_o[sc_oct4] >= 1.6).sum())
    n_iga_oct = int(sc_oct4.sum())
    k_iga_comb = k_iga_apr + k_iga_oct
    n_iga_comb = n_iga_apr + n_iga_oct
    k_iga_apr_persist_oct = int((a_o[sc_apr4] >= 1.6).sum())
    n_iga_apr_persist_oct = int(a_o[sc_apr4].notna().sum())
    k_iga_any36 = int(((a_a >= 1.6) | (a_o >= 1.6)).sum())

    # Exact verification of 3/25 peak seroconverters remaining >=100 IU/mL in October 2024 from Figure 3
    w34 = piv[["November 2023", "April 2024", "October 2024"]].dropna(subset=["November 2023", "April 2024"])
    sc34_peak = w34[(w34["April 2024"] / w34["November 2023"] >= 4.0) & (w34["April 2024"] >= 20.0)]
    sc34_with_oct = sc34_peak.dropna(subset=["October 2024"])
    k_peak_rem100 = int((sc34_with_oct["October 2024"] >= 100.0).sum())
    n_peak_rem100 = int(len(sc34_with_oct))
    assert (k_peak_rem100, n_peak_rem100) == (3, 25), f"Expected 3/25, got {k_peak_rem100}/{n_peak_rem100}"

    # Figure 6 pre-infection GMC summary (Infected Yes vs No)
    f6_gmc = f6[["Infected.1", "gmc_PTX_IgG", "ci_low_PTX_IgG", "ci_high_PTX_IgG", "gmc_PTX_IgA", "n"]].dropna(subset=["Infected.1"])
    f6_summary = f6_gmc.to_dict(orient="records")

    # 5. Export Figure 4 exact survey-weighted CIs + exact Wilson/Clopper-Pearson CIs for 3/25, 1/9, and IgA
    fig4_rows = []
    for (surv, age), grp in f4.groupby(["Sampling_round", "Age_group"], sort=False):
        n_grp = int(round(float(grp["Frequency"].sum())))
        k_50_100 = 0
        k_ge100 = 0
        w_ge50_pct = 0.0
        for r in grp.itertuples(index=False):
            cat = str(r.Seroprevalence_cat).strip()
            freq = int(round(float(r.Frequency)))
            sp_w = float(r.Seroprevalence)
            lo_w = float(r.LowerCL)
            hi_w = float(r.UpperCL)
            crude_p, w_lo, w_hi = wilson_ci_pct(freq, n_grp)
            cp_lo, cp_hi = clopper_pearson_ci_pct(freq, n_grp)
            if cat == "50-100":
                k_50_100 = freq
                w_ge50_pct += sp_w
            elif cat == ">=100":
                k_ge100 = freq
                w_ge50_pct += sp_w
            fig4_rows.append({
                "record_group": "Figure4_survey_weighted",
                "survey_or_cohort": str(surv).strip(),
                "age_group": str(age).strip(),
                "category": cat,
                "k_events": freq,
                "n_total": n_grp,
                "weighted_pct": round(sp_w, 4),
                "weighted_ci95_lo_pct": round(lo_w, 4),
                "weighted_ci95_hi_pct": round(hi_w, 4),
                "unweighted_pct": round(crude_p, 4),
                "wilson_ci95_lo_pct": round(w_lo, 4),
                "wilson_ci95_hi_pct": round(w_hi, 4),
                "clopper_pearson_lo_pct": round(cp_lo, 4),
                "clopper_pearson_hi_pct": round(cp_hi, 4),
            })
        # Combined >=50 IU/mL row
        k_ge50 = k_50_100 + k_ge100
        crude_p50, w_lo50, w_hi50 = wilson_ci_pct(k_ge50, n_grp)
        cp_lo50, cp_hi50 = clopper_pearson_ci_pct(k_ge50, n_grp)
        # Obtain exact 0-50 bounds so weighted >=50 CI = [100 - UpperCL(0-50), 100 - LowerCL(0-50)]
        r_lt50 = grp[grp["Seroprevalence_cat"].astype(str).str.strip() == "0-50"].iloc[0]
        w_ge50_lo = max(0.0, 100.0 - float(r_lt50["UpperCL"]))
        w_ge50_hi = min(100.0, 100.0 - float(r_lt50["LowerCL"]))
        fig4_rows.append({
            "record_group": "Figure4_survey_weighted_derived_ge50",
            "survey_or_cohort": str(surv).strip(),
            "age_group": str(age).strip(),
            "category": ">=50",
            "k_events": k_ge50,
            "n_total": n_grp,
            "weighted_pct": round(w_ge50_pct, 4),
            "weighted_ci95_lo_pct": round(w_ge50_lo, 4),
            "weighted_ci95_hi_pct": round(w_ge50_hi, 4),
            "unweighted_pct": round(crude_p50, 4),
            "wilson_ci95_lo_pct": round(w_lo50, 4),
            "wilson_ci95_hi_pct": round(w_hi50, 4),
            "clopper_pearson_lo_pct": round(cp_lo50, 4),
            "clopper_pearson_hi_pct": round(cp_hi50, 4),
        })

    # Exact Wilson & Clopper-Pearson CIs for key small-sample binomial ratios
    binomial_benchmarks = [
        ("SmallSample_PeakDecay", "PIENTER-Corona Apr2024 seroconverters remaining >=100 in Oct2024", "All_seroconverters", ">=100_at_6m", k_peak_rem100, n_peak_rem100),
        ("SmallSample_US_Outbreak", "US asymptomatic outbreak adolescents >=100 IU/mL (Brown et al. 2026)", "Adolescents", ">=100", 1, 9),
        ("SF3_IgA_Confirmation", "PIENTER-Corona SF3 IgG seroconverters (>=4x, Apr24+Oct24) with PTX_IgA >=1.6 at rise", "SF3_IgG_seroconverters", "PTX_IgA>=1.6_at_rise", k_iga_comb, n_iga_comb),
        ("SF3_IgA_Confirmation", "PIENTER-Corona SF3 Apr2024 IgG seroconverters with PTX_IgA >=1.6 at Apr2024", "SF3_Apr24_seroconverters", "PTX_IgA>=1.6_Apr24", k_iga_apr, n_iga_apr),
        ("SF3_IgA_Confirmation", "PIENTER-Corona SF3 Oct2024 IgG seroconverters with PTX_IgA >=1.6 at Oct2024", "SF3_Oct24_seroconverters", "PTX_IgA>=1.6_Oct24", k_iga_oct, n_iga_oct),
        ("SF3_IgA_Confirmation", "PIENTER-Corona SF3 Apr2024 IgG seroconverters retaining PTX_IgA >=1.6 at Oct2024", "SF3_Apr24_seroconverters", "PTX_IgA>=1.6_Oct24", k_iga_apr_persist_oct, n_iga_apr_persist_oct),
        ("SF3_IgA_Confirmation", "PIENTER-Corona SF3 all 36 infected individuals with PTX_IgA >=1.6 at Apr24 or Oct24", "SF3_all_infected", "PTX_IgA>=1.6_any", k_iga_any36, 36),
    ]
    for rgrp, surv_lbl, age_lbl, cat_lbl, k_ev, n_ev in binomial_benchmarks:
        p_pct, w_lo, w_hi = wilson_ci_pct(k_ev, n_ev)
        cp_lo, cp_hi = clopper_pearson_ci_pct(k_ev, n_ev)
        fig4_rows.append({
            "record_group": rgrp,
            "survey_or_cohort": surv_lbl,
            "age_group": age_lbl,
            "category": cat_lbl,
            "k_events": int(k_ev),
            "n_total": int(n_ev),
            "weighted_pct": round(p_pct, 4),
            "weighted_ci95_lo_pct": round(w_lo, 4),
            "weighted_ci95_hi_pct": round(w_hi, 4),
            "unweighted_pct": round(p_pct, 4),
            "wilson_ci95_lo_pct": round(w_lo, 4),
            "wilson_ci95_hi_pct": round(w_hi, 4),
            "clopper_pearson_lo_pct": round(cp_lo, 4),
            "clopper_pearson_hi_pct": round(cp_hi, 4),
        })

    fig4_out_df = pd.DataFrame(fig4_rows)
    fig4_out_df.to_csv(OUT_DIR / "u07c_pienter_fig4_exact_cis.csv", index=False)

    print(
        f"  Done in {time.time() - t0:.1f}s | Disambiguation max abs diff vs SF3 = {max_abs_diff_all} | "
        f"Peak 3/25 = 12.0% (Wilson {wilson_ci_pct(3,25)[1]:.2f}-{wilson_ci_pct(3,25)[2]:.2f}%), "
        f"US 1/9 = 11.1% (Wilson {wilson_ci_pct(1,9)[1]:.2f}-{wilson_ci_pct(1,9)[2]:.2f}%)",
        flush=True,
    )

    # Extract concise highlights for JSON
    def _pick(lb, fold, cut, age):
        s = ppv_df[
            (ppv_df["lookback_window"] == lb)
            & (ppv_df["fold_criterion"] == fold)
            & (ppv_df["cutoff_iu_ml"] == cut)
            & (ppv_df["age_stratum"] == age)
        ]
        return s[[
            "wave", "n_seropos", "k_recent_seroconv", "emp_ppv_pct",
            "emp_ppv_wilson_lo_pct", "emp_ppv_wilson_hi_pct", "fisher_p_vs_ref",
            "model_r1_ppv_inf_only_pct", "model_r1_ppv_total_seroconv_pct",
        ]].to_dict(orient="records")

    return {
        "disambiguation_verification": {
            "n_unique_individuals": int(len(piv)),
            "wave_counts": {w: int(piv[w].notna().sum()) for w in waves},
            "sf3_merged_rows": int(len(m_sf)),
            "max_abs_diff_all_sf3_rows": max_abs_diff_all,
            "max_abs_diff_april2024_sf3": max_abs_diff_apr24,
        },
        "empirical_ppv_highlights": {
            "6m_ge4x_ge50_All": _pick("6m_prev_wave", ">=4x", 50, "All_2_87y"),
            "6m_ge3x_ge50_All": _pick("6m_prev_wave", ">=3x", 50, "All_2_87y"),
            "6m_ge4x_ge50_Excl2_5y": _pick("6m_prev_wave", ">=4x", 50, "Excl_2_5y_ge6y"),
            "6m_ge4x_ge100_All": _pick("6m_prev_wave", ">=4x", 100, "All_2_87y"),
            "6m_ge4x_ge100_Excl2_5y": _pick("6m_prev_wave", ">=4x", 100, "Excl_2_5y_ge6y"),
            "12m_ge4x_ge50_All": _pick("12m_two_waves", ">=4x", 50, "All_2_87y"),
            "12m_ge4x_ge100_All": _pick("12m_two_waves", ">=4x", 100, "All_2_87y"),
            "12m_ge4x_ge100_Children_lt19y": _pick("12m_two_waves", ">=4x", 100, "Children_lt19y"),
            "12m_ge4x_ge100_Adults_ge19y": _pick("12m_two_waves", ">=4x", 100, "Adults_ge19y"),
        },
        "sf3_iga_confirmation": {
            "igg_seroconv_ge4x_at_rise_iga_ge1p6": {
                "k": k_iga_comb, "n": n_iga_comb,
                "pct": round(wilson_ci_pct(k_iga_comb, n_iga_comb)[0], 2),
                "wilson_ci95_pct": [round(wilson_ci_pct(k_iga_comb, n_iga_comb)[1], 2), round(wilson_ci_pct(k_iga_comb, n_iga_comb)[2], 2)],
            },
            "apr24_seroconv_iga_ge1p6_at_apr24": {"k": k_iga_apr, "n": n_iga_apr, "pct": round(100.0 * k_iga_apr / n_iga_apr, 2)},
            "apr24_seroconv_iga_ge1p6_at_oct24": {"k": k_iga_apr_persist_oct, "n": n_iga_apr_persist_oct, "pct": round(100.0 * k_iga_apr_persist_oct / n_iga_apr_persist_oct, 2)},
            "oct24_seroconv_iga_ge1p6_at_oct24": {"k": k_iga_oct, "n": n_iga_oct, "pct": round(100.0 * k_iga_oct / n_iga_oct, 2)},
            "all_36_sf3_infected_any_iga_ge1p6": {"k": k_iga_any36, "n": 36, "pct": round(100.0 * k_iga_any36 / 36.0, 2)},
        },
        "small_sample_exact_cis": {
            "pienter_peak_rem_ge100_3_of_25": {
                "k": 3, "n": 25, "pct": 12.0,
                "wilson_ci95_pct": [round(wilson_ci_pct(3, 25)[1], 2), round(wilson_ci_pct(3, 25)[2], 2)],
                "clopper_pearson_ci95_pct": [round(clopper_pearson_ci_pct(3, 25)[0], 2), round(clopper_pearson_ci_pct(3, 25)[1], 2)],
            },
            "us_adolescents_1_of_9": {
                "k": 1, "n": 9, "pct": 11.11,
                "wilson_ci95_pct": [round(wilson_ci_pct(1, 9)[1], 2), round(wilson_ci_pct(1, 9)[2], 2)],
                "clopper_pearson_ci95_pct": [round(clopper_pearson_ci_pct(1, 9)[0], 2), round(clopper_pearson_ci_pct(1, 9)[1], 2)],
            },
        },
        "figure6_gmc_summary": f6_summary,
    }


# =============================================================================
# ANALYSIS 3: PCR-Volume-Constrained Simultaneous 3-Stream Surge Attribution
# =============================================================================
def fit_age_structured_reporting_constrained(
    sim: Dict[str, np.ndarray],
    targets: Dict[str, object],
    *,
    pcr_fold_cap: Optional[float],
    cap_scope: str = "all_non_infant_ages",
    precomputed_nb_agg: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Exact counterpart of `core.fit_age_structured_reporting_mle(allow_school_pcr_shift=True)`
    with a hard empirical upper bound on the 2024/2021 capture fold-increase:
        rho_a(2024) / rho_a(2021) = [rho_agg(2024.5) / rho_agg(2021.5)] * exp(delta_a) <= pcr_fold_cap
    for a in {2..7} (cap_scope='all_non_infant_ages') or a == 3 (cap_scope='school_5_9y_only')."""
    cal = sim["cal_yr"]
    sym_d = sim["sym_rate"] * sim["pop"]
    obs_8 = np.asarray(targets["obs_age8_cases_2010_2025"], dtype=np.float64)
    yrs_16 = np.asarray(targets["age_years_2010_2025"], dtype=np.int64)

    sym_yr_8 = np.zeros((16, 8), dtype=np.float64)
    for iy, yr in enumerate(yrs_16):
        mask = (cal >= float(yr)) & (cal < float(yr + 1))
        sym_yr_8[iy] = np.maximum(sym_d[mask].sum(axis=0), 1e-3)

    if precomputed_nb_agg is not None:
        nb_agg = precomputed_nb_agg
    else:
        month_slices = core.compute_month_slices(cal, targets)
        nb_agg = core.fit_nb2_monotone_rho_mle(
            sym_d.sum(axis=1), month_slices, targets["mo_cases"], targets["mo_cal"]
        )

    rho_yr_base = core.eval_monotone_rho(yrs_16.astype(np.float64) + 0.5, nb_agg["rho_coefs"])
    b_pcr = core._smooth_step(yrs_16.astype(np.float64) + 0.5, 2021.5, 2024.3)
    base_fold_24_21 = float(rho_yr_base[14] / max(rho_yr_base[11], 1e-12))

    ln_base = np.log(sym_yr_8 * rho_yr_base[:, None])
    y_mat = np.maximum(obs_8, 0.0)
    gammaln_y1 = special.gammaln(y_mat + 1.0)

    # Construct exact upper bounds on delta[2..7]
    delta_bounds = [(-2.0, 5.0)] * 6
    if pcr_fold_cap is not None:
        max_delta = float(math.log(float(pcr_fold_cap) / max(base_fold_24_21, 1e-12)))
        max_delta_clipped = max(-2.0, min(5.0, max_delta))
        if cap_scope == "all_non_infant_ages":
            delta_bounds = [(-2.0, max_delta_clipped)] * 6
        elif cap_scope == "school_5_9y_only":
            # index 1 in delta[2..7] corresponds to a == 3 (5-9y)
            delta_bounds[1] = (-2.0, max_delta_clipped)
        else:
            raise ValueError(f"Unknown cap_scope: {cap_scope}")

    x0 = np.zeros(15, dtype=np.float64)
    x0[:8] = np.clip(
        np.log(np.maximum(y_mat[:8].mean(axis=0), 1.0) / np.maximum(np.exp(ln_base[:8]).mean(axis=0), 1.0)),
        -5.9, 3.9,
    )
    for j in range(6):
        lo_d, hi_d = delta_bounds[j]
        x0[8 + j] = min(max(0.0, lo_d), hi_d)
    x0[14] = math.log(8.0)
    bounds = [(-6.0, 4.0)] * 8 + delta_bounds + [(math.log(0.5), math.log(200.0))]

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

    res = optimize.minimize(
        neg_ll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400, "ftol": 1e-10}
    )
    alpha_hat = res.x[:8]
    delta_hat = np.zeros(8, dtype=np.float64)
    delta_hat[2:] = res.x[8:14]
    kp_hat = float(math.exp(res.x[14]))

    rho_ya = np.clip(
        rho_yr_base[:, None] * np.exp(alpha_hat[None, :] + b_pcr[:, None] * delta_hat[None, :]),
        1e-7,
        0.99,
    )
    pred_8 = sym_yr_8 * rho_ya
    ll_age = -float(res.fun)

    dln_sym_21_24 = np.log(sym_yr_8[14] / sym_yr_8[11])
    dln_rho_21_24 = np.log(rho_ya[14] / rho_ya[11])
    dln_tot_21_24 = dln_sym_21_24 + dln_rho_21_24
    dln_sym_tot = float(math.log(sym_yr_8[14].sum() / sym_yr_8[11].sum()))
    dln_pred_tot = float(math.log(pred_8[14].sum() / pred_8[11].sum()))
    f_epi_tot = dln_sym_tot / max(dln_pred_tot, 1e-9)

    return {
        "ll_age_nb2": ll_age,
        "kappa_age_nb": kp_hat,
        "alpha_age": alpha_hat,
        "delta_pcr_post2021": delta_hat,
        "rho_year_age": rho_ya,
        "sym_year_age": sym_yr_8,
        "pred_year_age": pred_8,
        "obs_year_age": y_mat,
        "base_fold_24_21": base_fold_24_21,
        "f_epi_total_2021_2024": f_epi_tot,
        "f_det_total_2021_2024": 1.0 - f_epi_tot,
        "f_epi_by_age_2021_2024": dln_sym_21_24 / np.where(np.abs(dln_tot_21_24) > 1e-6, dln_tot_21_24, 1.0),
    }


def _optimize_pcr_constrained_worker(
    args: Tuple[str, float, float, Optional[float], str, str, float, float, float, str, Optional[Tuple[float, float, float, float, float]]]
) -> Dict[str, object]:
    (
        reg_id, dur_mult, trans_mult, pcr_fold_cap, cap_anchor_label, cap_scope,
        dr_yr, eta_b, psi_b, kernel_name, warm_params,
    ) = args
    k_dict = _W_KERNELS[kernel_name]
    cohort_grid = _W_TARGETS["cohort_grid"]
    sero_recs = _W_TARGETS["sero_records"]
    min_beta0 = u02.MRBP_MIN_R0_PRE2022 / float(_W_DEMO["r0_per_beta"])

    def neg_ll_3stream(th: np.ndarray) -> float:
        b, pre_s, r20, r21, r23 = u02.unpack_mrbp_5d(th, min_beta0=min_beta0)
        s = core.run_sveiars_model(
            b, pre_s, r20, r21, r23, _W_DEMO,
            dr_yr=dr_yr, eta_b=eta_b,
            mrbp_dur_mult=dur_mult, mrbp_trans_mult=trans_mult, dt_days=1.0,
        )
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        nbf = core.fit_nb2_monotone_rho_mle(
            sym_d, _W_MS1, _W_TARGETS["mo_cases"], _W_TARGETS["mo_cal"], fixed_kappa=None
        )
        ka, na, pa, _ = core.evaluate_serology_predictions(s, psi_b, k_dict, sero_recs, cohort_grid)
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        age_fit = fit_age_structured_reporting_constrained(
            s, _W_TARGETS, pcr_fold_cap=pcr_fold_cap, cap_scope=cap_scope, precomputed_nb_agg=nbf
        )
        return -float(nbf["ll_nb2"] + ll_bb + age_fit["ll_age_nb2"])

    seeds = []
    for b0 in (min_beta0, max(min_beta0, 0.065), 0.080, 0.095):
        for z21 in (-0.7, 0.2, 1.0):
            seeds.append(np.array([math.log(b0), 0.35, -0.10, z21, 1.3], dtype=np.float64))
    if warm_params is not None:
        wb, wpre, wr20, wr21, wr23 = warm_params
        def _isig(val, lo, sp):
            u = min(max((val - lo) / sp, 1e-4), 1.0 - 1e-4)
            return math.log(u / (1.0 - u))
        seeds.append(np.array([
            math.log(max(wb, min_beta0)),
            _isig(wpre, 0.78, 0.22),
            _isig(wr20, 0.28, 0.36),
            _isig(wr21, 0.01, 0.54),
            _isig(wr23, 0.18, 0.60),
        ], dtype=np.float64))

    scored = sorted([(neg_ll_3stream(x0), x0) for x0 in seeds], key=lambda z: z[0])
    best_x = scored[0][1].copy()
    best_val = scored[0][0]
    for rank_i in range(2):
        x_start = scored[rank_i][1].copy()
        init_simplex = np.tile(x_start, (6, 1))
        for j, stp in enumerate([0.07, 0.35, 0.35, 0.40, 0.40]):
            init_simplex[j + 1, j] += stp
        n_it = 95 if rank_i == 0 else 65
        res = optimize.minimize(
            neg_ll_3stream, x_start, method="Nelder-Mead",
            options={"initial_simplex": init_simplex, "maxiter": n_it, "xatol": 2.0e-3, "fatol": 2.0e-2},
        )
        if res.fun < best_val:
            best_val = float(res.fun)
            best_x = res.x.copy()

    b, pre_s, r20, r21, r23 = u02.unpack_mrbp_5d(best_x, min_beta0=min_beta0)
    sim_1 = core.run_sveiars_model(
        b, pre_s, r20, r21, r23, _W_DEMO,
        dr_yr=dr_yr, eta_b=eta_b,
        mrbp_dur_mult=dur_mult, mrbp_trans_mult=trans_mult, dt_days=1.0,
    )
    sym_d1 = (sim_1["sym_rate"] * sim_1["pop"]).sum(axis=1)
    nbf1 = core.fit_nb2_monotone_rho_mle(
        sym_d1, _W_MS1, _W_TARGETS["mo_cases"], _W_TARGETS["mo_cal"], fixed_kappa=None
    )
    ka, na, pa, chi2 = core.evaluate_serology_predictions(sim_1, psi_b, k_dict, sero_recs, cohort_grid)
    ll_bb1, m_bb1, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
    age_fit = fit_age_structured_reporting_constrained(
        sim_1, _W_TARGETS, pcr_fold_cap=pcr_fold_cap, cap_scope=cap_scope, precomputed_nb_agg=nbf1
    )

    cal = sim_1["cal_yr"]
    mk21 = (cal >= 2021.0) & (cal < 2022.0)
    mk24 = (cal >= 2024.0) & (cal < 2025.0)
    mk25 = (cal >= 2025.0) & (cal < 2026.0)
    inf21_m = float((sim_1["inf_rate"][mk21] * sim_1["pop"][mk21]).sum() / 1e6)
    inf24_m = float((sim_1["inf_rate"][mk24] * sim_1["pop"][mk24]).sum() / 1e6)
    inf25_m = float((sim_1["inf_rate"][mk25] * sim_1["pop"][mk25]).sum() / 1e6)

    rho_ya = age_fit["rho_year_age"]
    sym_ya = age_fit["sym_year_age"]
    pred_ya = age_fit["pred_year_age"]
    obs_ya = age_fit["obs_year_age"]

    fold_by_age = rho_ya[14] / np.maximum(rho_ya[11], 1e-12)
    fold_5_9 = float(fold_by_age[3])
    fold_max_noninf = float(fold_by_age[2:].max())
    if pcr_fold_cap is not None:
        assert fold_5_9 <= pcr_fold_cap + 1e-4, f"5-9y cap violated: {fold_5_9} > {pcr_fold_cap}"
        if cap_scope == "all_non_infant_ages":
            assert fold_max_noninf <= pcr_fold_cap + 1e-4, f"Non-infant cap violated: {fold_max_noninf} > {pcr_fold_cap}"

    r0_pre = b * float(_W_DEMO["r0_per_beta"])
    ll_tot3 = float(nbf1["ll_nb2"] + ll_bb1 + age_fit["ll_age_nb2"])
    k_params = 27
    aic_tot3 = 2.0 * k_params - 2.0 * ll_tot3

    f_epi_tot = float(age_fit["f_epi_total_2021_2024"] * 100.0)
    f_det_tot = float(age_fit["f_det_total_2021_2024"] * 100.0)
    f_epi_5_9 = float(age_fit["f_epi_by_age_2021_2024"][3] * 100.0)
    f_det_5_9 = 100.0 - f_epi_5_9

    return {
        "regime_id": reg_id,
        "cap_scope": cap_scope,
        "pcr_fold_cap": -1.0 if pcr_fold_cap is None else float(pcr_fold_cap),
        "cap_anchor_label": cap_anchor_label,
        "mrbp_dur_mult": dur_mult,
        "mrbp_trans_mult": trans_mult,
        "beta0": round(b, 6),
        "pre_scale": round(pre_s, 5),
        "r20": round(r20, 5),
        "r21": round(r21, 5),
        "r23": round(r23, 5),
        "R0_pre2022": round(r0_pre, 3),
        "R0_eff_mrbp_2024": round(r0_pre * (0.72 * dur_mult * trans_mult + 0.28 * trans_mult), 3),
        "ll_monthly_nb2": round(float(nbf1["ll_nb2"]), 4),
        "ll_serology_bb": round(float(ll_bb1), 4),
        "ll_age_matrix_nb2": round(float(age_fit["ll_age_nb2"]), 4),
        "ll_total_3stream": round(ll_tot3, 4),
        "k_params_3stream": k_params,
        "aic_total_3stream": round(aic_tot3, 4),
        "m_bb": round(float(m_bb1), 3),
        "chi2_sero": round(float(chi2), 2),
        "inf_2021_millions": round(inf21_m, 3),
        "inf_2024_millions": round(inf24_m, 3),
        "inf_2025_millions": round(inf25_m, 3),
        "pred_5_9y_share_2024_pct": round(float(pred_ya[14, 3] / max(pred_ya[14].sum(), 1.0) * 100.0), 2),
        "obs_5_9y_share_2024_pct": round(float(obs_ya[14, 3] / max(obs_ya[14].sum(), 1.0) * 100.0), 2),
        "rho_agg_fold_2024_over_2021": round(float(age_fit["base_fold_24_21"]), 3),
        "rho_5_9y_2021_pct": round(float(rho_ya[11, 3] * 100.0), 4),
        "rho_5_9y_2024_pct": round(float(rho_ya[14, 3] * 100.0), 4),
        "achieved_pcr_fold_5_9y": round(fold_5_9, 3),
        "achieved_pcr_fold_max_noninfant": round(fold_max_noninf, 3),
        "sym_epi_fold_5_9y": round(float(sym_ya[14, 3] / max(sym_ya[11, 3], 1.0)), 3),
        "f_epi_tot_pct": round(f_epi_tot, 2),
        "f_det_tot_pct": round(f_det_tot, 2),
        "f_epi_5_9y_pct": round(f_epi_5_9, 2),
        "f_det_5_9y_pct": round(f_det_5_9, 2),
        "pred_5_9y_collapse_2025_pct": round(float((pred_ya[15, 3] / max(pred_ya[14, 3], 1.0) - 1.0) * 100.0), 2),
        "obs_5_9y_collapse_2025_pct": round(float((obs_ya[15, 3] / max(obs_ya[14, 3], 1.0) - 1.0) * 100.0), 2),
        "_sym_year_age": sym_ya.tolist(),
        "_rho_year_age": rho_ya.tolist(),
        "_pred_year_age": pred_ya.tolist(),
        "_obs_year_age": obs_ya.tolist(),
        "_rho_coefs_mo": list(nbf1["rho_coefs"]),
        "_pred_mo": nbf1["pred_mo"].tolist(),
        "_sym_mo": nbf1["sym_mo"].tolist(),
    }


def run_analysis_3_pcr_volume_constrained(
    top1_row: Dict[str, object],
    *,
    n_workers: int = 12,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
    print("\n=== [Analysis 3] PCR-Volume-Constrained Simultaneous 3-Stream Surge Attribution ===", flush=True)
    t0 = time.time()
    dr_yr = float(top1_row["dr_yr"])
    eta_b = float(top1_row["eta"])
    psi_b = float(top1_row["psi_boost"])
    kernel_name = str(top1_row["kernel"])

    # Warm seeds from u02_mrbp_surge_sensitivity.csv where available
    u02_mrbp = pd.read_csv(OUT_DIR / "u02_mrbp_surge_sensitivity.csv").set_index("regime_id")
    regimes = [
        ("M1_SingleStrain_SchoolPCRShift", 1.00, 1.00),
        ("M2_ModerateMRBP_SchoolPCRShift", 1.25, 1.08),
        ("M3_StrongMRBP_SchoolPCRShift", 1.40, 1.18),
    ]
    cap_specs_primary = [
        (4.9, "Jinan_tNGS_4.9x"),
        (5.0, "Sensitivity_5.0x"),
        (8.0, "Sensitivity_8.0x"),
        (11.5, "Beijing_Childrens_PCR_11.5x"),
        (15.0, "Sensitivity_15.0x"),
        (None, "Unconstrained_MLE"),
    ]
    cap_specs_59only = [
        (4.9, "Jinan_tNGS_4.9x"),
        (11.5, "Beijing_Childrens_PCR_11.5x"),
    ]

    tasks = []
    for reg_id, dur_m, tr_m in regimes:
        warm = None
        if reg_id in u02_mrbp.index:
            r_u2 = u02_mrbp.loc[reg_id]
            warm = (float(r_u2["beta0"]), 0.90, 0.45, float(r_u2["r21"]), float(r_u2["r23"]))
        for cap_val, cap_lbl in cap_specs_primary:
            tasks.append((reg_id, dur_m, tr_m, cap_val, cap_lbl, "all_non_infant_ages", dr_yr, eta_b, psi_b, kernel_name, warm))
        for cap_val, cap_lbl in cap_specs_59only:
            tasks.append((reg_id, dur_m, tr_m, cap_val, cap_lbl, "school_5_9y_only", dr_yr, eta_b, psi_b, kernel_name, warm))

    nw = min(n_workers, len(tasks))
    print(f"  Optimizing {len(tasks)} constrained/unconstrained 3-stream MRBP models on {nw} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=nw, initializer=_init_u07c_worker) as ex:
        raw_out = list(ex.map(_optimize_pcr_constrained_worker, tasks))

    # Separate unconstrained fits (for Analysis 4 reuse!) and compute exact delta AIC / delta LL
    unconstrained_map: Dict[str, Dict[str, object]] = {}
    for row in raw_out:
        if row["cap_anchor_label"] == "Unconstrained_MLE":
            unconstrained_map[row["regime_id"]] = row

    best_aic_unconst = min(r["aic_total_3stream"] for r in unconstrained_map.values())
    clean_rows = []
    for row in raw_out:
        u_ref = unconstrained_map[row["regime_id"]]
        clean_r = {k: v for k, v in row.items() if not k.startswith("_")}
        clean_r["delta_aic_vs_best_unconstrained"] = round(float(row["aic_total_3stream"] - best_aic_unconst), 2)
        clean_r["delta_aic_vs_same_regime_unconstrained"] = round(float(row["aic_total_3stream"] - u_ref["aic_total_3stream"]), 2)
        clean_r["delta_ll_vs_same_regime_unconstrained"] = round(float(row["ll_total_3stream"] - u_ref["ll_total_3stream"]), 3)
        clean_rows.append(clean_r)

    pcr_df = pd.DataFrame(clean_rows)
    pcr_df.to_csv(OUT_DIR / "u07c_pcr_volume_constrained_mrbp.csv", index=False)

    print(f"  Done in {time.time() - t0:.1f}s | Best unconstrained AIC={best_aic_unconst:.2f}", flush=True)
    for _, rr in pcr_df[(pcr_df["cap_scope"] == "all_non_infant_ages") & (pcr_df["regime_id"] == "M2_ModerateMRBP_SchoolPCRShift")].iterrows():
        print(
            f"    M2 [{rr['cap_anchor_label']:27s}] fold5-9={rr['achieved_pcr_fold_5_9y']:5.2f}x | "
            f"ll={rr['ll_total_3stream']:8.2f} dAIC={rr['delta_aic_vs_best_unconstrained']:+6.2f} | "
            f"5-9y share={rr['pred_5_9y_share_2024_pct']:5.2f}% | inf24={rr['inf_2024_millions']:5.2f}M | "
            f"f_epi_tot={rr['f_epi_tot_pct']:5.2f}% f_epi_5-9={rr['f_epi_5_9y_pct']:5.2f}%",
            flush=True,
        )

    return pcr_df, unconstrained_map


# =============================================================================
# ANALYSIS 4: 2025 Testing-Fatigue / Non-Constant Post-May-2024 Counterfactuals
# =============================================================================
def run_analysis_4_testing_fatigue_2025(
    demo: Dict[str, object],
    targets: Dict[str, object],
    top1_row: Dict[str, object],
    unconstrained_mrbp_map: Dict[str, Dict[str, object]],
) -> Dict[str, object]:
    print("\n=== [Analysis 4] 2025 Testing-Fatigue & Inverse No-Exhaustion Counterfactuals ===", flush=True)
    t0 = time.time()

    # Observed benchmarks
    obs_annual = targets["obs_annual_totals"]
    obs_cn_2024_final = float(obs_annual[2024])  # 476,690
    obs_cn_2025_final = float(obs_annual[2025])  # 33,364
    obs_cn_decline_final_pct = (obs_cn_2025_final / obs_cn_2024_final - 1.0) * 100.0  # -93.00%

    mo_yr = targets["mo_yr"]
    mo_cases = np.asarray(targets["mo_cases"], dtype=np.float64)
    obs_cn_2024_mo = float(mo_cases[mo_yr == 2024].sum())  # 494,321
    obs_cn_2025_mo = float(mo_cases[mo_yr == 2025].sum())  # 35,679
    obs_cn_decline_mo_pct = (obs_cn_2025_mo / obs_cn_2024_mo - 1.0) * 100.0  # -92.78%

    obs_age8 = targets["obs_age8_cases_2010_2025"]
    obs_cn_5_9_2024 = float(obs_age8[14, 3])  # 266,016
    obs_cn_5_9_2025 = float(obs_age8[15, 3])  # 13,518
    obs_cn_5_9_decline_pct = (obs_cn_5_9_2025 / obs_cn_5_9_2024 - 1.0) * 100.0  # -94.92%

    who_df = pd.read_csv(TABLES / "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv")
    nld_who = who_df[who_df["iso3"] == "NLD"].iloc[0]
    obs_nld_2024 = float(nld_who["cases_2024"])  # 18,180
    obs_nld_2025 = float(nld_who["cases_2025"])  # 333
    obs_nld_decline_pct = (obs_nld_2025 / obs_nld_2024 - 1.0) * 100.0  # -98.17%

    # Japan 2025 -> 2026 W1-48 collapse (from u05 / JIHS IDWR 2026 W48)
    obs_jpn_2025_nesid = 89387.0
    obs_jpn_2026_w48 = 5206.0
    obs_jpn_decline_pct = (obs_jpn_2026_w48 / obs_jpn_2025_nesid - 1.0) * 100.0  # -94.18%

    # Run Rank-1 2-stream MLE simulation & monthly NB2 fit
    sim_r1 = core.run_sveiars_model(
        float(top1_row["beta0"]), float(top1_row["pre_scale"]),
        float(top1_row["r20"]), float(top1_row["r21"]), float(top1_row["r23"]),
        demo, dr_yr=float(top1_row["dr_yr"]), eta_b=float(top1_row["eta"]), dt_days=1.0,
    )
    ms1 = core.compute_month_slices(sim_r1["cal_yr"], targets)
    sym_d_r1 = (sim_r1["sym_rate"] * sim_r1["pop"]).sum(axis=1)
    nb_r1 = core.fit_nb2_monotone_rho_mle(sym_d_r1, ms1, targets["mo_cases"], targets["mo_cal"], fixed_kappa=None)

    rows = []
    fatigue_deltas = [-50.0, -25.0, 0.0, 25.0]

    # Helper to append forward counterfactual rows for a monthly NB2 stream
    def _add_monthly_cf(model_id: str, stream_lbl: str, pred_mo: np.ndarray, sym_mo: np.ndarray, obs_ref_decline: float):
        mk24 = mo_yr == 2024
        mk25 = mo_yr == 2025
        p24 = float(pred_mo[mk24].sum())
        p25_base = float(pred_mo[mk25].sum())
        s24 = float(sym_mo[mk24].sum())
        s25 = float(sym_mo[mk25].sum())
        rho24_eff = p24 / max(s24, 1.0) * 100.0
        rho25_base = p25_base / max(s25, 1.0) * 100.0
        true_epi_drop = (s25 / max(s24, 1.0) - 1.0) * 100.0

        for df_pct in fatigue_deltas:
            mult = 1.0 + df_pct / 100.0
            p25_cf = p25_base * mult
            pred_drop = (p25_cf / max(p24, 1.0) - 1.0) * 100.0
            rows.append({
                "analysis_type": "forward_with_susceptible_exhaustion",
                "model_id": model_id,
                "target_stream": stream_lbl,
                "reporting_change_2025_vs_may2024_pct": df_pct,
                "reporting_mult_2025": mult,
                "pred_cases_2024": round(p24, 1),
                "pred_cases_2025": round(p25_cf, 1),
                "pred_collapse_2025_vs_2024_pct": round(pred_drop, 2),
                "obs_collapse_benchmark_pct": round(obs_ref_decline, 2),
                "gap_pred_minus_obs_pp": round(pred_drop - obs_ref_decline, 2),
                "sym_true_2024": round(s24, 1),
                "sym_true_2025": round(s25, 1),
                "true_epi_sym_collapse_pct": round(true_epi_drop, 2),
                "rho_2024_effective_pct": round(rho24_eff, 4),
                "rho_2025_effective_pct": round(rho25_base * mult, 4),
                "required_rho_drop_no_exhaustion_pct": round(obs_ref_decline, 2),
                "required_rho_fold_drop_no_exhaustion": round(1.0 / max(1.0 + obs_ref_decline / 100.0, 1e-6), 2),
            })

        # No-susceptible-exhaustion forward counterfactual (holding sym_2025 == sym_2024, keeping May-2024 plateau vs 2024 mean)
        for df_pct in fatigue_deltas:
            mult = 1.0 + df_pct / 100.0
            # Pure reporting change relative to 2024 constant epidemiological incidence
            p25_noex = p24 * mult
            pred_drop_noex = (mult - 1.0) * 100.0
            rows.append({
                "analysis_type": "forward_no_susceptible_exhaustion",
                "model_id": model_id,
                "target_stream": stream_lbl,
                "reporting_change_2025_vs_may2024_pct": df_pct,
                "reporting_mult_2025": mult,
                "pred_cases_2024": round(p24, 1),
                "pred_cases_2025": round(p25_noex, 1),
                "pred_collapse_2025_vs_2024_pct": round(pred_drop_noex, 2),
                "obs_collapse_benchmark_pct": round(obs_ref_decline, 2),
                "gap_pred_minus_obs_pp": round(pred_drop_noex - obs_ref_decline, 2),
                "sym_true_2024": round(s24, 1),
                "sym_true_2025": round(s24, 1),
                "true_epi_sym_collapse_pct": 0.0,
                "rho_2024_effective_pct": round(rho24_eff, 4),
                "rho_2025_effective_pct": round(rho24_eff * mult, 4),
                "required_rho_drop_no_exhaustion_pct": round(obs_ref_decline, 2),
                "required_rho_fold_drop_no_exhaustion": round(1.0 / max(1.0 + obs_ref_decline / 100.0, 1e-6), 2),
            })

    # Rank-1 2-stream MLE (monthly total)
    _add_monthly_cf("Rank1_2Stream_MLE", "China_all_ages_monthly_NB2", nb_r1["pred_mo"], nb_r1["sym_mo"], obs_cn_decline_final_pct)

    # M1, M2, M3 (both monthly all-age AND age-matrix 5–9y!)
    for reg_id in ("M1_SingleStrain_SchoolPCRShift", "M2_ModerateMRBP_SchoolPCRShift", "M3_StrongMRBP_SchoolPCRShift"):
        rec = unconstrained_mrbp_map[reg_id]
        _add_monthly_cf(
            reg_id, "China_all_ages_monthly_NB2",
            np.asarray(rec["_pred_mo"], dtype=np.float64),
            np.asarray(rec["_sym_mo"], dtype=np.float64),
            obs_cn_decline_final_pct,
        )
        # Age-matrix 5-9y
        sym_ya = np.asarray(rec["_sym_year_age"], dtype=np.float64)
        pred_ya = np.asarray(rec["_pred_year_age"], dtype=np.float64)
        rho_ya = np.asarray(rec["_rho_year_age"], dtype=np.float64)
        p24_59, p25_59 = float(pred_ya[14, 3]), float(pred_ya[15, 3])
        s24_59, s25_59 = float(sym_ya[14, 3]), float(sym_ya[15, 3])
        r24_59, r25_59 = float(rho_ya[14, 3] * 100.0), float(rho_ya[15, 3] * 100.0)
        true_epi_59 = (s25_59 / max(s24_59, 1.0) - 1.0) * 100.0
        for df_pct in fatigue_deltas:
            mult = 1.0 + df_pct / 100.0
            p25_cf = p25_59 * mult
            pred_drop = (p25_cf / max(p24_59, 1.0) - 1.0) * 100.0
            rows.append({
                "analysis_type": "forward_with_susceptible_exhaustion",
                "model_id": reg_id,
                "target_stream": "China_5_9y_age_matrix_NB2",
                "reporting_change_2025_vs_may2024_pct": df_pct,
                "reporting_mult_2025": mult,
                "pred_cases_2024": round(p24_59, 1),
                "pred_cases_2025": round(p25_cf, 1),
                "pred_collapse_2025_vs_2024_pct": round(pred_drop, 2),
                "obs_collapse_benchmark_pct": round(obs_cn_5_9_decline_pct, 2),
                "gap_pred_minus_obs_pp": round(pred_drop - obs_cn_5_9_decline_pct, 2),
                "sym_true_2024": round(s24_59, 1),
                "sym_true_2025": round(s25_59, 1),
                "true_epi_sym_collapse_pct": round(true_epi_59, 2),
                "rho_2024_effective_pct": round(r24_59, 4),
                "rho_2025_effective_pct": round(r25_59 * mult, 4),
                "required_rho_drop_no_exhaustion_pct": round(obs_cn_5_9_decline_pct, 2),
                "required_rho_fold_drop_no_exhaustion": round(1.0 / max(1.0 + obs_cn_5_9_decline_pct / 100.0, 1e-6), 2),
            })

    # Inverse counterfactual table across China, Netherlands, and Japan (WITHOUT susceptible exhaustion)
    inverse_benchmarks = [
        ("Inverse_China_Finalized_CaliberA", "China_all_ages_2024_to_2025", obs_cn_2024_final, obs_cn_2025_final, obs_cn_decline_final_pct),
        ("Inverse_China_Monthly_Public", "China_all_ages_monthly_2024_to_2025", obs_cn_2024_mo, obs_cn_2025_mo, obs_cn_decline_mo_pct),
        ("Inverse_China_5_9y", "China_5_9y_2024_to_2025", obs_cn_5_9_2024, obs_cn_5_9_2025, obs_cn_5_9_decline_pct),
        ("Inverse_Netherlands_WHO_JRF", "Netherlands_all_ages_2024_to_2025", obs_nld_2024, obs_nld_2025, obs_nld_decline_pct),
        ("Inverse_Japan_NESID_IDWR", "Japan_all_ages_2025_to_2026W48", obs_jpn_2025_nesid, obs_jpn_2026_w48, obs_jpn_decline_pct),
    ]
    for inv_id, inv_stream, c_peak, c_post, obs_drop in inverse_benchmarks:
        req_mult = c_post / c_peak
        req_fold = c_peak / c_post
        rows.append({
            "analysis_type": "inverse_required_reporting_drop_no_exhaustion",
            "model_id": inv_id,
            "target_stream": inv_stream,
            "reporting_change_2025_vs_may2024_pct": round(obs_drop, 2),
            "reporting_mult_2025": round(req_mult, 5),
            "pred_cases_2024": round(c_peak, 1),
            "pred_cases_2025": round(c_post, 1),
            "pred_collapse_2025_vs_2024_pct": round(obs_drop, 2),
            "obs_collapse_benchmark_pct": round(obs_drop, 2),
            "gap_pred_minus_obs_pp": 0.0,
            "sym_true_2024": round(c_peak, 1),
            "sym_true_2025": round(c_peak, 1),
            "true_epi_sym_collapse_pct": 0.0,
            "rho_2024_effective_pct": 100.0,
            "rho_2025_effective_pct": round(100.0 * req_mult, 4),
            "required_rho_drop_no_exhaustion_pct": round(obs_drop, 2),
            "required_rho_fold_drop_no_exhaustion": round(req_fold, 2),
        })

    cf_df = pd.DataFrame(rows)
    cf_df.to_csv(OUT_DIR / "u07c_testing_fatigue_2025_counterfactual.csv", index=False)

    r1_fwd = cf_df[(cf_df["model_id"] == "Rank1_2Stream_MLE") & (cf_df["analysis_type"] == "forward_with_susceptible_exhaustion")]
    r1_noex = cf_df[(cf_df["model_id"] == "Rank1_2Stream_MLE") & (cf_df["analysis_type"] == "forward_no_susceptible_exhaustion")]
    print(f"  Done in {time.time() - t0:.1f}s | Rank-1 2025 collapse across {{-50,-25,0,+25}}% fatigue:", flush=True)
    for _, r in r1_fwd.iterrows():
        print(
            f"    fatigue={r['reporting_change_2025_vs_may2024_pct']:+5.0f}% -> pred_2025={r['pred_cases_2025']:8.0f}, "
            f"collapse={r['pred_collapse_2025_vs_2024_pct']:6.2f}% (obs {obs_cn_decline_final_pct:.2f}%)",
            flush=True,
        )

    return {
        "observed_collapses": {
            "china_finalized_caliber_a_pct": round(obs_cn_decline_final_pct, 2),
            "china_monthly_public_pct": round(obs_cn_decline_mo_pct, 2),
            "china_5_9y_pct": round(obs_cn_5_9_decline_pct, 2),
            "netherlands_who_jrf_pct": round(obs_nld_decline_pct, 2),
            "japan_nesid_idwr_2026w48_vs_2025_pct": round(obs_jpn_decline_pct, 2),
        },
        "rank1_forward_fatigue": r1_fwd[[
            "reporting_change_2025_vs_may2024_pct", "pred_cases_2024", "pred_cases_2025",
            "pred_collapse_2025_vs_2024_pct", "gap_pred_minus_obs_pp", "true_epi_sym_collapse_pct",
        ]].to_dict(orient="records"),
        "rank1_no_exhaustion_fatigue": r1_noex[[
            "reporting_change_2025_vs_may2024_pct", "pred_collapse_2025_vs_2024_pct", "gap_pred_minus_obs_pp",
        ]].to_dict(orient="records"),
        "inverse_required_reporting_drops": cf_df[
            cf_df["analysis_type"] == "inverse_required_reporting_drop_no_exhaustion"
        ][[
            "model_id", "pred_cases_2024", "pred_cases_2025",
            "required_rho_drop_no_exhaustion_pct", "required_rho_fold_drop_no_exhaustion",
        ]].to_dict(orient="records"),
    }


# =============================================================================
# ANALYSIS 5: Fixed-Cutoff & Continuous-Year 3-Level Probit Meta-Regression
# =============================================================================
def build_exact_644_china_serology_df() -> pd.DataFrame:
    """Reproduce the exact 57-cohort (58-survey) / 616-stratum full-text-verified deduplicated
    Chinese quantitative (IU/mL or U/mL) age-stratified dataset constructed in
    `src/core/ch4_expansion_analysis.py::run_module_4c_china65_heterogeneity`."""
    wb = pd.read_csv(TABLES / "ch4_user_serology_observations.csv")
    twin_drop_ids = ["PM-22", "CNKI-107", "CNKI-86", "CNKI-71"]
    shared_cohort_map = {"PM-26": "TIANJIN-2010-2012", "WF-36": "TIANJIN-2010-2012"}
    wb_dedup = wb[~wb["study_id"].isin(twin_drop_ids)].copy()

    extra_rows: List[Dict[str, object]] = []
    henan_2024_table1 = [
        (0.0, 3.0, 1440, 368),
        (3.0, 5.0, 1446, 209),
        (5.0, 10.0, 1342, 275),
        (10.0, 20.0, 1595, 286),
        (20.0, 40.0, 1274, 201),
        (40.0, 60.0, 1415, 256),
        (60.0, 79.0, 721, 123),
    ]
    for a0, a1, n_s, k_s in henan_2024_table1:
        extra_rows.append({
            "study_id": "SUP-HN2024",
            "title": "2024年河南省人群百日咳血清流行病学研究",
            "location": "河南省16省辖市",
            "criterion_raw": "20 IU/mL",
            "target_raw": "PT-IgG",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "group_raw": "Age",
            "age_start_raw": a0,
            "age_end_raw": a1,
            "sample_size_raw": n_s,
            "positive_rate_raw": k_s / n_s,
        })
    wj_df = pd.read_csv(TABLES / "ch4_wujin_pertussis_2024.csv")
    wj_age_bounds = {
        "lt1.5y": (0.0, 1.5), "1.5-3y": (1.5, 3.0), "4-5y": (4.0, 5.0),
        "6-9y": (6.0, 9.0), "10-14y": (10.0, 14.0), "15-19y": (15.0, 19.0),
        "20-29y": (20.0, 29.0), "30-39y": (30.0, 39.0), "ge40y": (40.0, 79.0),
    }
    for _, wr in wj_df[wj_df["record_type"] == "serology_age_stratum"].iterrows():
        ag = str(wr["age_group"])
        if ag not in wj_age_bounds:
            continue
        a0, a1 = wj_age_bounds[ag]
        n_s = float(wr["denominator"])
        k_s = float(wr["numerator"])
        cut_str = "20 IU/mL" if wr["measure"] == "anti_pt_IgG_positive" else "80 IU/mL"
        extra_rows.append({
            "study_id": "SUP-WJ2024",
            "title": "Pertussis epidemiology and seroprevalence in Wujin District, Changzhou, China, 2024",
            "location": "江苏省常州市武进区",
            "criterion_raw": cut_str,
            "target_raw": "PT-IgG",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "group_raw": "Age",
            "age_start_raw": a0,
            "age_end_raw": a1,
            "sample_size_raw": n_s,
            "positive_rate_raw": k_s / n_s,
        })
    wb_dedup = pd.concat([wb_dedup, pd.DataFrame(extra_rows)], ignore_index=True)

    wb_dedup["cutoff_num"] = wb_dedup["criterion_raw"].astype(str).str.extract(r"([0-9]+(?:\.[0-9]+)?)")[0].astype(float)
    crit_str = wb_dedup["criterion_raw"].astype(str)
    wb_dedup["is_iu"] = (
        crit_str.str.contains(r"(?<![A-Za-z-])(?:IU|U)/m", case=False, na=False, regex=True)
        & ~crit_str.str.contains("FDA", case=False, na=False)
    )
    wb_dedup["rate_num"] = pd.to_numeric(wb_dedup["positive_rate_raw"], errors="coerce")
    wb_dedup["n_num"] = pd.to_numeric(wb_dedup["sample_size_raw"], errors="coerce")
    wb_dedup["age_s"] = pd.to_numeric(wb_dedup["age_start_raw"], errors="coerce")
    wb_dedup["age_e"] = pd.to_numeric(wb_dedup["age_end_raw"], errors="coerce")
    wb_dedup["age_mid"] = np.where(
        wb_dedup["age_s"].notna() & wb_dedup["age_e"].notna(),
        0.5 * (wb_dedup["age_s"] + wb_dedup["age_e"]),
        np.where(wb_dedup["age_s"].notna(), wb_dedup["age_s"], wb_dedup["age_e"]),
    )
    ys = wb_dedup["start_date"].astype(str).str.extract(r"(19\d{2}|20\d{2})")[0].astype(float)
    ye = wb_dedup["end_date"].astype(str).str.extract(r"(19\d{2}|20\d{2})")[0].astype(float)
    wb_dedup["yr_mid"] = np.where(ys.notna() & ye.notna(), 0.5 * (ys + ye), np.where(ys.notna(), ys, ye))

    clean_all = wb_dedup[
        wb_dedup["is_iu"]
        & wb_dedup["cutoff_num"].notna()
        & wb_dedup["rate_num"].notna()
        & (wb_dedup["rate_num"] > 0.0)
        & (wb_dedup["rate_num"] < 1.0)
        & wb_dedup["n_num"].notna()
        & (wb_dedup["n_num"] >= 30.0)
    ].copy()
    df = clean_all[clean_all["group_raw"] == "Age"].copy().reset_index(drop=True)
    df["study_cluster"] = df["study_id"].replace(shared_cohort_map)
    assert len(df) == 616 and int(df["study_cluster"].nunique()) == 57 and int(df["study_id"].nunique()) == 58, (
        f"Expected 616 strata across 57 cohorts (58 surveys), got {len(df)} strata across "
        f"{df['study_cluster'].nunique()} cohorts ({df['study_id'].nunique()} surveys)"
    )

    df["ln_c"] = np.log(df["cutoff_num"])
    df["age_band"] = pd.cut(
        df["age_mid"], bins=[-0.1, 1.0, 3.0, 5.0, 10.0, 20.0, 120.0],
        labels=["<1y", "1-2y", "3-4y", "5-9y", "10-19y", ">=20y"], right=False,
    ).astype(str)
    df["period"] = pd.cut(
        df["yr_mid"], bins=[2000, 2014.99, 2019.99, 2022.99, 2026],
        labels=["2005-2014", "2015-2019", "2020-2022", "2023-2025"],
    ).astype(str)
    is_mixed_tgt = (df["target_raw"] == "All") | df["target_raw"].astype(str).str.contains("mixed-antigen", case=False, na=False)
    df["target_grp"] = np.where(
        df["target_raw"] == "PT-IgG", "PT-IgG",
        np.where(is_mixed_tgt, "WholeCell_Mixed", "Unspecified_Composite"),
    )
    return df


def _run_metareg_spec(
    spec_id: str,
    subset_desc: str,
    sub_df: pd.DataFrame,
    block_order: List[str],
    block_labels: Dict[str, str],
    time_mode: str = "4era",
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Run exact 3-level probit meta-regression + exact k!-permutation Shapley decomposition,
    reporting every block's share of BOTH explainable variance (R_m^2) AND total variance."""
    sub = sub_df.reset_index(drop=True)
    p_vec = sub["rate_num"].to_numpy(dtype=np.float64)
    n_vec = sub["n_num"].to_numpy(dtype=np.float64)
    y_probit = stats.norm.ppf(p_vec)
    v_probit = (p_vec * (1.0 - p_vec) / n_vec) / np.maximum(stats.norm.pdf(y_probit) ** 2, 1e-8)
    clusters = sub["study_cluster"].to_numpy() if "study_cluster" in sub.columns else sub["study_id"].to_numpy()
    n_strata = int(len(sub))
    n_studies = int(sub["study_cluster"].nunique()) if "study_cluster" in sub.columns else int(sub["study_id"].nunique())

    # Build design blocks cleanly (dropping any zero-variance dummy column if absent in subset)
    blocks: Dict[str, np.ndarray] = {}
    if "cutoff" in block_order:
        blocks["cutoff"] = sub["ln_c"].to_numpy(dtype=np.float64)[:, None]

    age_levels = ["<1y", "1-2y", "3-4y", "5-9y", "10-19y"]
    age_cols = [
        (sub["age_band"] == lv).astype(np.float64).to_numpy()
        for lv in age_levels
        if (sub["age_band"] == lv).any()
    ]
    blocks["age"] = np.column_stack(age_cols)

    tgt_levels = ["WholeCell_Mixed", "Unspecified_Composite"]
    tgt_cols = [
        (sub["target_grp"] == lv).astype(np.float64).to_numpy()
        for lv in tgt_levels
        if (sub["target_grp"] == lv).any()
    ]
    blocks["target"] = np.column_stack(tgt_cols)

    yr = sub["yr_mid"].to_numpy(dtype=np.float64)
    if time_mode == "4era":
        per_levels = ["2015-2019", "2020-2022", "2023-2025"]
        t_cols = [
            (sub["period"] == lv).astype(np.float64).to_numpy()
            for lv in per_levels
            if (sub["period"] == lv).any()
        ]
        blocks["time"] = np.column_stack(t_cols)
    elif time_mode == "cont_year_wave":
        # Continuous calendar year (centered & scaled per 5 yr) + PHSM trough (2020-2022) + post-2023 resurgence wave
        y_lin = (yr - 2016.5) / 5.0
        ind_npi = ((yr >= 2020.0) & (yr < 2023.0)).astype(np.float64)
        ind_post23 = (yr >= 2023.0).astype(np.float64)
        t_cols = [y_lin]
        if ind_npi.std() > 0:
            t_cols.append(ind_npi)
        if ind_post23.std() > 0:
            t_cols.append(ind_post23)
        blocks["time"] = np.column_stack(t_cols)
    elif time_mode == "cont_year_spline":
        # Piecewise linear spline in continuous calendar year with knots at 2015, 2020, 2023 (4 df)
        y_base = (yr - 2010.0) / 5.0
        k15 = np.maximum(0.0, yr - 2015.0) / 5.0
        k20 = np.maximum(0.0, yr - 2020.0) / 5.0
        k23 = np.maximum(0.0, yr - 2023.0) / 5.0
        t_cols = [c for c in (y_base, k15, k20, k23) if c.std() > 0]
        blocks["time"] = np.column_stack(t_cols)
    else:
        raise ValueError(f"Unknown time_mode: {time_mode}")

    def assemble_X(keys: Tuple[str, ...]) -> np.ndarray:
        cols = [np.ones((n_strata, 1), dtype=np.float64)]
        for k in keys:
            cols.append(blocks[k])
        return np.hstack(cols)

    # Fit all 2^K subsets
    subset_fits: Dict[Tuple[str, ...], Dict[str, object]] = {}
    for r in range(len(block_order) + 1):
        for comb in itertools.combinations(block_order, r):
            Xc = assemble_X(comb)
            subset_fits[comb] = ch4_exp.fit_three_level_mixed_meta(y_probit, v_probit, Xc, clusters)

    null_f = subset_fits[()]
    full_key = tuple(block_order)
    full_f = subset_fits[full_key]

    def calc_r2_hetero(fit: Dict[str, object]) -> Tuple[float, float, float]:
        r2_tot = (null_f["tau2_total"] - fit["tau2_total"]) / max(null_f["tau2_total"], 1e-12) * 100.0
        r2_btw = (null_f["tau2_study"] - fit["tau2_study"]) / max(null_f["tau2_study"], 1e-12) * 100.0
        r2_wth = (null_f["sigma2_within"] - fit["sigma2_within"]) / max(null_f["sigma2_within"], 1e-12) * 100.0
        return r2_tot, r2_btw, r2_wth

    # Exact K! permutation Shapley decomposition
    shap_r2_m = {k: 0.0 for k in block_order}
    shap_het_tot = {k: 0.0 for k in block_order}
    shap_het_btw = {k: 0.0 for k in block_order}
    shap_het_wth = {k: 0.0 for k in block_order}
    perms = list(itertools.permutations(block_order))
    for perm in perms:
        cur: Tuple[str, ...] = ()
        cur_m = 0.0
        cur_t, cur_b, cur_w = 0.0, 0.0, 0.0
        for k in perm:
            nxt = tuple(x for x in block_order if x in cur or x == k)
            nxt_m = float(subset_fits[nxt]["r2_marginal_pct"])
            nxt_t, nxt_b, nxt_w = calc_r2_hetero(subset_fits[nxt])
            shap_r2_m[k] += (nxt_m - cur_m) / len(perms)
            shap_het_tot[k] += (nxt_t - cur_t) / len(perms)
            shap_het_btw[k] += (nxt_b - cur_b) / len(perms)
            shap_het_wth[k] += (nxt_w - cur_w) / len(perms)
            cur, cur_m, cur_t, cur_b, cur_w = nxt, nxt_m, nxt_t, nxt_b, nxt_w

    full_r2_m = float(full_f["r2_marginal_pct"])
    full_r2_c = float(full_f["r2_conditional_pct"])
    full_het_tot, full_het_btw, full_het_wth = calc_r2_hetero(full_f)

    # Full-model total variance partition (Nakagawa & Schielzeth denominator)
    yhat_full = assemble_X(full_key) @ full_f["beta"]
    var_fixed = float(np.var(yhat_full, ddof=1))
    denom_tot = var_fixed + float(full_f["tau2_study"]) + float(full_f["sigma2_within"]) + float(full_f["v_typ"])
    res_study_pct = float(full_f["tau2_study"]) / denom_tot * 100.0
    res_within_pct = float(full_f["sigma2_within"]) / denom_tot * 100.0
    samp_var_pct = float(full_f["v_typ"]) / denom_tot * 100.0

    rows = []
    for k in block_order:
        df_k = int(blocks[k].shape[1])
        drop_key = tuple(x for x in block_order if x != k)
        drop_f = subset_fits[drop_key]
        lrt_chi2 = max(0.0, 2.0 * (float(full_f["ml_ll"]) - float(drop_f["ml_ll"])))
        lrt_p = float(stats.chi2.sf(lrt_chi2, df=df_k))
        pct_of_r2m = (shap_r2_m[k] / full_r2_m * 100.0) if full_r2_m > 1e-9 else 0.0

        rows.append({
            "spec_id": spec_id,
            "subset_desc": subset_desc,
            "time_mode": time_mode,
            "n_strata": n_strata,
            "n_studies": n_studies,
            "n_permutations": len(perms),
            "block_key": k,
            "block_label": block_labels[k],
            "df": df_k,
            "shapley_pct_of_total_var": round(shap_r2_m[k], 3),
            "shapley_pct_of_r2_m": round(pct_of_r2m, 2),
            "shapley_hetero_r2_total_pct": round(shap_het_tot[k], 2),
            "shapley_hetero_r2_between_pct": round(shap_het_btw[k], 2),
            "shapley_hetero_r2_within_pct": round(shap_het_wth[k], 2),
            "drop1_lrt_chi2": round(lrt_chi2, 3),
            "drop1_lrt_p": float(lrt_p),
            "full_r2_marginal_pct": round(full_r2_m, 3),
            "full_r2_conditional_pct": round(full_r2_c, 3),
            "tau2_null": round(float(null_f["tau2_study"]), 4),
            "sigma2_null": round(float(null_f["sigma2_within"]), 4),
            "tau2_full": round(float(full_f["tau2_study"]), 4),
            "sigma2_full": round(float(full_f["sigma2_within"]), 4),
            "v_typ": round(float(full_f["v_typ"]), 5),
            "residual_study_pct_total_var": round(res_study_pct, 3),
            "residual_within_pct_total_var": round(res_within_pct, 3),
            "sampling_pct_total_var": round(samp_var_pct, 3),
        })

    # Total fixed-effects model summary row
    full_lrt = max(0.0, 2.0 * (float(full_f["ml_ll"]) - float(null_f["ml_ll"])))
    tot_df = sum(int(blocks[k].shape[1]) for k in block_order)
    rows.append({
        "spec_id": spec_id,
        "subset_desc": subset_desc,
        "time_mode": time_mode,
        "n_strata": n_strata,
        "n_studies": n_studies,
        "n_permutations": len(perms),
        "block_key": "TOTAL_FIXED_EFFECTS",
        "block_label": "Combined fixed-effects model (R_m^2)",
        "df": tot_df,
        "shapley_pct_of_total_var": round(full_r2_m, 3),
        "shapley_pct_of_r2_m": 100.0,
        "shapley_hetero_r2_total_pct": round(full_het_tot, 2),
        "shapley_hetero_r2_between_pct": round(full_het_btw, 2),
        "shapley_hetero_r2_within_pct": round(full_het_wth, 2),
        "drop1_lrt_chi2": round(full_lrt, 3),
        "drop1_lrt_p": float(stats.chi2.sf(full_lrt, df=tot_df)),
        "full_r2_marginal_pct": round(full_r2_m, 3),
        "full_r2_conditional_pct": round(full_r2_c, 3),
        "tau2_null": round(float(null_f["tau2_study"]), 4),
        "sigma2_null": round(float(null_f["sigma2_within"]), 4),
        "tau2_full": round(float(full_f["tau2_study"]), 4),
        "sigma2_full": round(float(full_f["sigma2_within"]), 4),
        "v_typ": round(float(full_f["v_typ"]), 5),
        "residual_study_pct_total_var": round(res_study_pct, 3),
        "residual_within_pct_total_var": round(res_within_pct, 3),
        "sampling_pct_total_var": round(samp_var_pct, 3),
    })

    # Verify exact variance partition sum == 100.0%
    tot_var_check = full_r2_m + res_study_pct + res_within_pct + samp_var_pct
    assert abs(tot_var_check - 100.0) < 1e-4, f"Total variance sum mismatch: {tot_var_check}"

    summary = {
        "spec_id": spec_id,
        "subset_desc": subset_desc,
        "time_mode": time_mode,
        "n_strata": n_strata,
        "n_studies": n_studies,
        "full_r2_marginal_pct": round(full_r2_m, 2),
        "full_r2_conditional_pct": round(full_r2_c, 2),
        "residual_unexplained_total_pct": round(res_study_pct + res_within_pct + samp_var_pct, 2),
        "residual_study_pct_total_var": round(res_study_pct, 2),
        "residual_within_pct_total_var": round(res_within_pct, 2),
        "sampling_pct_total_var": round(samp_var_pct, 2),
        "blocks": {
            r["block_key"]: {
                "pct_of_total_var": r["shapley_pct_of_total_var"],
                "pct_of_r2_m": r["shapley_pct_of_r2_m"],
                "hetero_r2_total_pct": r["shapley_hetero_r2_total_pct"],
                "drop1_lrt_chi2": r["drop1_lrt_chi2"],
                "drop1_lrt_p": r["drop1_lrt_p"],
            }
            for r in rows if r["block_key"] != "TOTAL_FIXED_EFFECTS"
        },
    }
    return rows, summary


def run_analysis_5_metareg_fixed_cutoff_year() -> Dict[str, object]:
    print("\n=== [Analysis 5] Fixed-Cutoff & Continuous-Year 3-Level Probit Meta-Regression ===", flush=True)
    t0 = time.time()
    df = build_exact_644_china_serology_df()

    lbl_4 = {
        "cutoff": "Diagnostic cutoff, ln(c)",
        "target": "Assay antigen specificity (3 classes)",
        "time": "Sampling era / calendar time",
        "age": "Host age stratum (6 groups)",
    }
    lbl_3 = {
        "target": "Assay antigen specificity (3 classes)",
        "time": "Sampling era / calendar time",
        "age": "Host age stratum (6 groups)",
    }

    specs = [
        ("spec0_full644_4era_baseline", "All 616 strata (57 cohorts / 58 surveys), 4 coarse eras (Table S4 baseline)", df, ["cutoff", "age", "time", "target"], lbl_4, "4era"),
        ("spec1_fixed_cutoff_100iu_4era", "Fixed cutoff == 100 IU/mL or U/mL only (no cutoff predictor), 4 eras", df[df["cutoff_num"] == 100.0], ["target", "time", "age"], lbl_3, "4era"),
        ("spec1b_fixed_cutoff_100iu_cont_year", "Fixed cutoff == 100 IU/mL or U/mL only (no cutoff predictor), continuous year + wave", df[df["cutoff_num"] == 100.0], ["target", "time", "age"], lbl_3, "cont_year_wave"),
        ("spec2_fixed_cutoff_40iu_4era", "Fixed cutoff == 40 IU/mL or U/mL only (no cutoff predictor), 4 eras", df[df["cutoff_num"] == 40.0], ["target", "time", "age"], lbl_3, "4era"),
        ("spec2b_fixed_cutoff_40_50iu_4era", "Fixed cutoff 40–50 IU/mL or U/mL (no cutoff predictor), 4 eras", df[df["cutoff_num"].isin([40.0, 50.0])], ["target", "time", "age"], lbl_3, "4era"),
        ("spec3_full644_cont_year_wave", "All 616 strata (57 cohorts / 58 surveys), continuous calendar year + PHSM/2023+ waves", df, ["cutoff", "age", "time", "target"], lbl_4, "cont_year_wave"),
        ("spec3b_full644_cont_year_spline", "All 616 strata (57 cohorts / 58 surveys), continuous calendar year piecewise spline (knots 2015/2020/2023)", df, ["cutoff", "age", "time", "target"], lbl_4, "cont_year_spline"),
    ]

    all_rows = []
    summaries = {}
    for spec_id, desc, sub_df, b_order, b_lbls, t_mode in specs:
        s_rows, s_sum = _run_metareg_spec(spec_id, desc, sub_df, b_order, b_lbls, time_mode=t_mode)
        all_rows.extend(s_rows)
        summaries[spec_id] = s_sum
        blk_str = ", ".join(
            f"{k}={v['pct_of_total_var']:.2f}% tot ({v['pct_of_r2_m']:.1f}% R2m)"
            for k, v in s_sum["blocks"].items()
        )
        print(
            f"  [{spec_id:36s}] N={s_sum['n_strata']:3d} G={s_sum['n_studies']:2d} R2m={s_sum['full_r2_marginal_pct']:5.2f}% "
            f"(resid={s_sum['residual_unexplained_total_pct']:5.2f}%) | {blk_str}",
            flush=True,
        )

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(OUT_DIR / "u07c_metareg_fixed_cutoff_year.csv", index=False)
    print(f"  Done in {time.time() - t0:.1f}s.", flush=True)
    return summaries


# =============================================================================
# Final Zero-NaN Integrity Audit & Main Entrypoint
# =============================================================================
def verify_no_nans_in_outputs(csv_paths: List[Path]) -> Dict[str, Dict[str, int]]:
    audit = {}
    for p in csv_paths:
        assert p.is_file(), f"Expected output CSV missing: {p}"
        d = pd.read_csv(p)
        n_nan = int(d.isna().sum().sum())
        num_cols = d.select_dtypes(include=[np.number]).columns
        n_inf = int(np.isinf(d[num_cols].to_numpy(dtype=np.float64)).sum()) if len(num_cols) > 0 else 0
        assert n_nan == 0, f"Found {n_nan} NaNs in {p}!"
        assert n_inf == 0, f"Found {n_inf} Infs in {p}!"
        audit[p.name] = {"rows": int(len(d)), "cols": int(len(d.columns)), "n_nan": n_nan, "n_inf": n_inf}
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Workstream 3: Strict LOPO, Empirical PIENTER PPV, PCR-Constrained MRBP, 2025 Fatigue, & Fixed-Cutoff/Year Meta-Regression")
    parser.add_argument("--workers", type=int, default=12, help="Parallel worker processes (max 12)")
    parser.add_argument("--maxiter", type=int, default=85, help="Nelder-Mead maxiter for LOPO 5D refits")
    parser.add_argument("--only-analysis5", action="store_true", help="Refresh only Analysis 5 (meta-regression) and update u07c_summary.json in place")
    args = parser.parse_args()
    n_workers = max(1, min(int(args.workers), 12))

    t_all = time.time()
    expected_csvs = [
        OUT_DIR / "u07c_strict_shandong_lopo.csv",
        OUT_DIR / "u07c_strict_shandong_lopo_annual.csv",
        OUT_DIR / "u07c_shandong_baseline_comparison.csv",
        OUT_DIR / "u07c_pienter_empirical_ppv.csv",
        OUT_DIR / "u07c_pienter_fig4_exact_cis.csv",
        OUT_DIR / "u07c_pcr_volume_constrained_mrbp.csv",
        OUT_DIR / "u07c_testing_fatigue_2025_counterfactual.csv",
        OUT_DIR / "u07c_metareg_fixed_cutoff_year.csv",
    ]
    sum_path = OUT_DIR / "u07c_summary.json"
    if args.only_analysis5:
        res_5 = run_analysis_5_metareg_fixed_cutoff_year()
        audit = verify_no_nans_in_outputs(expected_csvs)
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        summary["output_csv_integrity_audit"] = audit
        summary["analysis_5_metareg_fixed_cutoff_year"] = res_5
        with sum_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False, allow_nan=False)
        print(f"\n[u07c] Analysis 5 refreshed & verified (0 NaNs, 0 Infs) in {time.time() - t_all:.1f}s -> {sum_path}", flush=True)
        return

    print(f"[u07c] Starting Workstream 3 suite with n_workers={n_workers}...", flush=True)

    demo = core.load_china_demography_and_contacts()
    kernels = core.load_daily_antibody_kernels()
    targets = core.load_empirical_targets(demo, use_fulltext_serology=True)

    u02_grid = pd.read_csv(OUT_DIR / "u02_orthogonal_4d_grid_results.csv")
    ridge_df = u02_grid[u02_grid["delta_ll_profiled"] >= -3.0].sort_values("rank_profiled").copy()
    top1_row = ridge_df.iloc[0].to_dict()

    # Run all 5 analyses
    res_1 = run_analysis_1_strict_shandong_lopo(
        demo, kernels, targets, ridge_df, n_workers=n_workers, maxiter=args.maxiter
    )
    res_2 = run_analysis_2_pienter_empirical_ppv(ridge_df, n_workers=n_workers)
    pcr_df, unconstrained_mrbp_map = run_analysis_3_pcr_volume_constrained(top1_row, n_workers=n_workers)
    res_4 = run_analysis_4_testing_fatigue_2025(demo, targets, top1_row, unconstrained_mrbp_map)
    res_5 = run_analysis_5_metareg_fixed_cutoff_year()

    audit = verify_no_nans_in_outputs(expected_csvs)

    summary = {
        "module": "u07c_validation_metareg_pcr",
        "runtime_sec": round(time.time() - t_all, 1),
        "n_workers": n_workers,
        "output_csv_integrity_audit": audit,
        "analysis_1_strict_shandong_lopo": res_1,
        "analysis_2_pienter_empirical_ppv": res_2,
        "analysis_3_pcr_volume_constrained_mrbp": pcr_df.to_dict(orient="records"),
        "analysis_4_testing_fatigue_2025": res_4,
        "analysis_5_metareg_fixed_cutoff_year": res_5,
    }
    with sum_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"\n[u07c] ALL 5 ANALYSES COMPLETED & VERIFIED (0 NaNs, 0 Infs) in {time.time() - t_all:.1f}s!", flush=True)
    for fname, info in audit.items():
        print(f"  {fname:46s}: {info['rows']:4d} rows x {info['cols']:2d} cols | NaN={info['n_nan']} Inf={info['n_inf']}", flush=True)
    print(f"  Saved summary JSON -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
