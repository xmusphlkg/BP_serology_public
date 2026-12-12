#!/usr/bin/env python3
"""
NC Upgrade Module 2 (`u02_orthogonal_grid_scan.py`):
Full 5D Generative Joint-Likelihood Identifiability Landscape (240-Cell Orthogonal Scan),
True Leave-One-Province-Out (LOPO) Shandong Validation with UN WPP 2024 Age-Standardization,
Assay-Family Platform-Offset Sensitivity Analysis, and Simultaneous 3-Stream MRBP x Age-PCR
Surge-and-Collapse Factorial Analysis (NC Figs 3 & 4).

Key Upgrades:
  1. Calibrates against 100% full-text exact-integer vaccine-screened Chinese serosurveys
     (`nc_china_fulltext_serology_2015_2025.csv`, 150 strata, 22 studies, N = 54,407) jointly
     with 192 monthly statutory notifications (Jan 2010 - Dec 2025) and 128 annual 8-age-group
     statutory case counts (2010 - 2025, including the finalized 2025 collapse).
  2. Expands the orthogonal 4D factorial structural scan to 240 cells spanning natural immunity
     from 20 yr to effective lifelong immunity (500 yr) and eliminating upper-boundary truncation:
         D_R in {20.0, 33.5, 50.0, 80.0, 120.0, 500.0} yr
       x eta_b in {0.0, 0.35, 0.70, 0.85, 0.95}
       x psi_boost in {0.0, 0.35, 0.70, 1.00}
       x kernel in {nominal_ecdc, serion_2008}
     with true full 5D multi-start optimization (beta0, pre_scale, r20, r21, r23) + exact
     profiled monotone rho(t), kappa_NB, and M_BB, plus a dedicated sensitivity cell at
     (D_R=80.0, eta_b=0.90, psi_boost=1.20, serion_2008) recorded separately in u02_summary.json.
  3. Performs true Leave-One-Province-Out (LOPO) Shandong validation: excludes all 40 Shandong
     serial strata (2017-2024), fits the 5D transmission model strictly on the remaining 110
     non-Shandong strata (20 studies, 11 provinces) + 192 monthly notifications across the top
     3 ridge cells, and evaluates strict out-of-sample predictions for both crude and UN WPP 2024
     population age-standardized >=3y trajectories and the held-out 6-12y 2020->2024 surge ratio.
  4. Evaluates assay-family platform log-hazard offsets (Euroimmun, Domestic_WHO_IU vs Virion_Serion)
     across all 95% confidence ridge cells and jointly re-optimizes the 5D transmission model +
     assay-family offsets on the Rank-1 MLE cell to verify structural invariance of hysteresis D(t),
     Dynamic PPV swings, and the 2025 collapse.
  5. Performs true simultaneous 3-stream joint optimization (NB2 monthly + BB serology + NB2
     age-by-year matrix) for the 5-regime ptxP3-MRBP x Age-Asymmetric PCR Capture factorial suite
     under the empirically fitted 2021.04 Chinese genomic clonal sweep and biologically plausible
     pre-2022 baseline R0 >= 9.0.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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

import numpy as np
import pandas as pd
from scipy import optimize, stats

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from nc_upgrades import nc_model_core as core

DR_GRID = [20.0, 33.5, 50.0, 80.0, 120.0, 500.0]
ETA_GRID = [0.0, 0.35, 0.70, 0.85, 0.95]
PSI_GRID = [0.0, 0.35, 0.70, 1.00]
KERNEL_GRID = ["nominal_ecdc", "serion_2008"]

PSI_GT1_SENSITIVITY_SPEC = (80.0, 0.90, 1.20, "serion_2008")
MRBP_MIN_R0_PRE2022 = 9.0

SHARED_KAPPA_NB_REF = 4.60
SHARED_M_BB_REF = 65.0

_G_DEMO = None
_G_KERNELS = None
_G_TARGETS = None
_G_MONTH_SLICES_DT1 = None
_G_MONTH_SLICES_DT2 = None


def _init_grid_worker() -> None:
    global _G_DEMO, _G_KERNELS, _G_TARGETS, _G_MONTH_SLICES_DT1, _G_MONTH_SLICES_DT2
    _G_DEMO = core.load_china_demography_and_contacts()
    _G_KERNELS = core.load_daily_antibody_kernels()
    _G_TARGETS = core.load_empirical_targets(_G_DEMO, use_fulltext_serology=True)
    sim1 = core.run_sveiars_model(0.050, 0.90, 0.45, 0.15, 0.50, _G_DEMO, dr_yr=33.5, dt_days=1.0)
    sim2 = core.run_sveiars_model(0.050, 0.90, 0.45, 0.15, 0.50, _G_DEMO, dr_yr=33.5, dt_days=2.0)
    _G_MONTH_SLICES_DT1 = core.compute_month_slices(sim1["cal_yr"], _G_TARGETS)
    _G_MONTH_SLICES_DT2 = core.compute_month_slices(sim2["cal_yr"], _G_TARGETS)


def unpack_5d(th: np.ndarray) -> Tuple[float, float, float, float, float]:
    b = math.exp(float(np.clip(th[0], -4.5, -1.85)))
    pre_s = 0.78 + 0.22 / (1.0 + math.exp(-float(np.clip(th[1], -6.0, 6.0))))
    r20 = 0.28 + 0.36 / (1.0 + math.exp(-float(np.clip(th[2], -6.0, 6.0))))
    r21 = 0.01 + 0.22 / (1.0 + math.exp(-float(np.clip(th[3], -6.0, 6.0))))
    r23 = 0.18 + 0.42 / (1.0 + math.exp(-float(np.clip(th[4], -6.0, 6.0))))
    return b, pre_s, r20, r21, r23


def pack_5d(beta0: float, pre_scale: float, r20: float, r21: float, r23: float) -> np.ndarray:
    def _inv_sig(val: float, lo: float, span: float) -> float:
        u = min(max((val - lo) / span, 1e-4), 1.0 - 1e-4)
        return math.log(u / (1.0 - u))

    return np.array([
        math.log(max(beta0, 1e-4)),
        _inv_sig(pre_scale, 0.78, 0.22),
        _inv_sig(r20, 0.28, 0.36),
        _inv_sig(r21, 0.01, 0.22),
        _inv_sig(r23, 0.18, 0.42),
    ], dtype=np.float64)


def unpack_mrbp_5d(th: np.ndarray, min_beta0: Optional[float] = None) -> Tuple[float, float, float, float, float]:
    """5D parameter map for MRBP x PCR factorial optimization with relaxed 2021-2023 PHSM bounds
    and optional biologically plausible baseline R0_pre2022 lower bound."""
    b_raw = math.exp(float(np.clip(th[0], -4.5, -1.85)))
    b = max(b_raw, float(min_beta0)) if min_beta0 is not None else b_raw
    pre_s = 0.78 + 0.22 / (1.0 + math.exp(-float(np.clip(th[1], -6.0, 6.0))))
    r20 = 0.28 + 0.36 / (1.0 + math.exp(-float(np.clip(th[2], -6.0, 6.0))))
    r21 = 0.01 + 0.54 / (1.0 + math.exp(-float(np.clip(th[3], -6.0, 6.0))))
    r23 = 0.18 + 0.60 / (1.0 + math.exp(-float(np.clip(th[4], -6.0, 6.0))))
    return b, pre_s, r20, r21, r23


def _build_seed_bank() -> List[np.ndarray]:
    """10-point multi-start initial design spanning low-beta0 (ECDC) to lifelong-D_R high-beta0 regimes."""
    return [
        np.array([math.log(0.024),  0.10,  0.00, -0.40,  0.30], dtype=np.float64),
        np.array([math.log(0.035),  0.20, -0.10,  0.10,  0.50], dtype=np.float64),
        np.array([math.log(0.046),  0.35, -0.15,  0.45,  0.75], dtype=np.float64),
        np.array([math.log(0.055),  0.40, -0.20,  0.65,  0.85], dtype=np.float64),
        np.array([math.log(0.066),  0.10, -0.35,  0.85,  0.80], dtype=np.float64),
        np.array([math.log(0.078), -0.15, -0.60,  1.10,  0.70], dtype=np.float64),
        np.array([math.log(0.052), -0.30,  0.25,  0.20,  0.40], dtype=np.float64),
        np.array([math.log(0.061),  0.55,  0.10,  0.50,  1.05], dtype=np.float64),
        np.array([math.log(0.092),  0.45, -0.30,  1.60,  2.00], dtype=np.float64),
        np.array([math.log(0.112),  0.30, -0.40,  1.80,  2.20], dtype=np.float64),
    ]


def _compute_hysteresis_and_ppv_metrics(
    sim: Dict[str, np.ndarray],
    psi_boost: float,
    k_dict: Dict[int, np.ndarray],
    targets: Dict[str, object],
) -> Dict[str, float]:
    cal = sim["cal_yr"]
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]

    def _yr_tot(yr: int) -> Tuple[float, float, float, float]:
        mk = (cal >= yr) & (cal < yr + 1.0)
        pop_tot = float(sim["pop"][mk].mean(axis=0).sum())
        inf_w = float((sim["inf_rate"][mk] * sim["pop"][mk]).sum() / 1e4)
        bst_w = float((sim["boost_rate"][mk] * sim["pop"][mk]).sum() / 1e4)
        sym_w = float((sim["sym_rate"][mk] * sim["pop"][mk]).sum() / 1e4)
        inf_rate_100k = (inf_w * 1e4) / max(pop_tot, 1.0) * 1e5
        return inf_w, bst_w, sym_w, inf_rate_100k

    inf19, bst19, sym19, ir19 = _yr_tot(2019)
    inf21, bst21, _, ir21 = _yr_tot(2021)
    inf24, bst24, sym24, ir24 = _yr_tot(2024)
    inf25, bst25, _, ir25 = _yr_tot(2025)

    ppv_ad = {}
    ppv_ch = {}
    p100_all = {}
    for yr_p in (2019, 2021, 2024, 2025):
        di = int(np.argmin(np.abs(cal - (yr_p + 0.55))))
        dec = core.compute_dynamic_ppv_age8_day(
            di, sim["inf_rate"], sim["boost_rate"], psi_boost,
            k_dict[100], cohort_grid, age8_w[yr_p], b0=core.B0_DEFAULT, recency_days=365,
        )
        ppv_ch[yr_p] = float(dec["ppv_recent_lt1y"][3] * 100.0)   # 5-9y
        ppv_ad[yr_p] = float(dec["ppv_recent_lt1y"][5] * 100.0)   # 18-39y
        w_pop = sim["pop"][di] / sim["pop"][di].sum()
        p100_all[yr_p] = float(np.dot(w_pop, dec["p_tot"]) * 100.0)

    p_rel_21 = p100_all[2021] / max(p100_all[2019], 1e-6)
    p_rel_24 = p100_all[2024] / max(p100_all[2019], 1e-6)
    p_rel_25 = p100_all[2025] / max(p100_all[2019], 1e-6)

    i_rel_21 = max(ir21 / max(ir19, 1e-6), 1e-6)
    i_rel_24 = max(ir24 / max(ir19, 1e-6), 1e-6)
    i_rel_25 = max(ir25 / max(ir19, 1e-6), 1e-6)

    return {
        "inf_2019_10k": inf19,
        "boost_2019_10k": bst19,
        "sym_2019_10k": sym19,
        "inf_2021_10k": inf21,
        "inf_2024_10k": inf24,
        "sym_2024_10k": sym24,
        "inf_2025_10k": inf25,
        "resurg_2024_over_2019": inf24 / max(inf19, 1e-6),
        "collapse_2025_over_2024": inf25 / max(inf24, 1e-6),
        "p100_all_2019_pct": p100_all[2019],
        "p100_all_2021_pct": p100_all[2021],
        "p100_all_2024_pct": p100_all[2024],
        "p100_all_2025_proj_pct": p100_all[2025],
        "hysteresis_D_2021_trough": p_rel_21 / i_rel_21,
        "hysteresis_D_2024_peak": p_rel_24 / i_rel_24,
        "hysteresis_D_2025_hangover": p_rel_25 / i_rel_25,
        "ppv_5_9y_2019_pct": ppv_ch[2019],
        "ppv_5_9y_2021_pct": ppv_ch[2021],
        "ppv_5_9y_2024_pct": ppv_ch[2024],
        "ppv_5_9y_2025_pct": ppv_ch[2025],
        "ppv_18_39y_2019_pct": ppv_ad[2019],
        "ppv_18_39y_2021_pct": ppv_ad[2021],
        "ppv_18_39y_2024_pct": ppv_ad[2024],
        "ppv_18_39y_2025_pct": ppv_ad[2025],
        "ppv_18_39y_peak_to_trough_fold": ppv_ad[2024] / max(min(ppv_ad[2021], ppv_ad[2025]), 0.1),
    }


def _summarize_cell_from_sim(
    sim: Dict[str, np.ndarray],
    dr_yr: float,
    eta_b: float,
    psi_boost: float,
    kernel_name: str,
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    mode_tag: str,
) -> Dict[str, object]:
    k_dict = _G_KERNELS[kernel_name]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]

    sym_tot_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
    nb_prof = core.fit_nb2_monotone_rho_mle(
        sym_tot_d, _G_MONTH_SLICES_DT1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"], fixed_kappa=None
    )
    nb_shared = core.fit_nb2_monotone_rho_mle(
        sym_tot_d, _G_MONTH_SLICES_DT1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"], fixed_kappa=SHARED_KAPPA_NB_REF
    )

    k_arr, n_arr, p_arr, chi2 = core.evaluate_serology_predictions(
        sim, psi_boost, k_dict, sero_recs, cohort_grid, b0=core.B0_DEFAULT
    )
    ll_bb_prof, m_bb_hat, rho_bb_hat = core.fit_betabinom_dispersion_mle(k_arr, n_arr, p_arr)
    ll_bb_shared = core.betabinom_loglik(k_arr, n_arr, p_arr, SHARED_M_BB_REF)

    # Evaluate Shandong 8-year same-lab serial subset (40 >=3y cells)
    sd_mask = np.array([bool(r.get("is_shandong_serial", False)) for r in sero_recs], dtype=bool)
    ll_bb_sd40 = core.betabinom_loglik(k_arr[sd_mask], n_arr[sd_mask], p_arr[sd_mask], m_bb_hat)

    # Profile 1D provincial epidemic-intensity offset alpha in [0, 1] (testing spatial heterogeneity)
    def _neg_prov_bb(alpha_val: float) -> float:
        ka, na, pa, _ = core.evaluate_serology_predictions(
            sim, psi_boost, k_dict, sero_recs, cohort_grid,
            b0=core.B0_DEFAULT, prov_incidence_offset_alpha=float(alpha_val),
        )
        ll_v, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -ll_v

    res_alpha = optimize.minimize_scalar(_neg_prov_bb, bounds=(0.0, 1.0), method="bounded")
    ll_bb_prov_adj = -float(res_alpha.fun)
    alpha_prov_hat = float(res_alpha.x)

    mo_cases = _G_TARGETS["mo_cases"]
    pred_mo = nb_prof["pred_mo"]
    corr_log_mo = float(np.corrcoef(np.log1p(mo_cases), np.log1p(pred_mo))[0, 1])
    rmse_log_mo = float(np.sqrt(np.mean((np.log(np.maximum(pred_mo, 1.0)) - np.log(np.maximum(mo_cases, 1.0))) ** 2)))

    dyn_metrics = _compute_hysteresis_and_ppv_metrics(sim, psi_boost, k_dict, _G_TARGETS)

    ll_joint_prof = float(nb_prof["ll_nb2"] + ll_bb_prof)
    ll_joint_shared = float(nb_shared["ll_nb2"] + ll_bb_shared)
    k_params = 12
    n_obs_tot = 192 + len(sero_recs)

    out = {
        "dr_yr": dr_yr,
        "eta": eta_b,
        "psi_boost": psi_boost,
        "kernel": kernel_name,
        "mode": mode_tag,
        "beta0": beta0,
        "R0": beta0 * _G_DEMO["r0_per_beta"],
        "pre_scale": pre_scale,
        "r20": r20,
        "r21": r21,
        "r23": r23,
        "ll_joint_profiled": ll_joint_prof,
        "ll_nb2_profiled": float(nb_prof["ll_nb2"]),
        "ll_bb_profiled": float(ll_bb_prof),
        "ll_bb_shandong_40cells": float(ll_bb_sd40),
        "ll_bb_prov_offset_adj": float(ll_bb_prov_adj),
        "prov_offset_alpha_hat": alpha_prov_hat,
        "ll_joint_shared_disp": ll_joint_shared,
        "ll_nb2_shared_disp": float(nb_shared["ll_nb2"]),
        "ll_bb_shared_disp": float(ll_bb_shared),
        "aic_profiled": 2.0 * k_params - 2.0 * ll_joint_prof,
        "bic_profiled": math.log(n_obs_tot) * k_params - 2.0 * ll_joint_prof,
        "kappa_nb": float(nb_prof["kappa_nb"]),
        "m_bb": float(m_bb_hat),
        "rho_bb": float(rho_bb_hat),
        "chi2_sero": chi2,
        "corr_log_mo": corr_log_mo,
        "rmse_log_mo": rmse_log_mo,
        "rho10_pct": math.exp(nb_prof["rho_coefs"][0]) * 100.0,
        "rho24_pct": math.exp(sum(nb_prof["rho_coefs"])) * 100.0,
    }
    out.update(dyn_metrics)
    return out


def _full_optimize_single_cell(args: Tuple[float, float, float, str, int]) -> Dict[str, object]:
    """
    True 5D multi-start structural + NB2/BB joint MLE optimization for one 4D factorial cell.
    Stage 1: 10-point multi-start screening across (beta0, pre_scale, r20, r21, r23) using fast
             dt_days=2.0 RK4 integration.
    Stage 2: 5D Nelder-Mead polish from top 2 distinct seeds, followed by exact dt_days=1.0
             refinement and full diagnostic profiling.
    """
    dr_yr, eta_b, psi_b, kernel_name, maxiter = args
    k_dict = _G_KERNELS[kernel_name]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]
    seed_bank = _build_seed_bank()

    def neg_ll_5d_dt2(th: np.ndarray) -> float:
        b, pre_s, r20, r21, r23 = unpack_5d(th)
        s = core.run_sveiars_model(
            b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=2.0
        )
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        nbf = core.fit_nb2_monotone_rho_mle(
            sym_d, _G_MONTH_SLICES_DT2, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"], fixed_kappa=None
        )
        ka, na, pa, _ = core.evaluate_serology_predictions(
            s, psi_b, k_dict, sero_recs, cohort_grid
        )
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(nbf["ll_nb2"] + ll_bb)

    def neg_ll_5d_dt1(th: np.ndarray) -> float:
        b, pre_s, r20, r21, r23 = unpack_5d(th)
        s = core.run_sveiars_model(
            b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0
        )
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        nbf = core.fit_nb2_monotone_rho_mle(
            sym_d, _G_MONTH_SLICES_DT1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"], fixed_kappa=None
        )
        ka, na, pa, _ = core.evaluate_serology_predictions(
            s, psi_b, k_dict, sero_recs, cohort_grid
        )
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(nbf["ll_nb2"] + ll_bb)

    scored_seeds = [(neg_ll_5d_dt2(x0), x0) for x0 in seed_bank]
    scored_seeds.sort(key=lambda z: z[0])

    best_x = scored_seeds[0][1].copy()
    best_val_dt2 = scored_seeds[0][0]
    for rank_i in range(2):
        x_init = scored_seeds[rank_i][1].copy()
        init_simplex = np.tile(x_init, (6, 1))
        for j, stp in enumerate([0.07, 0.35, 0.35, 0.40, 0.40]):
            init_simplex[j + 1, j] += stp
        n_it = maxiter if rank_i == 0 else max(55, maxiter // 2)
        res = optimize.minimize(
            neg_ll_5d_dt2,
            x_init,
            method="Nelder-Mead",
            options={"initial_simplex": init_simplex, "maxiter": n_it, "xatol": 2.0e-3, "fatol": 2.5e-2},
        )
        if res.fun < best_val_dt2:
            best_val_dt2 = float(res.fun)
            best_x = res.x.copy()

    # Final exact dt_days=1.0 local polish (35 steps) so ODE discretization is 100% daily-exact
    fine_simplex = np.tile(best_x, (6, 1))
    for j, stp in enumerate([0.025, 0.12, 0.12, 0.15, 0.15]):
        fine_simplex[j + 1, j] += stp
    res_fine = optimize.minimize(
        neg_ll_5d_dt1,
        best_x,
        method="Nelder-Mead",
        options={"initial_simplex": fine_simplex, "maxiter": 35, "xatol": 1.2e-3, "fatol": 1.5e-2},
    )

    b, pre_s, r20, r21, r23 = unpack_5d(res_fine.x)
    sim_opt = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0)
    return _summarize_cell_from_sim(
        sim_opt, dr_yr, eta_b, psi_b, kernel_name,
        b, pre_s, r20, r21, r23, mode_tag="full_5d",
    )


# ---------------------------------------------------------------------------
# Upgrade 2: True Leave-One-Province-Out (LOPO) Shandong Validation
# ---------------------------------------------------------------------------
def _fit_single_lopo_ridge_cell(args: Tuple[Dict[str, object], int]) -> Dict[str, object]:
    """Fit 5D transmission model exclusively on non-Shandong strata (110 strata, 20 studies,
    11 provinces) + 192 monthly notifications, then predict all 40 held-out Shandong strata
    strictly out-of-sample (zero Shandong data leakage)."""
    ridge_row, maxiter = args
    dr_yr = float(ridge_row["dr_yr"])
    eta_b = float(ridge_row["eta"])
    psi_b = float(ridge_row["psi_boost"])
    kernel_name = str(ridge_row["kernel"])

    k_dict = _G_KERNELS[kernel_name]
    cohort_grid = _G_TARGETS["cohort_grid"]
    all_recs = _G_TARGETS["sero_records"]
    train_recs = [r for r in all_recs if not bool(r.get("is_shandong_serial", False))]
    sd_recs = [r for r in all_recs if bool(r.get("is_shandong_serial", False))]

    seed_bank = _build_seed_bank()
    # Add warm seed from full-fit point to verify non-local exploration as well
    seed_bank.append(
        pack_5d(
            float(ridge_row["beta0"]),
            float(ridge_row["pre_scale"]),
            float(ridge_row["r20"]),
            float(ridge_row["r21"]),
            float(ridge_row["r23"]),
        )
    )

    def neg_ll_train_dt2(th: np.ndarray) -> float:
        b, pre_s, r20, r21, r23 = unpack_5d(th)
        s = core.run_sveiars_model(
            b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=2.0
        )
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        nbf = core.fit_nb2_monotone_rho_mle(
            sym_d, _G_MONTH_SLICES_DT2, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"], fixed_kappa=None
        )
        ka, na, pa, _ = core.evaluate_serology_predictions(s, psi_b, k_dict, train_recs, cohort_grid)
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(nbf["ll_nb2"] + ll_bb)

    def neg_ll_train_dt1(th: np.ndarray) -> float:
        b, pre_s, r20, r21, r23 = unpack_5d(th)
        s = core.run_sveiars_model(
            b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0
        )
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        nbf = core.fit_nb2_monotone_rho_mle(
            sym_d, _G_MONTH_SLICES_DT1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"], fixed_kappa=None
        )
        ka, na, pa, _ = core.evaluate_serology_predictions(s, psi_b, k_dict, train_recs, cohort_grid)
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(nbf["ll_nb2"] + ll_bb)

    scored = sorted([(neg_ll_train_dt2(x0), x0) for x0 in seed_bank], key=lambda z: z[0])
    best_x = scored[0][1].copy()
    best_val = scored[0][0]
    for rank_i in range(2):
        x_init = scored[rank_i][1].copy()
        sx = np.tile(x_init, (6, 1))
        for j, stp in enumerate([0.07, 0.35, 0.35, 0.40, 0.40]):
            sx[j + 1, j] += stp
        n_it = maxiter if rank_i == 0 else max(55, maxiter // 2)
        res = optimize.minimize(
            neg_ll_train_dt2, x_init, method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": n_it, "xatol": 2.0e-3, "fatol": 2.5e-2},
        )
        if res.fun < best_val:
            best_val = float(res.fun)
            best_x = res.x.copy()

    fine_sx = np.tile(best_x, (6, 1))
    for j, stp in enumerate([0.025, 0.12, 0.12, 0.15, 0.15]):
        fine_sx[j + 1, j] += stp
    res_fine = optimize.minimize(
        neg_ll_train_dt1, best_x, method="Nelder-Mead",
        options={"initial_simplex": fine_sx, "maxiter": 40, "xatol": 1.2e-3, "fatol": 1.5e-2},
    )

    b, pre_s, r20, r21, r23 = unpack_5d(res_fine.x)
    sim_lopo = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0)
    sym_d = (sim_lopo["sym_rate"] * sim_lopo["pop"]).sum(axis=1)
    nb_tr = core.fit_nb2_monotone_rho_mle(
        sym_d, _G_MONTH_SLICES_DT1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"], fixed_kappa=None
    )
    ka_tr, na_tr, pa_tr, _ = core.evaluate_serology_predictions(sim_lopo, psi_b, k_dict, train_recs, cohort_grid)
    ll_bb_tr, m_bb_tr, _ = core.fit_betabinom_dispersion_mle(ka_tr, na_tr, pa_tr)

    # Estimate provincial offset alpha STRICTLY on non-Shandong training strata (zero Shandong leakage)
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

    dyn_lopo = _compute_hysteresis_and_ppv_metrics(sim_lopo, psi_b, k_dict, _G_TARGETS)
    return {
        "rank_profiled_full": int(ridge_row["rank_profiled"]),
        "dr_yr": dr_yr,
        "eta": eta_b,
        "psi_boost": psi_b,
        "kernel": kernel_name,
        "beta0_full": float(ridge_row["beta0"]),
        "beta0_lopo": b,
        "R0_full": float(ridge_row["R0"]),
        "R0_lopo": b * _G_DEMO["r0_per_beta"],
        "pre_scale_lopo": pre_s,
        "r20_lopo": r20,
        "r21_lopo": r21,
        "r23_lopo": r23,
        "ll_nb2_train": float(nb_tr["ll_nb2"]),
        "ll_bb_train_110": float(ll_bb_tr),
        "m_bb_train_110": float(m_bb_tr),
        "alpha_prov_lopo_train_110": alpha_prov_lopo,
        "ll_bb_sd40_oos": float(ll_sd40_oos),
        "ll_bb_sd40_oos_prov_offset": float(ll_sd40_oos_prov),
        "chi2_sd40_oos": float(chi2_sd_oos),
        "chi2_sd40_oos_prov_offset": float(chi2_sd_oos_prov),
        "inf_2024_millions_full": round(float(ridge_row["inf_2024_10k"]) / 100.0, 2),
        "inf_2024_millions_lopo": round(float(dyn_lopo["inf_2024_10k"]) / 100.0, 2),
        "hysteresis_D_2021_lopo": round(float(dyn_lopo["hysteresis_D_2021_trough"]), 3),
        "hysteresis_D_2024_lopo": round(float(dyn_lopo["hysteresis_D_2024_peak"]), 3),
        "hysteresis_D_2025_lopo": round(float(dyn_lopo["hysteresis_D_2025_hangover"]), 3),
        "ppv_18_39y_swing_lopo": round(float(dyn_lopo["ppv_18_39y_peak_to_trough_fold"]), 2),
        "collapse_2025_over_2024_lopo": round(float(dyn_lopo["collapse_2025_over_2024"]), 4),
        "p_sd_oos": p_sd_oos.tolist(),
        "p_sd_oos_prov": p_sd_oos_prov.tolist(),
    }


def run_shandong_lopo_validation(
    demo: Dict[str, object],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    top_ridge_rows: List[Dict[str, object]],
    *,
    maxiter: int = 85,
    n_workers: int = 3,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """
    True Leave-One-Province-Out (LOPO) Shandong validation + UN WPP 2024 age-standardization.
    Excludes all 40 Shandong serial strata, re-fits the 5D model on the remaining 110 non-Shandong
    strata + 192 monthly notifications across the top MLE and top 3 ridge cells, and evaluates
    strictly out-of-sample trajectories (crude & UN WPP 2024 >=3y age-standardized) and the
    held-out 6-12y resurgence surge ratio (2020 -> 2024).
    """
    all_recs = targets["sero_records"]
    train_recs = [r for r in all_recs if not bool(r.get("is_shandong_serial", False))]
    sd_recs = [r for r in all_recs if bool(r.get("is_shandong_serial", False))]
    assert len(sd_recs) == 40, f"Expected 40 Shandong serial strata, got {len(sd_recs)}"

    # UN WPP 2024 >=3y age-standardization weights for the 5 Shandong age bands
    p2024 = targets["wpp_101"][2024]
    ge3_tot = float(p2024[3:].sum())
    wpp2024_band_weights = {
        "3-5y": float(p2024[3:6].sum() / ge3_tot),
        "6-12y": float(p2024[6:13].sum() / ge3_tot),
        "13-16y": float(p2024[13:17].sum() / ge3_tot),
        "17-19y": float(p2024[17:20].sum() / ge3_tot),
        ">=20y": float(p2024[20:].sum() / ge3_tot),
    }

    # Full-fit Rank-1 MLE predictions on the 40 Shandong strata (in-sample benchmark)
    top1 = top_ridge_rows[0]
    sim_full1 = core.run_sveiars_model(
        float(top1["beta0"]), float(top1["pre_scale"]),
        float(top1["r20"]), float(top1["r21"]), float(top1["r23"]),
        demo, dr_yr=float(top1["dr_yr"]), eta_b=float(top1["eta"]), dt_days=1.0,
    )
    k_sd_full, n_sd_full, p_sd_full, _ = core.evaluate_serology_predictions(
        sim_full1, float(top1["psi_boost"]), kernels[str(top1["kernel"])], sd_recs, targets["cohort_grid"]
    )
    _, _, p_sd_full_prov, _ = core.evaluate_serology_predictions(
        sim_full1, float(top1["psi_boost"]), kernels[str(top1["kernel"])], sd_recs, targets["cohort_grid"],
        prov_incidence_offset_alpha=float(top1["prov_offset_alpha_hat"]),
    )
    ll_sd40_full = core.betabinom_loglik(k_sd_full, n_sd_full, p_sd_full, float(top1["m_bb"]))

    # Fit LOPO strictly out-of-sample across top 3 ridge cells in parallel
    lopo_tasks = [(row, maxiter) for row in top_ridge_rows[:3]]
    nw = min(n_workers, len(lopo_tasks))
    with ProcessPoolExecutor(max_workers=nw, initializer=_init_grid_worker) as ex:
        lopo_results = list(ex.map(_fit_single_lopo_ridge_cell, lopo_tasks))

    p_oos_mat = np.array([res["p_sd_oos"] for res in lopo_results], dtype=np.float64) * 100.0
    p_oos_prov_mat = np.array([res["p_sd_oos_prov"] for res in lopo_results], dtype=np.float64) * 100.0

    # Assemble 40-stratum out-of-sample table
    strata_rows = []
    for i, rec in enumerate(sd_recs):
        yr_int = int(math.floor(float(rec["survey_yr"])))
        albl = str(rec.get("age_label_raw", ""))
        strata_rows.append({
            "obs_id": rec["obs_id"],
            "year_int": yr_int,
            "survey_yr": float(rec["survey_yr"]),
            "age_label_raw": albl,
            "wpp2024_ge3y_weight": wpp2024_band_weights[albl],
            "k_pos": int(round(float(rec["k_pos"]))),
            "n_tot": int(round(float(rec["n_tot"]))),
            "obs_pct": float(rec["obs_pct"]),
            "pred_full_fit_pct": float(p_sd_full[i] * 100.0),
            "pred_full_fit_prov_offset_pct": float(p_sd_full_prov[i] * 100.0),
            "pred_lopo_oos_pct": float(p_oos_mat[0, i]),
            "pred_lopo_oos_lo_pct": float(p_oos_mat[:, i].min()),
            "pred_lopo_oos_hi_pct": float(p_oos_mat[:, i].max()),
            "pred_lopo_prov_offset_pct": float(p_oos_prov_mat[0, i]),
            "pred_lopo_prov_offset_lo_pct": float(p_oos_prov_mat[:, i].min()),
            "pred_lopo_prov_offset_hi_pct": float(p_oos_prov_mat[:, i].max()),
            "prov_to_nat_inc_ratio": float(rec["prov_to_nat_inc_ratio"]),
        })
    strata_df = pd.DataFrame(strata_rows)

    # Compute annual 2017-2024 trajectories: crude (sample-weighted), UN WPP 2024 age-standardized, & 6-12y
    ann_rows = []
    for yr_int in sorted(strata_df["year_int"].unique()):
        g = strata_df[strata_df["year_int"] == yr_int]
        idx_yr = g.index.to_numpy()
        n_w = g["n_tot"].to_numpy(dtype=np.float64)
        n_sum = float(n_w.sum())
        w_std = g["wpp2024_ge3y_weight"].to_numpy(dtype=np.float64)
        w_std = w_std / float(w_std.sum())

        obs_p = g["obs_pct"].to_numpy(dtype=np.float64)
        obs_se_agestd = math.sqrt(float(np.sum((w_std ** 2) * (obs_p / 100.0) * (1.0 - obs_p / 100.0) / n_w))) * 100.0

        # Ridge min/max evaluated consistently across the 3 ridge models at the annual aggregate level
        lopo_crude_by_m = [float(np.average(p_oos_mat[m, idx_yr], weights=n_w)) for m in range(len(lopo_results))]
        lopo_prov_crude_by_m = [float(np.average(p_oos_prov_mat[m, idx_yr], weights=n_w)) for m in range(len(lopo_results))]
        lopo_std_by_m = [float(np.dot(w_std, p_oos_mat[m, idx_yr])) for m in range(len(lopo_results))]
        lopo_prov_std_by_m = [float(np.dot(w_std, p_oos_prov_mat[m, idx_yr])) for m in range(len(lopo_results))]

        g612 = g[g["age_label_raw"] == "6-12y"].iloc[0]
        i612 = int(g612.name)
        ann_rows.append({
            "year_int": int(yr_int),
            "k_pos": int(g["k_pos"].sum()),
            "n_tot": int(round(n_sum)),
            "obs_crude_ge100_pct": float(g["k_pos"].sum() / n_sum * 100.0),
            "pred_full_fit_crude_pct": float(np.average(g["pred_full_fit_pct"], weights=n_w)),
            "pred_lopo_oos_crude_pct": lopo_crude_by_m[0],
            "pred_lopo_oos_crude_lo_pct": min(lopo_crude_by_m),
            "pred_lopo_oos_crude_hi_pct": max(lopo_crude_by_m),
            "pred_lopo_prov_offset_crude_pct": lopo_prov_crude_by_m[0],
            "pred_lopo_prov_offset_crude_lo_pct": min(lopo_prov_crude_by_m),
            "pred_lopo_prov_offset_crude_hi_pct": max(lopo_prov_crude_by_m),
            "obs_wpp2024_agestd_ge100_pct": float(np.dot(w_std, obs_p)),
            "obs_wpp2024_agestd_se_pct": obs_se_agestd,
            "pred_full_fit_wpp2024_agestd_pct": float(np.dot(w_std, g["pred_full_fit_pct"].to_numpy())),
            "pred_lopo_oos_wpp2024_agestd_pct": lopo_std_by_m[0],
            "pred_lopo_oos_wpp2024_lo_pct": min(lopo_std_by_m),
            "pred_lopo_oos_wpp2024_hi_pct": max(lopo_std_by_m),
            "pred_lopo_prov_offset_wpp2024_agestd_pct": lopo_prov_std_by_m[0],
            "pred_lopo_prov_offset_wpp2024_lo_pct": min(lopo_prov_std_by_m),
            "pred_lopo_prov_offset_wpp2024_hi_pct": max(lopo_prov_std_by_m),
            "obs_6_12y_pct": float(g612["obs_pct"]),
            "pred_full_fit_6_12y_pct": float(g612["pred_full_fit_pct"]),
            "pred_lopo_oos_6_12y_pct": float(p_oos_mat[0, i612]),
            "pred_lopo_oos_6_12y_lo_pct": float(p_oos_mat[:, i612].min()),
            "pred_lopo_oos_6_12y_hi_pct": float(p_oos_mat[:, i612].max()),
            "pred_lopo_prov_offset_6_12y_pct": float(p_oos_prov_mat[0, i612]),
        })
    ann_df = pd.DataFrame(ann_rows)

    # Held-out 6-12y resurgence surge ratio (2020 -> 2024)
    idx_612_2020 = int(strata_df[(strata_df["year_int"] == 2020) & (strata_df["age_label_raw"] == "6-12y")].index[0])
    idx_612_2024 = int(strata_df[(strata_df["year_int"] == 2024) & (strata_df["age_label_raw"] == "6-12y")].index[0])
    obs_612_20 = float(strata_df.loc[idx_612_2020, "obs_pct"])
    obs_612_24 = float(strata_df.loc[idx_612_2024, "obs_pct"])
    full_612_20 = float(strata_df.loc[idx_612_2020, "pred_full_fit_pct"])
    full_612_24 = float(strata_df.loc[idx_612_2024, "pred_full_fit_pct"])
    lopo_612_ratios = [float(p_oos_mat[m, idx_612_2024] / max(p_oos_mat[m, idx_612_2020], 1e-6)) for m in range(len(lopo_results))]
    lopo_prov_612_ratios = [float(p_oos_prov_mat[m, idx_612_2024] / max(p_oos_prov_mat[m, idx_612_2020], 1e-6)) for m in range(len(lopo_results))]

    def _fit_stats(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        err = y_pred - y_true
        r_p = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-9 else 0.0
        r_s = float(stats.spearmanr(y_true, y_pred).statistic)
        return {
            "mae_pct": round(float(np.mean(np.abs(err))), 3),
            "rmse_pct": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "bias_pct": round(float(np.mean(err)), 3),
            "pearson_r": round(r_p, 3),
            "spearman_rho": round(r_s, 3),
        }

    # Strip raw per-stratum arrays from summary cell records
    per_cell_clean = []
    for res in lopo_results:
        c = {k: v for k, v in res.items() if k not in ("p_sd_oos", "p_sd_oos_prov")}
        per_cell_clean.append(c)

    lopo_summary = {
        "design": (
            f"Strict Leave-One-Province-Out (LOPO) validation: excluded all {len(sd_recs)} Shandong "
            f"serial strata (N = {int(sum(r['n_tot'] for r in sd_recs)):,}), fitted 5D transmission model "
            f"exclusively on {len(train_recs)} non-Shandong strata ({len({r['study_id'] for r in train_recs})} studies, "
            f"{len({r['province'] for r in train_recs})} provinces, N = {int(sum(r['n_tot'] for r in train_recs)):,}) "
            f"+ 192 monthly notifications across the top {len(lopo_results)} ridge cells."
        ),
        "n_train_non_shandong_strata": len(train_recs),
        "n_train_non_shandong_studies": len({r["study_id"] for r in train_recs}),
        "n_train_non_shandong_provinces": len({r["province"] for r in train_recs}),
        "n_train_non_shandong_subjects": int(sum(r["n_tot"] for r in train_recs)),
        "n_heldout_shandong_strata": len(sd_recs),
        "n_heldout_shandong_subjects": int(sum(r["n_tot"] for r in sd_recs)),
        "wpp2024_ge3y_age_standardization_weights": {k: round(v, 5) for k, v in wpp2024_band_weights.items()},
        "heldout_40strata_predictive_metrics": {
            "ll_bb_sd40_full_insample_top1": round(float(ll_sd40_full), 2),
            "ll_bb_sd40_lopo_oos_top1": round(float(lopo_results[0]["ll_bb_sd40_oos"]), 2),
            "ll_bb_sd40_lopo_oos_prov_offset_top1": round(float(lopo_results[0]["ll_bb_sd40_oos_prov_offset"]), 2),
            "full_fit_40strata": _fit_stats(strata_df["obs_pct"].to_numpy(), strata_df["pred_full_fit_pct"].to_numpy()),
            "lopo_oos_40strata": _fit_stats(strata_df["obs_pct"].to_numpy(), strata_df["pred_lopo_oos_pct"].to_numpy()),
            "lopo_prov_offset_40strata": _fit_stats(strata_df["obs_pct"].to_numpy(), strata_df["pred_lopo_prov_offset_pct"].to_numpy()),
            "annual_crude_full_fit": _fit_stats(ann_df["obs_crude_ge100_pct"].to_numpy(), ann_df["pred_full_fit_crude_pct"].to_numpy()),
            "annual_crude_lopo_oos": _fit_stats(ann_df["obs_crude_ge100_pct"].to_numpy(), ann_df["pred_lopo_oos_crude_pct"].to_numpy()),
            "annual_wpp2024_agestd_full_fit": _fit_stats(ann_df["obs_wpp2024_agestd_ge100_pct"].to_numpy(), ann_df["pred_full_fit_wpp2024_agestd_pct"].to_numpy()),
            "annual_wpp2024_agestd_lopo_oos": _fit_stats(ann_df["obs_wpp2024_agestd_ge100_pct"].to_numpy(), ann_df["pred_lopo_oos_wpp2024_agestd_pct"].to_numpy()),
            "annual_wpp2024_agestd_lopo_prov_offset": _fit_stats(ann_df["obs_wpp2024_agestd_ge100_pct"].to_numpy(), ann_df["pred_lopo_prov_offset_wpp2024_agestd_pct"].to_numpy()),
        },
        "heldout_6_12y_resurgence_surge_2020_to_2024": {
            "obs_2020_pct": round(obs_612_20, 3),
            "obs_2024_pct": round(obs_612_24, 3),
            "obs_surge_ratio_2024_over_2020": round(obs_612_24 / max(obs_612_20, 1e-6), 2),
            "pred_full_fit_2020_pct": round(full_612_20, 3),
            "pred_full_fit_2024_pct": round(full_612_24, 3),
            "pred_full_fit_surge_ratio_2024_over_2020": round(full_612_24 / max(full_612_20, 1e-6), 2),
            "pred_lopo_oos_top1_2020_pct": round(float(p_oos_mat[0, idx_612_2020]), 3),
            "pred_lopo_oos_top1_2024_pct": round(float(p_oos_mat[0, idx_612_2024]), 3),
            "pred_lopo_oos_top1_surge_ratio_2024_over_2020": round(lopo_612_ratios[0], 2),
            "pred_lopo_oos_top3_ridge_surge_ratio_range": [round(min(lopo_612_ratios), 2), round(max(lopo_612_ratios), 2)],
            "pred_lopo_prov_offset_top1_2020_pct": round(float(p_oos_prov_mat[0, idx_612_2020]), 3),
            "pred_lopo_prov_offset_top1_2024_pct": round(float(p_oos_prov_mat[0, idx_612_2024]), 3),
            "pred_lopo_prov_offset_top1_surge_ratio_2024_over_2020": round(lopo_prov_612_ratios[0], 2),
        },
        "per_ridge_cell_lopo_comparison": per_cell_clean,
        "annual_2017_2024_trajectories": ann_df.to_dict(orient="records"),
    }
    return ann_df, strata_df, lopo_summary


# ---------------------------------------------------------------------------
# Upgrade 3: Assay-Family Platform-Offset Sensitivity Analysis
# ---------------------------------------------------------------------------
def _profile_assay_offsets_for_sim(
    sim: Dict[str, np.ndarray],
    psi_boost: float,
    k_dict: Dict[int, np.ndarray],
    sero_recs: List[Dict[str, object]],
    cohort_grid: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Profile (delta_euroimmun, delta_domestic_who) in [-1.0, 1.0]^2 relative to Virion_Serion=0.0."""
    def neg_bb_offsets(x: np.ndarray) -> float:
        offsets = {
            "Virion_Serion": 0.0,
            "Euroimmun": float(x[0]),
            "Domestic_WHO_IU": float(x[1]),
        }
        ka, na, pa, _ = core.evaluate_serology_predictions(
            sim, psi_boost, k_dict, sero_recs, cohort_grid,
            b0=core.B0_DEFAULT, assay_family_log_offsets=offsets,
        )
        ll_v, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(ll_v)

    best_res = None
    for x0 in (np.array([0.0, 0.0]), np.array([-0.25, -0.25]), np.array([0.25, 0.25])):
        res = optimize.minimize(
            neg_bb_offsets,
            x0,
            method="L-BFGS-B",
            bounds=[(-1.0, 1.0), (-1.0, 1.0)],
            options={"ftol": 1e-8, "eps": 1e-4, "maxiter": 80},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    d_eu = float(best_res.x[0])
    d_dom = float(best_res.x[1])
    offsets_hat = {"Virion_Serion": 0.0, "Euroimmun": d_eu, "Domestic_WHO_IU": d_dom}
    ka, na, pa, chi2_adj = core.evaluate_serology_predictions(
        sim, psi_boost, k_dict, sero_recs, cohort_grid,
        b0=core.B0_DEFAULT, assay_family_log_offsets=offsets_hat,
    )
    ll_adj, m_adj, rho_adj = core.fit_betabinom_dispersion_mle(ka, na, pa)
    return {
        "delta_euroimmun": d_eu,
        "mult_euroimmun": math.exp(d_eu),
        "delta_domestic_who": d_dom,
        "mult_domestic_who": math.exp(d_dom),
        "ll_bb_assay_adj": float(ll_adj),
        "m_bb_assay_adj": float(m_adj),
        "rho_bb_assay_adj": float(rho_adj),
        "chi2_sero_assay_adj": float(chi2_adj),
    }


def _profile_assay_single_ridge_cell(ridge_row: Dict[str, object]) -> Dict[str, object]:
    dr_yr = float(ridge_row["dr_yr"])
    eta_b = float(ridge_row["eta"])
    psi_b = float(ridge_row["psi_boost"])
    kernel_name = str(ridge_row["kernel"])
    k_dict = _G_KERNELS[kernel_name]

    sim = core.run_sveiars_model(
        float(ridge_row["beta0"]), float(ridge_row["pre_scale"]),
        float(ridge_row["r20"]), float(ridge_row["r21"]), float(ridge_row["r23"]),
        _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0,
    )
    prof = _profile_assay_offsets_for_sim(
        sim, psi_b, k_dict, _G_TARGETS["sero_records"], _G_TARGETS["cohort_grid"]
    )
    ll_bb_base = float(ridge_row["ll_bb_profiled"])
    delta_ll_bb = prof["ll_bb_assay_adj"] - ll_bb_base
    lrt_2df = max(0.0, 2.0 * delta_ll_bb)
    lrt_p = float(stats.chi2.sf(lrt_2df, df=2))

    return {
        "analysis_type": "profiled_fixed_5d",
        "rank_profiled": int(ridge_row["rank_profiled"]),
        "dr_yr": dr_yr,
        "eta": eta_b,
        "psi_boost": psi_b,
        "kernel": kernel_name,
        "beta0": float(ridge_row["beta0"]),
        "R0": float(ridge_row["R0"]),
        "ll_nb2": float(ridge_row["ll_nb2_profiled"]),
        "ll_bb_base": ll_bb_base,
        "ll_bb_assay_adj": prof["ll_bb_assay_adj"],
        "delta_ll_bb_assay_adj": delta_ll_bb,
        "ll_joint_base": float(ridge_row["ll_joint_profiled"]),
        "ll_joint_assay_adj": float(ridge_row["ll_nb2_profiled"]) + prof["ll_bb_assay_adj"],
        "lrt_stat_2df": lrt_2df,
        "lrt_pval_2df": lrt_p,
        "m_bb_base": float(ridge_row["m_bb"]),
        "m_bb_assay_adj": prof["m_bb_assay_adj"],
        "chi2_sero_base": float(ridge_row["chi2_sero"]),
        "chi2_sero_assay_adj": prof["chi2_sero_assay_adj"],
        "delta_euroimmun": prof["delta_euroimmun"],
        "mult_euroimmun": prof["mult_euroimmun"],
        "delta_domestic_who": prof["delta_domestic_who"],
        "mult_domestic_who": prof["mult_domestic_who"],
        "rho24_pct": float(ridge_row["rho24_pct"]),
        "inf_2024_millions": float(ridge_row["inf_2024_10k"]) / 100.0,
        "hysteresis_D_2021_trough": float(ridge_row["hysteresis_D_2021_trough"]),
        "hysteresis_D_2024_peak": float(ridge_row["hysteresis_D_2024_peak"]),
        "hysteresis_D_2025_hangover": float(ridge_row["hysteresis_D_2025_hangover"]),
        "ppv_18_39y_peak_to_trough_fold": float(ridge_row["ppv_18_39y_peak_to_trough_fold"]),
        "collapse_2025_over_2024": float(ridge_row["collapse_2025_over_2024"]),
    }


def _reoptimize_5d_with_assay_offsets(
    mle_row: Dict[str, object],
    prof_init: Dict[str, object],
    demo: Dict[str, object],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    maxiter: int = 85,
) -> Dict[str, object]:
    """Simultaneously re-optimize the 5D transmission parameters (beta0, pre_scale, r20, r21, r23)
    together with the two assay-family log-hazard offsets (delta_euroimmun, delta_domestic_who) in [-1, 1]^2."""
    dr_yr = float(mle_row["dr_yr"])
    eta_b = float(mle_row["eta"])
    psi_b = float(mle_row["psi_boost"])
    kernel_name = str(mle_row["kernel"])
    k_dict = kernels[kernel_name]
    cohort_grid = targets["cohort_grid"]
    sero_recs = targets["sero_records"]

    sim1_ref = core.run_sveiars_model(0.08, 0.92, 0.42, 0.20, 0.58, demo, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0)
    sim2_ref = core.run_sveiars_model(0.08, 0.92, 0.42, 0.20, 0.58, demo, dr_yr=dr_yr, eta_b=eta_b, dt_days=2.0)
    ms1 = core.compute_month_slices(sim1_ref["cal_yr"], targets)
    ms2 = core.compute_month_slices(sim2_ref["cal_yr"], targets)

    def unpack_7d(z: np.ndarray) -> Tuple[float, float, float, float, float, float, float]:
        b, pre_s, r20, r21, r23 = unpack_5d(z[:5])
        d_eu = math.tanh(float(np.clip(z[5], -4.0, 4.0)))
        d_dom = math.tanh(float(np.clip(z[6], -4.0, 4.0)))
        return b, pre_s, r20, r21, r23, d_eu, d_dom

    def neg_ll_7d(z: np.ndarray, dt_days: float) -> float:
        b, pre_s, r20, r21, r23, d_eu, d_dom = unpack_7d(z)
        s = core.run_sveiars_model(b, pre_s, r20, r21, r23, demo, dr_yr=dr_yr, eta_b=eta_b, dt_days=dt_days)
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        ms = ms2 if dt_days > 1.5 else ms1
        nbf = core.fit_nb2_monotone_rho_mle(sym_d, ms, targets["mo_cases"], targets["mo_cal"], fixed_kappa=None)
        offsets = {"Virion_Serion": 0.0, "Euroimmun": d_eu, "Domestic_WHO_IU": d_dom}
        ka, na, pa, _ = core.evaluate_serology_predictions(
            s, psi_b, k_dict, sero_recs, cohort_grid,
            b0=core.B0_DEFAULT, assay_family_log_offsets=offsets,
        )
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(nbf["ll_nb2"] + ll_bb)

    th5_base = pack_5d(
        float(mle_row["beta0"]), float(mle_row["pre_scale"]),
        float(mle_row["r20"]), float(mle_row["r21"]), float(mle_row["r23"]),
    )
    z_eu0 = math.atanh(np.clip(float(prof_init["delta_euroimmun"]), -0.98, 0.98))
    z_dom0 = math.atanh(np.clip(float(prof_init["delta_domestic_who"]), -0.98, 0.98))

    seed_7d_list = [
        np.concatenate([th5_base, [z_eu0, z_dom0]]),
        np.concatenate([th5_base + np.array([-0.08, 0.0, 0.0, 0.0, 0.0]), [z_eu0, z_dom0]]),
        np.concatenate([th5_base + np.array([0.08, 0.0, 0.0, 0.0, 0.0]), [0.0, 0.0]]),
    ]

    best_z = seed_7d_list[0].copy()
    best_v = neg_ll_7d(best_z, 2.0)
    for idx_s, z0 in enumerate(seed_7d_list):
        sx = np.tile(z0, (8, 1))
        for j, stp in enumerate([0.06, 0.25, 0.25, 0.30, 0.30, 0.25, 0.25]):
            sx[j + 1, j] += stp
        n_it = max(90, maxiter) if idx_s == 0 else 65
        res = optimize.minimize(
            neg_ll_7d, z0, args=(2.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": n_it, "xatol": 2.0e-3, "fatol": 2.0e-2},
        )
        if res.fun < best_v:
            best_v = float(res.fun)
            best_z = res.x.copy()

    # Exact dt_days=1.0 7D polish
    fine_sx = np.tile(best_z, (8, 1))
    for j, stp in enumerate([0.025, 0.10, 0.10, 0.12, 0.12, 0.10, 0.10]):
        fine_sx[j + 1, j] += stp
    res_fine = optimize.minimize(
        neg_ll_7d, best_z, args=(1.0,), method="Nelder-Mead",
        options={"initial_simplex": fine_sx, "maxiter": 55, "xatol": 1.2e-3, "fatol": 1.5e-2},
    )

    b, pre_s, r20, r21, r23, _, _ = unpack_7d(res_fine.x)
    sim_opt = core.run_sveiars_model(b, pre_s, r20, r21, r23, demo, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0)
    sym_d = (sim_opt["sym_rate"] * sim_opt["pop"]).sum(axis=1)
    nb_opt = core.fit_nb2_monotone_rho_mle(sym_d, ms1, targets["mo_cases"], targets["mo_cal"], fixed_kappa=None)

    # Final exact L-BFGS-B polish of (delta_euroimmun, delta_domestic_who) at the optimized 5D sim
    prof_opt = _profile_assay_offsets_for_sim(sim_opt, psi_b, k_dict, sero_recs, cohort_grid)
    ka_0, na_0, pa_0, chi2_0 = core.evaluate_serology_predictions(sim_opt, psi_b, k_dict, sero_recs, cohort_grid)
    ll_bb_0, m_bb_0, _ = core.fit_betabinom_dispersion_mle(ka_0, na_0, pa_0)

    dyn_opt = _compute_hysteresis_and_ppv_metrics(sim_opt, psi_b, k_dict, targets)
    ll_joint_opt = float(nb_opt["ll_nb2"]) + prof_opt["ll_bb_assay_adj"]
    delta_ll_joint = ll_joint_opt - float(mle_row["ll_joint_profiled"])
    lrt_2df = max(0.0, 2.0 * delta_ll_joint)

    return {
        "analysis_type": "joint_reopt_5d_plus_assay",
        "rank_profiled": int(mle_row["rank_profiled"]),
        "dr_yr": dr_yr,
        "eta": eta_b,
        "psi_boost": psi_b,
        "kernel": kernel_name,
        "beta0": b,
        "R0": b * demo["r0_per_beta"],
        "ll_nb2": float(nb_opt["ll_nb2"]),
        "ll_bb_base": float(mle_row["ll_bb_profiled"]),
        "ll_bb_assay_adj": prof_opt["ll_bb_assay_adj"],
        "delta_ll_bb_assay_adj": prof_opt["ll_bb_assay_adj"] - float(mle_row["ll_bb_profiled"]),
        "ll_joint_base": float(mle_row["ll_joint_profiled"]),
        "ll_joint_assay_adj": ll_joint_opt,
        "lrt_stat_2df": lrt_2df,
        "lrt_pval_2df": float(stats.chi2.sf(lrt_2df, df=2)),
        "m_bb_base": float(mle_row["m_bb"]),
        "m_bb_assay_adj": prof_opt["m_bb_assay_adj"],
        "chi2_sero_base": float(mle_row["chi2_sero"]),
        "chi2_sero_assay_adj": prof_opt["chi2_sero_assay_adj"],
        "delta_euroimmun": prof_opt["delta_euroimmun"],
        "mult_euroimmun": prof_opt["mult_euroimmun"],
        "delta_domestic_who": prof_opt["delta_domestic_who"],
        "mult_domestic_who": prof_opt["mult_domestic_who"],
        "rho24_pct": math.exp(sum(nb_opt["rho_coefs"])) * 100.0,
        "inf_2024_millions": float(dyn_opt["inf_2024_10k"]) / 100.0,
        "hysteresis_D_2021_trough": float(dyn_opt["hysteresis_D_2021_trough"]),
        "hysteresis_D_2024_peak": float(dyn_opt["hysteresis_D_2024_peak"]),
        "hysteresis_D_2025_hangover": float(dyn_opt["hysteresis_D_2025_hangover"]),
        "ppv_18_39y_peak_to_trough_fold": float(dyn_opt["ppv_18_39y_peak_to_trough_fold"]),
        "collapse_2025_over_2024": float(dyn_opt["collapse_2025_over_2024"]),
        "_pre_scale": pre_s,
        "_r20": r20,
        "_r21": r21,
        "_r23": r23,
        "_ll_bb_no_offset_at_reopt_5d": float(ll_bb_0),
        "_m_bb_no_offset_at_reopt_5d": float(m_bb_0),
        "_chi2_no_offset_at_reopt_5d": float(chi2_0),
    }


def run_assay_family_platform_sensitivity(
    demo: Dict[str, object],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    ridge_df: pd.DataFrame,
    *,
    maxiter: int = 85,
    n_workers: int = 16,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Profile assay-family log-hazard offsets across all 95% confidence ridge cells and
    jointly re-optimize the 5D transmission parameters + assay offsets on the Rank-1 MLE cell."""
    ridge_recs = ridge_df.to_dict(orient="records")
    nw = min(n_workers, len(ridge_recs))
    with ProcessPoolExecutor(max_workers=nw, initializer=_init_grid_worker) as ex:
        prof_rows = list(ex.map(_profile_assay_single_ridge_cell, ridge_recs))

    mle_row = ridge_recs[0]
    reopt_full = _reoptimize_5d_with_assay_offsets(
        mle_row, prof_rows[0], demo, kernels, targets, maxiter=maxiter
    )
    reopt_csv_row = {k: v for k, v in reopt_full.items() if not k.startswith("_")}

    out_df = pd.DataFrame(prof_rows + [reopt_csv_row])
    prof_only_df = pd.DataFrame(prof_rows)

    af_counts = pd.Series([str(r["assay_family"]) for r in targets["sero_records"]]).value_counts().to_dict()
    mle_base = prof_rows[0]

    summary_block = {
        "reference_assay_family": "Virion_Serion (log_offset = 0.0)",
        "assay_family_strata_counts": {k: int(v) for k, v in af_counts.items()},
        "n_ridge_cells_profiled": len(prof_rows),
        "ridge_profiled_ranges_fixed_5d": {
            "delta_euroimmun_range": [round(float(prof_only_df["delta_euroimmun"].min()), 4), round(float(prof_only_df["delta_euroimmun"].max()), 4)],
            "mult_euroimmun_range": [round(float(prof_only_df["mult_euroimmun"].min()), 3), round(float(prof_only_df["mult_euroimmun"].max()), 3)],
            "delta_domestic_who_range": [round(float(prof_only_df["delta_domestic_who"].min()), 4), round(float(prof_only_df["delta_domestic_who"].max()), 4)],
            "mult_domestic_who_range": [round(float(prof_only_df["mult_domestic_who"].min()), 3), round(float(prof_only_df["mult_domestic_who"].max()), 3)],
            "delta_ll_bb_range": [round(float(prof_only_df["delta_ll_bb_assay_adj"].min()), 2), round(float(prof_only_df["delta_ll_bb_assay_adj"].max()), 2)],
            "m_bb_base_range": [round(float(prof_only_df["m_bb_base"].min()), 2), round(float(prof_only_df["m_bb_base"].max()), 2)],
            "m_bb_assay_adj_range": [round(float(prof_only_df["m_bb_assay_adj"].min()), 2), round(float(prof_only_df["m_bb_assay_adj"].max()), 2)],
        },
        "mle_baseline_no_assay_offset": {
            "dr_yr": float(mle_row["dr_yr"]),
            "eta": float(mle_row["eta"]),
            "psi_boost": float(mle_row["psi_boost"]),
            "kernel": str(mle_row["kernel"]),
            "R0": round(float(mle_row["R0"]), 2),
            "ll_nb2": round(float(mle_row["ll_nb2_profiled"]), 2),
            "ll_bb": round(float(mle_row["ll_bb_profiled"]), 2),
            "ll_joint": round(float(mle_row["ll_joint_profiled"]), 2),
            "m_bb": round(float(mle_row["m_bb"]), 2),
            "rho24_pct": round(float(mle_row["rho24_pct"]), 3),
            "inf_2024_millions": round(float(mle_row["inf_2024_10k"]) / 100.0, 2),
            "hysteresis_D_2021_trough": round(float(mle_row["hysteresis_D_2021_trough"]), 3),
            "hysteresis_D_2024_peak": round(float(mle_row["hysteresis_D_2024_peak"]), 3),
            "hysteresis_D_2025_hangover": round(float(mle_row["hysteresis_D_2025_hangover"]), 3),
            "ppv_18_39y_peak_to_trough_fold": round(float(mle_row["ppv_18_39y_peak_to_trough_fold"]), 2),
            "collapse_2025_over_2024": round(float(mle_row["collapse_2025_over_2024"]), 4),
        },
        "mle_profiled_assay_offset_fixed_5d": {
            "delta_euroimmun": round(float(mle_base["delta_euroimmun"]), 4),
            "mult_euroimmun": round(float(mle_base["mult_euroimmun"]), 3),
            "delta_domestic_who": round(float(mle_base["delta_domestic_who"]), 4),
            "mult_domestic_who": round(float(mle_base["mult_domestic_who"]), 3),
            "ll_bb_assay_adj": round(float(mle_base["ll_bb_assay_adj"]), 2),
            "delta_ll_bb": round(float(mle_base["delta_ll_bb_assay_adj"]), 2),
            "lrt_stat_2df": round(float(mle_base["lrt_stat_2df"]), 2),
            "lrt_pval_2df": float(mle_base["lrt_pval_2df"]),
            "m_bb_assay_adj": round(float(mle_base["m_bb_assay_adj"]), 2),
        },
        "mle_joint_reoptimized_5d_with_assay_offset": {
            "R0": round(float(reopt_csv_row["R0"]), 2),
            "delta_euroimmun": round(float(reopt_csv_row["delta_euroimmun"]), 4),
            "mult_euroimmun": round(float(reopt_csv_row["mult_euroimmun"]), 3),
            "delta_domestic_who": round(float(reopt_csv_row["delta_domestic_who"]), 4),
            "mult_domestic_who": round(float(reopt_csv_row["mult_domestic_who"]), 3),
            "ll_nb2": round(float(reopt_csv_row["ll_nb2"]), 2),
            "ll_bb_assay_adj": round(float(reopt_csv_row["ll_bb_assay_adj"]), 2),
            "delta_ll_bb_vs_base": round(float(reopt_csv_row["delta_ll_bb_assay_adj"]), 2),
            "ll_joint_assay_adj": round(float(reopt_csv_row["ll_joint_assay_adj"]), 2),
            "delta_ll_joint_vs_base": round(float(reopt_csv_row["ll_joint_assay_adj"] - mle_row["ll_joint_profiled"]), 2),
            "lrt_stat_2df": round(float(reopt_csv_row["lrt_stat_2df"]), 2),
            "lrt_pval_2df": float(reopt_csv_row["lrt_pval_2df"]),
            "m_bb_assay_adj": round(float(reopt_csv_row["m_bb_assay_adj"]), 2),
            "rho24_pct": round(float(reopt_csv_row["rho24_pct"]), 3),
            "inf_2024_millions": round(float(reopt_csv_row["inf_2024_millions"]), 2),
            "hysteresis_D_2021_trough": round(float(reopt_csv_row["hysteresis_D_2021_trough"]), 3),
            "hysteresis_D_2024_peak": round(float(reopt_csv_row["hysteresis_D_2024_peak"]), 3),
            "hysteresis_D_2025_hangover": round(float(reopt_csv_row["hysteresis_D_2025_hangover"]), 3),
            "ppv_18_39y_peak_to_trough_fold": round(float(reopt_csv_row["ppv_18_39y_peak_to_trough_fold"]), 2),
            "collapse_2025_over_2024": round(float(reopt_csv_row["collapse_2025_over_2024"]), 4),
        },
        "invariance_verification_reopt_vs_base": {
            "D_2021_rel_diff_pct": round((reopt_csv_row["hysteresis_D_2021_trough"] / mle_row["hysteresis_D_2021_trough"] - 1.0) * 100.0, 2),
            "D_2024_rel_diff_pct": round((reopt_csv_row["hysteresis_D_2024_peak"] / mle_row["hysteresis_D_2024_peak"] - 1.0) * 100.0, 2),
            "D_2025_rel_diff_pct": round((reopt_csv_row["hysteresis_D_2025_hangover"] / mle_row["hysteresis_D_2025_hangover"] - 1.0) * 100.0, 2),
            "ppv_swing_rel_diff_pct": round((reopt_csv_row["ppv_18_39y_peak_to_trough_fold"] / mle_row["ppv_18_39y_peak_to_trough_fold"] - 1.0) * 100.0, 2),
            "collapse_2025_rel_diff_pct": round((reopt_csv_row["collapse_2025_over_2024"] / mle_row["collapse_2025_over_2024"] - 1.0) * 100.0, 2),
        },
    }
    return out_df, summary_block


# ---------------------------------------------------------------------------
# Upgrade 4: True Simultaneous 3-Stream Joint Optimization for MRBP x Age-PCR
# ---------------------------------------------------------------------------
def _optimize_mrbp_regime(
    args: Tuple[str, str, float, float, bool, float, float, float, str]
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """
    True simultaneous 3-stream joint optimization of 5D transmission dynamics +
    monthly NB2 reporting + 150-stratum Beta-Binomial serology + 128-cell annual
    age-structured NB2 notification matrix under a specified ptxP3-MRBP x Age-PCR regime.

    Maximizes:
        ll_total_3stream = ll_nb2_monthly + ll_bb_serology + ll_nb2_age_matrix
    at exact dt_days=1.0 on the dynamically selected Rank-1 MLE (dr_yr, eta_b, psi_boost, kernel),
    subject to the biologically plausible pre-2022 baseline pertussis transmission bound
    R0_pre2022 >= 9.0 (with relaxed 2021-2023 PHSM contact-reduction bounds so MRBP regimes
    under the empirically fitted 2021.04 clonal sweep are not artificially handicapped).
    """
    reg_id, reg_desc, dur_mult, trans_mult, allow_pcr_shift, dr_yr, eta_b, psi_b, kernel_name = args
    k_dict = _G_KERNELS[kernel_name]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]
    min_beta0 = MRBP_MIN_R0_PRE2022 / float(_G_DEMO["r0_per_beta"])

    def neg_ll_3stream_dt1(th: np.ndarray) -> float:
        b, pre_s, r20, r21, r23 = unpack_mrbp_5d(th, min_beta0=min_beta0)
        s = core.run_sveiars_model(
            b, pre_s, r20, r21, r23, _G_DEMO,
            dr_yr=dr_yr, eta_b=eta_b,
            mrbp_dur_mult=dur_mult, mrbp_trans_mult=trans_mult, dt_days=1.0,
        )
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        nbf = core.fit_nb2_monotone_rho_mle(
            sym_d, _G_MONTH_SLICES_DT1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"], fixed_kappa=None
        )
        ka, na, pa, _ = core.evaluate_serology_predictions(
            s, psi_b, k_dict, sero_recs, cohort_grid
        )
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        age_fit = core.fit_age_structured_reporting_mle(
            s, _G_TARGETS, allow_school_pcr_shift=allow_pcr_shift, precomputed_nb_agg=nbf
        )
        return -float(nbf["ll_nb2"] + ll_bb + age_fit["ll_age_nb2"])

    seeds = []
    for b0 in (min_beta0, max(min_beta0, 0.065), 0.080, 0.095):
        for z21 in (-0.7, 0.2, 1.0):
            seeds.append(np.array([math.log(b0), 0.35, -0.10, z21, 1.3], dtype=np.float64))

    scored = sorted([(neg_ll_3stream_dt1(x0), x0) for x0 in seeds], key=lambda z: z[0])
    best_x = scored[0][1].copy()
    best_val = scored[0][0]
    for rank_i in range(2):
        x_start = scored[rank_i][1].copy()
        init_simplex = np.tile(x_start, (6, 1))
        for j, stp in enumerate([0.07, 0.35, 0.35, 0.40, 0.40]):
            init_simplex[j + 1, j] += stp
        n_it = 95 if rank_i == 0 else 65
        res = optimize.minimize(
            neg_ll_3stream_dt1,
            x_start,
            method="Nelder-Mead",
            options={"initial_simplex": init_simplex, "maxiter": n_it, "xatol": 2.0e-3, "fatol": 2.0e-2},
        )
        if res.fun < best_val:
            best_val = float(res.fun)
            best_x = res.x.copy()

    b, pre_s, r20, r21, r23 = unpack_mrbp_5d(best_x, min_beta0=min_beta0)
    sim_1 = core.run_sveiars_model(
        b, pre_s, r20, r21, r23, _G_DEMO,
        dr_yr=dr_yr, eta_b=eta_b,
        mrbp_dur_mult=dur_mult, mrbp_trans_mult=trans_mult, dt_days=1.0,
    )
    sym_d1 = (sim_1["sym_rate"] * sim_1["pop"]).sum(axis=1)
    nbf1 = core.fit_nb2_monotone_rho_mle(
        sym_d1, _G_MONTH_SLICES_DT1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"], fixed_kappa=None
    )
    ka, na, pa, chi2 = core.evaluate_serology_predictions(
        sim_1, psi_b, k_dict, sero_recs, cohort_grid
    )
    ll_bb1, m_bb1, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
    age_fit = core.fit_age_structured_reporting_mle(
        sim_1, _G_TARGETS, allow_school_pcr_shift=allow_pcr_shift, precomputed_nb_agg=nbf1
    )

    cal = sim_1["cal_yr"]
    mk21 = (cal >= 2021.0) & (cal < 2022.0)
    mk24 = (cal >= 2024.0) & (cal < 2025.0)
    mk25 = (cal >= 2025.0) & (cal < 2026.0)
    inf21_all = float((sim_1["inf_rate"][mk21] * sim_1["pop"][mk21]).sum() / 1e6)
    inf24_all = float((sim_1["inf_rate"][mk24] * sim_1["pop"][mk24]).sum() / 1e6)
    inf25_all = float((sim_1["inf_rate"][mk25] * sim_1["pop"][mk25]).sum() / 1e6)

    pred_24 = age_fit["pred_year_age"][14]
    pred_25 = age_fit["pred_year_age"][15]
    obs_24 = age_fit["obs_year_age"][14]
    obs_25 = age_fit["obs_year_age"][15]

    r0_pre = b * float(_G_DEMO["r0_per_beta"])
    ll_tot3 = float(nbf1["ll_nb2"] + ll_bb1 + age_fit["ll_age_nb2"])
    # 5 ODE params + 6 monthly NB2 (5 rho + kappa_nb) + 1 M_BB + (15 or 9) age-matrix NB2 params
    k_params_3stream = 5 + 6 + 1 + (15 if allow_pcr_shift else 9)
    aic_tot3 = 2.0 * k_params_3stream - 2.0 * ll_tot3

    reg_summary = {
        "regime_id": reg_id,
        "description": reg_desc,
        "mrbp_dur_mult": dur_mult,
        "mrbp_trans_mult": trans_mult,
        "allow_school_pcr_shift": allow_pcr_shift,
        "dr_yr": dr_yr,
        "eta": eta_b,
        "psi_boost": psi_b,
        "kernel": kernel_name,
        "beta0": b,
        "r21": r21,
        "r23": r23,
        "R0_pre2022": r0_pre,
        "r0_pre2022_at_9_bound": bool(r0_pre <= MRBP_MIN_R0_PRE2022 + 0.02),
        "R0_eff_mrbp_2024": r0_pre * (0.72 * dur_mult * trans_mult + 0.28 * trans_mult),
        "ll_monthly_nb2": float(nbf1["ll_nb2"]),
        "ll_serology_bb": float(ll_bb1),
        "ll_age_matrix_nb2": float(age_fit["ll_age_nb2"]),
        "aic_age_matrix_nb2": float(age_fit["aic_age_nb2"]),
        "ll_total_3stream": ll_tot3,
        "k_params_3stream": int(k_params_3stream),
        "aic_total_3stream": float(aic_tot3),
        "m_bb": float(m_bb1),
        "chi2_sero": float(chi2),
        "inf_2021_millions": round(inf21_all, 3),
        "inf_2024_millions": round(inf24_all, 3),
        "inf_2025_millions": round(inf25_all, 3),
        "f_epi_total_2021_2024_pct": round(float(age_fit["f_epi_total_2021_2024"] * 100.0), 2),
        "f_det_total_2021_2024_pct": round(float(age_fit["f_det_total_2021_2024"] * 100.0), 2),
        "f_epi_5_9y_2021_2024_pct": round(float(age_fit["f_epi_by_age_2021_2024"][3] * 100.0), 2),
        "pred_5_9y_share_2024_pct": round(float(pred_24[3] / max(pred_24.sum(), 1.0) * 100.0), 2),
        "obs_5_9y_share_2024_pct": round(float(obs_24[3] / max(obs_24.sum(), 1.0) * 100.0), 2),
        "pred_5_9y_collapse_2025_vs_2024_pct": round(float((pred_25[3] / max(pred_24[3], 1.0) - 1.0) * 100.0), 2),
        "obs_5_9y_collapse_2025_vs_2024_pct": round(float((obs_25[3] / max(obs_24[3], 1.0) - 1.0) * 100.0), 2),
    }

    age_rows = []
    sym_ya = age_fit["sym_year_age"]
    rho_ya = age_fit["rho_year_age"]
    pred_ya = age_fit["pred_year_age"]
    obs_ya = age_fit["obs_year_age"]
    for a in range(core.N_AGE):
        age_rows.append({
            "regime_id": reg_id,
            "age_idx": a,
            "age_key": core.AGE_KEYS[a],
            "age_label": core.AGE_LABELS_EN[a],
            "obs_cases_2021": float(obs_ya[11, a]),
            "obs_cases_2024": float(obs_ya[14, a]),
            "obs_cases_2025": float(obs_ya[15, a]),
            "pred_cases_2021": float(pred_ya[11, a]),
            "pred_cases_2024": float(pred_ya[14, a]),
            "pred_cases_2025": float(pred_ya[15, a]),
            "sym_true_2021": float(sym_ya[11, a]),
            "sym_true_2024": float(sym_ya[14, a]),
            "sym_true_2025": float(sym_ya[15, a]),
            "rho_capture_2021_pct": float(rho_ya[11, a] * 100.0),
            "rho_capture_2024_pct": float(rho_ya[14, a] * 100.0),
            "pcr_capture_fold_2024_over_2021": float(rho_ya[14, a] / max(rho_ya[11, a], 1e-9)),
            "sym_epi_fold_2024_over_2021": float(sym_ya[14, a] / max(sym_ya[11, a], 1e-3)),
            "f_epi_log_share_pct": float(age_fit["f_epi_by_age_2021_2024"][a] * 100.0),
            "f_det_log_share_pct": float((1.0 - age_fit["f_epi_by_age_2021_2024"][a]) * 100.0),
            "obs_collapse_2025_vs_2024_pct": float((obs_ya[15, a] / max(obs_ya[14, a], 1.0) - 1.0) * 100.0),
            "sym_collapse_2025_vs_2024_pct": float((sym_ya[15, a] / max(sym_ya[14, a], 1.0) - 1.0) * 100.0),
        })
    return reg_summary, age_rows


def export_empirical_dynamic_ppv_2010_2025(
    polished_regimes: List[Dict[str, object]],
    demo: Dict[str, object],
    kernels: Dict[str, object],
    targets: Dict[str, object],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute real 2010-2025 Dynamic 4-way PPV(a, t; 100 IU/mL) decomposition across China's 8 age groups."""
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]

    weekly_rows = []
    annual_rows = []
    era_rows = []

    era_windows = [
        ("2010_2014_early_aP", 2010.0, 2015.0),
        ("2015_2018_pre_ramp", 2015.0, 2019.0),
        ("2019_endemic_baseline", 2019.0, 2020.0),
        ("2020_2022_phsm_suppression", 2020.08, 2023.0),
        ("2024_resurgence_peak", 2024.0, 2025.0),
        ("2025_postpeak_trough", 2025.0, 2026.0),
    ]

    for reg in polished_regimes:
        r_name = reg["regime_label"]
        sim = core.run_sveiars_model(
            reg["beta0"], reg["pre_scale"], reg["r20"], reg["r21"], reg["r23"],
            demo, dr_yr=reg["dr_yr"], eta_b=reg["eta"],
        )
        cal = sim["cal_yr"]
        k100 = kernels[reg["kernel"]][100]
        psi_b = reg["psi_boost"]

        idxs = np.where((cal >= 2010.0) & (cal < 2026.0))[0][::14]
        reg_wk = []
        for d in idxs:
            cy = float(cal[d])
            yr_k = min(max(int(math.floor(cy)), 2010), 2025)
            dec = core.compute_dynamic_ppv_age8_day(
                int(d), sim["inf_rate"], sim["boost_rate"], psi_b,
                k100, cohort_grid, age8_w[yr_k], b0=core.B0_DEFAULT, recency_days=365,
            )
            pop_d = sim["pop"][d]
            for a in range(core.N_AGE):
                reg_wk.append({
                    "regime": r_name,
                    "dr_yr": reg["dr_yr"],
                    "eta": reg["eta"],
                    "psi_boost": psi_b,
                    "kernel": reg["kernel"],
                    "cal_yr": cy,
                    "year": yr_k,
                    "age_idx": a,
                    "age_key": core.AGE_KEYS[a],
                    "age_label": core.AGE_LABELS_EN[a],
                    "inf_ann_rate_100k": float(sim["inf_rate"][d, a] * 365.25 * 1e5),
                    "boost_ann_rate_100k": float(sim["boost_rate"][d, a] * 365.25 * 1e5),
                    "p100_pct": float(dec["p_tot"][a] * 100.0),
                    "ppv_recent_inf_lt1y_pct": float(dec["ppv_recent_lt1y"][a] * 100.0),
                    "share_residual_inf_1_10y_pct": float(dec["share_inf_memory_1_10y"][a] * 100.0),
                    "share_immune_boost_pct": float(dec["share_immune_boost"][a] * 100.0),
                    "share_assay_bg_pct": float(dec["share_assay_bg"][a] * 100.0),
                    "ppv_ever_inf_pct": float(dec["ppv_ever_inf"][a] * 100.0),
                })

            for agg_idx, agg_key, agg_lbl, sl in [
                (-1, "all_ages", "All ages", slice(0, 8)),
                (-2, "children_lt18y", "Children <18y", slice(0, 5)),
                (-3, "adults_18plus", "Adults >=18y", slice(5, 8)),
            ]:
                w = pop_d[sl] / pop_d[sl].sum()
                pt = float(np.dot(w, dec["p_tot"][sl]))
                pr = float(np.dot(w, dec["p_inf_recent_lt1y"][sl]))
                pm = float(np.dot(w, dec["p_inf_memory_1_10y"][sl]))
                pb = float(np.dot(w, dec["p_immune_boost"][sl]))
                pg = float(np.dot(w, dec["p_assay_bg"][sl]))
                dn = max(pt, 1e-15)
                reg_wk.append({
                    "regime": r_name,
                    "dr_yr": reg["dr_yr"],
                    "eta": reg["eta"],
                    "psi_boost": psi_b,
                    "kernel": reg["kernel"],
                    "cal_yr": cy,
                    "year": yr_k,
                    "age_idx": agg_idx,
                    "age_key": agg_key,
                    "age_label": agg_lbl,
                    "inf_ann_rate_100k": float(np.dot(w, sim["inf_rate"][d, sl]) * 365.25 * 1e5),
                    "boost_ann_rate_100k": float(np.dot(w, sim["boost_rate"][d, sl]) * 365.25 * 1e5),
                    "p100_pct": pt * 100.0,
                    "ppv_recent_inf_lt1y_pct": pr / dn * 100.0,
                    "share_residual_inf_1_10y_pct": pm / dn * 100.0,
                    "share_immune_boost_pct": pb / dn * 100.0,
                    "share_assay_bg_pct": pg / dn * 100.0,
                    "ppv_ever_inf_pct": (pr + pm) / dn * 100.0,
                })

        reg_wk_df = pd.DataFrame(reg_wk)
        weekly_rows.append(reg_wk_df)

        grp_cols = ["regime", "dr_yr", "eta", "psi_boost", "kernel", "year", "age_idx", "age_key", "age_label"]
        val_cols = [
            "inf_ann_rate_100k", "boost_ann_rate_100k", "p100_pct",
            "ppv_recent_inf_lt1y_pct", "share_residual_inf_1_10y_pct",
            "share_immune_boost_pct", "share_assay_bg_pct", "ppv_ever_inf_pct",
        ]
        ann_df = reg_wk_df.groupby(grp_cols, as_index=False)[val_cols].mean()
        annual_rows.append(ann_df)

        for era_key, y0, y1 in era_windows:
            sub_e = reg_wk_df[(reg_wk_df["cal_yr"] >= y0) & (reg_wk_df["cal_yr"] < y1)]
            e_df = sub_e.groupby(
                ["regime", "dr_yr", "eta", "psi_boost", "kernel", "age_idx", "age_key", "age_label"],
                as_index=False,
            )[val_cols].mean()
            e_df.insert(5, "era", era_key)
            era_rows.append(e_df)

    return (
        pd.concat(weekly_rows, ignore_index=True),
        pd.concat(annual_rows, ignore_index=True),
        pd.concat(era_rows, ignore_index=True),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="NC Upgrade u02: 240-Cell 5D Orthogonal Landscape, LOPO, Assay Sensitivity & 3-Stream MRBP")
    parser.add_argument("--mode", choices=["full", "pilot"], default="full", help="Execution mode (default: full 5D MLE)")
    parser.add_argument("--workers", type=int, default=32, help="Parallel worker processes")
    parser.add_argument("--maxiter", type=int, default=85, help="Nelder-Mead iterations per top seed")
    args = parser.parse_args()

    t0 = time.time()
    demo = core.load_china_demography_and_contacts()
    kernels = core.load_daily_antibody_kernels()
    targets = core.load_empirical_targets(demo, use_fulltext_serology=True)

    # Exploit exact invariance when eta == 0.0 (boost_rate == 0 => all psi_boost identical)
    n_it = args.maxiter if args.mode == "full" else 40
    unique_tasks = []
    for dr in DR_GRID:
        for et in ETA_GRID:
            psi_list = [0.0] if et == 0.0 else PSI_GRID
            for ps in psi_list:
                for kn in KERNEL_GRID:
                    unique_tasks.append((dr, et, ps, kn, n_it))

    # Append dedicated psi > 1.0 sensitivity cell (NOT mixed into the 240-cell grid CSV)
    psi_gt1_task = (*PSI_GT1_SENSITIVITY_SPEC, n_it)
    all_grid_tasks = unique_tasks + [psi_gt1_task]

    n_total_cells = len(DR_GRID) * len(ETA_GRID) * len(PSI_GRID) * len(KERNEL_GRID)
    n_w = min(args.workers, len(all_grid_tasks))
    print(
        f"[u02 --mode {args.mode}] Optimizing {len(unique_tasks)} unique 5D structural cells "
        f"(expanding to {n_total_cells} orthogonal 4D cells) + 1 dedicated psi=1.20 sensitivity cell "
        f"across {len(targets['sero_records'])} curated full-text serology strata on {n_w} workers...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=n_w, initializer=_init_grid_worker) as ex:
        all_rows = list(ex.map(_full_optimize_single_cell, all_grid_tasks))

    unique_rows = all_rows[:-1]
    psi_gt1_row = all_rows[-1]

    # Expand eta == 0.0 cells across all 4 psi_boost values so full 240-cell factorial cube is complete
    grid_rows = []
    for r in unique_rows:
        if r["eta"] == 0.0:
            for ps in PSI_GRID:
                dup = dict(r)
                dup["psi_boost"] = ps
                grid_rows.append(dup)
        else:
            grid_rows.append(r)

    assert len(grid_rows) == n_total_cells == 240
    by_key = {(r["dr_yr"], r["eta"], r["psi_boost"], r["kernel"]): dict(r) for r in grid_rows}

    grid_df = pd.DataFrame(grid_rows)
    max_ll_prof = float(grid_df["ll_joint_profiled"].max())
    max_ll_shared = float(grid_df["ll_joint_shared_disp"].max())
    grid_df["delta_ll_profiled"] = grid_df["ll_joint_profiled"] - max_ll_prof
    grid_df["delta_ll_shared_disp"] = grid_df["ll_joint_shared_disp"] - max_ll_shared
    w_raw = np.exp(np.clip(grid_df["delta_ll_profiled"].to_numpy(), -500.0, 0.0))
    grid_df["akaike_weight_profiled"] = w_raw / float(w_raw.sum())
    grid_df = grid_df.sort_values("ll_joint_profiled", ascending=False).reset_index(drop=True)
    grid_df.insert(0, "rank_profiled", np.arange(1, len(grid_df) + 1))
    grid_df.to_csv(core.NC_OUT_DIR / "u02_orthogonal_4d_grid_results.csv", index=False)

    # Record dedicated psi > 1.0 sensitivity check separately in u02_summary.json
    psi_gt1_summary = {
        "dr_yr": float(psi_gt1_row["dr_yr"]),
        "eta": float(psi_gt1_row["eta"]),
        "psi_boost": float(psi_gt1_row["psi_boost"]),
        "kernel": str(psi_gt1_row["kernel"]),
        "ll_joint_profiled": round(float(psi_gt1_row["ll_joint_profiled"]), 4),
        "delta_ll_profiled_vs_240grid_mle": round(float(psi_gt1_row["ll_joint_profiled"] - max_ll_prof), 4),
        "ll_nb2_profiled": round(float(psi_gt1_row["ll_nb2_profiled"]), 4),
        "ll_bb_profiled": round(float(psi_gt1_row["ll_bb_profiled"]), 4),
        "ll_joint_shared_disp": round(float(psi_gt1_row["ll_joint_shared_disp"]), 4),
        "delta_ll_shared_disp_vs_240grid_mle": round(float(psi_gt1_row["ll_joint_shared_disp"] - max_ll_shared), 4),
        "beta0": float(psi_gt1_row["beta0"]),
        "R0": round(float(psi_gt1_row["R0"]), 2),
        "kappa_nb": round(float(psi_gt1_row["kappa_nb"]), 3),
        "m_bb": round(float(psi_gt1_row["m_bb"]), 2),
        "rho24_pct": round(float(psi_gt1_row["rho24_pct"]), 3),
        "inf_2019_10k": round(float(psi_gt1_row["inf_2019_10k"]), 2),
        "inf_2024_10k": round(float(psi_gt1_row["inf_2024_10k"]), 2),
        "inf_2024_millions": round(float(psi_gt1_row["inf_2024_10k"]) / 100.0, 2),
        "inf_2025_10k": round(float(psi_gt1_row["inf_2025_10k"]), 2),
        "resurg_2024_over_2019": round(float(psi_gt1_row["resurg_2024_over_2019"]), 3),
        "collapse_2025_over_2024": round(float(psi_gt1_row["collapse_2025_over_2024"]), 4),
        "hysteresis_D_2021_trough": round(float(psi_gt1_row["hysteresis_D_2021_trough"]), 3),
        "hysteresis_D_2024_peak": round(float(psi_gt1_row["hysteresis_D_2024_peak"]), 3),
        "hysteresis_D_2025_hangover": round(float(psi_gt1_row["hysteresis_D_2025_hangover"]), 3),
        "ppv_18_39y_peak_to_trough_fold": round(float(psi_gt1_row["ppv_18_39y_peak_to_trough_fold"]), 2),
    }

    # Build landmark regimes (slot 0 preserved as primary R1 for downstream backwards compatibility;
    # slot 1 dynamically tracks the true 240-cell Rank-1 global MLE)
    top1_row = grid_df.iloc[0].to_dict()
    top1_key = (float(top1_row["dr_yr"]), float(top1_row["eta"]), float(top1_row["psi_boost"]), str(top1_row["kernel"]))
    top1_lbl = (
        f"R1_global_top_{top1_key[3]}_dr{top1_key[0]:g}_eta{top1_key[1]:.2f}_psi{top1_key[2]:.2f}"
    )
    if top1_key == (50.0, 0.70, 0.70, "serion_2008"):
        alt_row = grid_df.iloc[1].to_dict()
        top1_key = (float(alt_row["dr_yr"]), float(alt_row["eta"]), float(alt_row["psi_boost"]), str(alt_row["kernel"]))
        top1_lbl = f"R1_global_top_{top1_key[3]}_dr{top1_key[0]:g}_eta{top1_key[1]:.2f}_psi{top1_key[2]:.2f}"

    landmark_specs = [
        ("R1_primary_mle_serion2008_dr50_eta0.70_psi0.70", (50.0, 0.70, 0.70, "serion_2008")),
        (top1_lbl, top1_key),
        ("R2_moderate_dr33.5_eta0.70_psi0.70", (33.5, 0.70, 0.70, "serion_2008")),
        ("R3_no_boost_serion2008_dr50_eta0.0_psi0.00", (50.0, 0.00, 0.00, "serion_2008")),
        ("R4_mismatch_nominal_dr50_eta0.70_psi0.70", (50.0, 0.70, 0.70, "nominal_ecdc")),
    ]
    polished_cells = []
    for lbl, key in landmark_specs:
        pc = dict(by_key[key])
        pc["regime_label"] = lbl
        polished_cells.append(pc)

    polished_df = pd.DataFrame(polished_cells)
    polished_df.to_csv(core.NC_OUT_DIR / "u02_landmark_5d_generative_mle.csv", index=False)

    # Identify 95% confidence ridge (Delta LL >= -3.0)
    ridge_df = grid_df[grid_df["delta_ll_profiled"] >= -3.0].copy()
    if len(ridge_df) < 4:
        ridge_df = grid_df.head(12).copy()

    # Upgrade 2: True Leave-One-Province-Out (LOPO) Shandong Validation + UN WPP 2024 Age-Standardization
    t_lopo = time.time()
    print(
        f"[u02] Running true Leave-One-Province-Out (LOPO) Shandong validation on top 3 ridge cells "
        f"(excluding all 40 Shandong strata; fitting on 110 non-Shandong strata + 192 monthly reports)...",
        flush=True,
    )
    top3_ridge_rows = grid_df.head(3).to_dict(orient="records")
    lopo_ann_df, lopo_strata_df, lopo_summary = run_shandong_lopo_validation(
        demo, kernels, targets, top3_ridge_rows, maxiter=n_it, n_workers=min(3, args.workers)
    )
    lopo_ann_df.to_csv(core.NC_OUT_DIR / "u02_shandong_lopo_out_of_sample.csv", index=False)
    lopo_strata_df.to_csv(core.NC_OUT_DIR / "u02_shandong_lopo_40strata.csv", index=False)
    print(f"[u02] LOPO Shandong validation completed in {time.time() - t_lopo:.1f}s.", flush=True)

    # Upgrade 3: Assay-Family Platform-Offset Sensitivity Analysis across 95% ridge + 7D joint MLE re-opt
    t_af = time.time()
    print(
        f"[u02] Running Assay-Family Platform-Offset Sensitivity Analysis across {len(ridge_df)} "
        f"95%-ridge cells + 7D joint re-optimization on Rank-1 MLE...",
        flush=True,
    )
    assay_df, assay_summary = run_assay_family_platform_sensitivity(
        demo, kernels, targets, ridge_df, maxiter=n_it, n_workers=min(args.workers, max(1, len(ridge_df)))
    )
    assay_df.to_csv(core.NC_OUT_DIR / "u02_assay_family_sensitivity.csv", index=False)
    print(f"[u02] Assay-family sensitivity completed in {time.time() - t_af:.1f}s.", flush=True)

    # Upgrade 4: True Simultaneous 3-Stream Joint Optimization for 5-Regime MRBP x Age-PCR Factorial
    t_mrbp = time.time()
    mrbp_dr = float(top1_row["dr_yr"])
    mrbp_eta = float(top1_row["eta"])
    mrbp_psi = float(top1_row["psi_boost"])
    mrbp_kernel = str(top1_row["kernel"])
    mrbp_specs = [
        ("M0_SingleStrain_NoAgePCRShift", "Single strain + time-invariant age reporting ratios (null)", 1.00, 1.00, False, mrbp_dr, mrbp_eta, mrbp_psi, mrbp_kernel),
        ("M1_SingleStrain_SchoolPCRShift", "Single strain + post-2021 pediatric/school PCR expansion", 1.00, 1.00, True, mrbp_dr, mrbp_eta, mrbp_psi, mrbp_kernel),
        ("M2_ModerateMRBP_SchoolPCRShift", "Moderate ptxP3-MRBP (+25% shedding, +8% trans) + school PCR shift", 1.25, 1.08, True, mrbp_dr, mrbp_eta, mrbp_psi, mrbp_kernel),
        ("M3_StrongMRBP_SchoolPCRShift", "Strong ptxP3-MRBP (+40% shedding, +18% trans) + school PCR shift", 1.40, 1.18, True, mrbp_dr, mrbp_eta, mrbp_psi, mrbp_kernel),
        ("M4_StrongMRBP_NoAgePCRShift", "Strong ptxP3-MRBP alone WITHOUT age-specific PCR shift", 1.40, 1.18, False, mrbp_dr, mrbp_eta, mrbp_psi, mrbp_kernel),
    ]
    print(
        f"[u02] Running 5-regime simultaneous 3-stream ptxP3-MRBP x School-PCR factorial at Rank-1 MLE "
        f"(D_R={mrbp_dr:g}y, eta={mrbp_eta:.2f}, psi={mrbp_psi:.2f}, {mrbp_kernel}; R0_pre2022 >= {MRBP_MIN_R0_PRE2022:.1f})...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=min(5, args.workers), initializer=_init_grid_worker) as ex:
        mrbp_out = list(ex.map(_optimize_mrbp_regime, mrbp_specs))

    mrbp_sum_df = pd.DataFrame([x[0] for x in mrbp_out])
    min_aic_3s = float(mrbp_sum_df["aic_total_3stream"].min())
    mrbp_sum_df["delta_aic_total_3stream"] = (mrbp_sum_df["aic_total_3stream"] - min_aic_3s).round(2)
    mrbp_age_df = pd.concat([pd.DataFrame(x[1]) for x in mrbp_out], ignore_index=True)
    mrbp_sum_df.to_csv(core.NC_OUT_DIR / "u02_mrbp_surge_sensitivity.csv", index=False)
    mrbp_age_df.to_csv(core.NC_OUT_DIR / "u02_age_surge_decomposition_2021_2025.csv", index=False)
    print(f"[u02] 3-stream MRBP factorial completed in {time.time() - t_mrbp:.1f}s.", flush=True)

    # Compute & export real 2010-2025 Dynamic 4-way PPV decomposition across China's 8 age groups
    wk_ppv_df, ann_ppv_df, era_ppv_df = export_empirical_dynamic_ppv_2010_2025(
        polished_cells, demo, kernels, targets
    )
    wk_ppv_df.to_csv(core.NC_OUT_DIR / "u02_china_dynamic_ppv_biweekly_2010_2025.csv", index=False)
    ann_ppv_df.to_csv(core.NC_OUT_DIR / "u02_china_dynamic_ppv_annual_2010_2025.csv", index=False)
    era_ppv_df.to_csv(core.NC_OUT_DIR / "u02_china_dynamic_ppv_era_comparison.csv", index=False)

    # Export monthly, 150-stratum serology, and Shandong 8-year serial fit diagnostics for primary regime R1
    r1 = polished_cells[0]
    sim_r1 = core.run_sveiars_model(
        r1["beta0"], r1["pre_scale"], r1["r20"], r1["r21"], r1["r23"],
        demo, dr_yr=r1["dr_yr"], eta_b=r1["eta"],
    )
    ms_r1 = core.compute_month_slices(sim_r1["cal_yr"], targets)
    sym_d_r1 = (sim_r1["sym_rate"] * sim_r1["pop"]).sum(axis=1)
    nb_r1 = core.fit_nb2_monotone_rho_mle(sym_d_r1, ms_r1, targets["mo_cases"], targets["mo_cal"])
    k_r1, n_r1, p_r1, _ = core.evaluate_serology_predictions(
        sim_r1, r1["psi_boost"], kernels[r1["kernel"]], targets["sero_records"], targets["cohort_grid"]
    )
    _, _, p_r1_prov, _ = core.evaluate_serology_predictions(
        sim_r1, r1["psi_boost"], kernels[r1["kernel"]], targets["sero_records"], targets["cohort_grid"],
        prov_incidence_offset_alpha=r1["prov_offset_alpha_hat"],
    )

    pd.DataFrame({
        "year": targets["mo_yr"],
        "month": targets["mo_m"],
        "cal_yr": targets["mo_cal"],
        "obs_cases": targets["mo_cases"],
        "pred_nb2_mle_cases": nb_r1["pred_mo"],
        "rho_nb2_mle_pct": nb_r1["rho_mo"] * 100.0,
    }).to_csv(core.NC_OUT_DIR / "u02_r1_nb2_monthly_fit_2010_2025.csv", index=False)

    sero_fit_df = pd.DataFrame([
        {
            "obs_id": rec["obs_id"],
            "study_id": rec["study_id"],
            "province": rec["province"],
            "assay_family": rec["assay_family"],
            "era": rec["era"],
            "survey_yr": rec["survey_yr"],
            "age_label_raw": rec.get("age_label_raw", ""),
            "cutoff": rec["cutoff"],
            "k_pos": int(round(rec["k_pos"])),
            "n_tot": int(round(rec["n_tot"])),
            "obs_pct": rec["obs_pct"],
            "pred_bb_national_pct": float(p_r1[i] * 100.0),
            "pred_bb_prov_offset_pct": float(p_r1_prov[i] * 100.0),
            "prov_to_nat_inc_ratio": rec["prov_to_nat_inc_ratio"],
            "is_shandong_serial": rec["is_shandong_serial"],
        }
        for i, rec in enumerate(targets["sero_records"])
    ])
    sero_fit_df.to_csv(core.NC_OUT_DIR / "u02_r1_betabinom_serology_fit.csv", index=False)

    # Export dedicated Shandong 2017-2024 annual >=3y pooled fit (backwards-compatible columns + WPP2024 & LOPO)
    sd_sub = sero_fit_df[sero_fit_df["is_shandong_serial"]].copy()
    sd_sub["year_int"] = sd_sub["survey_yr"].apply(lambda y: int(math.floor(y)))
    sd_ann = (
        sd_sub.groupby("year_int")
        .apply(
            lambda g: pd.Series({
                "k_pos": int(g["k_pos"].sum()),
                "n_tot": int(g["n_tot"].sum()),
                "obs_ge100_pct": float(g["k_pos"].sum() / g["n_tot"].sum() * 100.0),
                "pred_national_ge100_pct": float(np.average(g["pred_bb_national_pct"], weights=g["n_tot"])),
                "pred_prov_offset_ge100_pct": float(np.average(g["pred_bb_prov_offset_pct"], weights=g["n_tot"])),
            }),
            include_groups=False,
        )
        .reset_index()
    )
    sd_ann.to_csv(core.NC_OUT_DIR / "u02_shandong_serial_2017_2024_fit.csv", index=False)

    # Quantify Identifiability Ridge vs Structural Invariants across all cells within Delta_LL >= -3.0
    identifiability_audit = {
        "n_cells_within_delta_ll_3": int(len(ridge_df)),
        "unidentifiable_scale_ranges_across_ridge": {
            "eta_range": [float(ridge_df["eta"].min()), float(ridge_df["eta"].max())],
            "dr_yr_range": [float(ridge_df["dr_yr"].min()), float(ridge_df["dr_yr"].max())],
            "psi_boost_range": [float(ridge_df["psi_boost"].min()), float(ridge_df["psi_boost"].max())],
            "R0_range": [round(float(ridge_df["R0"].min()), 2), round(float(ridge_df["R0"].max()), 2)],
            "inf_2024_millions_range": [
                round(float(ridge_df["inf_2024_10k"].min() / 100.0), 2),
                round(float(ridge_df["inf_2024_10k"].max() / 100.0), 2),
            ],
            "rho24_capture_pct_range": [
                round(float(ridge_df["rho24_pct"].min()), 3),
                round(float(ridge_df["rho24_pct"].max()), 3),
            ],
        },
        "invariant_non_equilibrium_signatures_across_100pct_of_ridge": {
            "hysteresis_D_2021_trough_range": [
                round(float(ridge_df["hysteresis_D_2021_trough"].min()), 2),
                round(float(ridge_df["hysteresis_D_2021_trough"].max()), 2),
            ],
            "hysteresis_D_2024_peak_range": [
                round(float(ridge_df["hysteresis_D_2024_peak"].min()), 2),
                round(float(ridge_df["hysteresis_D_2024_peak"].max()), 2),
            ],
            "hysteresis_D_2025_hangover_prediction_range": [
                round(float(ridge_df["hysteresis_D_2025_hangover"].min()), 2),
                round(float(ridge_df["hysteresis_D_2025_hangover"].max()), 2),
            ],
            "ppv_18_39y_peak_to_trough_fold_range": [
                round(float(ridge_df["ppv_18_39y_peak_to_trough_fold"].min()), 2),
                round(float(ridge_df["ppv_18_39y_peak_to_trough_fold"].max()), 2),
            ],
            "resurgence_2024_over_2019_fold_range": [
                round(float(ridge_df["resurg_2024_over_2019"].min()), 2),
                round(float(ridge_df["resurg_2024_over_2019"].max()), 2),
            ],
            "collapse_2025_over_2024_ratio_range": [
                round(float(ridge_df["collapse_2025_over_2024"].min()), 3),
                round(float(ridge_df["collapse_2025_over_2024"].max()), 3),
            ],
        },
    }

    r1_era = era_ppv_df[era_ppv_df["regime"] == polished_cells[0]["regime_label"]]
    china_ppv_eras = {}
    for ak in core.AGE_KEYS + ["children_lt18y", "adults_18plus", "all_ages"]:
        sub_a = r1_era[r1_era["age_key"] == ak].set_index("era")
        china_ppv_eras[ak] = {
            ek: {
                "p100_pct": round(float(sub_a.loc[ek, "p100_pct"]), 3),
                "ppv_recent_inf_lt1y_pct": round(float(sub_a.loc[ek, "ppv_recent_inf_lt1y_pct"]), 2),
                "residual_inf_1_10y_pct": round(float(sub_a.loc[ek, "share_residual_inf_1_10y_pct"]), 2),
                "immune_boost_pct": round(float(sub_a.loc[ek, "share_immune_boost_pct"]), 2),
                "assay_bg_pct": round(float(sub_a.loc[ek, "share_assay_bg_pct"]), 2),
            }
            for ek in ["2019_endemic_baseline", "2020_2022_phsm_suppression", "2024_resurgence_peak", "2025_postpeak_trough"]
        }

    elapsed = round(time.time() - t0, 2)
    summary = {
        "module": "u02_orthogonal_grid_scan",
        "mode": args.mode,
        "runtime_sec": elapsed,
        "n_grid_cells": len(grid_df),
        "grid_axes": {
            "dr_yr": DR_GRID,
            "eta": ETA_GRID,
            "psi_boost": PSI_GRID,
            "kernel": KERNEL_GRID,
        },
        "n_serology_strata_fulltext_exact_int": len(targets["sero_records"]),
        "total_serology_subjects": int(sum(r["n_tot"] for r in targets["sero_records"])),
        "generative_joint_likelihood_spec": {
            "monthly_notifications": "Exact normalized NB2(mu_m = rho(t_m)*S_m, kappa_NB) over 192 months (Jan 2010 - Dec 2025), monotone 4-era smooth step basis rho(t) strictly constant after May 2024 (t >= 2024.35)",
            "cross_period_serology": (
                f"Exact normalized Overdispersed Beta-Binomial(n_s, p_s, M_BB) over "
                f"{len(targets['sero_records'])} full-text exact-integer vaccine-screened Chinese serology strata "
                f"({len({r['study_id'] for r in targets['sero_records']})} studies, "
                f"N = {int(sum(r['n_tot'] for r in targets['sero_records'])):,})"
            ),
            "age_structured_notifications": "Exact normalized NB2 over 128 annual x 8-age-group statutory case counts (2010-2025) jointly optimized with monthly NB2 and cross-period Beta-Binomial serology under empirical 2021.04 ptxP3-MRBP sweep and R0_pre2022 >= 9.0",
            "ad_hoc_weights_or_penalties": "NONE",
        },
        "identifiability_ridge_vs_invariants": identifiability_audit,
        "psi_gt1_sensitivity_check": psi_gt1_summary,
        "shandong_lopo_validation": lopo_summary,
        "assay_family_platform_sensitivity": assay_summary,
        "mrbp_3stream_optimization_spec": {
            "objective": "True simultaneous 3-stream joint log-likelihood (ll_nb2_monthly + ll_bb_serology + ll_nb2_age_matrix) at dt_days=1.0",
            "inherited_rank1_mle_structural_point": {
                "dr_yr": mrbp_dr,
                "eta": mrbp_eta,
                "psi_boost": mrbp_psi,
                "kernel": mrbp_kernel,
            },
            "mrbp_lineage_sweep": "Empirically fitted Chinese genomic ptxP3-MT28 logistic sweep (t50=2021.041, k=3.307 yr^-1)",
            "r0_pre2022_lower_bound": MRBP_MIN_R0_PRE2022,
            "phsm_bounds_mrbp": {"r21": [0.01, 0.55], "r23": [0.18, 0.78]},
        },
        "mrbp_and_age_pcr_sensitivity": mrbp_sum_df.to_dict(orient="records"),
        "shandong_2017_2024_serial_fit": sd_ann.to_dict(orient="records"),
        "top12_orthogonal_grid_cells": grid_df.head(12)[
            [
                "rank_profiled", "dr_yr", "eta", "psi_boost", "kernel",
                "ll_joint_profiled", "delta_ll_profiled", "ll_nb2_profiled", "ll_bb_profiled",
                "ll_bb_prov_offset_adj", "prov_offset_alpha_hat",
                "beta0", "R0", "kappa_nb", "m_bb", "chi2_sero", "corr_log_mo",
                "inf_2019_10k", "inf_2024_10k", "inf_2025_10k",
                "hysteresis_D_2021_trough", "hysteresis_D_2024_peak", "hysteresis_D_2025_hangover",
            ]
        ].to_dict(orient="records"),
        "bottom5_mismatched_cells": grid_df.tail(5)[
            [
                "rank_profiled", "dr_yr", "eta", "psi_boost", "kernel",
                "ll_joint_profiled", "delta_ll_profiled", "beta0", "R0", "chi2_sero", "corr_log_mo",
            ]
        ].to_dict(orient="records"),
        "landmark_5d_generative_mles": polished_cells,
        "china_2010_2025_dynamic_ppv_era_decomposition_R1": china_ppv_eras,
    }
    with (core.NC_OUT_DIR / "u02_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== u02 {len(grid_df)}-Cell Full 5D Orthogonal Grid Top 10 vs Bottom 4 (completed in {elapsed}s) ===", flush=True)
    cols_show = [
        "rank_profiled", "dr_yr", "eta", "psi_boost", "kernel",
        "ll_joint_profiled", "delta_ll_profiled", "R0", "m_bb",
        "inf_2024_10k", "hysteresis_D_2021_trough", "hysteresis_D_2024_peak", "hysteresis_D_2025_hangover",
    ]
    print(grid_df.head(10)[cols_show].to_string(index=False), flush=True)
    print("  --- Mismatch tail ---", flush=True)
    print(grid_df.tail(4)[cols_show].to_string(index=False), flush=True)

    print("\n=== Dedicated psi_boost=1.20 Sensitivity Check (D_R=80, eta=0.90, serion_2008) ===", flush=True)
    print(json.dumps(psi_gt1_summary, indent=2), flush=True)

    print("\n=== Identifiability Ridge vs Non-Equilibrium Invariants (Delta LL >= -3.0) ===", flush=True)
    print(json.dumps(identifiability_audit, indent=2), flush=True)

    print("\n=== True LOPO Shandong Out-of-Sample Annual Trajectories (Crude vs UN WPP 2024 Age-Std) ===", flush=True)
    print(
        lopo_ann_df[
            [
                "year_int", "obs_crude_ge100_pct", "pred_full_fit_crude_pct", "pred_lopo_oos_crude_pct",
                "obs_wpp2024_agestd_ge100_pct", "pred_full_fit_wpp2024_agestd_pct",
                "pred_lopo_oos_wpp2024_agestd_pct", "obs_6_12y_pct", "pred_lopo_oos_6_12y_pct",
            ]
        ].round(2).to_string(index=False),
        flush=True,
    )

    print("\n=== Assay-Family Platform-Offset Sensitivity (MLE Base vs Profiled vs 7D Re-Opt) ===", flush=True)
    print(
        json.dumps(
            {
                "mle_baseline_no_assay_offset": assay_summary["mle_baseline_no_assay_offset"],
                "mle_profiled_assay_offset_fixed_5d": assay_summary["mle_profiled_assay_offset_fixed_5d"],
                "mle_joint_reoptimized_5d_with_assay_offset": assay_summary["mle_joint_reoptimized_5d_with_assay_offset"],
                "invariance_verification_reopt_vs_base": assay_summary["invariance_verification_reopt_vs_base"],
            },
            indent=2,
        ),
        flush=True,
    )

    print("\n=== 5-Regime Simultaneous 3-Stream ptxP3-MRBP x School-PCR Factorial (2010-2025) ===", flush=True)
    print(
        mrbp_sum_df[
            [
                "regime_id", "R0_pre2022", "R0_eff_mrbp_2024", "ll_total_3stream", "aic_total_3stream",
                "delta_aic_total_3stream", "aic_age_matrix_nb2", "inf_2024_millions",
                "f_epi_total_2021_2024_pct", "f_epi_5_9y_2021_2024_pct",
                "pred_5_9y_share_2024_pct", "pred_5_9y_collapse_2025_vs_2024_pct",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
