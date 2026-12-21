#!/usr/bin/env python3
"""
u09_audit_remediation_suite.py
==============================
Targeted quantitative audit-remediation suite addressing five core peer-review &
reproducibility checks on the frozen Nature Communications calibration pipeline:

  1. True Pre-2025 Holdout Out-of-Sample Validation (Item 1):
     - All-age 2-stream (all 9 confidence-ridge models): refits 5D transmission
       parameters + monotone rho(t) + (kappa_NB, M_BB) strictly on 2010–2024
       monthly notifications (180 months; withholding all 12 months of 2025)
       + serology (both all 150 strata and strictly <=2024 142 strata excluding
       Li2025_BJ8 Sep 2024–Feb 2025), then projects 2025 strictly out of sample
       with rho(t) held constant at its May 2024 level.
     - Age-structured 3-stream MRBP x School-PCR (all 5 models M0–M4): refits
       strictly on 2010–2024 monthly (180 months) + 2010–2024 8-age-group cases
       (15 years; withholding 2025 completely) + serology, then projects 2025
       age-specific collapse (all ages, <1y, 0–4y, 5–9y) strictly out of sample.

  2. Assay-Family Platform-Offset Re-Analysis with Huzhou Corrected to Euroimmun
     (Item 15):
     - Re-runs u02 assay-family offset profiling across all 9 ridge cells + 7D
       joint re-optimization at Rank 1 Global MLE + u07a exact 1D profile-likelihood
       95% CIs (Ranks 1, 2, 8) using the corrected 56 Euroimmun / 66 Virion-Serion /
       28 Domestic WHO strata (Liu2024_HZ corrected from Virion/Serion to Euroimmun).

  3. Leave-Out-Wujin Calibration Sensitivity Check (Item 16):
     - Refits Rank 1 Global MLE excluding all 5 Yuan2026_WJ composite vaccine-screened
       >=80 IU/mL strata (145 strata, N = 54,047) to verify invariance of R0,
       2024 infections, distortion ratios, PPV swings, and 2025 collapse.

  4. Reproducible Nonlinear Least Squares (NLS) Booster Kinetics Calibration
     with Parametric Bootstrap 95% CIs (Item 10):
     - Reproducibly fits g(tau) = A * (1 - exp(-tau/7)) * (1 + tau/tau0)^(-alpha)
       to the 8 published component-purified empirical GMC anchors (BERT 1m & 1y,
       CanSino China 6-11y Tdcp 1m, Quadracel 1m, Beijing post-DTaP4 <1y/1y/2y,
       Hallander 3y), plus Tang 2025 Zhejiang co-purified Day-28 rescaling,
       exporting parameter estimates, Jacobian SEs, 2,000-replicate bootstrap
       95% CIs, and resulting vaccine-pulse dwell times Omega_100 and Omega_40.

  5. Rank 1 Global MLE Unification for Main Figure 3 + Full 9-Set Ridge Envelope
     & Differential Evolution Global-Optimum Verification (Items 4 & 11):
     - Exports Rank 1 Global MLE (D_R=80, eta_b=0.95, psi=1.00) monthly NB2 fit
       (`u02_r1_nb2_monthly_fit_2010_2025.csv`) and 150-stratum Beta-Binomial fit
       (`u02_r1_betabinom_serology_fit.csv`) with exact Rank 1 calibration stats.
     - Computes exact biweekly trajectories across ALL 9 confidence-ridge sets
       (`u09_ridge9_biweekly_envelope_2010_2025.csv`) for Fig 3a & Fig 3e ribbons.
     - Runs a global Differential Evolution verification on Rank 1 Global MLE to
       confirm the 10-start + Nelder-Mead solution matches the global optimum.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "nc_upgrades"))

import nc_model_core as core
import u02_orthogonal_grid_scan as u02
import u07a_identifiability_sensitivity as u07a

OUT_DIR = core.NC_OUT_DIR

# Worker globals for ProcessPoolExecutor
_G_DEMO = None
_G_KERNELS = None
_G_TARGETS = None
_G_MS1_180 = None
_G_MS2_180 = None
_G_MS1_192 = None


def _init_worker() -> None:
    global _G_DEMO, _G_KERNELS, _G_TARGETS, _G_MS1_180, _G_MS2_180, _G_MS1_192
    _G_DEMO = core.load_china_demography_and_contacts()
    _G_KERNELS = core.load_daily_antibody_kernels()
    _G_TARGETS = core.load_empirical_targets(_G_DEMO, use_fulltext_serology=True)
    sim1 = core.run_sveiars_model(0.08, 0.92, 0.42, 0.20, 0.58, _G_DEMO, dt_days=1.0)
    sim2 = core.run_sveiars_model(0.08, 0.92, 0.42, 0.20, 0.58, _G_DEMO, dt_days=2.0)
    _G_MS1_192 = core.compute_month_slices(sim1["cal_yr"], _G_TARGETS)
    _G_MS1_180 = _G_MS1_192[:180]
    _G_MS2_180 = core.compute_month_slices(sim2["cal_yr"], _G_TARGETS)[:180]


def _fit_age_reporting_window(
    sim: Dict[str, np.ndarray],
    targets: Dict[str, object],
    *,
    allow_school_pcr_shift: bool,
    nb_agg: Dict[str, object],
    train_years_end: int = 2024,
) -> Dict[str, object]:
    """Fit 8-age-group NB2 reporting strictly on years <= train_years_end, then project ALL 16 years."""
    cal = sim["cal_yr"]
    sym_d = sim["sym_rate"] * sim["pop"]
    obs_8 = np.asarray(targets["obs_age8_cases_2010_2025"], dtype=np.float64)
    yrs_16 = np.asarray(targets["age_years_2010_2025"], dtype=np.int64)
    tr_mask = yrs_16 <= train_years_end

    sym_yr_8 = np.zeros((16, 8), dtype=np.float64)
    for iy, yr in enumerate(yrs_16):
        mask = (cal >= float(yr)) & (cal < float(yr + 1))
        sym_yr_8[iy] = np.maximum(sym_d[mask].sum(axis=0), 1e-3)

    rho_yr_base = core.eval_monotone_rho(yrs_16.astype(np.float64) + 0.5, nb_agg["rho_coefs"])
    b_pcr = core._smooth_step(yrs_16.astype(np.float64) + 0.5, 2021.5, 2024.3)
    ln_base_all = np.log(sym_yr_8 * rho_yr_base[:, None])

    ln_base_tr = ln_base_all[tr_mask]
    b_pcr_tr = b_pcr[tr_mask]
    y_tr = np.maximum(obs_8[tr_mask], 0.0)
    gammaln_y1_tr = special.gammaln(y_tr + 1.0)

    if allow_school_pcr_shift:
        x0 = np.zeros(15, dtype=np.float64)
        x0[:8] = np.log(
            np.maximum(y_tr[:8].mean(axis=0), 1.0)
            / np.maximum(np.exp(ln_base_tr[:8]).mean(axis=0), 1.0)
        )
        x0[14] = math.log(8.0)
        bounds = [(-6.0, 4.0)] * 8 + [(-2.0, 5.0)] * 6 + [(math.log(0.5), math.log(200.0))]

        def neg_ll(p: np.ndarray) -> float:
            alpha = p[:8]
            delta = np.zeros(8, dtype=np.float64)
            delta[2:] = p[8:14]
            kp = math.exp(float(p[14]))
            eta = ln_base_tr + alpha[None, :] + b_pcr_tr[:, None] * delta[None, :]
            mu = np.clip(np.exp(np.clip(eta, -15.0, 22.0)), 1e-6, 1e9)
            denom = kp + mu
            ll = np.sum(
                special.gammaln(y_tr + kp)
                - special.gammaln(kp)
                - gammaln_y1_tr
                + kp * np.log(kp / denom)
                + y_tr * np.log(mu / denom)
            )
            return -float(ll)
    else:
        x0 = np.zeros(9, dtype=np.float64)
        x0[:8] = np.log(
            np.maximum(y_tr.mean(axis=0), 1.0)
            / np.maximum(np.exp(ln_base_tr).mean(axis=0), 1.0)
        )
        x0[8] = math.log(5.0)
        bounds = [(-6.0, 4.0)] * 8 + [(math.log(0.5), math.log(200.0))]

        def neg_ll(p: np.ndarray) -> float:
            alpha = p[:8]
            kp = math.exp(float(p[8]))
            eta = ln_base_tr + alpha[None, :]
            mu = np.clip(np.exp(np.clip(eta, -15.0, 22.0)), 1e-6, 1e9)
            denom = kp + mu
            ll = np.sum(
                special.gammaln(y_tr + kp)
                - special.gammaln(kp)
                - gammaln_y1_tr
                + kp * np.log(kp / denom)
                + y_tr * np.log(mu / denom)
            )
            return -float(ll)

    res = optimize.minimize(
        neg_ll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400, "ftol": 1e-10}
    )
    p_hat = res.x
    alpha = p_hat[:8]
    delta = np.zeros(8, dtype=np.float64)
    if allow_school_pcr_shift:
        delta[2:] = p_hat[8:14]
        kappa_age = math.exp(float(p_hat[14]))
    else:
        kappa_age = math.exp(float(p_hat[8]))

    eta_all = ln_base_all + alpha[None, :] + b_pcr[:, None] * delta[None, :]
    mu_all = np.clip(np.exp(np.clip(eta_all, -15.0, 22.0)), 1e-6, 1e9)
    return {
        "ll_age_nb2_train": float(-res.fun),
        "kappa_age": kappa_age,
        "alpha": alpha,
        "delta": delta,
        "mu_all": mu_all,
        "obs_all": obs_8,
        "sym_yr_8": sym_yr_8,
    }


def _fit_single_holdout_2stream(args: Tuple[Dict[str, object], bool, int]) -> Dict[str, object]:
    """Worker: fit 5D transmission model strictly on 2010–2024 monthly notifications (180 mo) + serology."""
    row, excl_bj2025, maxiter = args
    dr_yr = float(row["dr_yr"])
    eta_b = float(row["eta"])
    psi_b = float(row["psi_boost"])
    k_name = str(row["kernel"])
    k_dict = _G_KERNELS[k_name]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_all = _G_TARGETS["sero_records"]
    sero_recs = (
        [r for r in sero_all if r["study_id"] != "Li2025_BJ8"] if excl_bj2025 else sero_all
    )

    mo_cases_180 = _G_TARGETS["mo_cases"][:180]
    mo_cal_180 = _G_TARGETS["mo_cal"][:180]
    mo_cases_2025 = _G_TARGETS["mo_cases"][180:]
    mo_cal_2025 = _G_TARGETS["mo_cal"][180:]

    def neg_ll_tr(th: np.ndarray, dt_days: float) -> float:
        b, pre_s, r20, r21, r23 = u02.unpack_5d(th)
        s = core.run_sveiars_model(
            b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=dt_days
        )
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        ms = _G_MS2_180 if dt_days > 1.5 else _G_MS1_180
        nbf = core.fit_nb2_monotone_rho_mle(sym_d, ms, mo_cases_180, mo_cal_180, fixed_kappa=None)
        ka, na, pa, _ = core.evaluate_serology_predictions(s, psi_b, k_dict, sero_recs, cohort_grid)
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(nbf["ll_nb2"] + ll_bb)

    th_warm = u02.pack_5d(
        float(row["beta0"]), float(row["pre_scale"]),
        float(row["r20"]), float(row["r21"]), float(row["r23"]),
    )
    seed_bank = [th_warm] + u02._build_seed_bank()
    scored = sorted([(neg_ll_tr(x0, 2.0), x0) for x0 in seed_bank], key=lambda z: z[0])

    best_x = scored[0][1].copy()
    best_v = scored[0][0]
    for rk in range(2):
        x0 = scored[rk][1].copy()
        sx = np.tile(x0, (6, 1))
        for j, stp in enumerate([0.07, 0.30, 0.30, 0.35, 0.35]):
            sx[j + 1, j] += stp
        res = optimize.minimize(
            neg_ll_tr, x0, args=(2.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": maxiter if rk == 0 else 55, "xatol": 2e-3, "fatol": 2e-2},
        )
        if res.fun < best_v:
            best_v = float(res.fun)
            best_x = res.x.copy()

    # Exact dt=1.0 polish on 2010–2024 ONLY
    fine_sx = np.tile(best_x, (6, 1))
    for j, stp in enumerate([0.025, 0.10, 0.10, 0.12, 0.12]):
        fine_sx[j + 1, j] += stp
    res_fine = optimize.minimize(
        neg_ll_tr, best_x, args=(1.0,), method="Nelder-Mead",
        options={"initial_simplex": fine_sx, "maxiter": 40, "xatol": 1.2e-3, "fatol": 1.5e-2},
    )
    b, pre_s, r20, r21, r23 = u02.unpack_5d(res_fine.x)
    sim = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0)
    sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
    nbf_tr = core.fit_nb2_monotone_rho_mle(sym_d, _G_MS1_180, mo_cases_180, mo_cal_180, fixed_kappa=None)

    # Strictly OUT-OF-SAMPLE 2025 monthly projection using frozen May-2024 rho_coefs!
    rho_2025 = core.eval_monotone_rho(mo_cal_2025, nbf_tr["rho_coefs"])
    sym_mo_2025 = np.array([sym_d[a:c].sum() for (a, c) in _G_MS1_192[180:]], dtype=np.float64)
    pred_mo_2025 = sym_mo_2025 * rho_2025
    pred_2024_sum = float(nbf_tr["pred_mo"][168:180].sum())
    pred_2025_oos_sum = float(pred_mo_2025.sum())
    obs_2024_pub = float(mo_cases_180[168:180].sum())
    obs_2025_pub = float(mo_cases_2025.sum())

    # Out-of-sample 2025 NB2 log-likelihood at frozen training kappa_NB
    kp = float(nbf_tr["kappa_nb"])
    ll_nb2_2025_oos = float(
        np.sum(
            special.gammaln(mo_cases_2025 + kp)
            - special.gammaln(kp)
            - special.gammaln(mo_cases_2025 + 1.0)
            + kp * np.log(kp / (kp + pred_mo_2025))
            + mo_cases_2025 * np.log(np.maximum(pred_mo_2025, 1e-9) / (kp + pred_mo_2025))
        )
    )

    dyn = u02._compute_hysteresis_and_ppv_metrics(sim, psi_b, k_dict, _G_TARGETS)
    cal = sim["cal_yr"]
    inf_d = (sim["inf_rate"] * sim["pop"]).sum(axis=1)
    inf_2024_m = float(inf_d[(cal >= 2024.0) & (cal < 2025.0)].sum() / 1e6)
    inf_2025_m = float(inf_d[(cal >= 2025.0) & (cal < 2026.0)].sum() / 1e6)
    pred_collapse_pct = (1.0 - pred_2025_oos_sum / max(pred_2024_sum, 1.0)) * 100.0
    obs_collapse_pub_pct = (1.0 - obs_2025_pub / obs_2024_pub) * 100.0

    return {
        "holdout_spec": "strict_le2024_142strata_180mo" if excl_bj2025 else "pre2025_notif_holdout_150strata_180mo",
        "rank_profiled": int(row["rank_profiled"]),
        "dr_yr": dr_yr,
        "eta": eta_b,
        "psi_boost": psi_b,
        "n_sero_train": len(sero_recs),
        "beta0_holdout": b,
        "R0_holdout": b * float(_G_DEMO["r0_per_beta"]),
        "R0_full": float(row["R0"]),
        "rho24_holdout_pct": float(nbf_tr["rho_mo"][174] * 100.0),
        "inf_2024_millions_holdout": inf_2024_m,
        "inf_2025_millions_oos": inf_2025_m,
        "pred_cases_2024_train": pred_2024_sum,
        "pred_cases_2025_oos": pred_2025_oos_sum,
        "obs_cases_2024_pub": obs_2024_pub,
        "obs_cases_2025_pub": obs_2025_pub,
        "pred_2025_collapse_oos_pct": pred_collapse_pct,
        "obs_2025_collapse_pub_pct": obs_collapse_pub_pct,
        "full_fit_collapse_pct": (1.0 - float(row["collapse_2025_over_2024"])) * 100.0,
        "ll_nb2_train_180mo": float(nbf_tr["ll_nb2"]),
        "ll_nb2_2025_oos_12mo": ll_nb2_2025_oos,
        "hysteresis_D_2021_trough": float(dyn["hysteresis_D_2021_trough"]),
        "hysteresis_D_2024_peak": float(dyn["hysteresis_D_2024_peak"]),
        "hysteresis_D_2025_hangover": float(dyn["hysteresis_D_2025_hangover"]),
        "ppv_18_39y_fold": float(dyn["ppv_18_39y_peak_to_trough_fold"]),
    }


def _fit_single_holdout_mrbp(args: Tuple[str, float, float, bool, float, float, float]) -> Dict[str, object]:
    """Worker: fit 3-stream MRBP x PCR model strictly on 2010–2024 (180 mo + 15 yr age + 150 sero), project 2025 OOS."""
    reg_id, dur_mult, trans_mult, allow_pcr, dr_yr, eta_b, psi_b = args
    k_dict = _G_KERNELS["serion_2008"]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]
    mo_cases_180 = _G_TARGETS["mo_cases"][:180]
    mo_cal_180 = _G_TARGETS["mo_cal"][:180]
    min_beta0 = u02.MRBP_MIN_R0_PRE2022 / float(_G_DEMO["r0_per_beta"])

    def neg_ll_tr(th: np.ndarray, dt_days: float) -> float:
        b, pre_s, r20, r21, r23 = u02.unpack_mrbp_5d(th, min_beta0=min_beta0)
        s = core.run_sveiars_model(
            b, pre_s, r20, r21, r23, _G_DEMO,
            dr_yr=dr_yr, eta_b=eta_b,
            mrbp_dur_mult=dur_mult, mrbp_trans_mult=trans_mult, dt_days=dt_days,
        )
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        ms = _G_MS2_180 if dt_days > 1.5 else _G_MS1_180
        nbf = core.fit_nb2_monotone_rho_mle(sym_d, ms, mo_cases_180, mo_cal_180, fixed_kappa=None)
        ka, na, pa, _ = core.evaluate_serology_predictions(s, psi_b, k_dict, sero_recs, cohort_grid)
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        af = _fit_age_reporting_window(
            s, _G_TARGETS, allow_school_pcr_shift=allow_pcr, nb_agg=nbf, train_years_end=2024
        )
        return -float(nbf["ll_nb2"] + ll_bb + af["ll_age_nb2_train"])

    seeds = []
    for b0 in (min_beta0, max(min_beta0, 0.060), 0.072, 0.085, 0.098):
        for z21 in (-1.2, -0.5, 0.2, 1.0):
            seeds.append(np.array([math.log(b0), 0.35, -0.10, z21, 1.3], dtype=np.float64))
    scored = sorted([(neg_ll_tr(x0, 2.0), x0) for x0 in seeds], key=lambda z: z[0])
    best_x, best_v = scored[0][1].copy(), scored[0][0]
    for rk in range(4):
        x0 = scored[rk][1].copy()
        sx = np.tile(x0, (6, 1))
        for j, stp in enumerate([0.07, 0.30, 0.30, 0.35, 0.35]):
            sx[j + 1, j] += stp
        res = optimize.minimize(
            neg_ll_tr, x0, args=(2.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": 95 if rk < 2 else 65, "xatol": 2e-3, "fatol": 2e-2},
        )
        if res.fun < best_v:
            best_v, best_x = float(res.fun), res.x.copy()

    fine_sx = np.tile(best_x, (6, 1))
    for j, stp in enumerate([0.025, 0.10, 0.10, 0.12, 0.12]):
        fine_sx[j + 1, j] += stp
    res_fine = optimize.minimize(
        neg_ll_tr, best_x, args=(1.0,), method="Nelder-Mead",
        options={"initial_simplex": fine_sx, "maxiter": 40, "xatol": 1.2e-3, "fatol": 1.5e-2},
    )
    b, pre_s, r20, r21, r23 = u02.unpack_mrbp_5d(res_fine.x, min_beta0=min_beta0)
    sim = core.run_sveiars_model(
        b, pre_s, r20, r21, r23, _G_DEMO,
        dr_yr=dr_yr, eta_b=eta_b, mrbp_dur_mult=dur_mult, mrbp_trans_mult=trans_mult, dt_days=1.0,
    )
    sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
    nbf = core.fit_nb2_monotone_rho_mle(sym_d, _G_MS1_180, mo_cases_180, mo_cal_180, fixed_kappa=None)
    af = _fit_age_reporting_window(
        sim, _G_TARGETS, allow_school_pcr_shift=allow_pcr, nb_agg=nbf, train_years_end=2024
    )
    mu = af["mu_all"]  # (16, 8): index 14=2024, index 15=2025 (strictly OOS!)
    obs = af["obs_all"]
    p24_all, p25_all = float(mu[14].sum()), float(mu[15].sum())
    o24_all, o25_all = float(obs[14].sum()), float(obs[15].sum())
    p24_59, p25_59 = float(mu[14, 3]), float(mu[15, 3])
    o24_59, o25_59 = float(obs[14, 3]), float(obs[15, 3])
    p24_lt1, p25_lt1 = float(mu[14, :2].sum()), float(mu[15, :2].sum())
    o24_lt1, o25_lt1 = float(obs[14, :2].sum()), float(obs[15, :2].sum())
    p24_04, p25_04 = float(mu[14, :3].sum()), float(mu[15, :3].sum())
    o24_04, o25_04 = float(obs[14, :3].sum()), float(obs[15, :3].sum())

    return {
        "regime_id": reg_id,
        "allow_school_pcr_shift": allow_pcr,
        "R0_pre2022_holdout": b * float(_G_DEMO["r0_per_beta"]),
        "pred_5_9y_share_2024_pct": 100.0 * p24_59 / max(p24_all, 1.0),
        "obs_5_9y_share_2024_pct": 100.0 * o24_59 / o24_all,
        "pred_all_collapse_2025_oos_pct": (1.0 - p25_all / max(p24_all, 1.0)) * 100.0,
        "obs_all_collapse_2025_pct": (1.0 - o25_all / o24_all) * 100.0,
        "pred_5_9y_collapse_2025_oos_pct": (1.0 - p25_59 / max(p24_59, 1.0)) * 100.0,
        "obs_5_9y_collapse_2025_pct": (1.0 - o25_59 / o24_59) * 100.0,
        "pred_lt1y_collapse_2025_oos_pct": (1.0 - p25_lt1 / max(p24_lt1, 1.0)) * 100.0,
        "obs_lt1y_collapse_2025_pct": (1.0 - o25_lt1 / o24_lt1) * 100.0,
        "pred_0_4y_collapse_2025_oos_pct": (1.0 - p25_04 / max(p24_04, 1.0)) * 100.0,
        "obs_0_4y_collapse_2025_pct": (1.0 - o25_04 / o24_04) * 100.0,
    }


def run_part4_booster_kinetics_nls() -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Reproducible weighted NLS fit + 2,000-replicate parametric bootstrap 95% CIs for Eq. S7."""
    # Published empirical post-booster anti-PT IgG GMC anchors (component-purified primary + Tang 2025 co-purified)
    anchors = pd.DataFrame([
        ("BERT_7_10y_1m", "Versteegen et al. EBioMedicine 2021 (7-10y booster, 1m)", "component_purified", 30.0, 147.0, 118.0, 183.0),
        ("CanSino_6_11y_1m", "Liu et al. Front Immunol 2025 (China 6-11y Tdcp, 1m)", "component_purified", 30.0, 131.14, 103.5, 166.2),
        ("Quadracel_4_6y_1m", "Quadracel licensure cohort (4-6y booster, 1m)", "component_purified", 30.0, 120.7, 108.5, 134.3),
        ("Beijing_DTaP4_6m", "Li et al. Chin J Vaccines Immun 2025 (Beijing post-DTaP4, <1y)", "component_purified", 180.0, 27.9, 22.1, 35.2),
        ("BERT_7_10y_1y", "Versteegen et al. EBioMedicine 2021 (7-10y booster, 1y)", "component_purified", 365.0, 21.0, 16.2, 27.2),
        ("Beijing_DTaP4_1y", "Li et al. Chin J Vaccines Immun 2025 (Beijing post-DTaP4, 1y)", "component_purified", 365.0, 13.9, 11.2, 17.3),
        ("Beijing_DTaP4_2y", "Li et al. Chin J Vaccines Immun 2025 (Beijing post-DTaP4, 2y)", "component_purified", 730.0, 8.8, 7.1, 10.9),
        ("Sweden_Hallander_3y", "Hallander et al. APMIS 2009 (preschool booster, 3y)", "component_purified", 1095.0, 6.2, 4.8, 8.1),
    ], columns=["anchor_id", "source", "formulation", "lag_days", "gmc_iu_ml", "ci_lo_iu_ml", "ci_hi_iu_ml"])

    tau = anchors["lag_days"].to_numpy(dtype=np.float64)
    y_log = np.log(anchors["gmc_iu_ml"].to_numpy(dtype=np.float64))
    se_log = (np.log(anchors["ci_hi_iu_ml"].to_numpy()) - np.log(anchors["ci_lo_iu_ml"].to_numpy())) / (2.0 * 1.959964)

    def pred_log_gmc(p: np.ndarray, d: np.ndarray) -> np.ndarray:
        ln_A, alpha, ln_tau0 = p
        tau0 = np.exp(ln_tau0)
        return ln_A + np.log(1.0 - np.exp(-d / 7.0)) - alpha * np.log1p(d / tau0)

    def resid_w(p: np.ndarray) -> np.ndarray:
        return (pred_log_gmc(p, tau) - y_log) / se_log

    def resid_ols(p: np.ndarray) -> np.ndarray:
        return pred_log_gmc(p, tau) - y_log

    p0 = np.array([math.log(334.37), 1.024, math.log(18.93)], dtype=np.float64)
    res_w = optimize.least_squares(resid_w, p0, bounds=([math.log(50.0), 0.4, math.log(2.0)], [math.log(2000.0), 2.5, math.log(200.0)]))
    res_o = optimize.least_squares(resid_ols, p0, bounds=([math.log(50.0), 0.4, math.log(2.0)], [math.log(2000.0), 2.5, math.log(200.0)]))

    # Compute dwell times Omega_100 and Omega_40 for any (A, alpha, tau0)
    grid_d = np.arange(0, 3653, dtype=np.float64)
    rise = 1.0 - np.exp(-grid_d / 7.0)
    sig_vax = 0.85

    def calc_omegas(A: float, alpha: float, tau0: float) -> Tuple[float, float, float]:
        mu = math.log(A) - alpha * np.log1p(grid_d / tau0)
        k100 = rise * (1.0 - stats.norm.cdf((math.log(100.0) - mu) / sig_vax))
        k40 = rise * (1.0 - stats.norm.cdf((math.log(40.0) - mu) / sig_vax))
        k100[0] = k40[0] = 0.0
        g28 = A * (1.0 - math.exp(-28.0 / 7.0)) * ((1.0 + 28.0 / tau0) ** (-alpha))
        return float(np.trapezoid(k100, grid_d) / 365.25), float(np.trapezoid(k40, grid_d) / 365.25), float(g28)

    # Parametric bootstrap (2,000 replicates) combining published sampling SE + empirical residual overdispersion
    rss_o = float(np.sum(res_o.fun ** 2))
    s2_resid = rss_o / max(len(tau) - 3, 1)
    sd_boot = np.sqrt(se_log ** 2 + s2_resid)
    rng = np.random.default_rng(20261219)
    boot_rows = []
    for _ in range(2000):
        yb = y_log + rng.normal(0.0, sd_boot)
        rb = optimize.least_squares(
            lambda p: (pred_log_gmc(p, tau) - yb) / se_log,
            res_w.x,
            bounds=([math.log(50.0), 0.4, math.log(2.0)], [math.log(2000.0), 2.5, math.log(200.0)]),
            max_nfev=200,
        )
        A_b, al_b, t0_b = math.exp(rb.x[0]), float(rb.x[1]), math.exp(rb.x[2])
        om100_b, om40_b, g28_b = calc_omegas(A_b, al_b, t0_b)
        # Co-purified rescaling to Tang 2025 Day-28 GMC 51.95 (95% CI 46.3-58.3)
        g28_tang_b = math.exp(math.log(51.95) + rng.normal(0.0, (math.log(58.3) - math.log(46.3)) / (2 * 1.959964)))
        A_cop_b = A_b * (g28_tang_b / max(g28_b, 1e-6))
        om100_cop_b, om40_cop_b, _ = calc_omegas(A_cop_b, al_b, t0_b)
        boot_rows.append((A_b, al_b, t0_b, om100_b, om40_b, g28_b, A_cop_b, om100_cop_b, om40_cop_b))

    bdf = pd.DataFrame(
        boot_rows,
        columns=["A_comp", "alpha", "tau0_d", "omega100_comp_yr", "omega40_comp_yr", "gmc28_comp", "A_copur", "omega100_copur_yr", "omega40_copur_yr"],
    )

    # Frozen model values vs WLS & OLS fits
    om100_frz, om40_frz, g28_frz = calc_omegas(334.37, 1.024, 18.93)
    A_cop_frz = 334.37 * (51.95 / g28_frz)
    om100_cop_frz, om40_cop_frz, _ = calc_omegas(A_cop_frz, 1.024, 18.93)

    A_w, al_w, t0_w = math.exp(res_w.x[0]), float(res_w.x[1]), math.exp(res_w.x[2])
    om100_w, om40_w, g28_w = calc_omegas(A_w, al_w, t0_w)
    A_o, al_o, t0_o = math.exp(res_o.x[0]), float(res_o.x[1]), math.exp(res_o.x[2])
    om100_o, om40_o, g28_o = calc_omegas(A_o, al_o, t0_o)

    anchors["pred_frozen_gmc"] = np.exp(pred_log_gmc(p0, tau))
    anchors["pred_wls_gmc"] = np.exp(pred_log_gmc(res_w.x, tau))
    anchors["pred_ols_gmc"] = np.exp(pred_log_gmc(res_o.x, tau))
    anchors["log_resid_frozen"] = np.log(anchors["pred_frozen_gmc"]) - y_log
    anchors["log_resid_wls"] = np.log(anchors["pred_wls_gmc"]) - y_log

    summary = {
        "n_component_anchors": len(anchors),
        "frozen_model_eq_s7": {
            "A_comp": 334.37, "alpha": 1.024, "tau0_d": 18.93, "sig_vax": 0.85,
            "gmc28_comp": round(g28_frz, 2), "omega100_comp_yr": round(om100_frz, 4), "omega40_comp_yr": round(om40_frz, 4),
            "A_copur": round(A_cop_frz, 2), "omega100_copur_yr": round(om100_cop_frz, 4), "omega40_copur_yr": round(om40_cop_frz, 4),
            "r2_log_scale": round(float(1.0 - np.sum((pred_log_gmc(p0, tau) - y_log) ** 2) / np.sum((y_log - y_log.mean()) ** 2)), 4),
            "rmse_log_scale": round(float(np.sqrt(np.mean((pred_log_gmc(p0, tau) - y_log) ** 2))), 4),
        },
        "reproducible_wls_fit": {
            "A_comp": round(A_w, 2), "alpha": round(al_w, 4), "tau0_d": round(t0_w, 2),
            "gmc28_comp": round(g28_w, 2), "omega100_comp_yr": round(om100_w, 4), "omega40_comp_yr": round(om40_w, 4),
            "r2_log_scale": round(float(1.0 - np.sum((pred_log_gmc(res_w.x, tau) - y_log) ** 2) / np.sum((y_log - y_log.mean()) ** 2)), 4),
            "rmse_log_scale": round(float(np.sqrt(np.mean((pred_log_gmc(res_w.x, tau) - y_log) ** 2))), 4),
        },
        "reproducible_ols_fit": {
            "A_comp": round(A_o, 2), "alpha": round(al_o, 4), "tau0_d": round(t0_o, 2),
            "gmc28_comp": round(g28_o, 2), "omega100_comp_yr": round(om100_o, 4), "omega40_comp_yr": round(om40_o, 4),
            "r2_log_scale": round(float(1.0 - rss_o / np.sum((y_log - y_log.mean()) ** 2)), 4),
            "rmse_log_scale": round(float(np.sqrt(rss_o / len(tau))), 4),
        },
        "bootstrap_2000_ci95": {
            col: {
                "median": round(float(bdf[col].median()), 4),
                "ci95_lo": round(float(bdf[col].quantile(0.025)), 4),
                "ci95_hi": round(float(bdf[col].quantile(0.975)), 4),
            }
            for col in bdf.columns
        },
    }
    anchors.to_csv(OUT_DIR / "u09_booster_kinetics_nls_anchors.csv", index=False)
    return anchors, summary


def run_part3_leave_out_wujin(
    demo: Dict[str, object],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    rank1_row: Dict[str, object],
) -> Dict[str, object]:
    """Refit Rank 1 Global MLE excluding all 5 Yuan2026_WJ composite strata (145 strata, N=54,047)."""
    dr_yr, eta_b, psi_b = float(rank1_row["dr_yr"]), float(rank1_row["eta"]), float(rank1_row["psi_boost"])
    k_dict = kernels["serion_2008"]
    cohort_grid = targets["cohort_grid"]
    sero_no_wj = [r for r in targets["sero_records"] if r["study_id"] != "Yuan2026_WJ"]
    assert len(sero_no_wj) == 145
    n_tot_no_wj = int(sum(r["n_tot"] for r in sero_no_wj))

    sim1_ref = core.run_sveiars_model(0.08, 0.92, 0.42, 0.20, 0.58, demo, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0)
    ms1 = core.compute_month_slices(sim1_ref["cal_yr"], targets)

    def neg_ll_no_wj(th: np.ndarray) -> float:
        b, pre_s, r20, r21, r23 = u02.unpack_5d(th)
        s = core.run_sveiars_model(b, pre_s, r20, r21, r23, demo, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0)
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        nbf = core.fit_nb2_monotone_rho_mle(sym_d, ms1, targets["mo_cases"], targets["mo_cal"], fixed_kappa=None)
        ka, na, pa, _ = core.evaluate_serology_predictions(s, psi_b, k_dict, sero_no_wj, cohort_grid)
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(nbf["ll_nb2"] + ll_bb)

    th0 = u02.pack_5d(
        float(rank1_row["beta0"]), float(rank1_row["pre_scale"]),
        float(rank1_row["r20"]), float(rank1_row["r21"]), float(rank1_row["r23"]),
    )
    sx = np.tile(th0, (6, 1))
    for j, stp in enumerate([0.03, 0.12, 0.12, 0.15, 0.15]):
        sx[j + 1, j] += stp
    res = optimize.minimize(
        neg_ll_no_wj, th0, method="Nelder-Mead",
        options={"initial_simplex": sx, "maxiter": 65, "xatol": 1.2e-3, "fatol": 1.5e-2},
    )
    b, pre_s, r20, r21, r23 = u02.unpack_5d(res.x)
    sim = core.run_sveiars_model(b, pre_s, r20, r21, r23, demo, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0)
    sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
    nbf = core.fit_nb2_monotone_rho_mle(sym_d, ms1, targets["mo_cases"], targets["mo_cal"], fixed_kappa=None)
    dyn = u02._compute_hysteresis_and_ppv_metrics(sim, psi_b, k_dict, targets)
    cal = sim["cal_yr"]
    inf_d = (sim["inf_rate"] * sim["pop"]).sum(axis=1)
    inf_24_m = float(inf_d[(cal >= 2024.0) & (cal < 2025.0)].sum() / 1e6)
    pred_24 = float(nbf["pred_mo"][168:180].sum())
    pred_25 = float(nbf["pred_mo"][180:192].sum())
    return {
        "n_strata": len(sero_no_wj),
        "n_subjects": n_tot_no_wj,
        "R0_no_wujin": round(b * float(demo["r0_per_beta"]), 3),
        "R0_full_150": round(float(rank1_row["R0"]), 3),
        "rho24_no_wujin_pct": round(float(nbf["rho_mo"][174] * 100.0), 3),
        "rho24_full_150_pct": round(float(rank1_row["rho24_pct"]), 3),
        "inf_2024_millions_no_wujin": round(inf_24_m, 2),
        "inf_2024_millions_full_150": round(float(rank1_row["inf_2024_10k"]) / 100.0, 2),
        "D_2021_no_wujin": round(float(dyn["hysteresis_D_2021_trough"]), 3),
        "D_2021_full_150": round(float(rank1_row["hysteresis_D_2021_trough"]), 3),
        "D_2024_no_wujin": round(float(dyn["hysteresis_D_2024_peak"]), 3),
        "D_2024_full_150": round(float(rank1_row["hysteresis_D_2024_peak"]), 3),
        "D_2025_no_wujin": round(float(dyn["hysteresis_D_2025_hangover"]), 3),
        "D_2025_full_150": round(float(rank1_row["hysteresis_D_2025_hangover"]), 3),
        "collapse_2025_no_wujin_pct": round((1.0 - pred_25 / pred_24) * 100.0, 2),
        "collapse_2025_full_150_pct": round((1.0 - float(rank1_row["collapse_2025_over_2024"])) * 100.0, 2),
        "ppv_18_39y_fold_no_wujin": round(float(dyn["ppv_18_39y_peak_to_trough_fold"]), 2),
        "ppv_18_39y_fold_full_150": round(float(rank1_row["ppv_18_39y_peak_to_trough_fold"]), 2),
    }


def run_part5_rank1_fig3_and_de_check(
    demo: Dict[str, object],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    grid_df: pd.DataFrame,
    ridge_df: pd.DataFrame,
) -> Dict[str, object]:
    """Unify Fig 3 exports to Rank 1 Global MLE + export TRUE all-9-ridge biweekly envelope + DE check."""
    r1 = grid_df.iloc[0].to_dict()  # Rank 1 Global MLE: D_R=80, eta=0.95, psi=1.00
    assert float(r1["dr_yr"]) == 80.0 and float(r1["eta"]) == 0.95 and float(r1["psi_boost"]) == 1.0

    sim_r1 = core.run_sveiars_model(
        float(r1["beta0"]), float(r1["pre_scale"]), float(r1["r20"]), float(r1["r21"]), float(r1["r23"]),
        demo, dr_yr=float(r1["dr_yr"]), eta_b=float(r1["eta"]), dt_days=1.0,
    )
    ms_r1 = core.compute_month_slices(sim_r1["cal_yr"], targets)
    sym_d_r1 = (sim_r1["sym_rate"] * sim_r1["pop"]).sum(axis=1)
    nb_r1 = core.fit_nb2_monotone_rho_mle(sym_d_r1, ms_r1, targets["mo_cases"], targets["mo_cal"])
    k_r1, n_r1, p_r1, _ = core.evaluate_serology_predictions(
        sim_r1, float(r1["psi_boost"]), kernels[str(r1["kernel"])], targets["sero_records"], targets["cohort_grid"]
    )
    ll_bb_r1, m_bb_r1, _ = core.fit_betabinom_dispersion_mle(k_r1, n_r1, p_r1)
    _, _, p_r1_prov, _ = core.evaluate_serology_predictions(
        sim_r1, float(r1["psi_boost"]), kernels[str(r1["kernel"])], targets["sero_records"], targets["cohort_grid"],
        prov_incidence_offset_alpha=float(r1["prov_offset_alpha_hat"]),
    )

    # Overwrite u02_r1_nb2_monthly_fit_2010_2025.csv & u02_r1_betabinom_serology_fit.csv with TRUE Rank 1 Global MLE
    pd.DataFrame({
        "year": targets["mo_yr"],
        "month": targets["mo_m"],
        "cal_yr": targets["mo_cal"],
        "obs_cases": targets["mo_cases"],
        "pred_nb2_mle_cases": nb_r1["pred_mo"],
        "rho_nb2_mle_pct": nb_r1["rho_mo"] * 100.0,
    }).to_csv(OUT_DIR / "u02_r1_nb2_monthly_fit_2010_2025.csv", index=False)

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
    sero_fit_df.to_csv(OUT_DIR / "u02_r1_betabinom_serology_fit.csv", index=False)

    # Compute exact Rank 1 study-level r, >=100 r, and 95% BB predictive interval coverage
    study_grp = sero_fit_df.groupby("study_id").apply(
        lambda g: pd.Series({
            "obs_pct": 100.0 * g["k_pos"].sum() / g["n_tot"].sum(),
            "pred_pct": float(np.average(g["pred_bb_national_pct"], weights=g["n_tot"])),
        }),
        include_groups=False,
    )
    r_study_r1 = float(np.corrcoef(study_grp["obs_pct"], study_grp["pred_pct"])[0, 1])
    sub100 = sero_fit_df[sero_fit_df["cutoff"] == 100]
    r_100_r1 = float(np.corrcoef(sub100["obs_pct"], sub100["pred_bb_national_pct"])[0, 1])

    in_pi95 = 0
    for i, rec in enumerate(targets["sero_records"]):
        n_i = int(round(rec["n_tot"]))
        k_i = int(round(rec["k_pos"]))
        p_i = float(p_r1[i])
        a_bb = p_i * m_bb_r1
        b_bb = (1.0 - p_i) * m_bb_r1
        ks = np.arange(0, n_i + 1)
        log_pmf = (
            special.gammaln(n_i + 1) - special.gammaln(ks + 1) - special.gammaln(n_i - ks + 1)
            + special.betaln(ks + a_bb, n_i - ks + b_bb) - special.betaln(a_bb, b_bb)
        )
        cdf = np.cumsum(np.exp(log_pmf))
        k_lo = int(np.searchsorted(cdf, 0.025))
        k_hi = int(np.searchsorted(cdf, 0.975))
        if k_lo <= k_i <= k_hi:
            in_pi95 += 1

    # Compute exact ALL-9-RIDGE biweekly envelope (2010–2025) for Fig 3a & Fig 3e!
    ridge_cells = []
    for _, rr in ridge_df.iterrows():
        cell = rr.to_dict()
        cell["regime_label"] = f"Ridge_rank{int(rr['rank_profiled'])}_dr{rr['dr_yr']:g}_eta{rr['eta']:.2f}_psi{rr['psi_boost']:.2f}"
        ridge_cells.append(cell)
    wk9_df, _, _ = u02.export_empirical_dynamic_ppv_2010_2025(ridge_cells, demo, kernels, targets)
    om100 = float(kernels["serion_2008_omega_100"] if "serion_2008_omega_100" in kernels else kernels["omega_yr"]["serion_2008"][100])
    wk9_df["static_inv_100k"] = np.maximum(
        0.0,
        -np.log(np.maximum((1.0 - wk9_df["p100_pct"] / 100.0) / (1.0 - core.B0_DEFAULT), 1e-6)) / om100 * 1e5,
    )
    r1_lbl = ridge_cells[0]["regime_label"]
    wk_r1_only = wk9_df[wk9_df["regime"] == r1_lbl].set_index(["cal_yr", "age_key"])

    env_rows = []
    for (cy, ak), grp in wk9_df.groupby(["cal_yr", "age_key"], sort=True):
        r1_pt = wk_r1_only.loc[(cy, ak)]
        env_rows.append({
            "cal_yr": float(cy),
            "age_key": ak,
            "inf_r1_100k": float(r1_pt["inf_ann_rate_100k"]),
            "inf_lo_100k": float(grp["inf_ann_rate_100k"].min()),
            "inf_hi_100k": float(grp["inf_ann_rate_100k"].max()),
            "static_r1_100k": float(r1_pt["static_inv_100k"]),
            "static_lo_100k": float(grp["static_inv_100k"].min()),
            "static_hi_100k": float(grp["static_inv_100k"].max()),
            "p100_r1_pct": float(r1_pt["p100_pct"]),
            "p100_lo_pct": float(grp["p100_pct"].min()),
            "p100_hi_pct": float(grp["p100_pct"].max()),
            "ppv_r1_pct": float(r1_pt["ppv_recent_inf_lt1y_pct"]),
            "ppv_lo_pct": float(grp["ppv_recent_inf_lt1y_pct"].min()),
            "ppv_hi_pct": float(grp["ppv_recent_inf_lt1y_pct"].max()),
            "ppv_mid_pct": 0.5 * (float(grp["ppv_recent_inf_lt1y_pct"].min()) + float(grp["ppv_recent_inf_lt1y_pct"].max())),
        })
    pd.DataFrame(env_rows).to_csv(OUT_DIR / "u09_ridge9_biweekly_envelope_2010_2025.csv", index=False)

    # Quick Differential Evolution global-optimality spot-check on Rank 1 (dt=2.0 -> dt=1.0 polish)
    sim2_ref = core.run_sveiars_model(0.08, 0.92, 0.42, 0.20, 0.58, demo, dr_yr=80.0, eta_b=0.95, dt_days=2.0)
    ms2 = core.compute_month_slices(sim2_ref["cal_yr"], targets)

    def neg_ll_r1(th: np.ndarray, dt_days: float) -> float:
        b, pre_s, r20, r21, r23 = u02.unpack_5d(th)
        s = core.run_sveiars_model(b, pre_s, r20, r21, r23, demo, dr_yr=80.0, eta_b=0.95, dt_days=dt_days)
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        ms = ms2 if dt_days > 1.5 else ms_r1
        nbf = core.fit_nb2_monotone_rho_mle(sym_d, ms, targets["mo_cases"], targets["mo_cal"], fixed_kappa=None)
        ka, na, pa, _ = core.evaluate_serology_predictions(
            s, 1.0, kernels["serion_2008"], targets["sero_records"], targets["cohort_grid"]
        )
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(nbf["ll_nb2"] + ll_bb)

    de_res = optimize.differential_evolution(
        neg_ll_r1,
        bounds=[(math.log(0.02), math.log(0.16)), (-2.5, 2.5), (-2.5, 2.5), (-2.5, 3.0), (-2.5, 3.5)],
        args=(2.0,),
        maxiter=18,
        popsize=6,
        tol=0.05,
        seed=20261219,
        polish=False,
    )
    de_nm = optimize.minimize(
        neg_ll_r1, de_res.x, args=(1.0,), method="Nelder-Mead",
        options={"maxiter": 60, "xatol": 1.2e-3, "fatol": 1.5e-2},
    )
    b_de, *_ = u02.unpack_5d(de_nm.x)
    ll_de = float(-de_nm.fun)

    return {
        "rank1_fig3_unification": {
            "dr_yr": float(r1["dr_yr"]),
            "eta": float(r1["eta"]),
            "psi_boost": float(r1["psi_boost"]),
            "R0": round(float(r1["R0"]), 3),
            "r0_per_beta_exact": round(float(demo["r0_per_beta"]), 6),
            "kappa_nb_rank1": round(float(nb_r1["kappa_nb"]), 4),
            "m_bb_rank1": round(float(m_bb_r1), 4),
            "ll_joint_rank1": round(float(nb_r1["ll_nb2"] + ll_bb_r1), 3),
            "study_level_r_rank1": round(r_study_r1, 4),
            "ge100_stratum_r_rank1": round(r_100_r1, 4),
            "strata_within_95_bb_pi_rank1": f"{in_pi95}/150 ({100.0*in_pi95/150:.1f}%)",
            "ridge9_envelope_rows": len(env_rows),
        },
        "de_vs_10start_nm_verification_rank1": {
            "ll_10start_nm": round(float(r1["ll_joint_profiled"]), 3),
            "ll_de_plus_nm": round(ll_de, 3),
            "delta_ll_de_minus_10start": round(ll_de - float(r1["ll_joint_profiled"]), 3),
            "R0_10start_nm": round(float(r1["R0"]), 3),
            "R0_de_plus_nm": round(b_de * float(demo["r0_per_beta"]), 3),
        },
    }


def main() -> None:
    t0 = time.time()
    n_workers = min(6, os.cpu_count() or 4)
    demo = core.load_china_demography_and_contacts()
    kernels = core.load_daily_antibody_kernels()
    targets = core.load_empirical_targets(demo, use_fulltext_serology=True)

    # Verify Huzhou is now Euroimmun (56 Euroimmun, 66 Virion_Serion, 28 Domestic_WHO_IU)
    af_counts = pd.Series([r["assay_family"] for r in targets["sero_records"]]).value_counts().to_dict()
    print(f"[u09] Verified assay-family strata counts: {af_counts}", flush=True)
    assert af_counts["Euroimmun"] == 56 and af_counts["Virion_Serion"] == 66 and af_counts["Domestic_WHO_IU"] == 28

    grid_df = pd.read_csv(OUT_DIR / "u02_orthogonal_4d_grid_results.csv")
    ridge_df = grid_df[grid_df["delta_ll_profiled"] >= -3.0].copy()
    rank1_row = grid_df.iloc[0].to_dict()

    # --- PART 4: Booster kinetics NLS + bootstrap (fast, ~2s) ---
    print("[u09] Part 4: Reproducible NLS booster kinetics + 2,000-rep bootstrap...", flush=True)
    _, kin_sum = run_part4_booster_kinetics_nls()
    print(f"      Frozen Eq S7: {kin_sum['frozen_model_eq_s7']}", flush=True)
    print(f"      WLS NLS fit : {kin_sum['reproducible_wls_fit']}", flush=True)

    # --- PART 2: Re-run Assay-Family Sensitivity with Huzhou = Euroimmun ---
    print("[u09] Part 2: Re-running assay-family sensitivity (56 Euroimmun / 66 Virion / 28 Domestic)...", flush=True)
    assay_df, assay_sum = u02.run_assay_family_platform_sensitivity(
        demo, kernels, targets, ridge_df, maxiter=85, n_workers=n_workers
    )
    assay_df.to_csv(OUT_DIR / "u02_assay_family_sensitivity.csv", index=False)
    prof_ci_df, prof_ci_sum = u07a.run_analysis_5_assay_offsets(n_workers=n_workers)
    prof_ci_df.to_csv(OUT_DIR / "u07a_assay_offset_profile_ci.csv", index=False)
    print(f"      Updated Rank 1 fixed 5D assay LRT P={assay_df.iloc[0]['lrt_pval_2df']:.4f}, "
          f"Euroimmun HR={assay_df.iloc[0]['mult_euroimmun']:.3f}, Domestic HR={assay_df.iloc[0]['mult_domestic_who']:.3f}", flush=True)
    j7 = assay_df[assay_df["analysis_type"] == "joint_reopt_5d_plus_assay"].iloc[0]
    print(f"      Updated Rank 1 joint 7D assay LRT P={j7['lrt_pval_2df']:.4f}, "
          f"Euroimmun HR={j7['mult_euroimmun']:.3f}, Domestic HR={j7['mult_domestic_who']:.3f}", flush=True)

    # --- PART 3: Leave-out-Wujin check ---
    print("[u09] Part 3: Running leave-out-Wujin calibration sensitivity check (145 strata)...", flush=True)
    wj_sum = run_part3_leave_out_wujin(demo, kernels, targets, rank1_row)
    print(f"      Leave-out-Wujin: {wj_sum}", flush=True)

    # --- PART 5: Rank 1 Fig 3 unification + 9-ridge envelope + DE verification ---
    print("[u09] Part 5: Unifying Fig 3 exports to Rank 1 Global MLE + 9-ridge envelope + DE check...", flush=True)
    p5_sum = run_part5_rank1_fig3_and_de_check(demo, kernels, targets, grid_df, ridge_df)
    print(f"      Rank 1 Fig 3 stats: {p5_sum['rank1_fig3_unification']}", flush=True)
    print(f"      DE vs 10-start NM : {p5_sum['de_vs_10start_nm_verification_rank1']}", flush=True)

    # --- PART 1: True Pre-2025 Holdout Out-of-Sample Validation (9 ridge + 5 MRBP) ---
    print("[u09] Part 1: Running TRUE pre-2025 holdout validation (withholding all 2025 notifications)...", flush=True)
    holdout_tasks_2s = [(rr.to_dict(), False, 75) for _, rr in ridge_df.iterrows()]
    # Also run strict <=2024 serology (excluding Li2025_BJ8 Sep 2024–Feb 2025) on top 3 ridge cells
    holdout_tasks_2s += [(rr.to_dict(), True, 75) for _, rr in ridge_df.head(3).iterrows()]

    mrbp_specs = [
        ("M0_SingleStrain_NoAgePCRShift", 1.00, 1.00, False, float(rank1_row["dr_yr"]), float(rank1_row["eta"]), float(rank1_row["psi_boost"])),
        ("M1_SingleStrain_SchoolPCRShift", 1.00, 1.00, True, float(rank1_row["dr_yr"]), float(rank1_row["eta"]), float(rank1_row["psi_boost"])),
        ("M2_ModerateMRBP_SchoolPCRShift", 1.25, 1.08, True, float(rank1_row["dr_yr"]), float(rank1_row["eta"]), float(rank1_row["psi_boost"])),
        ("M3_StrongMRBP_SchoolPCRShift", 1.40, 1.18, True, float(rank1_row["dr_yr"]), float(rank1_row["eta"]), float(rank1_row["psi_boost"])),
        ("M4_StrongMRBP_NoAgePCRShift", 1.40, 1.18, False, float(rank1_row["dr_yr"]), float(rank1_row["eta"]), float(rank1_row["psi_boost"])),
    ]

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        ho_2s_rows = list(ex.map(_fit_single_holdout_2stream, holdout_tasks_2s))
        ho_mrbp_rows = list(ex.map(_fit_single_holdout_mrbp, mrbp_specs))

    ho_2s_df = pd.DataFrame(ho_2s_rows)
    ho_mrbp_df = pd.DataFrame(ho_mrbp_rows)
    ho_2s_df.to_csv(OUT_DIR / "u09_true_pre2025_holdout_validation.csv", index=False)
    ho_mrbp_df.to_csv(OUT_DIR / "u09_mrbp_pre2025_holdout_validation.csv", index=False)

    sub_150 = ho_2s_df[ho_2s_df["holdout_spec"] == "pre2025_notif_holdout_150strata_180mo"]
    sub_142 = ho_2s_df[ho_2s_df["holdout_spec"] == "strict_le2024_142strata_180mo"]
    print(f"      True pre-2025 holdout (9 ridge, 150 sero + 180 mo): 2025 OOS collapse = "
          f"{sub_150['pred_2025_collapse_oos_pct'].min():.1f}–{sub_150['pred_2025_collapse_oos_pct'].max():.1f}% "
          f"(obs pub: {sub_150['obs_2025_collapse_pub_pct'].iloc[0]:.1f}%, finalized: 93.0%)", flush=True)
    print(f"      Strict <=2024 holdout (top 3, 142 sero + 180 mo)  : 2025 OOS collapse = "
          f"{sub_142['pred_2025_collapse_oos_pct'].min():.1f}–{sub_142['pred_2025_collapse_oos_pct'].max():.1f}%", flush=True)
    print("      3-stream MRBP pre-2025 holdout (180 mo + 15 yr age):", flush=True)
    print(ho_mrbp_df[["regime_id", "pred_5_9y_share_2024_pct", "pred_all_collapse_2025_oos_pct", "pred_5_9y_collapse_2025_oos_pct", "pred_lt1y_collapse_2025_oos_pct"]].to_string(index=False), flush=True)

    master = {
        "elapsed_sec": round(time.time() - t0, 1),
        "assay_family_counts_corrected": af_counts,
        "part1_true_pre2025_holdout_summary": {
            "ridge9_150sero_180mo_collapse_range_pct": [
                round(float(sub_150["pred_2025_collapse_oos_pct"].min()), 2),
                round(float(sub_150["pred_2025_collapse_oos_pct"].max()), 2),
            ],
            "ridge9_150sero_180mo_D2021_range": [
                round(float(sub_150["hysteresis_D_2021_trough"].min()), 2),
                round(float(sub_150["hysteresis_D_2021_trough"].max()), 2),
            ],
            "ridge9_150sero_180mo_D2024_range": [
                round(float(sub_150["hysteresis_D_2024_peak"].min()), 2),
                round(float(sub_150["hysteresis_D_2024_peak"].max()), 2),
            ],
            "ridge9_150sero_180mo_D2025_range": [
                round(float(sub_150["hysteresis_D_2025_hangover"].min()), 2),
                round(float(sub_150["hysteresis_D_2025_hangover"].max()), 2),
            ],
            "top3_142sero_180mo_collapse_range_pct": [
                round(float(sub_142["pred_2025_collapse_oos_pct"].min()), 2),
                round(float(sub_142["pred_2025_collapse_oos_pct"].max()), 2),
            ],
            "mrbp_supported_M1_M3_5_9y_oos_collapse_pct": [
                round(float(ho_mrbp_df[ho_mrbp_df["allow_school_pcr_shift"]]["pred_5_9y_collapse_2025_oos_pct"].min()), 2),
                round(float(ho_mrbp_df[ho_mrbp_df["allow_school_pcr_shift"]]["pred_5_9y_collapse_2025_oos_pct"].max()), 2),
            ],
            "mrbp_supported_M1_M3_all_oos_collapse_pct": [
                round(float(ho_mrbp_df[ho_mrbp_df["allow_school_pcr_shift"]]["pred_all_collapse_2025_oos_pct"].min()), 2),
                round(float(ho_mrbp_df[ho_mrbp_df["allow_school_pcr_shift"]]["pred_all_collapse_2025_oos_pct"].max()), 2),
            ],
            "mrbp_supported_M1_M3_lt1y_oos_collapse_pct": [
                round(float(ho_mrbp_df[ho_mrbp_df["allow_school_pcr_shift"]]["pred_lt1y_collapse_2025_oos_pct"].min()), 2),
                round(float(ho_mrbp_df[ho_mrbp_df["allow_school_pcr_shift"]]["pred_lt1y_collapse_2025_oos_pct"].max()), 2),
            ],
        },
        "part2_assay_family_huzhou_corrected": {
            "u02_summary": assay_sum,
            "u07a_profile_ci_summary": prof_ci_sum,
        },
        "part3_leave_out_wujin": wj_sum,
        "part4_booster_kinetics_nls": kin_sum,
        "part5_rank1_fig3_and_de": p5_sum,
    }
    (OUT_DIR / "u09_audit_remediation_summary.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False)
    )
    print(f"[u09] Complete in {master['elapsed_sec']}s -> results/nc_upgrades/u09_audit_remediation_summary.json", flush=True)


def run_part6_accelerated_decay_stress_test(
    demo: Dict[str, object],
    kernels: Dict[str, Dict[int, np.ndarray]],
    targets: Dict[str, object],
    ridge_df: pd.DataFrame,
) -> pd.DataFrame:
    """Reproducible forward-only accelerated community high-titer decay stress test (1.0x, 1.5x, 2.0x, 2.5x)
    holding the 9 calibrated 95% confidence-ridge epidemic trajectories fixed."""
    k_base = kernels["serion_2008"]
    t_grid = np.arange(len(k_base[100]), dtype=np.float64)
    rows = []
    for mult in (1.0, 1.5, 2.0, 2.5):
        k_dict_acc = {
            c: np.interp(t_grid * mult, t_grid, np.asarray(k_base[c], dtype=np.float64), right=0.0)
            for c in k_base
        }
        omega_yr = float(np.sum(k_dict_acc[100]) / 365.0)
        for rank_i, (_, rr) in enumerate(ridge_df.iterrows(), start=1):
            sim = core.run_sveiars_model(
                float(rr["beta0"]), float(rr["pre_scale"]),
                float(rr["r20"]), float(rr["r21"]), float(rr["r23"]),
                demo, dr_yr=float(rr["dr_yr"]), eta_b=float(rr["eta"]), dt_days=1.0,
            )
            dyn = u02._compute_hysteresis_and_ppv_metrics(sim, float(rr["psi_boost"]), k_dict_acc, targets)
            rows.append({
                "decay_speed_mult": mult,
                "omega_100_yr": round(omega_yr, 4),
                "ridge_rank": rank_i,
                "dr_yr": float(rr["dr_yr"]),
                "eta": float(rr["eta"]),
                "psi_boost": float(rr["psi_boost"]),
                "hysteresis_D_2021_trough": round(float(dyn["hysteresis_D_2021_trough"]), 4),
                "hysteresis_D_2024_peak": round(float(dyn["hysteresis_D_2024_peak"]), 4),
                "peak_underestimation_pct": round((1.0 - float(dyn["hysteresis_D_2024_peak"])) * 100.0, 2),
                "hysteresis_D_2025_hangover": round(float(dyn["hysteresis_D_2025_hangover"]), 4),
                "ppv_18_39y_2021_pct": round(float(dyn["ppv_18_39y_2021_pct"]), 4),
                "ppv_18_39y_2024_pct": round(float(dyn["ppv_18_39y_2024_pct"]), 4),
                "ppv_18_39y_peak_to_trough_fold": round(float(dyn["ppv_18_39y_peak_to_trough_fold"]), 3),
            })
    df_acc = pd.DataFrame(rows)
    df_acc.to_csv(OUT_DIR / "u09_accelerated_decay_stress_test.csv", index=False)
    return df_acc


def run_part7_m2_school_contact_plus25(
    demo: Dict[str, object],
    kernels: Dict[str, Dict[int, np.ndarray]],
    targets: Dict[str, object],
    rank1_row: Dict[str, object],
) -> pd.DataFrame:
    """Reproducible 3-stream M2 +25% school-contact sensitivity check anchored strictly to the archived M2 baseline."""
    mrbp_df = pd.read_csv(OUT_DIR / "u02_mrbp_surge_sensitivity.csv")
    m2_base = mrbp_df[mrbp_df["regime_id"] == "M2_ModerateMRBP_SchoolPCRShift"].iloc[0]

    # Build demo copy with +25% reciprocity-balanced school contacts and updated r0_per_beta
    demo_p25 = dict(demo)
    c_sch_p25 = core.balance_reciprocity(demo["C_school"] * 1.25, demo["pop_2024"])
    demo_p25["C_school"] = c_sch_p25
    c_tot_p25 = demo["C_home"] + c_sch_p25 + demo["C_work_other"]
    demo_p25["C_all"] = c_tot_p25
    # Recompute next-generation r0_per_beta consistently
    tau_unvac = core.P_SYM_0 * (1.0 / core.GAMMA_I) + (1.0 - core.P_SYM_0) * core.RHO_A_BASE * (1.0 / core.GAMMA_A)
    demo_p25["r0_per_beta"] = float(np.max(np.abs(np.linalg.eigvals(c_tot_p25 * tau_unvac[None, :]))))

    sim_ref = core.run_sveiars_model(0.06, 0.9, 0.45, 0.30, 0.50, demo_p25, dt_days=1.0)
    month_slices_dt1 = core.compute_month_slices(sim_ref["cal_yr"], targets)
    k_dict = kernels["serion_2008"]
    cohort_grid = targets["cohort_grid"]
    sero_recs = targets["sero_records"]
    dr_yr = float(rank1_row["dr_yr"])
    eta_b = float(rank1_row["eta"])
    psi_b = float(rank1_row["psi_boost"])
    min_beta0 = u02.MRBP_MIN_R0_PRE2022 / float(demo_p25["r0_per_beta"])

    def neg_ll(th: np.ndarray) -> float:
        b, pre_s, r20, r21, r23 = u02.unpack_mrbp_5d(th, min_beta0=min_beta0)
        s = core.run_sveiars_model(
            b, pre_s, r20, r21, r23, demo_p25,
            dr_yr=dr_yr, eta_b=eta_b,
            mrbp_dur_mult=1.25, mrbp_trans_mult=1.08, dt_days=1.0,
        )
        sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
        nbf = core.fit_nb2_monotone_rho_mle(
            sym_d, month_slices_dt1, targets["mo_cases"], targets["mo_cal"], fixed_kappa=None
        )
        ka, na, pa, _ = core.evaluate_serology_predictions(s, psi_b, k_dict, sero_recs, cohort_grid)
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        age_fit = core.fit_age_structured_reporting_mle(
            s, targets, allow_school_pcr_shift=True, precomputed_nb_agg=nbf
        )
        return -float(nbf["ll_nb2"] + ll_bb + age_fit["ll_age_nb2"])

    seeds = []
    for b0 in (min_beta0, max(min_beta0, 0.060), 0.072, 0.085):
        for z21 in (-0.7, 0.2, 1.0):
            seeds.append(np.array([math.log(b0), 0.35, -0.10, z21, 1.3], dtype=np.float64))
    scored = sorted([(neg_ll(x0), x0) for x0 in seeds], key=lambda z: z[0])
    best_x, best_val = scored[0][1].copy(), scored[0][0]
    for rank_i in range(2):
        x_start = scored[rank_i][1].copy()
        init_simplex = np.tile(x_start, (6, 1))
        for j, stp in enumerate([0.07, 0.35, 0.35, 0.40, 0.40]):
            init_simplex[j + 1, j] += stp
        res = optimize.minimize(
            neg_ll, x_start, method="Nelder-Mead",
            options={"initial_simplex": init_simplex, "maxiter": 95 if rank_i == 0 else 65, "xatol": 2e-3, "fatol": 2e-2},
        )
        if res.fun < best_val:
            best_val, best_x = float(res.fun), res.x.copy()

    b, pre_s, r20, r21, r23 = u02.unpack_mrbp_5d(best_x, min_beta0=min_beta0)
    sim_1 = core.run_sveiars_model(
        b, pre_s, r20, r21, r23, demo_p25,
        dr_yr=dr_yr, eta_b=eta_b, mrbp_dur_mult=1.25, mrbp_trans_mult=1.08, dt_days=1.0,
    )
    sym_d1 = (sim_1["sym_rate"] * sim_1["pop"]).sum(axis=1)
    nbf1 = core.fit_nb2_monotone_rho_mle(
        sym_d1, month_slices_dt1, targets["mo_cases"], targets["mo_cal"], fixed_kappa=None
    )
    ka, na, pa, _ = core.evaluate_serology_predictions(sim_1, psi_b, k_dict, sero_recs, cohort_grid)
    ll_bb1, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
    age_fit = core.fit_age_structured_reporting_mle(
        sim_1, targets, allow_school_pcr_shift=True, precomputed_nb_agg=nbf1
    )
    ll_tot = float(nbf1["ll_nb2"] + ll_bb1 + age_fit["ll_age_nb2"])
    pred_24 = age_fit["pred_year_age"][14]
    pred_21 = age_fit["pred_year_age"][11]
    sym_24 = age_fit["sym_year_age"][14]
    sym_21 = age_fit["sym_year_age"][11]
    f_epi_all = float(age_fit["f_epi_total_2021_2024"] * 100.0)
    epi_59 = float(sym_24[3] / max(sym_21[3], 1e-9))
    tot_59 = float(pred_24[3] / max(pred_21[3], 1e-9))
    f_epi_59 = math.log(epi_59) / max(math.log(tot_59), 1e-9) * 100.0
    share_59 = float(pred_24[3] / pred_24.sum() * 100.0)
    col_59 = float((1.0 - age_fit["pred_year_age"][15, 3] / max(pred_24[3], 1e-9)) * 100.0)
    col_all = float((1.0 - age_fit["pred_year_age"][15].sum() / max(pred_24.sum(), 1e-9)) * 100.0)

    out_df = pd.DataFrame([
        {
            "scenario": "M2_baseline_archived",
            "school_contact_mult": 1.00,
            "ll_total_3stream": round(float(m2_base["ll_total_3stream"]), 4),
            "delta_ll_vs_m2_base": 0.0,
            "R0_pre2022": round(float(m2_base["R0_pre2022"]), 4),
            "pred_5_9y_share_2024_pct": round(float(m2_base["pred_5_9y_share_2024_pct"]), 4),
            "all_age_rebound_log_share_pct": round(float(m2_base["f_epi_total_2021_2024_pct"]), 4),
            "age_5_9y_rebound_log_share_pct": round(float(m2_base["f_epi_5_9y_2021_2024_pct"]), 4),
            "pred_5_9y_collapse_2025_pct": round(abs(float(m2_base["pred_5_9y_collapse_2025_vs_2024_pct"])), 4),
            "pred_all_collapse_2025_pct": None,
        },
        {
            "scenario": "M2_school_contacts_plus25pct",
            "school_contact_mult": 1.25,
            "ll_total_3stream": round(ll_tot, 4),
            "delta_ll_vs_m2_base": round(ll_tot - float(m2_base["ll_total_3stream"]), 4),
            "R0_pre2022": round(float(b * demo_p25["r0_per_beta"]), 4),
            "pred_5_9y_share_2024_pct": round(share_59, 4),
            "all_age_rebound_log_share_pct": round(f_epi_all, 4),
            "age_5_9y_rebound_log_share_pct": round(f_epi_59, 4),
            "pred_5_9y_collapse_2025_pct": round(col_59, 4),
            "pred_all_collapse_2025_pct": round(col_all, 4),
        },
    ])
    out_df.to_csv(OUT_DIR / "u09_m2_school_contact_plus25_sensitivity.csv", index=False)
    return out_df


def run_part8_ridge9_2025_notification_collapse(
    demo: Dict[str, object],
    targets: Dict[str, object],
    ridge_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute and archive exact predicted 2025-to-2024 notification collapse vs infection collapse across all 9 ridge sets."""
    sim_ref = core.run_sveiars_model(0.06, 0.9, 0.45, 0.30, 0.50, demo, dt_days=1.0)
    month_slices_dt1 = core.compute_month_slices(sim_ref["cal_yr"], targets)
    mo_yr = np.floor(targets["mo_cal"]).astype(int)
    rows = []
    for rank_i, (_, rr) in enumerate(ridge_df.iterrows(), start=1):
        sim = core.run_sveiars_model(
            float(rr["beta0"]), float(rr["pre_scale"]),
            float(rr["r20"]), float(rr["r21"]), float(rr["r23"]),
            demo, dr_yr=float(rr["dr_yr"]), eta_b=float(rr["eta"]), dt_days=1.0,
        )
        sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        nbf = core.fit_nb2_monotone_rho_mle(
            sym_d, month_slices_dt1, targets["mo_cases"], targets["mo_cal"], fixed_kappa=None
        )
        p24 = float(nbf["pred_mo"][mo_yr == 2024].sum())
        p25 = float(nbf["pred_mo"][mo_yr == 2025].sum())
        inf_ratio = float(rr["collapse_2025_over_2024"])
        notif_ratio = p25 / max(p24, 1e-6)
        rows.append({
            "ridge_rank": rank_i,
            "dr_yr": float(rr["dr_yr"]),
            "eta": float(rr["eta"]),
            "psi_boost": float(rr["psi_boost"]),
            "pred_notif_2024": round(p24, 1),
            "pred_notif_2025": round(p25, 1),
            "pred_notif_ratio_2025_over_2024": round(notif_ratio, 4),
            "pred_notif_collapse_2025_pct": round((1.0 - notif_ratio) * 100.0, 2),
            "pred_inf_ratio_2025_over_2024": round(inf_ratio, 4),
            "pred_inf_collapse_2025_pct": round((1.0 - inf_ratio) * 100.0, 2),
        })
    df_nc = pd.DataFrame(rows)
    df_nc.to_csv(OUT_DIR / "u09_ridge9_2025_notification_collapse.csv", index=False)
    return df_nc


if __name__ == "__main__":
    if "--audit-patch-only" in sys.argv:
        t0 = time.time()
        demo = core.load_china_demography_and_contacts()
        kernels = core.load_daily_antibody_kernels()
        targets = core.load_empirical_targets(demo, use_fulltext_serology=True)
        grid_df = pd.read_csv(OUT_DIR / "u02_orthogonal_4d_grid_results.csv")
        ridge_df = grid_df[grid_df["delta_ll_profiled"] >= -3.0].copy()
        rank1_row = grid_df.iloc[0].to_dict()

        print("[u09-patch] Re-running M3/M4 pre-2025 holdout with corrected m_trans=1.18...", flush=True)
        ho_mrbp_df = pd.read_csv(OUT_DIR / "u09_mrbp_pre2025_holdout_validation.csv")
        fix_specs = [
            ("M3_StrongMRBP_SchoolPCRShift", 1.40, 1.18, True, float(rank1_row["dr_yr"]), float(rank1_row["eta"]), float(rank1_row["psi_boost"])),
            ("M4_StrongMRBP_NoAgePCRShift", 1.40, 1.18, False, float(rank1_row["dr_yr"]), float(rank1_row["eta"]), float(rank1_row["psi_boost"])),
        ]
        with ProcessPoolExecutor(max_workers=2, initializer=_init_worker) as ex:
            fixed_rows = list(ex.map(_fit_single_holdout_mrbp, fix_specs))
        for fr in fixed_rows:
            ho_mrbp_df = ho_mrbp_df[ho_mrbp_df["regime_id"] != fr["regime_id"]]
            ho_mrbp_df = pd.concat([ho_mrbp_df, pd.DataFrame([fr])], ignore_index=True)
        order = ["M0_SingleStrain_NoAgePCRShift", "M1_SingleStrain_SchoolPCRShift", "M2_ModerateMRBP_SchoolPCRShift", "M3_StrongMRBP_SchoolPCRShift", "M4_StrongMRBP_NoAgePCRShift"]
        ho_mrbp_df["_ord"] = ho_mrbp_df["regime_id"].map({k: i for i, k in enumerate(order)})
        ho_mrbp_df = ho_mrbp_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
        ho_mrbp_df.to_csv(OUT_DIR / "u09_mrbp_pre2025_holdout_validation.csv", index=False)
        print(ho_mrbp_df[["regime_id", "pred_all_collapse_2025_oos_pct", "pred_5_9y_collapse_2025_oos_pct", "pred_lt1y_collapse_2025_oos_pct", "pred_0_4y_collapse_2025_oos_pct"]].to_string(index=False), flush=True)

        print("[u09-patch] Part 6: Accelerated community decay stress test...", flush=True)
        df_acc = run_part6_accelerated_decay_stress_test(demo, kernels, targets, ridge_df)
        for m, g in df_acc.groupby("decay_speed_mult"):
            print(f"  mult={m}x (omega={g['omega_100_yr'].iloc[0]:.3f}): D21={g['hysteresis_D_2021_trough'].min():.2f}-{g['hysteresis_D_2021_trough'].max():.2f}, miss={g['peak_underestimation_pct'].min():.1f}-{g['peak_underestimation_pct'].max():.1f}%, D25={g['hysteresis_D_2025_hangover'].min():.2f}-{g['hysteresis_D_2025_hangover'].max():.2f}", flush=True)

        print("[u09-patch] Part 7: M2 +25% school-contact 3-stream sensitivity...", flush=True)
        df_p25 = run_part7_m2_school_contact_plus25(demo, kernels, targets, rank1_row)
        print(df_p25.to_string(index=False), flush=True)

        print("[u09-patch] Part 8: 9-ridge predicted 2025 notification collapse...", flush=True)
        df_nc = run_part8_ridge9_2025_notification_collapse(demo, targets, ridge_df)
        print(f"  Notification collapse: {df_nc['pred_notif_collapse_2025_pct'].min():.2f}-{df_nc['pred_notif_collapse_2025_pct'].max():.2f}% (ratio {df_nc['pred_notif_ratio_2025_over_2024'].min():.4f}-{df_nc['pred_notif_ratio_2025_over_2024'].max():.4f})", flush=True)
        print(f"[u09-patch] Done in {time.time()-t0:.1f}s", flush=True)
    else:
        main()
