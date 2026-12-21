#!/usr/bin/env python3
"""
Workstream 1 (`u07a_identifiability_sensitivity.py`):
Identifiability, Sensitivity & Calibration Audit for China Pertussis Serodynamic Model.

Standalone, reproducible script producing 6 tidy CSVs and 1 consolidated JSON in
`results/nc_upgrades/` without modifying any existing scripts or manuscript files:

  1. `u07a_continuous_profiles.csv`:
       Continuous 1D profile likelihoods on D_R (14 points, profiled under psi <= 1.2 and
       psi <= 1.0), eta_b (9 points), and psi_boost (8 points), with exact interpolated 95%
       profile-likelihood CIs (Delta_LL >= -1.9207) and 2D/3D ridge bounds (Delta_LL >= -3.00),
       exact continuous LRT for eta_b = 0, and invariance tracking of hysteresis D(t), Dynamic
       PPV swings, and 2025 collapse.
  2. `u07a_unequal_rw_split.csv`:
       Unequal R vs W immunity split test (f_R in {0.25, 0.50, 0.75} at D_R in {50, 80} yr
       for Rank 1 [eta=0.95, psi=1.0] and Rank 8 [eta=0.70, psi=0.70]), with full 5D
       transmission re-optimization.
  3. `u07a_global_fixed_param_sensitivity.csv`:
       Global one-way and structural fixed-parameter sensitivity analysis around Rank 1 MLE
       (s_W, rho_A, D_I, D_E, D_vax, matched & sterilizing all-or-nothing primary aP vaccine,
       reciprocity-balanced school contacts +/-25%, P_SYM_0 scaling & reduced adult clinical
       fraction, and nonspecific serology background b_0), re-optimizing 5D transmission for
       every perturbation.
  4. `u07a_etab0_age_reporting_counterfactual.csv`:
       Counterfactual test of zero silent boosting (eta_b = 0) under the full 3-stream
       age-structured likelihood (NB2 monthly + BB serology + 128-cell NB2 age-by-year with
       free age-specific reporting alpha_a and post-2021 PCR shift delta_a) under M1 and M2
       and with reduced adult clinical fraction, jointly evaluated against held-out Yiwu
       2021-2022 active community surveillance.
  5. `u07a_assay_offset_profile_ci.csv`:
       Exact 1D profile-likelihood 95% CIs, Hessian Wald SEs, multiplicative hazard-ratio
       equivalence bounds for (delta_Euro, delta_Dom) at Rank 1, Rank 2, and Rank 8, plus
       direct platform-shift AND full 5D re-optimization sensitivity at every 95% CI endpoint.
  6. `u07a_within_cutoff_and_free_tail.csv`:
       Stratum-level and study-level calibration audit stratified by cutoff (>=40, >=80, >=100
       IU/mL) on u02_r1_betabinom_serology_fit.csv (Rank 8) and Rank 1 MLE, plus free per-cutoff
       kernel log-hazard sensitivity (relative tail anchored at >=100 AND fully free 3-cutoff
       scales) jointly re-optimized with 5D transmission parameters.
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

import numba as nb
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from nc_upgrades import nc_model_core as core
from nc_upgrades import u02_orthogonal_grid_scan as u02

KERNEL_NAME = "serion_2008"
CHI2_1DF_95_HALF = 0.5 * float(stats.chi2.ppf(0.95, df=1))  # 1.920729410347062
RIDGE_THRESH = 3.00

# Worker-local globals (populated before fork or via initializer)
_G_DEMO = None
_G_KERNELS = None
_G_TARGETS = None
_G_MS1 = None
_G_MS2 = None
_G_U02_GRID = None
_G_YIWU_OBS = None


def _ensure_globals() -> None:
    global _G_DEMO, _G_KERNELS, _G_TARGETS, _G_MS1, _G_MS2, _G_U02_GRID, _G_YIWU_OBS
    if _G_DEMO is not None:
        return
    _G_DEMO = core.load_china_demography_and_contacts()
    _G_KERNELS = core.load_daily_antibody_kernels()
    _G_TARGETS = core.load_empirical_targets(_G_DEMO, use_fulltext_serology=True)
    sim1 = core.run_sveiars_model(0.08, 0.90, 0.40, 0.20, 0.55, _G_DEMO, dr_yr=80.0, dt_days=1.0)
    sim2 = core.run_sveiars_model(0.08, 0.90, 0.40, 0.20, 0.55, _G_DEMO, dr_yr=80.0, dt_days=2.0)
    _G_MS1 = core.compute_month_slices(sim1["cal_yr"], _G_TARGETS)
    _G_MS2 = core.compute_month_slices(sim2["cal_yr"], _G_TARGETS)
    _G_U02_GRID = pd.read_csv(core.NC_OUT_DIR / "u02_orthogonal_4d_grid_results.csv")
    _G_YIWU_OBS = _load_yiwu_observed_targets()


def _load_yiwu_observed_targets() -> Dict[str, float]:
    yiwu_obs = pd.read_csv(core.TABLES / "ch7_dai2024_yiwu_active_surveillance.csv")
    broad = yiwu_obs[yiwu_obs["age_level"] == "broad"].set_index("age_group")
    sub_1_5 = broad.loc[["1 y", "2–3 y", "4–5 y"]]
    obs_1_5 = float(sub_1_5["estimated_community_cases_n"].sum() / sub_1_5["resident_population_n"].sum() * 1e5)
    return {
        "obs_all_age": float(broad.loc["All groups", "incidence_per_100k"]),
        "obs_all_age_lo": float(broad.loc["All groups", "incidence_lower_95CrI"]),
        "obs_all_age_hi": float(broad.loc["All groups", "incidence_upper_95CrI"]),
        "obs_1_5y": obs_1_5,
        "obs_6_19y": float(broad.loc["6–19 y", "incidence_per_100k"]),
        "obs_6_19y_lo": float(broad.loc["6–19 y", "incidence_lower_95CrI"]),
        "obs_6_19y_hi": float(broad.loc["6–19 y", "incidence_upper_95CrI"]),
        "obs_20_59y": float(broad.loc["20–59 y", "incidence_per_100k"]),
        "obs_20_59y_lo": float(broad.loc["20–59 y", "incidence_lower_95CrI"]),
        "obs_20_59y_hi": float(broad.loc["20–59 y", "incidence_upper_95CrI"]),
        "obs_lt1y": float(broad.loc["<1 y", "incidence_per_100k"]),
    }


# =============================================================================
# Flexible Local Numba SVEIARS–SIRWS Kernel & Fast Hazard-Linear Serology Helper
# =============================================================================
@nb.njit(cache=False)
def _rhs_sveiars_flex_nb(
    cal_yr: float,
    doy: float,
    st: np.ndarray,
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    dr_yr: float,
    f_R: float,
    rho_A: float,
    eta_b: float,
    s_W: float,
    sigma: float,
    gamma_i: float,
    gamma_a: float,
    w_vax: float,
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
    alpha_r = 1.0 / (f_R * dr_yr * 365.25)
    alpha_w = 1.0 / ((1.0 - f_R) * dr_yr * 365.25)
    vax_rate = 2.0 / 365.0
    max_f = 0.01

    w_mrbp = core._mrbp_lineage_ramp(cal_yr)
    eff_dur_mult = 1.0 + (mrbp_dur_mult - 1.0) * w_mrbp
    gamma_i_eff = gamma_i / max(eff_dur_mult, 0.25)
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

    ms, mo = core._phsm_mult_3phase(cal_yr, r20, r21, r23)
    pm = core._pre_transition_ramp(cal_yr, pre_scale)
    seas = 1.0 + core.SEAS_AMP * math.cos(2.0 * math.pi * (doy - core.SEAS_PHASE) / 365.25)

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
            sch_mult = ms * eff_trans_mult
            oth_mult = 1.0 + 0.5 * (eff_trans_mult - 1.0)
            acc += (oth_mult * C_h[a, bb] + sch_mult * C_s[a, bb] + mo * oth_mult * C_w[a, bb]) * J_tot[bb]
        v = beta0 * pm * seas * acc
        lam[a] = v if v > 0.0 else 0.0

    tp = 0.0
    for a in range(8):
        tp += N[a]
    ib = tp * core.IMPORT_RATE_PER_100K_YR / 1.0e5 / 365.25

    inf_inc = np.zeros(8, dtype=np.float64)
    bst_inc = np.zeros(8, dtype=np.float64)
    sym_inc = np.zeros(8, dtype=np.float64)
    vax_pt_inc = np.zeros(8, dtype=np.float64)

    for a in range(8):
        xs = 0.0
        for o in range(7):
            if st[a, o] > 0.0 and sus_orig[o] > 0.0:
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
            uao = (ia * (xv / xs)) if sus_orig[o] > 0.0 else 0.0
            if uao > 0.5 * xv:
                uao = 0.5 * xv
            dY[a, o] -= (fao + uao)
            ifa += fao + uao

            ev = st[a, 7 + o] if st[a, 7 + o] > 0.0 else 0.0
            iv = st[a, 14 + o] if st[a, 14 + o] > 0.0 else 0.0
            av = st[a, 21 + o] if st[a, 21 + o] > 0.0 else 0.0
            pr = sigma * ev
            dY[a, 7 + o] += fao + uao + (bkf if o == 0 else 0.0) - pr

            syo = p_sym_8x7[a, o] * pr
            asyo = (1.0 - p_sym_8x7[a, o]) * pr
            sfa += syo
            dY[a, 14 + o] += syo - gamma_i_eff * iv
            dY[a, 21 + o] += asyo - gamma_a * av
            rca += gamma_i_eff * iv + gamma_a * av

        inf_inc[a] = ifa
        sym_inc[a] = sfa

        for ri in (1, 3, 5):
            vr = st[a, ri] if st[a, ri] > 0.0 else 0.0
            vw = st[a, ri + 1] if st[a, ri + 1] > 0.0 else 0.0
            frw = w_vax * vr
            fws = w_vax * vw
            dY[a, ri] -= frw
            dY[a, ri + 1] += frw - fws
            dY[a, 0] += fws

        dY[a, 28] += rca - alpha_r * rv + bsf
        dY[a, 29] += alpha_r * rv - alpha_w * wv - bsf - bkf
        dY[a, 0] += alpha_w * wv

        vb = st[a, 30] if st[a, 30] > 0.0 else 0.0
        if vb > 0.0:
            fvb = w_vax * vb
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

        if a == 2:
            r_18m = 0.90 / (4.0 * 365.25)
            vax_pt_inc[2] += N[2] * r_18m

        if use_new and a == 0:
            ramp_2m = min(1.0, max(0.0, (cal_yr - switch_year) / 0.25))
            s0_inf = st[0, 0] if st[0, 0] > 0.0 else 0.0
            fl_2m = ramp_2m * 0.19554 * aging_rate[0] * s0_inf
            if fl_2m > 0.05 * s0_inf:
                fl_2m = 0.05 * s0_inf
            dY[0, 0] -= fl_2m
            dY[0, 1] += fl_2m
            vax_pt_inc[0] += fl_2m

        if use_new and a == 3 and booster_6y_cov > 0.0:
            ramp_b = min(1.0, max(0.0, (cal_yr - switch_year) / 0.5))
            rate_6y = ramp_b * booster_6y_cov / (5.0 * 365.25)
            f_ster_5th = 0.55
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


@nb.njit(cache=False)
def _integrate_sveiars_flex_nb(
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    dr_yr: float,
    f_R: float,
    rho_A: float,
    eta_b: float,
    s_W: float,
    sigma: float,
    gamma_i: float,
    gamma_a: float,
    w_vax: float,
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
            _, lam0, inf0, bst0, sym0, vax0, N0 = _rhs_sveiars_flex_nb(
                cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, f_R, rho_A, eta_b, s_W,
                sigma, gamma_i, gamma_a, w_vax, mrbp_dur_mult, mrbp_trans_mult,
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

        k1, _, _, _, _, _, _ = _rhs_sveiars_flex_nb(
            cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, f_R, rho_A, eta_b, s_W,
            sigma, gamma_i, gamma_a, w_vax, mrbp_dur_mult, mrbp_trans_mult,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp,
            vcov_s0, tdist_s0, vcov_s1, tdist_s1,
            enable_2025_switch, switch_year, booster_6y_cov,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        tm = cur_t + 0.5 * dt_days
        cm = start_year + tm / 365.25
        dm = tm % 365.25
        k2, _, _, _, _, _, _ = _rhs_sveiars_flex_nb(
            cm, dm, Y + 0.5 * dt_days * k1, beta0, pre_scale, r20, r21, r23, dr_yr, f_R, rho_A, eta_b, s_W,
            sigma, gamma_i, gamma_a, w_vax, mrbp_dur_mult, mrbp_trans_mult,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp,
            vcov_s0, tdist_s0, vcov_s1, tdist_s1,
            enable_2025_switch, switch_year, booster_6y_cov,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        k3, _, _, _, _, _, _ = _rhs_sveiars_flex_nb(
            cm, dm, Y + 0.5 * dt_days * k2, beta0, pre_scale, r20, r21, r23, dr_yr, f_R, rho_A, eta_b, s_W,
            sigma, gamma_i, gamma_a, w_vax, mrbp_dur_mult, mrbp_trans_mult,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp,
            vcov_s0, tdist_s0, vcov_s1, tdist_s1,
            enable_2025_switch, switch_year, booster_6y_cov,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        te = cur_t + dt_days
        ce = start_year + te / 365.25
        de = te % 365.25
        k4, _, _, _, _, _, _ = _rhs_sveiars_flex_nb(
            ce, de, Y + dt_days * k3, beta0, pre_scale, r20, r21, r23, dr_yr, f_R, rho_A, eta_b, s_W,
            sigma, gamma_i, gamma_a, w_vax, mrbp_dur_mult, mrbp_trans_mult,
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


def run_sveiars_flex(
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    demo: Dict[str, object],
    *,
    dr_yr: float = 80.0,
    f_R: float = 0.50,
    rho_A: float = core.RHO_A_BASE,
    eta_b: float = core.ETA_BOOST_BASE,
    s_W: float = core.S_W_BASE,
    sigma: float = core.SIGMA,
    gamma_i: float = core.GAMMA_I,
    gamma_a: float = core.GAMMA_A,
    w_vax: float = core.W_VAX,
    mrbp_dur_mult: float = 1.0,
    mrbp_trans_mult: float = 1.0,
    dt_days: float = 1.0,
    C_home: Optional[np.ndarray] = None,
    C_school: Optional[np.ndarray] = None,
    C_work_other: Optional[np.ndarray] = None,
    vcov_s0: Optional[np.ndarray] = None,
    tdist_s0: Optional[np.ndarray] = None,
    sus_orig: Optional[np.ndarray] = None,
    inf_orig: Optional[np.ndarray] = None,
    p_sym_8x7: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    cal, inf, bst, sym, vax, pop, lam = _integrate_sveiars_flex_nb(
        float(beta0), float(pre_scale), float(r20), float(r21), float(r23),
        float(dr_yr), float(f_R), float(rho_A), float(eta_b), float(s_W),
        float(sigma), float(gamma_i), float(gamma_a), float(w_vax),
        float(mrbp_dur_mult), float(mrbp_trans_mult), float(dt_days),
        1955, 2026, 1999,
        0, 2025.0, 0.92,
        demo["C_home"] if C_home is None else C_home,
        demo["C_school"] if C_school is None else C_school,
        demo["C_work_other"] if C_work_other is None else C_work_other,
        demo["years"], demo["pop_by_yr"], demo["births_by_yr"],
        core.VAX_COV_S0 if vcov_s0 is None else vcov_s0,
        core.TGT_DIST_S0 if tdist_s0 is None else tdist_s0,
        core.VAX_COV_S1, core.TGT_DIST_S1,
        core.SUS_ORIG if sus_orig is None else sus_orig,
        core.INF_ORIG if inf_orig is None else inf_orig,
        core.P_SYM_8x7 if p_sym_8x7 is None else p_sym_8x7,
        core.AGING_RATE, core.IMPORT_AGE_W,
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


@nb.njit(cache=False)
def _convolve_cohort_hazards_pair_nb(
    day_idx: int,
    inf_rate: np.ndarray,
    boost_rate: np.ndarray,
    kernel_daily: np.ndarray,
    seg_a: np.ndarray,
    seg_lo: np.ndarray,
    seg_hi: np.ndarray,
    seg_n: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 163-node cumulative infection & boosting antibody hazards for instant psi_boost profiling."""
    k_len = len(kernel_daily)
    L = k_len if k_len < (day_idx + 1) else (day_idx + 1)
    cs_inf = np.zeros((L + 1, 8), dtype=np.float64)
    cs_bst = np.zeros((L + 1, 8), dtype=np.float64)
    for tau in range(L):
        kw = kernel_daily[tau]
        src_d = day_idx - tau
        for a in range(8):
            cs_inf[tau + 1, a] = cs_inf[tau, a] + kw * inf_rate[src_d, a]
            cs_bst[tau + 1, a] = cs_bst[tau, a] + kw * boost_rate[src_d, a]

    n_nodes = len(seg_n)
    h_inf = np.empty(n_nodes, dtype=np.float64)
    h_bst = np.empty(n_nodes, dtype=np.float64)
    for i in range(n_nodes):
        ai = 0.0
        ab = 0.0
        ns = seg_n[i]
        for s in range(ns):
            lo = seg_lo[i, s]
            if lo < L:
                hi = seg_hi[i, s]
                if hi > L:
                    hi = L
                a = seg_a[i, s]
                ai += cs_inf[hi, a] - cs_inf[lo, a]
                ab += cs_bst[hi, a] - cs_bst[lo, a]
        h_inf[i] = ai if ai > 0.0 else 0.0
        h_bst[i] = ab if ab > 0.0 else 0.0
    return h_inf, h_bst


def precompute_sero_hazard_pairs(
    sim: Dict[str, np.ndarray],
    k_dict: Dict[int, np.ndarray],
    sero_recs: List[Dict[str, object]],
    cohort_grid: Dict[str, np.ndarray],
) -> Dict[str, object]:
    """Precompute per-stratum node hazards (h_inf, h_bst) once per ODE simulation."""
    cal = sim["cal_yr"]
    cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    n_s = len(sero_recs)
    n_nodes = len(cohort_grid["seg_n"])
    H_inf = np.empty((n_s, n_nodes), dtype=np.float64)
    H_bst = np.empty((n_s, n_nodes), dtype=np.float64)
    W_mat = np.empty((n_s, n_nodes), dtype=np.float64)
    k_arr = np.empty(n_s, dtype=np.float64)
    n_arr = np.empty(n_s, dtype=np.float64)
    for idx, rec in enumerate(sero_recs):
        di = int(np.argmin(np.abs(cal - rec["survey_yr"])))
        cut = int(rec["cutoff"])
        key = (di, cut)
        pair = cache.get(key)
        if pair is None:
            pair = _convolve_cohort_hazards_pair_nb(
                di, sim["inf_rate"], sim["boost_rate"], k_dict[cut],
                cohort_grid["seg_a"], cohort_grid["seg_lo"], cohort_grid["seg_hi"], cohort_grid["seg_n"],
            )
            cache[key] = pair
        H_inf[idx] = pair[0]
        H_bst[idx] = pair[1]
        W_mat[idx] = rec["node_weights"]
        k_arr[idx] = rec["k_pos"]
        n_arr[idx] = rec["n_tot"]
    return {
        "H_inf": H_inf,
        "H_bst": H_bst,
        "W_mat": W_mat,
        "k_arr": k_arr,
        "n_arr": n_arr,
    }


def eval_p_from_hazard_pairs(
    pre: Dict[str, object],
    psi_boost: float,
    b0: float = core.B0_DEFAULT,
) -> np.ndarray:
    p_nodes = 1.0 - np.exp(-np.maximum(pre["H_inf"] + float(psi_boost) * pre["H_bst"], 0.0))
    p_nat = np.clip(np.einsum("ij,ij->i", pre["W_mat"], p_nodes), 0.0, 1.0 - 1e-9)
    p_comb = 1.0 - (1.0 - float(b0)) * (1.0 - p_nat)
    return np.clip(p_comb, 1e-7, 1.0 - 1e-7)


def profile_psi_exact_for_sim(
    sim: Dict[str, np.ndarray],
    k_dict: Dict[int, np.ndarray],
    sero_recs: List[Dict[str, object]],
    cohort_grid: Dict[str, np.ndarray],
    psi_lo: float,
    psi_hi: float,
    b0: float = core.B0_DEFAULT,
) -> Tuple[float, float, float]:
    """Exact inner MLE of psi_boost in [psi_lo, psi_hi] and M_BB for a fixed ODE simulation."""
    pre = precompute_sero_hazard_pairs(sim, k_dict, sero_recs, cohort_grid)
    k_arr = pre["k_arr"]
    n_arr = pre["n_arr"]
    if float(np.max(pre["H_bst"])) <= 1e-15 or psi_hi <= psi_lo + 1e-12:
        p0 = eval_p_from_hazard_pairs(pre, psi_lo, b0=b0)
        ll0, m0, _ = core.fit_betabinom_dispersion_mle(k_arr, n_arr, p0)
        return float(psi_lo), float(ll0), float(m0)

    def neg_ll_psi(psi_val: float) -> float:
        p = eval_p_from_hazard_pairs(pre, psi_val, b0=b0)
        ll_v, _, _ = core.fit_betabinom_dispersion_mle(k_arr, n_arr, p)
        return -float(ll_v)

    grid = np.linspace(psi_lo, psi_hi, 13)
    vals = [neg_ll_psi(float(g)) for g in grid]
    i_best = int(np.argmin(vals))
    lo_b = float(grid[max(0, i_best - 1)])
    hi_b = float(grid[min(len(grid) - 1, i_best + 1)])
    res = optimize.minimize_scalar(neg_ll_psi, bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-4})
    psi_hat = float(res.x)
    best_neg = float(res.fun)
    # Also check exact endpoints
    for ep in (psi_lo, psi_hi):
        v_ep = neg_ll_psi(ep)
        if v_ep < best_neg:
            best_neg = v_ep
            psi_hat = float(ep)
    p_hat = eval_p_from_hazard_pairs(pre, psi_hat, b0=b0)
    ll_hat, m_hat, _ = core.fit_betabinom_dispersion_mle(k_arr, n_arr, p_hat)
    return psi_hat, float(ll_hat), float(m_hat)


# =============================================================================
# Shared Metrics, R0 Helper, Yiwu Active Surveillance, & CI Interpolation
# =============================================================================
def compute_r0_per_beta(
    C_all: np.ndarray,
    p_sym_0: np.ndarray,
    rho_A: float,
    gamma_i: float,
    gamma_a: float,
) -> float:
    tau_unvac = p_sym_0 * (1.0 / gamma_i) + (1.0 - p_sym_0) * rho_A * (1.0 / gamma_a)
    return float(np.max(np.abs(np.linalg.eigvals(C_all * tau_unvac[None, :]))))


def compute_hysteresis_and_ppv(
    sim: Dict[str, np.ndarray],
    psi_boost: float,
    k_dict: Dict[int, np.ndarray],
    targets: Dict[str, object],
    *,
    b0: float = core.B0_DEFAULT,
    k100_hazard_mult: float = 1.0,
) -> Dict[str, float]:
    """Identical to u02._compute_hysteresis_and_ppv_metrics, with explicit b0 and optional k100 hazard multiplier."""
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

    k100_eff = k_dict[100] * float(k100_hazard_mult)

    ppv_ad = {}
    ppv_ch = {}
    p100_all = {}
    for yr_p in (2019, 2021, 2024, 2025):
        di = int(np.argmin(np.abs(cal - (yr_p + 0.55))))
        dec = core.compute_dynamic_ppv_age8_day(
            di, sim["inf_rate"], sim["boost_rate"], psi_boost,
            k100_eff, cohort_grid, age8_w[yr_p], b0=float(b0), recency_days=365,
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

    collapse_ratio = inf25 / max(inf24, 1e-6)
    return {
        "inf_2019_millions": inf19 / 100.0,
        "inf_2021_millions": inf21 / 100.0,
        "inf_2024_millions": inf24 / 100.0,
        "inf_2025_millions": inf25 / 100.0,
        "sym_2024_millions": sym24 / 100.0,
        "resurg_2024_over_2019": inf24 / max(inf19, 1e-6),
        "collapse_2025_over_2024": collapse_ratio,
        "collapse_2025_pct": (1.0 - collapse_ratio) * 100.0,
        "p100_all_2019_pct": p100_all[2019],
        "p100_all_2021_pct": p100_all[2021],
        "p100_all_2024_pct": p100_all[2024],
        "p100_all_2025_pct": p100_all[2025],
        "hysteresis_D_2021": p_rel_21 / i_rel_21,
        "hysteresis_D_2024": p_rel_24 / i_rel_24,
        "hysteresis_D_2025": p_rel_25 / i_rel_25,
        "ppv_5_9y_2019_pct": ppv_ch[2019],
        "ppv_5_9y_2021_pct": ppv_ch[2021],
        "ppv_5_9y_2024_pct": ppv_ch[2024],
        "ppv_5_9y_2025_pct": ppv_ch[2025],
        "ppv_18_39y_2019_pct": ppv_ad[2019],
        "ppv_18_39y_2021_pct": ppv_ad[2021],
        "ppv_18_39y_2024_pct": ppv_ad[2024],
        "ppv_18_39y_2025_pct": ppv_ad[2025],
        "ppv_18_39y_fold_swing": ppv_ad[2024] / max(min(ppv_ad[2021], ppv_ad[2025]), 0.1),
    }


def evaluate_yiwu_from_sim(sim: Dict[str, np.ndarray], yiwu_obs: Dict[str, float]) -> Dict[str, float]:
    """Identical to u05_external_validation.py June 2021 - May 2022 held-out Yiwu active surveillance."""
    m = (sim["cal_yr"] >= 2021.416) & (sim["cal_yr"] < 2022.416)
    pop8 = sim["pop"][m].mean(axis=0)
    sym8 = (sim["sym_rate"][m] * sim["pop"][m]).sum(axis=0)
    inf8 = (sim["inf_rate"][m] * sim["pop"][m]).sum(axis=0)
    pred_all = float(sym8.sum() / pop8.sum() * 1e5)
    pred_1_4 = float(sym8[2] / pop8[2] * 1e5)
    pred_5_17 = float((sym8[3] + sym8[4]) / (pop8[3] + pop8[4]) * 1e5)
    pred_18_64 = float((sym8[5] + sym8[6]) / (pop8[5] + pop8[6]) * 1e5)
    pred_inf_all = float(inf8.sum() / pop8.sum() * 1e5)
    return {
        "yiwu_pred_all_age_per_100k": pred_all,
        "yiwu_obs_all_age_per_100k": yiwu_obs["obs_all_age"],
        "yiwu_all_age_fold_vs_obs": pred_all / yiwu_obs["obs_all_age"],
        "yiwu_pred_1_4y_per_100k": pred_1_4,
        "yiwu_obs_1_5y_per_100k": yiwu_obs["obs_1_5y"],
        "yiwu_pred_5_17y_per_100k": pred_5_17,
        "yiwu_obs_6_19y_per_100k": yiwu_obs["obs_6_19y"],
        "yiwu_pred_18_64y_per_100k": pred_18_64,
        "yiwu_obs_20_59y_per_100k": yiwu_obs["obs_20_59y"],
        "yiwu_adult_fold_vs_obs": pred_18_64 / yiwu_obs["obs_20_59y"],
        "yiwu_pred_all_age_inf_per_100k": pred_inf_all,
    }


def unpack_5d_wide(th: np.ndarray, log_b_hi: float = -1.85) -> Tuple[float, float, float, float, float]:
    b = math.exp(float(np.clip(th[0], -4.5, log_b_hi)))
    pre_s = 0.78 + 0.22 / (1.0 + math.exp(-float(np.clip(th[1], -6.0, 6.0))))
    r20 = 0.28 + 0.36 / (1.0 + math.exp(-float(np.clip(th[2], -6.0, 6.0))))
    r21 = 0.01 + 0.22 / (1.0 + math.exp(-float(np.clip(th[3], -6.0, 6.0))))
    r23 = 0.18 + 0.42 / (1.0 + math.exp(-float(np.clip(th[4], -6.0, 6.0))))
    return b, pre_s, r20, r21, r23


def interpolate_profile_bounds(
    x_vals: np.ndarray,
    delta_ll: np.ndarray,
    threshold: float,
) -> Dict[str, object]:
    """Exact piecewise-linear interpolation of lower and upper profile-likelihood CI bounds."""
    order = np.argsort(x_vals)
    xs = np.asarray(x_vals[order], dtype=np.float64)
    ys = np.asarray(delta_ll[order], dtype=np.float64)
    i_peak = int(np.argmax(ys))
    x_peak = float(xs[i_peak])

    # Search leftward from peak for first crossing below -threshold
    target = -abs(float(threshold))
    lo_bound = None
    lo_censored = False
    for i in range(i_peak, 0, -1):
        if ys[i] >= target and ys[i - 1] < target:
            frac = (target - ys[i - 1]) / max(ys[i] - ys[i - 1], 1e-12)
            lo_bound = float(xs[i - 1] + frac * (xs[i] - xs[i - 1]))
            break
    if lo_bound is None:
        if ys[0] >= target:
            lo_bound = float(xs[0])
            lo_censored = True
        else:
            lo_bound = float(xs[0])

    # Search rightward from peak for first crossing below -threshold
    hi_bound = None
    hi_censored = False
    for i in range(i_peak, len(xs) - 1):
        if ys[i] >= target and ys[i + 1] < target:
            frac = (ys[i] - target) / max(ys[i] - ys[i + 1], 1e-12)
            hi_bound = float(xs[i] + frac * (xs[i + 1] - xs[i]))
            break
    if hi_bound is None:
        if ys[-1] >= target:
            hi_bound = float(xs[-1])
            hi_censored = True
        else:
            hi_bound = float(xs[-1])

    return {
        "threshold_delta_ll": round(target, 4),
        "peak_grid_x": round(x_peak, 4),
        "lower": round(lo_bound, 4),
        "upper": round(hi_bound, 4),
        "lower_at_grid_edge": bool(lo_censored),
        "upper_at_grid_edge": bool(hi_censored),
    }


def _get_u02_row(dr_yr: float, eta: float, psi: float) -> Dict[str, object]:
    df = _G_U02_GRID
    sub = df[
        (df["kernel"] == KERNEL_NAME)
        & (np.isclose(df["dr_yr"], dr_yr))
        & (np.isclose(df["eta"], eta))
        & (np.isclose(df["psi_boost"], psi))
    ]
    assert len(sub) >= 1, f"Missing u02 grid cell ({dr_yr}, {eta}, {psi})"
    return sub.iloc[0].to_dict()


# =============================================================================
# Analysis 1: Continuous 1D Profile Likelihoods (D_R, eta_b, psi_boost)
# =============================================================================
def _profile_dr_worker(args: Tuple[float, float, float, str]) -> Dict[str, object]:
    """Optimize continuous (5D + eta_b in [0, 0.98]) with exact inner psi_boost in [psi_lo, psi_hi]
    at fixed D_R."""
    dr_yr, psi_lo, psi_hi, axis_name = args
    _ensure_globals()
    k_dict = _G_KERNELS[KERNEL_NAME]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]

    def _eval(th6: np.ndarray, dt_days: float) -> float:
        eta_raw = float(th6[5])
        eta_c = min(max(eta_raw, 0.0), 0.98)
        pen = 5000.0 * (eta_raw - eta_c) ** 2
        b, pre_s, r20, r21, r23 = u02.unpack_5d(th6[:5])
        sim = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_c, dt_days=dt_days)
        sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        ms = _G_MS2 if dt_days > 1.5 else _G_MS1
        nb = core.fit_nb2_monotone_rho_mle(sym_d, ms, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
        _, ll_bb, _ = profile_psi_exact_for_sim(sim, k_dict, sero_recs, cohort_grid, psi_lo, psi_hi)
        return -float(nb["ll_nb2"] + ll_bb) + pen

    # Build rich multi-start seeds combining nearest u02 cells and canonical beta0 x eta_b seeds
    seeds: List[np.ndarray] = []
    u02_ser = _G_U02_GRID[_G_U02_GRID["kernel"] == KERNEL_NAME].copy()
    u02_ser["dr_dist"] = np.abs(np.log(u02_ser["dr_yr"]) - math.log(dr_yr))
    near_df = u02_ser.sort_values(["dr_dist", "ll_joint_profiled"], ascending=[True, False]).head(12)
    for _, r in near_df.iterrows():
        th5 = u02.pack_5d(float(r["beta0"]), float(r["pre_scale"]), float(r["r20"]), float(r["r21"]), float(r["r23"]))
        seeds.append(np.append(th5, min(float(r["eta"]), 0.98)))

    # Add structured sweep over (beta0, eta_b) covering low/mid/high D_R regimes
    b_guess = 0.048 if dr_yr <= 28 else (0.068 if dr_yr <= 42 else (0.084 if dr_yr <= 65 else (0.094 if dr_yr <= 105 else 0.102)))
    for b_mult in (0.82, 1.00, 1.15):
        for eta_s in (0.35, 0.75, 0.95, 0.98):
            seeds.append(np.array([math.log(b_guess * b_mult), 0.30, -0.10, 1.80, 2.50, eta_s], dtype=np.float64))

    scored = sorted([(_eval(s, 2.0), s) for s in seeds], key=lambda z: z[0])
    # Select up to 3 distinct starting seeds (separated in eta or beta0)
    chosen = [scored[0][1]]
    for _, cand in scored[1:]:
        if all(abs(cand[5] - c[5]) > 0.08 or abs(cand[0] - c[0]) > 0.06 for c in chosen):
            chosen.append(cand)
        if len(chosen) >= 3:
            break

    top_dt2: List[Tuple[float, np.ndarray]] = []
    for idx_c, x0 in enumerate(chosen):
        sx = np.tile(x0, (7, 1))
        for j, stp in enumerate([0.06, 0.30, 0.30, 0.35, 0.35, -0.08 if x0[5] > 0.85 else 0.08]):
            sx[j + 1, j] += stp
        res = optimize.minimize(
            _eval, x0, args=(2.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": 130 if idx_c == 0 else 85, "xatol": 1.5e-3, "fatol": 1.5e-2},
        )
        top_dt2.append((float(res.fun), res.x.copy()))
    top_dt2.sort(key=lambda z: z[0])

    # Exact dt=1.0 polish from top 2 distinct dt=2.0 winners
    best_x1 = top_dt2[0][1].copy()
    best_v1 = _eval(best_x1, 1.0)
    for idx_p in range(min(2, len(top_dt2))):
        x_st = top_dt2[idx_p][1].copy()
        sx = np.tile(x_st, (7, 1))
        for j, stp in enumerate([0.025, 0.12, 0.12, 0.15, 0.15, -0.03 if x_st[5] > 0.90 else 0.03]):
            sx[j + 1, j] += stp
        res1 = optimize.minimize(
            _eval, x_st, args=(1.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": 75 if idx_p == 0 else 45, "xatol": 1.0e-3, "fatol": 1.0e-2},
        )
        if res1.fun < best_v1:
            best_v1 = float(res1.fun)
            best_x1 = res1.x.copy()

    # Final evaluation at dt=1.0
    eta_hat = min(max(float(best_x1[5]), 0.0), 0.98)
    b, pre_s, r20, r21, r23 = u02.unpack_5d(best_x1[:5])
    sim = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_hat, dt_days=1.0)
    sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
    nb = core.fit_nb2_monotone_rho_mle(sym_d, _G_MS1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
    psi_hat, ll_bb, m_bb = profile_psi_exact_for_sim(sim, k_dict, sero_recs, cohort_grid, psi_lo, psi_hi)
    # Cross-check exact core serology likelihood
    ka, na, pa, _ = core.evaluate_serology_predictions(sim, psi_hat, k_dict, sero_recs, cohort_grid)
    ll_bb_chk, m_bb_chk, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
    dyn = compute_hysteresis_and_ppv(sim, psi_hat, k_dict, _G_TARGETS)
    ll_joint = float(nb["ll_nb2"] + ll_bb_chk)

    return {
        "profile_axis": axis_name,
        "param_value": float(dr_yr),
        "psi_upper_bound": float(psi_hi),
        "dr_yr": float(dr_yr),
        "eta_b": float(eta_hat),
        "psi_boost": float(psi_hat),
        "beta0": float(b),
        "pre_scale": float(pre_s),
        "r20": float(r20),
        "r21": float(r21),
        "r23": float(r23),
        "R0": float(b * _G_DEMO["r0_per_beta"]),
        "ll_joint": ll_joint,
        "ll_nb2": float(nb["ll_nb2"]),
        "ll_bb": float(ll_bb_chk),
        "kappa_nb": float(nb["kappa_nb"]),
        "m_bb": float(m_bb_chk),
        "rho24_pct": float(math.exp(sum(nb["rho_coefs"])) * 100.0),
        **dyn,
    }


def _profile_eta_worker(args: Tuple[float, float, float]) -> Dict[str, object]:
    """Optimize continuous (5D + D_R in [25, 220]) with exact inner psi_boost in [psi_lo, psi_hi]
    at fixed eta_b."""
    eta_b, psi_lo, psi_hi = args
    _ensure_globals()
    k_dict = _G_KERNELS[KERNEL_NAME]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]
    ln_dr_lo, ln_dr_hi = math.log(25.0), math.log(220.0)

    def _eval(th6: np.ndarray, dt_days: float) -> float:
        ldr_raw = float(th6[5])
        ldr_c = min(max(ldr_raw, ln_dr_lo), ln_dr_hi)
        pen = 5000.0 * (ldr_raw - ldr_c) ** 2
        dr_val = math.exp(ldr_c)
        b, pre_s, r20, r21, r23 = u02.unpack_5d(th6[:5])
        sim = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_val, eta_b=eta_b, dt_days=dt_days)
        sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        ms = _G_MS2 if dt_days > 1.5 else _G_MS1
        nb = core.fit_nb2_monotone_rho_mle(sym_d, ms, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
        if eta_b <= 1e-12:
            ka, na, pa, _ = core.evaluate_serology_predictions(sim, 0.0, k_dict, sero_recs, cohort_grid)
            ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        else:
            _, ll_bb, _ = profile_psi_exact_for_sim(sim, k_dict, sero_recs, cohort_grid, psi_lo, psi_hi)
        return -float(nb["ll_nb2"] + ll_bb) + pen

    seeds: List[np.ndarray] = []
    u02_ser = _G_U02_GRID[_G_U02_GRID["kernel"] == KERNEL_NAME].copy()
    u02_ser["eta_dist"] = np.abs(u02_ser["eta"] - eta_b)
    near_df = u02_ser.sort_values(["eta_dist", "ll_joint_profiled"], ascending=[True, False]).head(12)
    for _, r in near_df.iterrows():
        th5 = u02.pack_5d(float(r["beta0"]), float(r["pre_scale"]), float(r["r20"]), float(r["r21"]), float(r["r23"]))
        ldr = min(max(math.log(float(r["dr_yr"])), ln_dr_lo), ln_dr_hi)
        seeds.append(np.append(th5, ldr))
    for dr_s in (35.0, 50.0, 70.0, 90.0, 115.0):
        b_s = 0.060 if eta_b < 0.25 else (0.075 if eta_b < 0.6 else 0.088)
        seeds.append(np.array([math.log(b_s), 0.30, -0.10, 1.50, 2.20, math.log(dr_s)], dtype=np.float64))

    scored = sorted([(_eval(s, 2.0), s) for s in seeds], key=lambda z: z[0])
    chosen = [scored[0][1]]
    for _, cand in scored[1:]:
        if all(abs(cand[5] - c[5]) > 0.15 or abs(cand[0] - c[0]) > 0.06 for c in chosen):
            chosen.append(cand)
        if len(chosen) >= 3:
            break

    top_dt2: List[Tuple[float, np.ndarray]] = []
    for idx_c, x0 in enumerate(chosen):
        sx = np.tile(x0, (7, 1))
        for j, stp in enumerate([0.06, 0.30, 0.30, 0.35, 0.35, 0.18]):
            sx[j + 1, j] += stp
        res = optimize.minimize(
            _eval, x0, args=(2.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": 130 if idx_c == 0 else 85, "xatol": 1.5e-3, "fatol": 1.5e-2},
        )
        top_dt2.append((float(res.fun), res.x.copy()))
    top_dt2.sort(key=lambda z: z[0])

    best_x1 = top_dt2[0][1].copy()
    best_v1 = _eval(best_x1, 1.0)
    for idx_p in range(min(2, len(top_dt2))):
        x_st = top_dt2[idx_p][1].copy()
        sx = np.tile(x_st, (7, 1))
        for j, stp in enumerate([0.025, 0.12, 0.12, 0.15, 0.15, 0.06]):
            sx[j + 1, j] += stp
        res1 = optimize.minimize(
            _eval, x_st, args=(1.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": 75 if idx_p == 0 else 45, "xatol": 1.0e-3, "fatol": 1.0e-2},
        )
        if res1.fun < best_v1:
            best_v1 = float(res1.fun)
            best_x1 = res1.x.copy()

    dr_hat = math.exp(min(max(float(best_x1[5]), ln_dr_lo), ln_dr_hi))
    b, pre_s, r20, r21, r23 = u02.unpack_5d(best_x1[:5])
    sim = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_hat, eta_b=eta_b, dt_days=1.0)
    sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
    nb = core.fit_nb2_monotone_rho_mle(sym_d, _G_MS1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
    if eta_b <= 1e-12:
        psi_hat = 0.0
    else:
        psi_hat, _, _ = profile_psi_exact_for_sim(sim, k_dict, sero_recs, cohort_grid, psi_lo, psi_hi)
    ka, na, pa, _ = core.evaluate_serology_predictions(sim, psi_hat, k_dict, sero_recs, cohort_grid)
    ll_bb_chk, m_bb_chk, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
    dyn = compute_hysteresis_and_ppv(sim, psi_hat, k_dict, _G_TARGETS)

    return {
        "profile_axis": "eta_b",
        "param_value": float(eta_b),
        "psi_upper_bound": float(psi_hi),
        "dr_yr": float(dr_hat),
        "eta_b": float(eta_b),
        "psi_boost": float(psi_hat),
        "beta0": float(b),
        "pre_scale": float(pre_s),
        "r20": float(r20),
        "r21": float(r21),
        "r23": float(r23),
        "R0": float(b * _G_DEMO["r0_per_beta"]),
        "ll_joint": float(nb["ll_nb2"] + ll_bb_chk),
        "ll_nb2": float(nb["ll_nb2"]),
        "ll_bb": float(ll_bb_chk),
        "kappa_nb": float(nb["kappa_nb"]),
        "m_bb": float(m_bb_chk),
        "rho24_pct": float(math.exp(sum(nb["rho_coefs"])) * 100.0),
        **dyn,
    }


def _profile_psi_worker(psi_val: float) -> Dict[str, object]:
    """Optimize continuous 7D (5D + D_R in [20, 220] + eta_b in [0, 0.98]) at fixed psi_boost."""
    _ensure_globals()
    k_dict = _G_KERNELS[KERNEL_NAME]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]
    ln_dr_lo, ln_dr_hi = math.log(20.0), math.log(220.0)

    def _eval(th7: np.ndarray, dt_days: float) -> float:
        ldr_raw = float(th7[5])
        eta_raw = float(th7[6])
        ldr_c = min(max(ldr_raw, ln_dr_lo), ln_dr_hi)
        eta_c = min(max(eta_raw, 0.0), 0.98)
        pen = 5000.0 * ((ldr_raw - ldr_c) ** 2 + (eta_raw - eta_c) ** 2)
        dr_val = math.exp(ldr_c)
        b, pre_s, r20, r21, r23 = u02.unpack_5d(th7[:5])
        sim = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_val, eta_b=eta_c, dt_days=dt_days)
        sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        ms = _G_MS2 if dt_days > 1.5 else _G_MS1
        nb = core.fit_nb2_monotone_rho_mle(sym_d, ms, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
        ka, na, pa, _ = core.evaluate_serology_predictions(sim, psi_val, k_dict, sero_recs, cohort_grid)
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(nb["ll_nb2"] + ll_bb) + pen

    seeds: List[np.ndarray] = []
    u02_ser = _G_U02_GRID[_G_U02_GRID["kernel"] == KERNEL_NAME].copy()
    u02_ser["psi_dist"] = np.abs(u02_ser["psi_boost"] - min(psi_val, 1.0))
    near_df = u02_ser.sort_values(["psi_dist", "ll_joint_profiled"], ascending=[True, False]).head(12)
    for _, r in near_df.iterrows():
        th5 = u02.pack_5d(float(r["beta0"]), float(r["pre_scale"]), float(r["r20"]), float(r["r21"]), float(r["r23"]))
        ldr = min(max(math.log(float(r["dr_yr"])), ln_dr_lo), ln_dr_hi)
        seeds.append(np.concatenate([th5, [ldr, min(float(r["eta"]), 0.98)]]))
    for dr_s, b_s in ((25.0, 0.050), (45.0, 0.075), (65.0, 0.088), (85.0, 0.093), (110.0, 0.098)):
        for eta_s in (0.75, 0.95):
            seeds.append(np.array([math.log(b_s), 0.30, -0.10, 1.80, 2.50, math.log(dr_s), eta_s], dtype=np.float64))

    scored = sorted([(_eval(s, 2.0), s) for s in seeds], key=lambda z: z[0])
    chosen = [scored[0][1]]
    for _, cand in scored[1:]:
        if all(abs(cand[5] - c[5]) > 0.18 or abs(cand[6] - c[6]) > 0.12 for c in chosen):
            chosen.append(cand)
        if len(chosen) >= 3:
            break

    top_dt2: List[Tuple[float, np.ndarray]] = []
    for idx_c, x0 in enumerate(chosen):
        sx = np.tile(x0, (8, 1))
        for j, stp in enumerate([0.06, 0.30, 0.30, 0.35, 0.35, 0.16, -0.07 if x0[6] > 0.85 else 0.07]):
            sx[j + 1, j] += stp
        res = optimize.minimize(
            _eval, x0, args=(2.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": 150 if idx_c == 0 else 95, "xatol": 1.5e-3, "fatol": 1.5e-2},
        )
        top_dt2.append((float(res.fun), res.x.copy()))
    top_dt2.sort(key=lambda z: z[0])

    best_x1 = top_dt2[0][1].copy()
    best_v1 = _eval(best_x1, 1.0)
    for idx_p in range(min(2, len(top_dt2))):
        x_st = top_dt2[idx_p][1].copy()
        sx = np.tile(x_st, (8, 1))
        for j, stp in enumerate([0.025, 0.12, 0.12, 0.15, 0.15, 0.06, -0.03 if x_st[6] > 0.90 else 0.03]):
            sx[j + 1, j] += stp
        res1 = optimize.minimize(
            _eval, x_st, args=(1.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": 85 if idx_p == 0 else 50, "xatol": 1.0e-3, "fatol": 1.0e-2},
        )
        if res1.fun < best_v1:
            best_v1 = float(res1.fun)
            best_x1 = res1.x.copy()

    dr_hat = math.exp(min(max(float(best_x1[5]), ln_dr_lo), ln_dr_hi))
    eta_hat = min(max(float(best_x1[6]), 0.0), 0.98)
    b, pre_s, r20, r21, r23 = u02.unpack_5d(best_x1[:5])
    sim = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_hat, eta_b=eta_hat, dt_days=1.0)
    sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
    nb = core.fit_nb2_monotone_rho_mle(sym_d, _G_MS1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
    ka, na, pa, _ = core.evaluate_serology_predictions(sim, psi_val, k_dict, sero_recs, cohort_grid)
    ll_bb_chk, m_bb_chk, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
    dyn = compute_hysteresis_and_ppv(sim, psi_val, k_dict, _G_TARGETS)

    return {
        "profile_axis": "psi_boost",
        "param_value": float(psi_val),
        "psi_upper_bound": float(psi_val),
        "dr_yr": float(dr_hat),
        "eta_b": float(eta_hat),
        "psi_boost": float(psi_val),
        "beta0": float(b),
        "pre_scale": float(pre_s),
        "r20": float(r20),
        "r21": float(r21),
        "r23": float(r23),
        "R0": float(b * _G_DEMO["r0_per_beta"]),
        "ll_joint": float(nb["ll_nb2"] + ll_bb_chk),
        "ll_nb2": float(nb["ll_nb2"]),
        "ll_bb": float(ll_bb_chk),
        "kappa_nb": float(nb["kappa_nb"]),
        "m_bb": float(m_bb_chk),
        "rho24_pct": float(math.exp(sum(nb["rho_coefs"])) * 100.0),
        **dyn,
    }


def _refine_continuous_global_mle(
    seed_rows: List[Dict[str, object]],
    psi_lo: float,
    psi_hi: float,
) -> Dict[str, object]:
    """Refine full continuous global MLE over (5D, D_R in [25, 220], eta_b in [0, 0.98])
    with exact inner psi_boost profiling in [psi_lo, psi_hi] at dt=1.0."""
    _ensure_globals()
    k_dict = _G_KERNELS[KERNEL_NAME]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]
    ln_dr_lo, ln_dr_hi = math.log(25.0), math.log(220.0)

    def _eval_dt1(th7: np.ndarray) -> float:
        ldr_raw = float(th7[5])
        eta_raw = float(th7[6])
        ldr_c = min(max(ldr_raw, ln_dr_lo), ln_dr_hi)
        eta_c = min(max(eta_raw, 0.0), 0.98)
        pen = 5000.0 * ((ldr_raw - ldr_c) ** 2 + (eta_raw - eta_c) ** 2)
        b, pre_s, r20, r21, r23 = u02.unpack_5d(th7[:5])
        sim = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=math.exp(ldr_c), eta_b=eta_c, dt_days=1.0)
        sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        nb = core.fit_nb2_monotone_rho_mle(sym_d, _G_MS1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
        _, ll_bb, _ = profile_psi_exact_for_sim(sim, k_dict, sero_recs, cohort_grid, psi_lo, psi_hi)
        return -float(nb["ll_nb2"] + ll_bb) + pen

    best_x = None
    best_v = 1e18
    for r in seed_rows:
        th5 = u02.pack_5d(float(r["beta0"]), float(r["pre_scale"]), float(r["r20"]), float(r["r21"]), float(r["r23"]))
        x0 = np.concatenate([th5, [math.log(float(r["dr_yr"])), float(r["eta_b"])]])
        sx = np.tile(x0, (8, 1))
        for j, stp in enumerate([0.025, 0.10, 0.10, 0.12, 0.12, 0.08, -0.025 if x0[6] > 0.92 else 0.025]):
            sx[j + 1, j] += stp
        res = optimize.minimize(
            _eval_dt1, x0, method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": 90, "xatol": 1.0e-3, "fatol": 1.0e-2},
        )
        if res.fun < best_v:
            best_v = float(res.fun)
            best_x = res.x.copy()

    dr_hat = math.exp(min(max(float(best_x[5]), ln_dr_lo), ln_dr_hi))
    eta_hat = min(max(float(best_x[6]), 0.0), 0.98)
    b, pre_s, r20, r21, r23 = u02.unpack_5d(best_x[:5])
    sim = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_hat, eta_b=eta_hat, dt_days=1.0)
    sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
    nb = core.fit_nb2_monotone_rho_mle(sym_d, _G_MS1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
    psi_hat, _, _ = profile_psi_exact_for_sim(sim, k_dict, sero_recs, cohort_grid, psi_lo, psi_hi)
    ka, na, pa, _ = core.evaluate_serology_predictions(sim, psi_hat, k_dict, sero_recs, cohort_grid)
    ll_bb_chk, m_bb_chk, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
    dyn = compute_hysteresis_and_ppv(sim, psi_hat, k_dict, _G_TARGETS)
    return {
        "psi_upper_bound": float(psi_hi),
        "dr_yr": float(dr_hat),
        "eta_b": float(eta_hat),
        "psi_boost": float(psi_hat),
        "beta0": float(b),
        "pre_scale": float(pre_s),
        "r20": float(r20),
        "r21": float(r21),
        "r23": float(r23),
        "R0": float(b * _G_DEMO["r0_per_beta"]),
        "ll_joint": float(nb["ll_nb2"] + ll_bb_chk),
        "ll_nb2": float(nb["ll_nb2"]),
        "ll_bb": float(ll_bb_chk),
        "kappa_nb": float(nb["kappa_nb"]),
        "m_bb": float(m_bb_chk),
        "rho24_pct": float(math.exp(sum(nb["rho_coefs"])) * 100.0),
        **dyn,
    }


def run_analysis_1_continuous_profiles(n_workers: int) -> Tuple[pd.DataFrame, Dict[str, object]]:
    t0 = time.time()
    dr_grid = [25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 70.0, 80.0, 95.0, 110.0, 130.0, 160.0, 220.0]
    eta_grid = [0.0, 0.20, 0.40, 0.55, 0.65, 0.75, 0.85, 0.92, 0.97]
    psi_grid = [0.0, 0.25, 0.50, 0.70, 0.85, 1.00, 1.15, 1.30]

    print(
        f"[A1] Running continuous 1D profiles: 14 D_R (psi<=1.2) + 14 D_R (psi<=1.0) + 9 eta_b + 8 psi_boost "
        f"on {n_workers} workers...",
        flush=True,
    )
    dr_tasks_12 = [(dr, 0.0, 1.2, "D_R") for dr in dr_grid]
    dr_tasks_10 = [(dr, 0.0, 1.0, "D_R_psi_le_1") for dr in dr_grid]
    eta_tasks = [(et, 0.0, 1.2) for et in eta_grid]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        fut_dr12 = [ex.submit(_profile_dr_worker, t) for t in dr_tasks_12]
        fut_dr10 = [ex.submit(_profile_dr_worker, t) for t in dr_tasks_10]
        fut_eta = [ex.submit(_profile_eta_worker, t) for t in eta_tasks]
        fut_psi = [ex.submit(_profile_psi_worker, p) for p in psi_grid]

        rows_dr12 = [f.result() for f in fut_dr12]
        rows_dr10 = [f.result() for f in fut_dr10]
        rows_eta = [f.result() for f in fut_eta]
        rows_psi = [f.result() for f in fut_psi]

    # Refine exact continuous global MLEs under psi <= 1.2 and psi <= 1.0
    top_seeds_12 = sorted(rows_dr12 + rows_eta, key=lambda r: r["ll_joint"], reverse=True)[:3]
    top_seeds_10 = sorted(rows_dr10, key=lambda r: r["ll_joint"], reverse=True)[:3]
    mle_12 = _refine_continuous_global_mle(top_seeds_12, 0.0, 1.2)
    mle_10 = _refine_continuous_global_mle(top_seeds_10, 0.0, 1.0)

    ll_mle_12 = max(mle_12["ll_joint"], max(r["ll_joint"] for r in rows_dr12 + rows_eta))
    ll_mle_10 = max(mle_10["ll_joint"], max(r["ll_joint"] for r in rows_dr10))
    ll_psi_max = max(r["ll_joint"] for r in rows_psi)

    for r in rows_dr12:
        r["delta_ll"] = r["ll_joint"] - ll_mle_12
        r["delta_ll_vs_axis_max"] = r["ll_joint"] - max(x["ll_joint"] for x in rows_dr12)
    for r in rows_dr10:
        r["delta_ll"] = r["ll_joint"] - ll_mle_10
        r["delta_ll_vs_axis_max"] = r["ll_joint"] - max(x["ll_joint"] for x in rows_dr10)
    for r in rows_eta:
        r["delta_ll"] = r["ll_joint"] - ll_mle_12
        r["delta_ll_vs_axis_max"] = r["ll_joint"] - max(x["ll_joint"] for x in rows_eta)
    for r in rows_psi:
        r["delta_ll"] = r["ll_joint"] - ll_mle_12
        r["delta_ll_vs_axis_max"] = r["ll_joint"] - ll_psi_max

    df_all = pd.DataFrame(rows_dr12 + rows_dr10 + rows_eta + rows_psi)
    df_all.to_csv(core.NC_OUT_DIR / "u07a_continuous_profiles.csv", index=False)

    # Interpolate exact CIs
    def _ci_block(rows: List[Dict[str, object]], use_axis_max: bool = False) -> Dict[str, object]:
        xs = np.array([r["param_value"] for r in rows], dtype=np.float64)
        ds = np.array([r["delta_ll_vs_axis_max" if use_axis_max else "delta_ll"] for r in rows], dtype=np.float64)
        return {
            "ci95_1d_delta192": interpolate_profile_bounds(xs, ds, CHI2_1DF_95_HALF),
            "ci_ridge_delta300": interpolate_profile_bounds(xs, ds, RIDGE_THRESH),
        }

    eta0_row = [r for r in rows_eta if r["param_value"] == 0.0][0]
    lrt_eta0_psi12 = max(0.0, 2.0 * (ll_mle_12 - eta0_row["ll_joint"]))
    lrt_eta0_psi10 = max(0.0, 2.0 * (ll_mle_10 - eta0_row["ll_joint"]))

    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "continuous_global_mle_psi_le_1p2": {
            k: (round(v, 5) if isinstance(v, float) else v)
            for k, v in mle_12.items()
            if k in ("dr_yr", "eta_b", "psi_boost", "R0", "ll_joint", "ll_nb2", "ll_bb",
                     "inf_2024_millions", "rho24_pct", "hysteresis_D_2021", "hysteresis_D_2024",
                     "hysteresis_D_2025", "ppv_18_39y_fold_swing", "collapse_2025_pct")
        },
        "continuous_global_mle_psi_le_1p0": {
            k: (round(v, 5) if isinstance(v, float) else v)
            for k, v in mle_10.items()
            if k in ("dr_yr", "eta_b", "psi_boost", "R0", "ll_joint", "ll_nb2", "ll_bb",
                     "inf_2024_millions", "rho24_pct", "hysteresis_D_2021", "hysteresis_D_2024",
                     "hysteresis_D_2025", "ppv_18_39y_fold_swing", "collapse_2025_pct")
        },
        "D_R_profile_psi_le_1p2_bounds": _ci_block(rows_dr12, use_axis_max=False),
        "D_R_profile_psi_le_1p0_bounds": _ci_block(rows_dr10, use_axis_max=False),
        "eta_b_profile_psi_le_1p2_bounds": _ci_block(rows_eta, use_axis_max=False),
        "psi_boost_profile_bounds_vs_axis_max": _ci_block(rows_psi, use_axis_max=True),
        "psi_boost_profile_bounds_vs_psi1p2_mle": _ci_block(rows_psi, use_axis_max=False),
        "exact_lrt_eta_b_eq_0": {
            "ll_eta0_continuous_dr_profiled": round(eta0_row["ll_joint"], 4),
            "dr_hat_at_eta0": round(eta0_row["dr_yr"], 2),
            "R0_at_eta0": round(eta0_row["R0"], 2),
            "vs_psi_le_1p2_mle": {
                "delta_ll": round(eta0_row["ll_joint"] - ll_mle_12, 4),
                "lrt_stat": round(lrt_eta0_psi12, 4),
                "p_1df": float(stats.chi2.sf(lrt_eta0_psi12, df=1)),
                "p_half_chi2_boundary": float(0.5 * stats.chi2.sf(lrt_eta0_psi12, df=1)),
                "p_2df_conservative": float(stats.chi2.sf(lrt_eta0_psi12, df=2)),
            },
            "vs_psi_le_1p0_mle": {
                "delta_ll": round(eta0_row["ll_joint"] - ll_mle_10, 4),
                "lrt_stat": round(lrt_eta0_psi10, 4),
                "p_1df": float(stats.chi2.sf(lrt_eta0_psi10, df=1)),
                "p_half_chi2_boundary": float(0.5 * stats.chi2.sf(lrt_eta0_psi10, df=1)),
                "p_2df_conservative": float(stats.chi2.sf(lrt_eta0_psi10, df=2)),
            },
        },
    }
    print(f"[A1] Completed in {summary['runtime_sec']}s.", flush=True)
    return df_all, summary


# =============================================================================
# Shared 5D Flexible Optimization Worker (Used by Analyses 2, 3, 5)
# =============================================================================
def _optimize_5d_flex_core(
    *,
    dr_yr: float,
    eta_b: float,
    psi_boost: float,
    f_R: float = 0.50,
    rho_A: float = core.RHO_A_BASE,
    s_W: float = core.S_W_BASE,
    sigma: float = core.SIGMA,
    gamma_i: float = core.GAMMA_I,
    gamma_a: float = core.GAMMA_A,
    w_vax: float = core.W_VAX,
    C_home: Optional[np.ndarray] = None,
    C_school: Optional[np.ndarray] = None,
    C_work_other: Optional[np.ndarray] = None,
    vcov_s0: Optional[np.ndarray] = None,
    tdist_s0: Optional[np.ndarray] = None,
    sus_orig: Optional[np.ndarray] = None,
    inf_orig: Optional[np.ndarray] = None,
    p_sym_0: Optional[np.ndarray] = None,
    p_sym_8x7: Optional[np.ndarray] = None,
    b0: float = core.B0_DEFAULT,
    assay_family_log_offsets: Optional[Dict[str, float]] = None,
    warm_th5: Optional[np.ndarray] = None,
    log_b_hi: float = -1.85,
    maxiter_dt2: int = 90,
    maxiter_dt1: int = 45,
) -> Dict[str, object]:
    _ensure_globals()
    k_dict = _G_KERNELS[KERNEL_NAME]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]

    C_h = _G_DEMO["C_home"] if C_home is None else C_home
    C_s = _G_DEMO["C_school"] if C_school is None else C_school
    C_w = _G_DEMO["C_work_other"] if C_work_other is None else C_work_other
    C_all_eff = core.balance_reciprocity(C_h + C_s + C_w, _G_DEMO["pop_2024"])
    ps0_eff = core.P_SYM_0 if p_sym_0 is None else p_sym_0
    r0_per_beta = compute_r0_per_beta(C_all_eff, ps0_eff, rho_A, gamma_i, gamma_a)

    def _run_sim(th: np.ndarray, dt_days: float) -> Dict[str, np.ndarray]:
        b, pre_s, r20, r21, r23 = unpack_5d_wide(th, log_b_hi=log_b_hi)
        return run_sveiars_flex(
            b, pre_s, r20, r21, r23, _G_DEMO,
            dr_yr=dr_yr, f_R=f_R, rho_A=rho_A, eta_b=eta_b, s_W=s_W,
            sigma=sigma, gamma_i=gamma_i, gamma_a=gamma_a, w_vax=w_vax,
            dt_days=dt_days,
            C_home=C_h, C_school=C_s, C_work_other=C_w,
            vcov_s0=vcov_s0, tdist_s0=tdist_s0,
            sus_orig=sus_orig, inf_orig=inf_orig, p_sym_8x7=p_sym_8x7,
        )

    def _neg_ll(th: np.ndarray, dt_days: float) -> float:
        sim = _run_sim(th, dt_days)
        sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        ms = _G_MS2 if dt_days > 1.5 else _G_MS1
        nb = core.fit_nb2_monotone_rho_mle(sym_d, ms, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
        ka, na, pa, _ = core.evaluate_serology_predictions(
            sim, psi_boost, k_dict, sero_recs, cohort_grid,
            b0=b0, assay_family_log_offsets=assay_family_log_offsets,
        )
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        return -float(nb["ll_nb2"] + ll_bb)

    seeds = list(u02._build_seed_bank())
    # Scale-adjusted beta0 seeds so R0 ~ 12..18 is always well covered under perturbed r0_per_beta
    for r0_tgt in (10.0, 13.0, 15.0, 17.5):
        b_s = min(max(r0_tgt / max(r0_per_beta, 1.0), 0.015), math.exp(log_b_hi - 0.05))
        seeds.append(np.array([math.log(b_s), 0.30, -0.15, 1.80, 2.50], dtype=np.float64))
    if warm_th5 is not None:
        seeds.append(warm_th5.copy())
        # Also scale warm beta0 to match same R0
        b_warm_scaled = math.exp(warm_th5[0]) * (_G_DEMO["r0_per_beta"] / max(r0_per_beta, 1.0))
        w2 = warm_th5.copy()
        w2[0] = math.log(min(max(b_warm_scaled, 0.015), math.exp(log_b_hi - 0.05)))
        seeds.append(w2)

    scored = sorted([(_neg_ll(x0, 2.0), x0) for x0 in seeds], key=lambda z: z[0])
    chosen = [scored[0][1]]
    for _, cand in scored[1:]:
        if abs(cand[0] - chosen[0][0]) > 0.05 or np.linalg.norm(cand - chosen[0]) > 0.4:
            chosen.append(cand)
            break

    best_x = scored[0][1].copy()
    best_v = scored[0][0]
    for idx_c, x0 in enumerate(chosen):
        sx = np.tile(x0, (6, 1))
        for j, stp in enumerate([0.07, 0.35, 0.35, 0.40, 0.40]):
            sx[j + 1, j] += stp
        res = optimize.minimize(
            _neg_ll, x0, args=(2.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": maxiter_dt2 if idx_c == 0 else max(60, maxiter_dt2 // 2),
                     "xatol": 2.0e-3, "fatol": 2.0e-2},
        )
        if res.fun < best_v:
            best_v = float(res.fun)
            best_x = res.x.copy()

    # Exact dt=1.0 polish
    fine_sx = np.tile(best_x, (6, 1))
    for j, stp in enumerate([0.025, 0.12, 0.12, 0.15, 0.15]):
        fine_sx[j + 1, j] += stp
    res1 = optimize.minimize(
        _neg_ll, best_x, args=(1.0,), method="Nelder-Mead",
        options={"initial_simplex": fine_sx, "maxiter": maxiter_dt1, "xatol": 1.2e-3, "fatol": 1.2e-2},
    )
    b, pre_s, r20, r21, r23 = unpack_5d_wide(res1.x, log_b_hi=log_b_hi)
    sim1 = _run_sim(res1.x, 1.0)
    sym_d = (sim1["sym_rate"] * sim1["pop"]).sum(axis=1)
    nb1 = core.fit_nb2_monotone_rho_mle(sym_d, _G_MS1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
    ka, na, pa, chi2 = core.evaluate_serology_predictions(
        sim1, psi_boost, k_dict, sero_recs, cohort_grid,
        b0=b0, assay_family_log_offsets=assay_family_log_offsets,
    )
    ll_bb1, m_bb1, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
    dyn = compute_hysteresis_and_ppv(sim1, psi_boost, k_dict, _G_TARGETS, b0=b0)

    return {
        "beta0": float(b),
        "pre_scale": float(pre_s),
        "r20": float(r20),
        "r21": float(r21),
        "r23": float(r23),
        "r0_per_beta": float(r0_per_beta),
        "R0": float(b * r0_per_beta),
        "ll_joint": float(nb1["ll_nb2"] + ll_bb1),
        "ll_nb2": float(nb1["ll_nb2"]),
        "ll_bb": float(ll_bb1),
        "kappa_nb": float(nb1["kappa_nb"]),
        "m_bb": float(m_bb1),
        "chi2_sero": float(chi2),
        "rho24_pct": float(math.exp(sum(nb1["rho_coefs"])) * 100.0),
        **dyn,
    }


# =============================================================================
# Analysis 2: Unequal R vs W Immunity Split Test
# =============================================================================
def _rw_split_worker(args: Tuple[str, float, float, float, float]) -> Dict[str, object]:
    tag, dr_yr, eta_b, psi_b, f_R = args
    _ensure_globals()
    base_row = _get_u02_row(dr_yr, eta_b, psi_b)
    warm = u02.pack_5d(
        float(base_row["beta0"]), float(base_row["pre_scale"]),
        float(base_row["r20"]), float(base_row["r21"]), float(base_row["r23"]),
    )
    res = _optimize_5d_flex_core(
        dr_yr=dr_yr, eta_b=eta_b, psi_boost=psi_b, f_R=f_R, warm_th5=warm,
        maxiter_dt2=95, maxiter_dt1=45,
    )
    return {
        "regime_tag": tag,
        "dr_yr": float(dr_yr),
        "eta_b": float(eta_b),
        "psi_boost": float(psi_b),
        "f_R": float(f_R),
        "mean_R_yr": float(f_R * dr_yr),
        "mean_W_yr": float((1.0 - f_R) * dr_yr),
        **res,
    }


def run_analysis_2_rw_split(n_workers: int) -> Tuple[pd.DataFrame, Dict[str, object]]:
    t0 = time.time()
    tasks = []
    for tag, eta_b, psi_b in (("Rank1_eta095_psi100", 0.95, 1.00), ("Rank8_eta070_psi070", 0.70, 0.70)):
        for dr_yr in (50.0, 80.0):
            for f_R in (0.25, 0.50, 0.75):
                tasks.append((tag, dr_yr, eta_b, psi_b, f_R))

    print(f"[A2] Running Unequal R vs W immunity split test ({len(tasks)} cells) on {min(n_workers, len(tasks))} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
        rows = list(ex.map(_rw_split_worker, tasks))

    df = pd.DataFrame(rows)
    # Compute delta_ll relative to f_R=0.50 within each (regime_tag, dr_yr) block and relative to overall max
    max_ll_all = float(df["ll_joint"].max())
    df["delta_ll_vs_best_overall"] = df["ll_joint"] - max_ll_all
    d_vs_05 = []
    for _, r in df.iterrows():
        ref = df[
            (df["regime_tag"] == r["regime_tag"])
            & (np.isclose(df["dr_yr"], r["dr_yr"]))
            & (np.isclose(df["f_R"], 0.50))
        ].iloc[0]["ll_joint"]
        d_vs_05.append(float(r["ll_joint"] - ref))
    df["delta_ll_vs_fR050"] = d_vs_05
    df.to_csv(core.NC_OUT_DIR / "u07a_unequal_rw_split.csv", index=False)

    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "n_cells": int(len(df)),
        "by_block": [],
    }
    for (tag, dr), g in df.groupby(["regime_tag", "dr_yr"], sort=False):
        g_s = g.sort_values("f_R")
        best_r = g_s.loc[g_s["ll_joint"].idxmax()]
        summary["by_block"].append({
            "regime_tag": str(tag),
            "dr_yr": float(dr),
            "best_f_R": float(best_r["f_R"]),
            "ll_fR_025": round(float(g_s[np.isclose(g_s["f_R"], 0.25)].iloc[0]["ll_joint"]), 4),
            "ll_fR_050": round(float(g_s[np.isclose(g_s["f_R"], 0.50)].iloc[0]["ll_joint"]), 4),
            "ll_fR_075": round(float(g_s[np.isclose(g_s["f_R"], 0.75)].iloc[0]["ll_joint"]), 4),
            "delta_ll_025_vs_050": round(float(g_s[np.isclose(g_s["f_R"], 0.25)].iloc[0]["delta_ll_vs_fR050"]), 4),
            "delta_ll_075_vs_050": round(float(g_s[np.isclose(g_s["f_R"], 0.75)].iloc[0]["delta_ll_vs_fR050"]), 4),
            "D_2021_range": [round(float(g_s["hysteresis_D_2021"].min()), 3), round(float(g_s["hysteresis_D_2021"].max()), 3)],
            "D_2024_range": [round(float(g_s["hysteresis_D_2024"].min()), 3), round(float(g_s["hysteresis_D_2024"].max()), 3)],
            "D_2025_range": [round(float(g_s["hysteresis_D_2025"].min()), 3), round(float(g_s["hysteresis_D_2025"].max()), 3)],
            "ppv_swing_range": [round(float(g_s["ppv_18_39y_fold_swing"].min()), 2), round(float(g_s["ppv_18_39y_fold_swing"].max()), 2)],
            "collapse_pct_range": [round(float(g_s["collapse_2025_pct"].min()), 2), round(float(g_s["collapse_2025_pct"].max()), 2)],
        })
    print(f"[A2] Completed in {summary['runtime_sec']}s.", flush=True)
    return df, summary


# =============================================================================
# Analysis 3: Global One-Way & Structural Fixed-Parameter Sensitivity Analysis
# =============================================================================
def _build_aon_vaccine_arrays(mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct all-or-nothing primary aP vaccine arrays matching baseline age-specific
    overall efficacy:
      - 'matched_VE': exact first-moment match to BOTH baseline VE_SUS=15% (sterilizing take,
        slots 1-2 with sus=0, p_sym=0) AND VE_SYM=86.7% (clinical-only take, slots 3-4 with
        sus=1, p_sym=0, inf=1-VE_INF); unprotected vaccine failures stay in S (slot 0).
      - 'sterilizing_VE': strict all-or-nothing sterilizing take matching baseline overall
        disease VE (~88.7% at full dose, slots 1-2 with sus=0, p_sym=0); unprotected vaccine
        failures stay in S (slot 0).
    Both use exact 2-stage Erlang waning (rate w_vax per stage, mean D_vax = 4.37 yr) directly to S.
    """
    sus_aon = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    inf_aon = np.array([1.0, 0.0, 0.0, 1.0 - core.VE_INF, 1.0 - core.VE_INF, 1.0, 1.0], dtype=np.float64)
    psym_aon = np.repeat(core.P_SYM_0[:, None], 7, axis=1)
    psym_aon[:, 1:5] = 0.0

    vcov_aon = np.zeros(8, dtype=np.float64)
    tdist_aon = np.zeros((8, 7), dtype=np.float64)
    for a in range(8):
        vc = float(core.VAX_COV_S0[a])
        if vc <= 0.0:
            continue
        td = core.TGT_DIST_S0[a]
        rec_share = float(td[1] + td[3] + td[5])
        wan_share = 1.0 - rec_share

        p_ster_cond = float(np.sum(td[1:] * (core.VE_SUS * core.THETA_ORIG[1:])))
        p_clin_cond = float(np.sum(td[1:] * (1.0 - core.VE_SUS * core.THETA_ORIG[1:]) * (core.VE_SYM * core.THETA_ORIG[1:])))
        if mode == "matched_VE":
            f_ster = vc * p_ster_cond
            f_clin = vc * p_clin_cond
            f_tot = f_ster + f_clin
            vcov_aon[a] = f_tot
            if f_tot > 0.0:
                tdist_aon[a, 1] = (f_ster / f_tot) * rec_share
                tdist_aon[a, 2] = (f_ster / f_tot) * wan_share
                tdist_aon[a, 3] = (f_clin / f_tot) * rec_share
                tdist_aon[a, 4] = (f_clin / f_tot) * wan_share
        elif mode == "sterilizing_VE":
            f_ster = vc * (p_ster_cond + p_clin_cond)
            vcov_aon[a] = f_ster
            if f_ster > 0.0:
                tdist_aon[a, 1] = rec_share
                tdist_aon[a, 2] = wan_share
        else:
            raise ValueError(f"Unknown AoN mode: {mode}")
    return vcov_aon, tdist_aon, sus_aon, inf_aon, psym_aon


def _fixed_param_sens_worker(spec: Dict[str, object]) -> Dict[str, object]:
    _ensure_globals()
    sid = str(spec["scenario_id"])
    r1 = _get_u02_row(80.0, 0.95, 1.00)
    warm = u02.pack_5d(float(r1["beta0"]), float(r1["pre_scale"]), float(r1["r20"]), float(r1["r21"]), float(r1["r23"]))

    kw: Dict[str, object] = {
        "dr_yr": 80.0,
        "eta_b": 0.95,
        "psi_boost": 1.00,
        "warm_th5": warm,
        "log_b_hi": -1.20,
        "maxiter_dt2": 95,
        "maxiter_dt1": 45,
    }
    if sid == "baseline_rank1_mle":
        kw["log_b_hi"] = -1.85
    elif sid == "s_W_0.20":
        kw["s_W"] = 0.20
    elif sid == "s_W_0.55":
        kw["s_W"] = 0.55
    elif sid == "rho_A_0.20":
        kw["rho_A"] = 0.20
    elif sid == "rho_A_0.55":
        kw["rho_A"] = 0.55
    elif sid == "D_I_18d":
        kw["gamma_i"] = 1.0 / 18.0
    elif sid == "D_I_30d":
        kw["gamma_i"] = 1.0 / 30.0
    elif sid == "D_E_7d":
        kw["sigma"] = 1.0 / 7.0
    elif sid == "D_E_12d":
        kw["sigma"] = 1.0 / 12.0
    elif sid == "D_vax_3.0yr":
        kw["w_vax"] = 2.0 / (3.0 * 365.25)
    elif sid == "D_vax_6.5yr":
        kw["w_vax"] = 2.0 / (6.5 * 365.25)
    elif sid == "aon_aP_matched_VE":
        vc, td, su, inf, ps = _build_aon_vaccine_arrays("matched_VE")
        kw.update({"vcov_s0": vc, "tdist_s0": td, "sus_orig": su, "inf_orig": inf, "p_sym_8x7": ps})
    elif sid == "aon_aP_sterilizing_VE":
        vc, td, su, inf, ps = _build_aon_vaccine_arrays("sterilizing_VE")
        kw.update({"vcov_s0": vc, "tdist_s0": td, "sus_orig": su, "inf_orig": inf, "p_sym_8x7": ps})
    elif sid == "school_contacts_plus25pct":
        kw["C_school"] = core.balance_reciprocity(_G_DEMO["C_school"] * 1.25, _G_DEMO["pop_2024"])
    elif sid == "school_contacts_minus25pct":
        kw["C_school"] = core.balance_reciprocity(_G_DEMO["C_school"] * 0.75, _G_DEMO["pop_2024"])
    elif sid == "P_SYM_0_scaled_0.70x":
        ps0 = np.clip(core.P_SYM_0 * 0.70, 0.0, 1.0)
        kw["p_sym_0"] = ps0
        kw["p_sym_8x7"] = np.clip(ps0[:, None] * (1.0 - core.VE_SYM * core.THETA_ORIG[None, :]), 0.0, 1.0)
    elif sid == "P_SYM_0_scaled_1.30x":
        ps0 = np.clip(core.P_SYM_0 * 1.30, 0.0, 1.0)
        kw["p_sym_0"] = ps0
        kw["p_sym_8x7"] = np.clip(ps0[:, None] * (1.0 - core.VE_SYM * core.THETA_ORIG[None, :]), 0.0, 1.0)
    elif sid == "P_SYM_0_reduced_adult":
        ps0 = core.P_SYM_0.copy()
        ps0[5:8] = np.array([0.08, 0.08, 0.12], dtype=np.float64)
        kw["p_sym_0"] = ps0
        kw["p_sym_8x7"] = np.clip(ps0[:, None] * (1.0 - core.VE_SYM * core.THETA_ORIG[None, :]), 0.0, 1.0)
    elif sid == "b0_0.0010":
        kw["b0"] = 0.0010
    elif sid == "b0_0.0050":
        kw["b0"] = 0.0050
    else:
        raise ValueError(f"Unknown scenario_id: {sid}")

    res = _optimize_5d_flex_core(**kw)
    return {
        "scenario_id": sid,
        "category": str(spec["category"]),
        "perturbation_desc": str(spec["desc"]),
        **res,
    }


def run_analysis_3_global_sensitivity(n_workers: int) -> Tuple[pd.DataFrame, Dict[str, object]]:
    t0 = time.time()
    specs = [
        {"scenario_id": "baseline_rank1_mle", "category": "Baseline", "desc": "Rank 1 MLE (D_R=80, eta=0.95, psi=1.00, baseline fixed params)"},
        {"scenario_id": "s_W_0.20", "category": "Waned immunity", "desc": "s_W = 0.20 (vs 0.35)"},
        {"scenario_id": "s_W_0.55", "category": "Waned immunity", "desc": "s_W = 0.55 (vs 0.35)"},
        {"scenario_id": "rho_A_0.20", "category": "Asymptomatic infectiousness", "desc": "rho_A = 0.20 (vs 0.35)"},
        {"scenario_id": "rho_A_0.55", "category": "Asymptomatic infectiousness", "desc": "rho_A = 0.55 (vs 0.35)"},
        {"scenario_id": "D_I_18d", "category": "Infectious period", "desc": "D_I = 18 d (vs 24 d)"},
        {"scenario_id": "D_I_30d", "category": "Infectious period", "desc": "D_I = 30 d (vs 24 d)"},
        {"scenario_id": "D_E_7d", "category": "Latent period", "desc": "D_E = 7 d (vs 9 d)"},
        {"scenario_id": "D_E_12d", "category": "Latent period", "desc": "D_E = 12 d (vs 9 d)"},
        {"scenario_id": "D_vax_3.0yr", "category": "Vaccine waning", "desc": "D_vax = 3.0 yr (vs 4.37 yr)"},
        {"scenario_id": "D_vax_6.5yr", "category": "Vaccine waning", "desc": "D_vax = 6.5 yr (vs 4.37 yr)"},
        {"scenario_id": "aon_aP_matched_VE", "category": "Vaccine mechanism", "desc": "All-or-nothing aP matching VE_SUS=15% & VE_SYM=86.7%"},
        {"scenario_id": "aon_aP_sterilizing_VE", "category": "Vaccine mechanism", "desc": "All-or-nothing sterilizing aP matching overall disease VE=88.7%"},
        {"scenario_id": "school_contacts_plus25pct", "category": "Contact structure", "desc": "School contacts +25% (reciprocity-balanced)"},
        {"scenario_id": "school_contacts_minus25pct", "category": "Contact structure", "desc": "School contacts -25% (reciprocity-balanced)"},
        {"scenario_id": "P_SYM_0_scaled_0.70x", "category": "Clinical fraction", "desc": "P_SYM_0 scaled 0.70x across all ages"},
        {"scenario_id": "P_SYM_0_scaled_1.30x", "category": "Clinical fraction", "desc": "P_SYM_0 scaled 1.30x across all ages"},
        {"scenario_id": "P_SYM_0_reduced_adult", "category": "Clinical fraction", "desc": "Reduced adult P_SYM_0[5:8] = [0.08, 0.08, 0.12]"},
        {"scenario_id": "b0_0.0010", "category": "Assay background", "desc": "Nonspecific serology background b_0 = 0.0010 (vs 0.0025)"},
        {"scenario_id": "b0_0.0050", "category": "Assay background", "desc": "Nonspecific serology background b_0 = 0.0050 (vs 0.0025)"},
    ]
    print(f"[A3] Running Global Fixed-Parameter Sensitivity ({len(specs)} scenarios) on {min(n_workers, len(specs))} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=min(n_workers, len(specs))) as ex:
        rows = list(ex.map(_fixed_param_sens_worker, specs))

    df = pd.DataFrame(rows)
    base_ll = float(df[df["scenario_id"] == "baseline_rank1_mle"].iloc[0]["ll_joint"])
    df["delta_ll_vs_baseline"] = df["ll_joint"] - base_ll
    df.to_csv(core.NC_OUT_DIR / "u07a_global_fixed_param_sensitivity.csv", index=False)

    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "n_scenarios": int(len(df)),
        "ranges_across_all_20_scenarios": {
            "ll_joint_range": [round(float(df["ll_joint"].min()), 2), round(float(df["ll_joint"].max()), 2)],
            "R0_range": [round(float(df["R0"].min()), 2), round(float(df["R0"].max()), 2)],
            "inf_2024_millions_range": [round(float(df["inf_2024_millions"].min()), 2), round(float(df["inf_2024_millions"].max()), 2)],
            "rho24_pct_range": [round(float(df["rho24_pct"].min()), 3), round(float(df["rho24_pct"].max()), 3)],
            "hysteresis_D_2021_range": [round(float(df["hysteresis_D_2021"].min()), 3), round(float(df["hysteresis_D_2021"].max()), 3)],
            "hysteresis_D_2024_range": [round(float(df["hysteresis_D_2024"].min()), 3), round(float(df["hysteresis_D_2024"].max()), 3)],
            "hysteresis_D_2025_range": [round(float(df["hysteresis_D_2025"].min()), 3), round(float(df["hysteresis_D_2025"].max()), 3)],
            "ppv_5_9y_2021_pct_range": [round(float(df["ppv_5_9y_2021_pct"].min()), 2), round(float(df["ppv_5_9y_2021_pct"].max()), 2)],
            "ppv_5_9y_2024_pct_range": [round(float(df["ppv_5_9y_2024_pct"].min()), 2), round(float(df["ppv_5_9y_2024_pct"].max()), 2)],
            "ppv_18_39y_2021_pct_range": [round(float(df["ppv_18_39y_2021_pct"].min()), 2), round(float(df["ppv_18_39y_2021_pct"].max()), 2)],
            "ppv_18_39y_2024_pct_range": [round(float(df["ppv_18_39y_2024_pct"].min()), 2), round(float(df["ppv_18_39y_2024_pct"].max()), 2)],
            "ppv_18_39y_fold_swing_range": [round(float(df["ppv_18_39y_fold_swing"].min()), 2), round(float(df["ppv_18_39y_fold_swing"].max()), 2)],
            "collapse_2025_pct_range": [round(float(df["collapse_2025_pct"].min()), 2), round(float(df["collapse_2025_pct"].max()), 2)],
        },
        "best_fitting_perturbation": {
            "scenario_id": str(df.loc[df["ll_joint"].idxmax(), "scenario_id"]),
            "delta_ll_vs_baseline": round(float(df["delta_ll_vs_baseline"].max()), 3),
        },
        "worst_fitting_perturbation": {
            "scenario_id": str(df.loc[df["ll_joint"].idxmin(), "scenario_id"]),
            "delta_ll_vs_baseline": round(float(df["delta_ll_vs_baseline"].min()), 3),
        },
    }
    print(f"[A3] Completed in {summary['runtime_sec']}s.", flush=True)
    return df, summary


# =============================================================================
# Analysis 4: Counterfactual Test of Zero Silent Boosting (eta_b=0) under Full
#             3-Stream Age-Structured Likelihood + Held-Out Yiwu Validation
# =============================================================================
def _etab0_3stream_worker(spec: Dict[str, object]) -> Dict[str, object]:
    _ensure_globals()
    k_dict = _G_KERNELS[KERNEL_NAME]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]

    dr_yr = float(spec["dr_yr"])
    eta_b = float(spec["eta_b"])
    psi_b = float(spec["psi_boost"])
    dur_mult = float(spec["mrbp_dur_mult"])
    trans_mult = float(spec["mrbp_trans_mult"])
    low_adult = bool(spec["low_adult_psym"])
    enforce_r0_min = bool(spec["enforce_r0_min9"])

    ps0 = core.P_SYM_0.copy()
    if low_adult:
        ps0[5:8] = np.array([0.05, 0.05, 0.08], dtype=np.float64)
    p_sym_8x7 = np.clip(ps0[:, None] * (1.0 - core.VE_SYM * core.THETA_ORIG[None, :]), 0.0, 1.0)
    r0_per_beta = compute_r0_per_beta(_G_DEMO["C_all"], ps0, core.RHO_A_BASE, core.GAMMA_I, core.GAMMA_A)
    min_beta0 = (u02.MRBP_MIN_R0_PRE2022 / r0_per_beta) if enforce_r0_min else None

    def _neg_ll_3stream(th: np.ndarray, dt_days: float) -> float:
        b, pre_s, r20, r21, r23 = u02.unpack_mrbp_5d(th, min_beta0=min_beta0)
        sim = run_sveiars_flex(
            b, pre_s, r20, r21, r23, _G_DEMO,
            dr_yr=dr_yr, eta_b=eta_b,
            mrbp_dur_mult=dur_mult, mrbp_trans_mult=trans_mult,
            p_sym_8x7=p_sym_8x7, dt_days=dt_days,
        )
        sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        ms = _G_MS2 if dt_days > 1.5 else _G_MS1
        nbf = core.fit_nb2_monotone_rho_mle(sym_d, ms, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
        ka, na, pa, _ = core.evaluate_serology_predictions(sim, psi_b, k_dict, sero_recs, cohort_grid)
        ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
        age_fit = core.fit_age_structured_reporting_mle(
            sim, _G_TARGETS, allow_school_pcr_shift=True, precomputed_nb_agg=nbf
        )
        return -float(nbf["ll_nb2"] + ll_bb + age_fit["ll_age_nb2"])

    seeds = []
    b_floor = min_beta0 if min_beta0 is not None else 0.042
    for b0_s in (b_floor, max(b_floor, 0.055), max(b_floor, 0.070), 0.085, 0.100):
        for z21 in (-0.7, 0.2, 1.0):
            seeds.append(np.array([math.log(b0_s), 0.35, -0.10, z21, 1.3], dtype=np.float64))

    scored = sorted([(_neg_ll_3stream(x0, 2.0), x0) for x0 in seeds], key=lambda z: z[0])
    chosen = [scored[0][1]]
    for _, cand in scored[1:]:
        if abs(cand[0] - chosen[0][0]) > 0.08 or abs(cand[3] - chosen[0][3]) > 0.5:
            chosen.append(cand)
            break

    top_dt2 = []
    for idx_c, x0 in enumerate(chosen):
        sx = np.tile(x0, (6, 1))
        for j, stp in enumerate([0.07, 0.35, 0.35, 0.40, 0.40]):
            sx[j + 1, j] += stp
        res = optimize.minimize(
            _neg_ll_3stream, x0, args=(2.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": 100 if idx_c == 0 else 65, "xatol": 2.0e-3, "fatol": 2.0e-2},
        )
        top_dt2.append((float(res.fun), res.x.copy()))
    top_dt2.sort(key=lambda z: z[0])

    # Exact dt=1.0 polish (matching u02._optimize_mrbp_regime)
    best_x1 = top_dt2[0][1].copy()
    best_v1 = _neg_ll_3stream(best_x1, 1.0)
    for idx_p in range(min(2, len(top_dt2))):
        x_st = top_dt2[idx_p][1].copy()
        sx = np.tile(x_st, (6, 1))
        for j, stp in enumerate([0.035, 0.18, 0.18, 0.20, 0.20]):
            sx[j + 1, j] += stp
        res1 = optimize.minimize(
            _neg_ll_3stream, x_st, args=(1.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": 70 if idx_p == 0 else 45, "xatol": 1.5e-3, "fatol": 1.5e-2},
        )
        if res1.fun < best_v1:
            best_v1 = float(res1.fun)
            best_x1 = res1.x.copy()

    b, pre_s, r20, r21, r23 = u02.unpack_mrbp_5d(best_x1, min_beta0=min_beta0)
    sim1 = run_sveiars_flex(
        b, pre_s, r20, r21, r23, _G_DEMO,
        dr_yr=dr_yr, eta_b=eta_b,
        mrbp_dur_mult=dur_mult, mrbp_trans_mult=trans_mult,
        p_sym_8x7=p_sym_8x7, dt_days=1.0,
    )
    sym_d = (sim1["sym_rate"] * sim1["pop"]).sum(axis=1)
    nbf = core.fit_nb2_monotone_rho_mle(sym_d, _G_MS1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
    ka, na, pa, chi2 = core.evaluate_serology_predictions(sim1, psi_b, k_dict, sero_recs, cohort_grid)
    ll_bb, m_bb, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
    age_fit = core.fit_age_structured_reporting_mle(
        sim1, _G_TARGETS, allow_school_pcr_shift=True, precomputed_nb_agg=nbf
    )
    dyn = compute_hysteresis_and_ppv(sim1, psi_b, k_dict, _G_TARGETS)
    yiwu = evaluate_yiwu_from_sim(sim1, _G_YIWU_OBS)

    ll_tot3 = float(nbf["ll_nb2"] + ll_bb + age_fit["ll_age_nb2"])
    k_3s = 5 + 6 + 1 + 15  # 27 params (identical to u02 M1/M2)
    aic_3s = 2.0 * k_3s - 2.0 * ll_tot3
    rho_ya = age_fit["rho_year_age"]

    return {
        "model_id": str(spec["model_id"]),
        "mrbp_regime": str(spec["mrbp_regime"]),
        "dr_yr": dr_yr,
        "eta_b": eta_b,
        "psi_boost": psi_b,
        "low_adult_psym": low_adult,
        "enforce_r0_min9": enforce_r0_min,
        "beta0": float(b),
        "pre_scale": float(pre_s),
        "r20": float(r20),
        "r21": float(r21),
        "r23": float(r23),
        "R0_pre2022": float(b * r0_per_beta),
        "r0_at_9_bound": bool(enforce_r0_min and (b * r0_per_beta <= u02.MRBP_MIN_R0_PRE2022 + 0.03)),
        "ll_total_3stream": ll_tot3,
        "ll_2stream_mo_sero": float(nbf["ll_nb2"] + ll_bb),
        "ll_monthly_nb2": float(nbf["ll_nb2"]),
        "ll_serology_bb": float(ll_bb),
        "ll_age_matrix_nb2": float(age_fit["ll_age_nb2"]),
        "aic_total_3stream": float(aic_3s),
        "kappa_nb": float(nbf["kappa_nb"]),
        "m_bb": float(m_bb),
        "kappa_age_nb": float(age_fit["kappa_age_nb"]),
        "chi2_sero": float(chi2),
        "rho_agg_2024_pct": float(math.exp(sum(nbf["rho_coefs"])) * 100.0),
        "rho_5_9y_2024_pct": float(rho_ya[14, 3] * 100.0),
        "rho_18_39y_2021_pct": float(rho_ya[11, 5] * 100.0),
        "rho_18_39y_2024_pct": float(rho_ya[14, 5] * 100.0),
        "alpha_18_39y": float(age_fit["alpha_age"][5]),
        "delta_pcr_18_39y": float(age_fit["delta_pcr_post2021"][5]),
        "f_epi_total_2021_2024_pct": float(age_fit["f_epi_total_2021_2024"] * 100.0),
        **dyn,
        **yiwu,
    }


def run_analysis_4_etab0_counterfactual(n_workers: int) -> Tuple[pd.DataFrame, Dict[str, object]]:
    t0 = time.time()
    specs = [
        {"model_id": "Rank1_MLE_M1", "mrbp_regime": "M1", "dr_yr": 80.0, "eta_b": 0.95, "psi_boost": 1.00, "mrbp_dur_mult": 1.00, "mrbp_trans_mult": 1.00, "low_adult_psym": False, "enforce_r0_min9": True},
        {"model_id": "Rank1_MLE_M2", "mrbp_regime": "M2", "dr_yr": 80.0, "eta_b": 0.95, "psi_boost": 1.00, "mrbp_dur_mult": 1.25, "mrbp_trans_mult": 1.08, "low_adult_psym": False, "enforce_r0_min9": True},
        {"model_id": "ZeroBoost_DR50_M1", "mrbp_regime": "M1", "dr_yr": 50.0, "eta_b": 0.0, "psi_boost": 0.0, "mrbp_dur_mult": 1.00, "mrbp_trans_mult": 1.00, "low_adult_psym": False, "enforce_r0_min9": True},
        {"model_id": "ZeroBoost_DR50_M2", "mrbp_regime": "M2", "dr_yr": 50.0, "eta_b": 0.0, "psi_boost": 0.0, "mrbp_dur_mult": 1.25, "mrbp_trans_mult": 1.08, "low_adult_psym": False, "enforce_r0_min9": True},
        {"model_id": "ZeroBoost_DR80_M1", "mrbp_regime": "M1", "dr_yr": 80.0, "eta_b": 0.0, "psi_boost": 0.0, "mrbp_dur_mult": 1.00, "mrbp_trans_mult": 1.00, "low_adult_psym": False, "enforce_r0_min9": True},
        {"model_id": "ZeroBoost_DR80_M2", "mrbp_regime": "M2", "dr_yr": 80.0, "eta_b": 0.0, "psi_boost": 0.0, "mrbp_dur_mult": 1.25, "mrbp_trans_mult": 1.08, "low_adult_psym": False, "enforce_r0_min9": True},
        {"model_id": "ZeroBoost_DR120_M1", "mrbp_regime": "M1", "dr_yr": 120.0, "eta_b": 0.0, "psi_boost": 0.0, "mrbp_dur_mult": 1.00, "mrbp_trans_mult": 1.00, "low_adult_psym": False, "enforce_r0_min9": True},
        {"model_id": "ZeroBoost_DR120_M2", "mrbp_regime": "M2", "dr_yr": 120.0, "eta_b": 0.0, "psi_boost": 0.0, "mrbp_dur_mult": 1.25, "mrbp_trans_mult": 1.08, "low_adult_psym": False, "enforce_r0_min9": True},
        {"model_id": "ZeroBoost_DR80_LowAdultSym_M1", "mrbp_regime": "M1", "dr_yr": 80.0, "eta_b": 0.0, "psi_boost": 0.0, "mrbp_dur_mult": 1.00, "mrbp_trans_mult": 1.00, "low_adult_psym": True, "enforce_r0_min9": True},
        {"model_id": "ZeroBoost_DR80_LowAdultSym_M2", "mrbp_regime": "M2", "dr_yr": 80.0, "eta_b": 0.0, "psi_boost": 0.0, "mrbp_dur_mult": 1.25, "mrbp_trans_mult": 1.08, "low_adult_psym": True, "enforce_r0_min9": True},
        # Unconstrained-R0 checks so R0>=9.0 never artificially handicaps eta_b=0 under M2
        {"model_id": "ZeroBoost_DR50_M2_unconstrainedR0", "mrbp_regime": "M2", "dr_yr": 50.0, "eta_b": 0.0, "psi_boost": 0.0, "mrbp_dur_mult": 1.25, "mrbp_trans_mult": 1.08, "low_adult_psym": False, "enforce_r0_min9": False},
        {"model_id": "ZeroBoost_DR80_LowAdultSym_M2_unconstrainedR0", "mrbp_regime": "M2", "dr_yr": 80.0, "eta_b": 0.0, "psi_boost": 0.0, "mrbp_dur_mult": 1.25, "mrbp_trans_mult": 1.08, "low_adult_psym": True, "enforce_r0_min9": False},
    ]
    print(f"[A4] Running Zero-Boosting 3-Stream Age-Reporting Counterfactual ({len(specs)} models) on {min(n_workers, len(specs))} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=min(n_workers, len(specs))) as ex:
        rows = list(ex.map(_etab0_3stream_worker, specs))

    df = pd.DataFrame(rows)
    ll_m1 = float(df[df["model_id"] == "Rank1_MLE_M1"].iloc[0]["ll_total_3stream"])
    ll_m2 = float(df[df["model_id"] == "Rank1_MLE_M2"].iloc[0]["ll_total_3stream"])
    df["delta_ll_3stream_vs_Rank1_M1"] = df["ll_total_3stream"] - ll_m1
    df["delta_ll_3stream_vs_Rank1_M2"] = df["ll_total_3stream"] - ll_m2
    df["delta_ll_3stream_vs_matched_M"] = [
        float(r["ll_total_3stream"] - (ll_m1 if r["mrbp_regime"] == "M1" else ll_m2))
        for _, r in df.iterrows()
    ]
    df.to_csv(core.NC_OUT_DIR / "u07a_etab0_age_reporting_counterfactual.csv", index=False)

    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "yiwu_observed_benchmarks": _G_YIWU_OBS,
        "models": df[
            [
                "model_id", "mrbp_regime", "dr_yr", "eta_b", "low_adult_psym", "enforce_r0_min9",
                "R0_pre2022", "ll_total_3stream", "delta_ll_3stream_vs_matched_M",
                "ll_monthly_nb2", "ll_serology_bb", "ll_age_matrix_nb2",
                "yiwu_pred_all_age_per_100k", "yiwu_pred_1_4y_per_100k",
                "yiwu_pred_5_17y_per_100k", "yiwu_pred_18_64y_per_100k",
                "yiwu_adult_fold_vs_obs", "inf_2024_millions",
            ]
        ].round(4).to_dict(orient="records"),
    }
    print(f"[A4] Completed in {summary['runtime_sec']}s.", flush=True)
    return df, summary


# =============================================================================
# Analysis 5: Assay-Family Offset Profile-Likelihood 95% CIs & Equivalence Bounds
# =============================================================================
def _compute_h_nat_base(
    sim: Dict[str, np.ndarray],
    psi_boost: float,
    k_dict: Dict[int, np.ndarray],
    sero_recs: List[Dict[str, object]],
    cohort_grid: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-stratum baseline natural hazard h_nat_base (before offsets & b0)."""
    cal = sim["cal_yr"]
    sr = sim["inf_rate"] + float(psi_boost) * sim["boost_rate"]
    cache: Dict[Tuple[int, int], np.ndarray] = {}
    n_s = len(sero_recs)
    h_base = np.empty(n_s, dtype=np.float64)
    k_arr = np.empty(n_s, dtype=np.float64)
    n_arr = np.empty(n_s, dtype=np.float64)
    for idx, rec in enumerate(sero_recs):
        di = int(np.argmin(np.abs(cal - rec["survey_yr"])))
        cut = int(rec["cutoff"])
        key = (di, cut)
        vec = cache.get(key)
        if vec is None:
            vec = core.convolve_cohort_nodes_day(di, sr, k_dict[cut], cohort_grid, b0=0.0)
            cache[key] = vec
        p_nat = float(np.clip(np.dot(rec["node_weights"], vec), 0.0, 1.0 - 1e-9))
        h_base[idx] = -math.log(max(1.0 - p_nat, 1e-12))
        k_arr[idx] = rec["k_pos"]
        n_arr[idx] = rec["n_tot"]
    return k_arr, n_arr, h_base


def _assay_endpoint_reopt_worker(
    args: Tuple[int, float, float, float, str, float, float, Dict[str, float]]
) -> Dict[str, object]:
    rank_id, dr_yr, eta_b, psi_b, eval_mode, d_eu, d_dom, ci_meta = args
    _ensure_globals()
    base_row = _get_u02_row(dr_yr, eta_b, psi_b)
    warm = u02.pack_5d(
        float(base_row["beta0"]), float(base_row["pre_scale"]),
        float(base_row["r20"]), float(base_row["r21"]), float(base_row["r23"]),
    )
    offsets = {"Virion_Serion": 0.0, "Euroimmun": float(d_eu), "Domestic_WHO_IU": float(d_dom)}
    res = _optimize_5d_flex_core(
        dr_yr=dr_yr, eta_b=eta_b, psi_boost=psi_b,
        assay_family_log_offsets=offsets, warm_th5=warm,
        maxiter_dt2=80, maxiter_dt1=40,
    )
    return {
        "rank_id": rank_id,
        "dr_yr": dr_yr,
        "eta_b": eta_b,
        "psi_boost": psi_b,
        "eval_mode": eval_mode,
        "delta_euro": float(d_eu),
        "delta_dom": float(d_dom),
        "mult_euro": math.exp(float(d_eu)),
        "mult_dom": math.exp(float(d_dom)),
        **ci_meta,
        "R0": res["R0"],
        "ll_joint": res["ll_joint"],
        "ll_nb2": res["ll_nb2"],
        "ll_bb": res["ll_bb"],
        "m_bb": res["m_bb"],
        "rho24_pct": res["rho24_pct"],
        "inf_2024_millions": res["inf_2024_millions"],
        "hysteresis_D_2021": res["hysteresis_D_2021"],
        "hysteresis_D_2024": res["hysteresis_D_2024"],
        "hysteresis_D_2025": res["hysteresis_D_2025"],
        "ppv_5_9y_2021_pct": res["ppv_5_9y_2021_pct"],
        "ppv_5_9y_2024_pct": res["ppv_5_9y_2024_pct"],
        "ppv_18_39y_2021_pct": res["ppv_18_39y_2021_pct"],
        "ppv_18_39y_2024_pct": res["ppv_18_39y_2024_pct"],
        "ppv_18_39y_fold_swing": res["ppv_18_39y_fold_swing"],
        "collapse_2025_pct": res["collapse_2025_pct"],
    }


def run_analysis_5_assay_offsets(n_workers: int) -> Tuple[pd.DataFrame, Dict[str, object]]:
    t0 = time.time()
    _ensure_globals()
    k_dict = _G_KERNELS[KERNEL_NAME]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]
    is_eu = np.array([str(r["assay_family"]) == "Euroimmun" for r in sero_recs], dtype=bool)
    is_dom = np.array([str(r["assay_family"]) == "Domestic_WHO_IU" for r in sero_recs], dtype=bool)

    rank_specs = [
        (1, 80.0, 0.95, 1.00),
        (2, 50.0, 0.95, 0.70),
        (8, 50.0, 0.70, 0.70),
    ]
    print(f"[A5] Computing exact 1D profile-likelihood 95% CIs, Hessian Wald SEs & endpoint sensitivity for Ranks 1, 2, 8...", flush=True)

    fixed_rows = []
    reopt_tasks = []
    json_by_rank = {}

    for rnk, dr_yr, eta_b, psi_b in rank_specs:
        row = _get_u02_row(dr_yr, eta_b, psi_b)
        sim = core.run_sveiars_model(
            float(row["beta0"]), float(row["pre_scale"]),
            float(row["r20"]), float(row["r21"]), float(row["r23"]),
            _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0,
        )
        k_arr, n_arr, h_base = _compute_h_nat_base(sim, psi_b, k_dict, sero_recs, cohort_grid)

        def _ll_bb_3(d_eu: float, d_dom: float, ln_m: float) -> float:
            mult = np.ones_like(h_base)
            mult[is_eu] = math.exp(d_eu)
            mult[is_dom] = math.exp(d_dom)
            p_arr = np.clip(1.0 - (1.0 - core.B0_DEFAULT) * np.exp(-h_base * mult), 1e-7, 1.0 - 1e-7)
            return core.betabinom_loglik(k_arr, n_arr, p_arr, math.exp(ln_m))

        def _prof_ll_2(d_eu: float, d_dom: float) -> Tuple[float, float]:
            mult = np.ones_like(h_base)
            mult[is_eu] = math.exp(d_eu)
            mult[is_dom] = math.exp(d_dom)
            p_arr = np.clip(1.0 - (1.0 - core.B0_DEFAULT) * np.exp(-h_base * mult), 1e-7, 1.0 - 1e-7)
            ll_v, m_v, _ = core.fit_betabinom_dispersion_mle(k_arr, n_arr, p_arr)
            return float(ll_v), float(m_v)

        res3 = optimize.minimize(
            lambda z: -_ll_bb_3(float(z[0]), float(z[1]), float(z[2])),
            np.array([-0.15, -0.05, math.log(45.0)]),
            method="L-BFGS-B",
            bounds=[(-2.5, 2.5), (-2.5, 2.5), (math.log(2.0), math.log(1e5))],
            options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 300},
        )
        d_eu_hat, d_dom_hat, lnm_hat = [float(v) for v in res3.x]
        ll_mle = -float(res3.fun)
        ll_null, m_null = _prof_ll_2(0.0, 0.0)

        # Numerical 3x3 Hessian of -ll_bb_3 for exact marginal Wald SEs
        eps = np.array([1e-4, 1e-4, 1e-4])
        z_hat = np.array([d_eu_hat, d_dom_hat, lnm_hat])
        H = np.zeros((3, 3), dtype=np.float64)
        f0 = -ll_mle
        for i in range(3):
            ei = np.zeros(3)
            ei[i] = eps[i]
            fp = -_ll_bb_3(*(z_hat + ei))
            fm = -_ll_bb_3(*(z_hat - ei))
            H[i, i] = (fp - 2.0 * f0 + fm) / (eps[i] ** 2)
            for j in range(i + 1, 3):
                ej = np.zeros(3)
                ej[j] = eps[j]
                fpp = -_ll_bb_3(*(z_hat + ei + ej))
                fpm = -_ll_bb_3(*(z_hat + ei - ej))
                fmp = -_ll_bb_3(*(z_hat - ei + ej))
                fmm = -_ll_bb_3(*(z_hat - ei - ej))
                H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * eps[i] * eps[j])
        cov = np.linalg.inv(H)
        se_eu = math.sqrt(float(cov[0, 0]))
        se_dom = math.sqrt(float(cov[1, 1]))
        corr_eu_dom = float(cov[0, 1] / (se_eu * se_dom))

        def _prof_euro(d_eu_val: float) -> Tuple[float, float]:
            r_in = optimize.minimize(
                lambda u: -_ll_bb_3(d_eu_val, float(u[0]), float(u[1])),
                np.array([d_dom_hat, lnm_hat]),
                method="L-BFGS-B",
                bounds=[(-2.5, 2.5), (math.log(2.0), math.log(1e5))],
                options={"ftol": 1e-12, "gtol": 1e-8},
            )
            return -float(r_in.fun), float(r_in.x[0])

        def _prof_dom(d_dom_val: float) -> Tuple[float, float]:
            r_in = optimize.minimize(
                lambda u: -_ll_bb_3(float(u[0]), d_dom_val, float(u[1])),
                np.array([d_eu_hat, lnm_hat]),
                method="L-BFGS-B",
                bounds=[(-2.5, 2.5), (math.log(2.0), math.log(1e5))],
                options={"ftol": 1e-12, "gtol": 1e-8},
            )
            return -float(r_in.fun), float(r_in.x[0])

        def _find_profile_ci(prof_fn, hat_val: float, se_val: float) -> Tuple[float, float, float, float]:
            def g(v: float) -> float:
                return prof_fn(v)[0] - ll_mle + CHI2_1DF_95_HALF

            lo_br = hat_val - max(3.5 * se_val, 0.30)
            while g(lo_br) > 0.0 and lo_br > -2.4:
                lo_br -= 0.25
            hi_br = hat_val + max(3.5 * se_val, 0.30)
            while g(hi_br) > 0.0 and hi_br < 2.4:
                hi_br += 0.25
            lo_ci = float(optimize.brentq(g, lo_br, hat_val, xtol=1e-5))
            hi_ci = float(optimize.brentq(g, hat_val, hi_br, xtol=1e-5))
            other_at_lo = prof_fn(lo_ci)[1]
            other_at_hi = prof_fn(hi_ci)[1]
            return lo_ci, hi_ci, other_at_lo, other_at_hi

        eu_lo, eu_hi, dom_at_eulo, dom_at_euhi = _find_profile_ci(_prof_euro, d_eu_hat, se_eu)
        dom_lo, dom_hi, eu_at_domlo, eu_at_domhi = _find_profile_ci(_prof_dom, d_dom_hat, se_dom)
        lrt_2df = max(0.0, 2.0 * (ll_mle - ll_null))
        p_lrt_2df = float(stats.chi2.sf(lrt_2df, df=2))
        lrt_1df_eu = max(0.0, 2.0 * (ll_mle - _prof_euro(0.0)[0]))
        lrt_1df_dom = max(0.0, 2.0 * (ll_mle - _prof_dom(0.0)[0]))

        ci_meta = {
            "delta_euro_mle": d_eu_hat,
            "wald_se_euro": se_eu,
            "prof_ci95_lo_euro": eu_lo,
            "prof_ci95_hi_euro": eu_hi,
            "mult_hr_mle_euro": math.exp(d_eu_hat),
            "mult_hr_ci95_lo_euro": math.exp(eu_lo),
            "mult_hr_ci95_hi_euro": math.exp(eu_hi),
            "delta_dom_mle": d_dom_hat,
            "wald_se_dom": se_dom,
            "prof_ci95_lo_dom": dom_lo,
            "prof_ci95_hi_dom": dom_hi,
            "mult_hr_mle_dom": math.exp(d_dom_hat),
            "mult_hr_ci95_lo_dom": math.exp(dom_lo),
            "mult_hr_ci95_hi_dom": math.exp(dom_hi),
            "corr_delta_euro_dom": corr_eu_dom,
            "lrt_2df_fixed5d": lrt_2df,
            "p_lrt_2df_fixed5d": p_lrt_2df,
            "lrt_1df_euro_fixed5d": lrt_1df_eu,
            "p_lrt_1df_euro_fixed5d": float(stats.chi2.sf(lrt_1df_eu, df=1)),
            "lrt_1df_dom_fixed5d": lrt_1df_dom,
            "p_lrt_1df_dom_fixed5d": float(stats.chi2.sf(lrt_1df_dom, df=1)),
        }

        ll_nb_base = float(row["ll_nb2_profiled"])
        rho24_base = float(row["rho24_pct"])
        r0_base = float(row["R0"])

        def _append_fixed_row(mode: str, d_eu_u: float, d_dom_u: float, k_scale: float) -> None:
            ll_bb_u, m_bb_u = _prof_ll_2(d_eu_u, d_dom_u)
            dyn_u = compute_hysteresis_and_ppv(sim, psi_b, k_dict, _G_TARGETS, k100_hazard_mult=k_scale)
            fixed_rows.append({
                "rank_id": rnk,
                "dr_yr": dr_yr,
                "eta_b": eta_b,
                "psi_boost": psi_b,
                "eval_mode": mode,
                "delta_euro": float(d_eu_u),
                "delta_dom": float(d_dom_u),
                "mult_euro": math.exp(float(d_eu_u)),
                "mult_dom": math.exp(float(d_dom_u)),
                **ci_meta,
                "R0": r0_base,
                "ll_joint": ll_nb_base + ll_bb_u,
                "ll_nb2": ll_nb_base,
                "ll_bb": ll_bb_u,
                "m_bb": m_bb_u,
                "rho24_pct": rho24_base,
                "inf_2024_millions": dyn_u["inf_2024_millions"],
                "hysteresis_D_2021": dyn_u["hysteresis_D_2021"],
                "hysteresis_D_2024": dyn_u["hysteresis_D_2024"],
                "hysteresis_D_2025": dyn_u["hysteresis_D_2025"],
                "ppv_5_9y_2021_pct": dyn_u["ppv_5_9y_2021_pct"],
                "ppv_5_9y_2024_pct": dyn_u["ppv_5_9y_2024_pct"],
                "ppv_18_39y_2021_pct": dyn_u["ppv_18_39y_2021_pct"],
                "ppv_18_39y_2024_pct": dyn_u["ppv_18_39y_2024_pct"],
                "ppv_18_39y_fold_swing": dyn_u["ppv_18_39y_fold_swing"],
                "collapse_2025_pct": dyn_u["collapse_2025_pct"],
            })

        _append_fixed_row("baseline_no_offset", 0.0, 0.0, 1.0)
        _append_fixed_row("profiled_mle_fixed5d", d_eu_hat, d_dom_hat, 1.0)
        _append_fixed_row("direct_shift_euro_lo", eu_lo, dom_at_eulo, math.exp(eu_lo))
        _append_fixed_row("direct_shift_euro_hi", eu_hi, dom_at_euhi, math.exp(eu_hi))
        _append_fixed_row("direct_shift_dom_lo", eu_at_domlo, dom_lo, math.exp(dom_lo))
        _append_fixed_row("direct_shift_dom_hi", eu_at_domhi, dom_hi, math.exp(dom_hi))

        reopt_tasks.append((rnk, dr_yr, eta_b, psi_b, "reopt_5d_euro_lo", eu_lo, dom_at_eulo, ci_meta))
        reopt_tasks.append((rnk, dr_yr, eta_b, psi_b, "reopt_5d_euro_hi", eu_hi, dom_at_euhi, ci_meta))
        reopt_tasks.append((rnk, dr_yr, eta_b, psi_b, "reopt_5d_dom_lo", eu_at_domlo, dom_lo, ci_meta))
        reopt_tasks.append((rnk, dr_yr, eta_b, psi_b, "reopt_5d_dom_hi", eu_at_domhi, dom_hi, ci_meta))

        json_by_rank[f"rank_{rnk}"] = {
            "dr_yr": dr_yr, "eta_b": eta_b, "psi_boost": psi_b,
            "delta_Euro": {
                "mle": round(d_eu_hat, 4), "wald_se": round(se_eu, 4),
                "wald_ci95": [round(d_eu_hat - 1.959964 * se_eu, 4), round(d_eu_hat + 1.959964 * se_eu, 4)],
                "prof_ci95": [round(eu_lo, 4), round(eu_hi, 4)],
                "hr_mle": round(math.exp(d_eu_hat), 3),
                "hr_prof_ci95": [round(math.exp(eu_lo), 3), round(math.exp(eu_hi), 3)],
                "max_abs_log_equiv_bound": round(max(abs(eu_lo), abs(eu_hi)), 4),
                "lrt_1df": round(lrt_1df_eu, 4), "p_lrt_1df": float(stats.chi2.sf(lrt_1df_eu, df=1)),
            },
            "delta_Dom": {
                "mle": round(d_dom_hat, 4), "wald_se": round(se_dom, 4),
                "wald_ci95": [round(d_dom_hat - 1.959964 * se_dom, 4), round(d_dom_hat + 1.959964 * se_dom, 4)],
                "prof_ci95": [round(dom_lo, 4), round(dom_hi, 4)],
                "hr_mle": round(math.exp(d_dom_hat), 3),
                "hr_prof_ci95": [round(math.exp(dom_lo), 3), round(math.exp(dom_hi), 3)],
                "max_abs_log_equiv_bound": round(max(abs(dom_lo), abs(dom_hi)), 4),
                "lrt_1df": round(lrt_1df_dom, 4), "p_lrt_1df": float(stats.chi2.sf(lrt_1df_dom, df=1)),
            },
            "lrt_2df": round(lrt_2df, 4),
            "p_lrt_2df": p_lrt_2df,
        }

    print(f"[A5] Running 5D re-optimization at {len(reopt_tasks)} CI endpoints on {min(n_workers, len(reopt_tasks))} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=min(n_workers, len(reopt_tasks))) as ex:
        reopt_rows = list(ex.map(_assay_endpoint_reopt_worker, reopt_tasks))

    df_out = pd.DataFrame(fixed_rows + reopt_rows).sort_values(["rank_id", "eval_mode"]).reset_index(drop=True)
    df_out.to_csv(core.NC_OUT_DIR / "u07a_assay_offset_profile_ci.csv", index=False)

    for rnk in (1, 2, 8):
        sub_r = df_out[(df_out["rank_id"] == rnk) & (df_out["eval_mode"].str.startswith("reopt_5d_"))]
        sub_d = df_out[(df_out["rank_id"] == rnk) & (df_out["eval_mode"].str.startswith("direct_shift_"))]
        json_by_rank[f"rank_{rnk}"]["reopt_5d_endpoint_ranges"] = {
            "R0_range": [round(float(sub_r["R0"].min()), 2), round(float(sub_r["R0"].max()), 2)],
            "inf_2024_millions_range": [round(float(sub_r["inf_2024_millions"].min()), 2), round(float(sub_r["inf_2024_millions"].max()), 2)],
            "D_2021_range": [round(float(sub_r["hysteresis_D_2021"].min()), 3), round(float(sub_r["hysteresis_D_2021"].max()), 3)],
            "D_2024_range": [round(float(sub_r["hysteresis_D_2024"].min()), 3), round(float(sub_r["hysteresis_D_2024"].max()), 3)],
            "D_2025_range": [round(float(sub_r["hysteresis_D_2025"].min()), 3), round(float(sub_r["hysteresis_D_2025"].max()), 3)],
            "ppv_18_39y_fold_swing_range": [round(float(sub_r["ppv_18_39y_fold_swing"].min()), 2), round(float(sub_r["ppv_18_39y_fold_swing"].max()), 2)],
            "collapse_2025_pct_range": [round(float(sub_r["collapse_2025_pct"].min()), 2), round(float(sub_r["collapse_2025_pct"].max()), 2)],
        }
        json_by_rank[f"rank_{rnk}"]["direct_platform_shift_endpoint_ranges"] = {
            "D_2021_range": [round(float(sub_d["hysteresis_D_2021"].min()), 3), round(float(sub_d["hysteresis_D_2021"].max()), 3)],
            "D_2024_range": [round(float(sub_d["hysteresis_D_2024"].min()), 3), round(float(sub_d["hysteresis_D_2024"].max()), 3)],
            "D_2025_range": [round(float(sub_d["hysteresis_D_2025"].min()), 3), round(float(sub_d["hysteresis_D_2025"].max()), 3)],
            "ppv_18_39y_fold_swing_range": [round(float(sub_d["ppv_18_39y_fold_swing"].min()), 2), round(float(sub_d["ppv_18_39y_fold_swing"].max()), 2)],
        }

    summary = {"runtime_sec": round(time.time() - t0, 2), "by_rank": json_by_rank}
    print(f"[A5] Completed in {summary['runtime_sec']}s.", flush=True)
    return df_out, summary


# =============================================================================
# Analysis 6: Within-Cutoff Calibration Audit & Free-Tail Kernel Sensitivity
# =============================================================================
def _calibration_metrics(
    obs_pct: np.ndarray,
    pred_pct: np.ndarray,
    n_tot: np.ndarray,
) -> Dict[str, float]:
    n = len(obs_pct)
    err = pred_pct - obs_pct
    if n >= 3 and np.std(obs_pct) > 1e-12 and np.std(pred_pct) > 1e-12:
        pr = stats.pearsonr(obs_pct, pred_pct)
        sr = stats.spearmanr(obs_pct, pred_pct)
        r_p, p_p = float(pr.statistic), float(pr.pvalue)
        r_s, p_s = float(sr.statistic), float(sr.pvalue)
    else:
        r_p, p_p, r_s, p_s = 0.0, 1.0, 0.0, 1.0
    return {
        "n_units": int(n),
        "n_subjects": int(round(float(np.sum(n_tot)))),
        "pearson_r": r_p,
        "pearson_p": p_p,
        "spearman_rho": r_s,
        "spearman_p": p_s,
        "mae_pct": float(np.mean(np.abs(err))),
        "rmse_pct": float(np.sqrt(np.mean(err ** 2))),
        "mean_obs_pct": float(np.mean(obs_pct)),
        "mean_pred_pct": float(np.mean(pred_pct)),
        "bias_pct": float(np.mean(err)),
        "weighted_obs_pct": float(np.average(obs_pct, weights=n_tot)),
        "weighted_pred_pct": float(np.average(pred_pct, weights=n_tot)),
        "frac_overpredicted": float(np.mean(pred_pct > obs_pct)),
    }


def _audit_df_by_cutoff(
    df_sero: pd.DataFrame,
    pred_col: str,
    model_tag: str,
) -> List[Dict[str, object]]:
    out = []
    for cut_label, sub in [("all", df_sero)] + [(str(c), df_sero[df_sero["cutoff"] == c]) for c in (40, 80, 100)]:
        # Stratum-level
        m_st = _calibration_metrics(
            sub["obs_pct"].to_numpy(dtype=np.float64),
            sub[pred_col].to_numpy(dtype=np.float64),
            sub["n_tot"].to_numpy(dtype=np.float64),
        )
        out.append({
            "section": "within_cutoff_calibration",
            "model_tag": model_tag,
            "level": "stratum",
            "cutoff_iu_ml": cut_label,
            "n_studies": int(sub["study_id"].nunique()),
            **m_st,
        })
        # Study-level (subject-weighted pooled obs & pred within each study)
        st_rows = []
        for sid, g in sub.groupby("study_id"):
            nt = g["n_tot"].to_numpy(dtype=np.float64)
            st_rows.append({
                "study_id": sid,
                "n_tot": float(nt.sum()),
                "obs_pct": float(g["k_pos"].sum() / nt.sum() * 100.0),
                "pred_pct": float(np.average(g[pred_col].to_numpy(dtype=np.float64), weights=nt)),
            })
        st_df = pd.DataFrame(st_rows)
        m_su = _calibration_metrics(
            st_df["obs_pct"].to_numpy(dtype=np.float64),
            st_df["pred_pct"].to_numpy(dtype=np.float64),
            st_df["n_tot"].to_numpy(dtype=np.float64),
        )
        out.append({
            "section": "within_cutoff_calibration",
            "model_tag": model_tag,
            "level": "study",
            "cutoff_iu_ml": cut_label,
            "n_studies": int(len(st_df)),
            **m_su,
        })
    return out


def _profile_cutoff_deltas_for_sim(
    sim: Dict[str, np.ndarray],
    psi_boost: float,
    k_dict: Dict[int, np.ndarray],
    sero_recs: List[Dict[str, object]],
    cohort_grid: Dict[str, np.ndarray],
    free_100: bool,
) -> Dict[str, object]:
    """Exact inner L-BFGS-B MLE of per-cutoff log-hazard offsets (Delta_40, Delta_80, [Delta_100])
    and M_BB for a fixed ODE simulation."""
    k_arr, n_arr, h_base = _compute_h_nat_base(sim, psi_boost, k_dict, sero_recs, cohort_grid)
    cuts = np.array([int(r["cutoff"]) for r in sero_recs], dtype=np.int64)
    m40 = cuts == 40
    m80 = cuts == 80
    m100 = cuts == 100

    def _p_from_d(d40: float, d80: float, d100: float) -> np.ndarray:
        mult = np.ones_like(h_base)
        mult[m40] = math.exp(d40)
        mult[m80] = math.exp(d80)
        mult[m100] = math.exp(d100)
        return np.clip(1.0 - (1.0 - core.B0_DEFAULT) * np.exp(-h_base * mult), 1e-7, 1.0 - 1e-7)

    if free_100:
        def neg_ll(z: np.ndarray) -> float:
            p = _p_from_d(float(z[0]), float(z[1]), float(z[2]))
            return -core.betabinom_loglik(k_arr, n_arr, p, math.exp(float(z[3])))

        res = optimize.minimize(
            neg_ll, np.array([0.30, 0.0, -0.40, math.log(55.0)]),
            method="L-BFGS-B",
            bounds=[(-1.5, 1.5), (-1.5, 1.5), (-1.5, 1.5), (math.log(2.0), math.log(1e5))],
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 200},
        )
        d40, d80, d100, lnm = [float(v) for v in res.x]
    else:
        def neg_ll(z: np.ndarray) -> float:
            p = _p_from_d(float(z[0]), float(z[1]), 0.0)
            return -core.betabinom_loglik(k_arr, n_arr, p, math.exp(float(z[2])))

        res = optimize.minimize(
            neg_ll, np.array([0.30, 0.0, math.log(50.0)]),
            method="L-BFGS-B",
            bounds=[(-1.5, 1.5), (-1.5, 1.5), (math.log(2.0), math.log(1e5))],
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 200},
        )
        d40, d80, lnm = [float(v) for v in res.x]
        d100 = 0.0

    p_hat = _p_from_d(d40, d80, d100)
    ll_bb = core.betabinom_loglik(k_arr, n_arr, p_hat, math.exp(lnm))
    return {
        "Delta_40": d40,
        "Delta_80": d80,
        "Delta_100": d100,
        "scale_40": math.exp(d40),
        "scale_80": math.exp(d80),
        "scale_100": math.exp(d100),
        "rel_c40_over_c100": math.exp(d40 - d100),
        "rel_c80_over_c100": math.exp(d80 - d100),
        "ll_bb": float(ll_bb),
        "m_bb": math.exp(lnm),
        "p_arr": p_hat,
    }


def _free_tail_worker(args: Tuple[int, float, float, float, str, bool]) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    rank_id, dr_yr, eta_b, psi_b, variant_name, free_100 = args
    _ensure_globals()
    k_dict = _G_KERNELS[KERNEL_NAME]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]
    base_row = _get_u02_row(dr_yr, eta_b, psi_b)
    warm = u02.pack_5d(
        float(base_row["beta0"]), float(base_row["pre_scale"]),
        float(base_row["r20"]), float(base_row["r21"]), float(base_row["r23"]),
    )

    def _neg_ll(th: np.ndarray, dt_days: float) -> float:
        b, pre_s, r20, r21, r23 = u02.unpack_5d(th)
        sim = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=dt_days)
        sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        ms = _G_MS2 if dt_days > 1.5 else _G_MS1
        nb = core.fit_nb2_monotone_rho_mle(sym_d, ms, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
        prof = _profile_cutoff_deltas_for_sim(sim, psi_b, k_dict, sero_recs, cohort_grid, free_100=free_100)
        return -float(nb["ll_nb2"] + prof["ll_bb"])

    seeds = list(u02._build_seed_bank()) + [warm]
    scored = sorted([(_neg_ll(x0, 2.0), x0) for x0 in seeds], key=lambda z: z[0])
    best_x = scored[0][1].copy()
    best_v = scored[0][0]
    for idx_c in range(2):
        x0 = scored[idx_c][1].copy()
        sx = np.tile(x0, (6, 1))
        for j, stp in enumerate([0.07, 0.35, 0.35, 0.40, 0.40]):
            sx[j + 1, j] += stp
        res = optimize.minimize(
            _neg_ll, x0, args=(2.0,), method="Nelder-Mead",
            options={"initial_simplex": sx, "maxiter": 95 if idx_c == 0 else 55, "xatol": 2.0e-3, "fatol": 2.0e-2},
        )
        if res.fun < best_v:
            best_v = float(res.fun)
            best_x = res.x.copy()

    # Exact dt=1.0 polish
    fine_sx = np.tile(best_x, (6, 1))
    for j, stp in enumerate([0.025, 0.12, 0.12, 0.15, 0.15]):
        fine_sx[j + 1, j] += stp
    res1 = optimize.minimize(
        _neg_ll, best_x, args=(1.0,), method="Nelder-Mead",
        options={"initial_simplex": fine_sx, "maxiter": 50, "xatol": 1.2e-3, "fatol": 1.2e-2},
    )
    b, pre_s, r20, r21, r23 = u02.unpack_5d(res1.x)
    sim1 = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=dr_yr, eta_b=eta_b, dt_days=1.0)
    sym_d = (sim1["sym_rate"] * sim1["pop"]).sum(axis=1)
    nb1 = core.fit_nb2_monotone_rho_mle(sym_d, _G_MS1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
    prof1 = _profile_cutoff_deltas_for_sim(sim1, psi_b, k_dict, sero_recs, cohort_grid, free_100=free_100)
    dyn = compute_hysteresis_and_ppv(sim1, psi_b, k_dict, _G_TARGETS, k100_hazard_mult=prof1["scale_100"])

    # Compute within-cutoff calibration metrics AFTER free-tail adjustment
    fit_df = pd.DataFrame([
        {
            "obs_id": r["obs_id"],
            "study_id": r["study_id"],
            "cutoff": int(r["cutoff"]),
            "k_pos": float(r["k_pos"]),
            "n_tot": float(r["n_tot"]),
            "obs_pct": float(r["obs_pct"]),
            "pred_pct": float(prof1["p_arr"][i] * 100.0),
        }
        for i, r in enumerate(sero_recs)
    ])
    cal_rows = _audit_df_by_cutoff(fit_df, "pred_pct", f"Rank{rank_id}_{variant_name}")

    ll_joint = float(nb1["ll_nb2"] + prof1["ll_bb"])
    delta_ll_joint = ll_joint - float(base_row["ll_joint_profiled"])
    delta_ll_bb = prof1["ll_bb"] - float(base_row["ll_bb_profiled"])
    df_lrt = 3 if free_100 else 2
    lrt_stat = max(0.0, 2.0 * delta_ll_joint)

    model_row = {
        "model_tag": f"Rank{rank_id}_{variant_name}",
        "rank_id": rank_id,
        "dr_yr": dr_yr,
        "eta_b": eta_b,
        "psi_boost": psi_b,
        "variant": variant_name,
        "free_100_scale": free_100,
        "Delta_40": prof1["Delta_40"],
        "Delta_80": prof1["Delta_80"],
        "Delta_100": prof1["Delta_100"],
        "scale_40": prof1["scale_40"],
        "scale_80": prof1["scale_80"],
        "scale_100": prof1["scale_100"],
        "rel_c40_over_c100": prof1["rel_c40_over_c100"],
        "rel_c80_over_c100": prof1["rel_c80_over_c100"],
        "beta0": float(b),
        "R0": float(b * _G_DEMO["r0_per_beta"]),
        "ll_joint": ll_joint,
        "ll_nb2": float(nb1["ll_nb2"]),
        "ll_bb": prof1["ll_bb"],
        "delta_ll_joint_vs_base": delta_ll_joint,
        "delta_ll_bb_vs_base": delta_ll_bb,
        "lrt_df": df_lrt,
        "lrt_stat": lrt_stat,
        "lrt_pval": float(stats.chi2.sf(lrt_stat, df=df_lrt)),
        "kappa_nb": float(nb1["kappa_nb"]),
        "m_bb": prof1["m_bb"],
        "rho24_pct": float(math.exp(sum(nb1["rho_coefs"])) * 100.0),
        "inf_2024_millions": dyn["inf_2024_millions"],
        "hysteresis_D_2021": dyn["hysteresis_D_2021"],
        "hysteresis_D_2024": dyn["hysteresis_D_2024"],
        "hysteresis_D_2025": dyn["hysteresis_D_2025"],
        "ppv_5_9y_2021_pct": dyn["ppv_5_9y_2021_pct"],
        "ppv_5_9y_2024_pct": dyn["ppv_5_9y_2024_pct"],
        "ppv_18_39y_2021_pct": dyn["ppv_18_39y_2021_pct"],
        "ppv_18_39y_2024_pct": dyn["ppv_18_39y_2024_pct"],
        "ppv_18_39y_fold_swing": dyn["ppv_18_39y_fold_swing"],
        "collapse_2025_over_2024": dyn["collapse_2025_over_2024"],
        "collapse_2025_pct": dyn["collapse_2025_pct"],
    }
    return model_row, cal_rows


def run_analysis_6_calibration_and_free_tail(n_workers: int) -> Tuple[pd.DataFrame, Dict[str, object]]:
    t0 = time.time()
    _ensure_globals()
    k_dict = _G_KERNELS[KERNEL_NAME]
    cohort_grid = _G_TARGETS["cohort_grid"]
    sero_recs = _G_TARGETS["sero_records"]

    print("[A6] Auditing within-cutoff calibration (Rank 8 exported CSV & Rank 1 MLE) + running free-tail kernel sensitivity...", flush=True)

    # 1. Exact audit of existing u02_r1_betabinom_serology_fit.csv (Rank 8: D_R=50, eta=0.70, psi=0.70)
    r8_csv = pd.read_csv(core.NC_OUT_DIR / "u02_r1_betabinom_serology_fit.csv")
    cal_r8_base = _audit_df_by_cutoff(r8_csv, "pred_bb_national_pct", "Rank8_baseline_u02_r1_csv")

    # 2. Exact audit of Rank 1 MLE (D_R=80, eta=0.95, psi=1.00)
    r1_row = _get_u02_row(80.0, 0.95, 1.00)
    sim_r1 = core.run_sveiars_model(
        float(r1_row["beta0"]), float(r1_row["pre_scale"]),
        float(r1_row["r20"]), float(r1_row["r21"]), float(r1_row["r23"]),
        _G_DEMO, dr_yr=80.0, eta_b=0.95, dt_days=1.0,
    )
    _, _, p_r1, _ = core.evaluate_serology_predictions(sim_r1, 1.00, k_dict, sero_recs, cohort_grid)
    r1_fit_df = r8_csv.copy()
    r1_fit_df["pred_rank1_pct"] = p_r1 * 100.0
    cal_r1_base = _audit_df_by_cutoff(r1_fit_df, "pred_rank1_pct", "Rank1_baseline_fixed_kernel")

    # 3. Build baseline model metadata rows (exact same schema as _free_tail_worker model_row)
    base_model_by_tag: Dict[str, Dict[str, object]] = {}
    for mtag, rnk, dr, et, ps in (
        ("Rank1_baseline_fixed_kernel", 1, 80.0, 0.95, 1.00),
        ("Rank8_baseline_u02_r1_csv", 8, 50.0, 0.70, 0.70),
    ):
        rr = _get_u02_row(dr, et, ps)
        base_model_by_tag[mtag] = {
            "model_tag": mtag,
            "rank_id": rnk,
            "dr_yr": dr,
            "eta_b": et,
            "psi_boost": ps,
            "variant": "baseline_fixed_kernel",
            "free_100_scale": False,
            "Delta_40": 0.0, "Delta_80": 0.0, "Delta_100": 0.0,
            "scale_40": 1.0, "scale_80": 1.0, "scale_100": 1.0,
            "rel_c40_over_c100": 1.0, "rel_c80_over_c100": 1.0,
            "beta0": float(rr["beta0"]),
            "R0": float(rr["R0"]),
            "ll_joint": float(rr["ll_joint_profiled"]),
            "ll_nb2": float(rr["ll_nb2_profiled"]),
            "ll_bb": float(rr["ll_bb_profiled"]),
            "delta_ll_joint_vs_base": 0.0,
            "delta_ll_bb_vs_base": 0.0,
            "lrt_df": 0, "lrt_stat": 0.0, "lrt_pval": 1.0,
            "kappa_nb": float(rr["kappa_nb"]),
            "m_bb": float(rr["m_bb"]),
            "rho24_pct": float(rr["rho24_pct"]),
            "inf_2024_millions": float(rr["inf_2024_10k"]) / 100.0,
            "hysteresis_D_2021": float(rr["hysteresis_D_2021_trough"]),
            "hysteresis_D_2024": float(rr["hysteresis_D_2024_peak"]),
            "hysteresis_D_2025": float(rr["hysteresis_D_2025_hangover"]),
            "ppv_5_9y_2021_pct": float(rr["ppv_5_9y_2021_pct"]),
            "ppv_5_9y_2024_pct": float(rr["ppv_5_9y_2024_pct"]),
            "ppv_18_39y_2021_pct": float(rr["ppv_18_39y_2021_pct"]),
            "ppv_18_39y_2024_pct": float(rr["ppv_18_39y_2024_pct"]),
            "ppv_18_39y_fold_swing": float(rr["ppv_18_39y_peak_to_trough_fold"]),
            "collapse_2025_over_2024": float(rr["collapse_2025_over_2024"]),
            "collapse_2025_pct": (1.0 - float(rr["collapse_2025_over_2024"])) * 100.0,
        }

    # 4. Free per-cutoff kernel scale sensitivity (anchored-100 relative tails AND fully free 3-cutoff scales)
    ft_tasks = [
        (1, 80.0, 0.95, 1.00, "free_rel_tail_anchor100", False),
        (1, 80.0, 0.95, 1.00, "free_3cutoff_abs", True),
        (8, 50.0, 0.70, 0.70, "free_rel_tail_anchor100", False),
        (8, 50.0, 0.70, 0.70, "free_3cutoff_abs", True),
    ]
    with ProcessPoolExecutor(max_workers=min(n_workers, len(ft_tasks))) as ex:
        ft_results = list(ex.map(_free_tail_worker, ft_tasks))

    model_rows = [base_model_by_tag["Rank1_baseline_fixed_kernel"], base_model_by_tag["Rank8_baseline_u02_r1_csv"]]
    all_cal_rows = cal_r1_base + cal_r8_base
    model_by_tag = dict(base_model_by_tag)
    for m_row, c_rows in ft_results:
        model_rows.append(m_row)
        model_by_tag[str(m_row["model_tag"])] = m_row
        all_cal_rows.extend(c_rows)

    # Merge model-level free-tail & macro columns onto every calibration row -> 100% tidy, ZERO NaNs!
    unified_rows = []
    for c_row in all_cal_rows:
        m_meta = model_by_tag[str(c_row["model_tag"])]
        merged = {k: v for k, v in c_row.items() if k != "section"}
        for k, v in m_meta.items():
            if k not in merged:
                merged[k] = v
        unified_rows.append(merged)

    df_out = pd.DataFrame(unified_rows)
    df_out.to_csv(core.NC_OUT_DIR / "u07a_within_cutoff_and_free_tail.csv", index=False)

    summary = {
        "runtime_sec": round(time.time() - t0, 2),
        "baseline_calibration_u02_r1_csv_Rank8": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "section"}
            for r in cal_r8_base
        ],
        "baseline_calibration_Rank1_MLE": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "section"}
            for r in cal_r1_base
        ],
        "free_tail_models": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            for r in model_rows
        ],
        "post_free_tail_stratum_calibration": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "section"}
            for _, c_rows in ft_results for r in c_rows if r["level"] == "stratum"
        ],
    }
    print(f"[A6] Completed in {summary['runtime_sec']}s.", flush=True)
    return df_out, summary


# =============================================================================
# Startup Verification & Main Entrypoint
# =============================================================================
def _verify_local_kernels() -> None:
    """Warm-compile Numba kernels BEFORE fork and assert < 1e-12 identity with nc_model_core."""
    _ensure_globals()
    r1 = _get_u02_row(80.0, 0.95, 1.00)
    b, pre_s, r20, r21, r23 = float(r1["beta0"]), float(r1["pre_scale"]), float(r1["r20"]), float(r1["r21"]), float(r1["r23"])

    sim_core = core.run_sveiars_model(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=80.0, eta_b=0.95, dt_days=1.0)
    sim_flex = run_sveiars_flex(b, pre_s, r20, r21, r23, _G_DEMO, dr_yr=80.0, f_R=0.50, eta_b=0.95, dt_days=1.0)
    for k in ("inf_rate", "boost_rate", "sym_rate", "pop"):
        err = float(np.max(np.abs(sim_core[k] - sim_flex[k])))
        assert err < 1e-12, f"Flex ODE mismatch on {k}: {err}"

    # Verify fast hazard-linear psi_boost evaluator matches core.evaluate_serology_predictions identically
    k_dict = _G_KERNELS[KERNEL_NAME]
    pre = precompute_sero_hazard_pairs(sim_core, k_dict, _G_TARGETS["sero_records"], _G_TARGETS["cohort_grid"])
    for psi_t in (0.0, 0.70, 1.00, 1.20):
        _, _, p_ref, _ = core.evaluate_serology_predictions(
            sim_core, psi_t, k_dict, _G_TARGETS["sero_records"], _G_TARGETS["cohort_grid"]
        )
        p_fast = eval_p_from_hazard_pairs(pre, psi_t)
        err_p = float(np.max(np.abs(p_ref - p_fast)))
        assert err_p < 1e-12, f"Fast hazard-pair mismatch at psi={psi_t}: {err_p}"

    # Verify exact reproduction of u02 Rank 1 joint log-likelihood
    sym_d = (sim_core["sym_rate"] * sim_core["pop"]).sum(axis=1)
    nb = core.fit_nb2_monotone_rho_mle(sym_d, _G_MS1, _G_TARGETS["mo_cases"], _G_TARGETS["mo_cal"])
    ka, na, pa, _ = core.evaluate_serology_predictions(
        sim_core, 1.00, k_dict, _G_TARGETS["sero_records"], _G_TARGETS["cohort_grid"]
    )
    ll_bb, _, _ = core.fit_betabinom_dispersion_mle(ka, na, pa)
    ll_chk = float(nb["ll_nb2"] + ll_bb)
    diff_u02 = abs(ll_chk - float(r1["ll_joint_profiled"]))
    assert diff_u02 < 1e-4, f"Rank 1 u02 reproduction mismatch: {ll_chk} vs {r1['ll_joint_profiled']}"
    print(
        f"[Verify] Local flex ODE & fast psi evaluator match nc_model_core (<1e-12); "
        f"Rank 1 ll_joint={ll_chk:.4f} (u02={float(r1['ll_joint_profiled']):.4f}, diff={diff_u02:.2e}).",
        flush=True,
    )


def _check_clean_df(name: str, df: pd.DataFrame, allow_nan_cols: Optional[set] = None) -> Dict[str, object]:
    allow = allow_nan_cols or set()
    num_cols = df.select_dtypes(include=[np.number]).columns
    bad = {}
    for c in num_cols:
        arr = df[c].to_numpy(dtype=np.float64)
        n_inf = int(np.sum(np.isinf(arr)))
        n_nan = int(np.sum(np.isnan(arr)))
        if n_inf > 0 or (n_nan > 0 and c not in allow):
            bad[c] = {"nan": n_nan, "inf": n_inf}
    return {"table": name, "rows": int(len(df)), "cols": int(len(df.columns)), "unexpected_nan_inf": bad}


def main() -> None:
    parser = argparse.ArgumentParser(description="Workstream 1: Identifiability, Sensitivity & Calibration Audit (u07a)")
    parser.add_argument("--workers", type=int, default=20, help="Parallel worker processes (default: 20)")
    args = parser.parse_args()
    n_workers = max(1, min(int(args.workers), 20))

    t_start = time.time()
    _verify_local_kernels()

    df1, s1 = run_analysis_1_continuous_profiles(n_workers)
    df2, s2 = run_analysis_2_rw_split(n_workers)
    df3, s3 = run_analysis_3_global_sensitivity(n_workers)
    df4, s4 = run_analysis_4_etab0_counterfactual(n_workers)
    df5, s5 = run_analysis_5_assay_offsets(n_workers)
    df6, s6 = run_analysis_6_calibration_and_free_tail(n_workers)

    # Audit EVERY single table strictly: zero NaNs and zero Infs across ALL columns!
    audits = [
        _check_clean_df("u07a_continuous_profiles.csv", df1),
        _check_clean_df("u07a_unequal_rw_split.csv", df2),
        _check_clean_df("u07a_global_fixed_param_sensitivity.csv", df3),
        _check_clean_df("u07a_etab0_age_reporting_counterfactual.csv", df4),
        _check_clean_df("u07a_assay_offset_profile_ci.csv", df5),
        _check_clean_df("u07a_within_cutoff_and_free_tail.csv", df6),
    ]
    for au in audits:
        assert len(au["unexpected_nan_inf"]) == 0, f"NaN/Inf detected in {au}"

    summary = {
        "module": "u07a_identifiability_sensitivity",
        "total_runtime_sec": round(time.time() - t_start, 2),
        "n_workers": n_workers,
        "outputs": {
            "continuous_profiles_csv": str(core.NC_OUT_DIR / "u07a_continuous_profiles.csv"),
            "unequal_rw_split_csv": str(core.NC_OUT_DIR / "u07a_unequal_rw_split.csv"),
            "global_fixed_param_sensitivity_csv": str(core.NC_OUT_DIR / "u07a_global_fixed_param_sensitivity.csv"),
            "etab0_age_reporting_counterfactual_csv": str(core.NC_OUT_DIR / "u07a_etab0_age_reporting_counterfactual.csv"),
            "assay_offset_profile_ci_csv": str(core.NC_OUT_DIR / "u07a_assay_offset_profile_ci.csv"),
            "within_cutoff_and_free_tail_csv": str(core.NC_OUT_DIR / "u07a_within_cutoff_and_free_tail.csv"),
        },
        "table_integrity_audits": audits,
        "analysis_1_continuous_profiles": s1,
        "analysis_2_unequal_rw_split": s2,
        "analysis_3_global_fixed_param_sensitivity": s3,
        "analysis_4_etab0_age_reporting_counterfactual": s4,
        "analysis_5_assay_offset_profile_ci": s5,
        "analysis_6_within_cutoff_and_free_tail": s6,
    }
    out_json = core.NC_OUT_DIR / "u07a_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[u07a] ALL 6 ANALYSES COMPLETED CLEANLY in {summary['total_runtime_sec']}s! Summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
