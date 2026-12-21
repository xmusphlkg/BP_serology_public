#!/usr/bin/env python3
"""
NC Upgrade Module 7d (`u07d_copurified_osse_reconciliation.py`):
Workstream 4 — Co-Purified vs Component-Purified 300-Trial Blinded OSSE,
Rank 1 Global MLE vs 9-Cell Ridge Reconciliation, & Booster Protection Mechanism Sensitivity.

Executes four self-contained, strictly reproducible analyses without modifying `u00`–`u06`:
  1. Full 300-Trial Blinded Zero-Oracle OSSE under China's Deployed Co-Purified 6-Year DTaP
     (A = 134.08, Day-28 GMC = 51.95 IU/mL; Tang et al., Nat. Commun. 2025, NCT05870631;
     omega_vax_100 = 0.0432 yr, omega_vax_40 = 0.1713 yr) across N in {500, 1000, 2000, 5000},
     all 6 core designs (D1, D2, D3, D4, D4b, D5) PLUS single-cutoff >=40 IU/mL cross-sectional
     (`D1_ge40_single_cutoff_40_xsec`), evaluated under BOTH:
       - Rank 1 Global MLE (`D_R=80, eta_b=0.95, psi=1.00`, row 1 of `u02_landmark_5d_generative_mle.csv`)
       - Ridge Rank 8 (`D_R=50, eta_b=0.70, psi=0.70`, row 0, direct comparison with Table 1 / u03).
     Outputs:
       - `results/nc_upgrades/u07d_copurified_osse_accuracy.csv`
       - `results/nc_upgrades/u07d_copurified_osse_power.csv`
  2. Full 300-Trial Blinded Zero-Oracle OSSE under Component-Purified 6-Year Booster
     (A = 334.37, Day-28 GMC = 129.55 IU/mL) at Rank 1 Global MLE (`D_R=80, eta_b=0.95, psi=1.00`)
     across N in {500, 1000, 2000, 5000} and all 7 designs (D1..D5 + D1_ge40), reconciling
     the `iloc[0]` (Ridge Rank 8) vs `iloc[1]` (Rank 1 Global MLE) pipeline comparison.
     Also verifies bit-for-bit reproduction of `u03` at (Ridge Rank 8, Component-Purified).
     Outputs:
       - `results/nc_upgrades/u07d_rank1_component_osse_accuracy.csv`
       - `results/nc_upgrades/u07d_rank1_component_osse_power.csv`
  3. Full 9-Cell 95% Confidence Ridge Schedule-Impact & Booster-Inversion Sweep across ALL
     9 supported ridge parameter sets (`rank_profiled` 1..9 in `u02_orthogonal_4d_grid_results.csv`,
     delta_ll >= -3.0), comparing S0 vs S1 (2m priming + 6y 5th dose at 92% uptake) through 2032,
     both co-purified and component-purified booster inversion, and unboosted (S0) 2025 5–17y
     >=100 & >=40 IU/mL seroprevalence (St. Petersburg Sep 2025 benchmark).
     Output:
       - `results/nc_upgrades/u07d_ridge9_schedule_and_inversion.csv`
  4. 6-Year Booster Protection Mechanism Sensitivity (`f_ster_5th` in {0.0, 0.25, 0.55, 1.0}
     x 6-year booster uptake in {0.80, 0.92}) at Rank 1 Global MLE and Ridge Rank 8.
     Output:
       - `results/nc_upgrades/u07d_booster_mechanism_sensitivity.csv`
  5. Complete machine-readable summary & verification audit:
       - `results/nc_upgrades/u07d_summary.json`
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
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numba as nb
import numpy as np
import pandas as pd
from scipy import optimize, stats

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from nc_upgrades import nc_model_core as core
from nc_upgrades.u03_osse_serosurveillance_design import (
    B0_BY_CUTOFF,
    OSSE_YEARS,
    SAMPLE_SIZES,
    SURVEY_AGE_IDXS,
    SURVEY_ALLOC_WEIGHTS,
    calibrate_analyst_serojump_kinetic_prior,
    estimate_paired_multiwave_zero_oracle,
    sample_dirichlet_multinomial,
)

OUT_DIR = REPO_ROOT / "results" / "nc_upgrades"

# Booster formulation constants (synced identically with nc_model_core.py & u06_post2025_extensions.py)
VAX_ALPHA = 1.024
VAX_TAU0 = 18.93
VAX_SIG = 0.85
A_COMP = 334.37
GMC28_COMP = float(
    np.exp(np.log(A_COMP) - VAX_ALPHA * np.log1p(28.0 / VAX_TAU0)) * (1.0 - np.exp(-28.0 / 7.0))
)
GMC28_COPUR = 51.95  # Tang et al., Nat. Commun. 2025 (NCT05870631), 95% CI 46.30-58.30
A_COPUR = A_COMP * (GMC28_COPUR / GMC28_COMP)
A_LIT_RATIO = 310.0 / A_COMP  # Realistic -7.29% analyst misspecification ratio from u03


# ---------------------------------------------------------------------------
# 1. Local Parameterized-f_ster_5th ODE Solver (Exact Match to nc_model_core.py at f_ster_5th=0.55)
# ---------------------------------------------------------------------------
@nb.njit(cache=False)
def _rhs_sveiars_fster_nb(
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
    f_ster_5th: float,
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

    w_mrbp = core._mrbp_lineage_ramp(cal_yr)
    eff_dur_mult = 1.0 + (mrbp_dur_mult - 1.0) * w_mrbp
    gamma_i_eff = core.GAMMA_I / max(eff_dur_mult, 0.25)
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
            pr = core.SIGMA * ev
            dY[a, 7 + o] += fao + uao + (bkf if o == 0 else 0.0) - pr

            syo = p_sym_8x7[a, o] * pr
            asyo = (1.0 - p_sym_8x7[a, o]) * pr
            sfa += syo
            dY[a, 14 + o] += syo - gamma_i_eff * iv
            dY[a, 21 + o] += asyo - core.GAMMA_A * av
            rca += gamma_i_eff * iv + core.GAMMA_A * av

        inf_inc[a] = ifa
        sym_inc[a] = sfa

        for ri in (1, 3, 5):
            vr = st[a, ri] if st[a, ri] > 0.0 else 0.0
            vw = st[a, ri + 1] if st[a, ri + 1] > 0.0 else 0.0
            frw = core.W_VAX * vr
            fws = core.W_VAX * vw
            dY[a, ri] -= frw
            dY[a, ri + 1] += frw - fws
            dY[a, 0] += fws

        dY[a, 28] += rca - alpha_r * rv + bsf
        dY[a, 29] += alpha_r * rv - alpha_w * wv - bsf - bkf
        dY[a, 0] += alpha_w * wv

        vb = st[a, 30] if st[a, 30] > 0.0 else 0.0
        if vb > 0.0:
            fvb = core.W_VAX * vb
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
def _integrate_sveiars_fster_nb(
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
    f_ster_5th: float,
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
            _, lam0, inf0, bst0, sym0, vax0, N0 = _rhs_sveiars_fster_nb(
                cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
                mrbp_dur_mult, mrbp_trans_mult,
                C_h, C_s, C_w, yrs, p_wpp, b_wpp,
                vcov_s0, tdist_s0, vcov_s1, tdist_s1,
                enable_2025_switch, switch_year, booster_6y_cov, f_ster_5th,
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

        k1, _, _, _, _, _, _ = _rhs_sveiars_fster_nb(
            cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            mrbp_dur_mult, mrbp_trans_mult,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp,
            vcov_s0, tdist_s0, vcov_s1, tdist_s1,
            enable_2025_switch, switch_year, booster_6y_cov, f_ster_5th,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        tm = cur_t + 0.5 * dt_days
        cm = start_year + tm / 365.25
        dm = tm % 365.25
        k2, _, _, _, _, _, _ = _rhs_sveiars_fster_nb(
            cm, dm, Y + 0.5 * dt_days * k1, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            mrbp_dur_mult, mrbp_trans_mult,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp,
            vcov_s0, tdist_s0, vcov_s1, tdist_s1,
            enable_2025_switch, switch_year, booster_6y_cov, f_ster_5th,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        k3, _, _, _, _, _, _ = _rhs_sveiars_fster_nb(
            cm, dm, Y + 0.5 * dt_days * k2, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            mrbp_dur_mult, mrbp_trans_mult,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp,
            vcov_s0, tdist_s0, vcov_s1, tdist_s1,
            enable_2025_switch, switch_year, booster_6y_cov, f_ster_5th,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        te = cur_t + dt_days
        ce = start_year + te / 365.25
        de = te % 365.25
        k4, _, _, _, _, _, _ = _rhs_sveiars_fster_nb(
            ce, de, Y + dt_days * k3, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            mrbp_dur_mult, mrbp_trans_mult,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp,
            vcov_s0, tdist_s0, vcov_s1, tdist_s1,
            enable_2025_switch, switch_year, booster_6y_cov, f_ster_5th,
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


def run_sveiars_model_fster(
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    demo: Dict[str, object],
    *,
    dr_yr: float,
    eta_b: float,
    rho_A: float = core.RHO_A_BASE,
    s_W: float = core.S_W_BASE,
    end_year: int = 2033,
    enable_2025_switch: bool = False,
    switch_year: float = 2025.0,
    booster_6y_cov: float = 0.92,
    f_ster_5th: float = 0.55,
) -> Dict[str, np.ndarray]:
    cal, inf, bst, sym, vax, pop, lam = _integrate_sveiars_fster_nb(
        float(beta0), float(pre_scale), float(r20), float(r21), float(r23),
        float(dr_yr), float(rho_A), float(eta_b), float(s_W),
        1.0, 1.0, 1.0,
        1955, int(end_year), 1999,
        1 if enable_2025_switch else 0, float(switch_year),
        float(booster_6y_cov), float(f_ster_5th),
        demo["C_home"], demo["C_school"], demo["C_work_other"],
        demo["years"], demo["pop_by_yr"], demo["births_by_yr"],
        core.VAX_COV_S0, core.TGT_DIST_S0, core.VAX_COV_S1, core.TGT_DIST_S1,
        core.SUS_ORIG, core.INF_ORIG, core.P_SYM_8x7, core.AGING_RATE, core.IMPORT_AGE_W,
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
# 2. Vaccine Kernels & Pure (Zero-Global) Wave Truth / Registry Helpers
# ---------------------------------------------------------------------------
def build_copurified_kernels(kernels_comp: Dict[str, object]) -> Tuple[Dict[str, object], Dict[str, float]]:
    """Build exact co-purified 6-year DTaP kernel anchored to Tang et al., Nat. Commun. 2025."""
    grid_d = np.arange(0, 3653, dtype=np.float64)
    rise = 1.0 - np.exp(-grid_d / 7.0)
    mu_copur = np.log(A_COPUR) - VAX_ALPHA * np.log1p(grid_d / VAX_TAU0)

    k_copur_dict: Dict[int, np.ndarray] = {}
    for c in (5, 20, 40, 80, 100):
        k_arr = rise * (1.0 - stats.norm.cdf((math.log(float(c)) - mu_copur) / VAX_SIG))
        k_arr[0] = 0.0
        k_copur_dict[c] = k_arr

    kernels_copur = dict(kernels_comp)
    kernels_copur["dtap_vaccine_pt"] = k_copur_dict
    omega_yr_copy = dict(kernels_comp["omega_yr"])
    omega_yr_copy["dtap_vaccine_pt"] = {c: float(v.sum() / 365.25) for c, v in k_copur_dict.items()}
    kernels_copur["omega_yr"] = omega_yr_copy

    meta = {
        "A_copur": float(A_COPUR),
        "day28_gmc_copur": float(GMC28_COPUR),
        "omega_vax_100_yr_trapz": float(np.trapezoid(k_copur_dict[100], grid_d) / 365.25),
        "omega_vax_40_yr_trapz": float(np.trapezoid(k_copur_dict[40], grid_d) / 365.25),
        "omega_vax_100_comp_yr_trapz": float(np.trapezoid(kernels_comp["dtap_vaccine_pt"][100], grid_d) / 365.25),
        "omega_vax_40_comp_yr_trapz": float(np.trapezoid(kernels_comp["dtap_vaccine_pt"][40], grid_d) / 365.25),
    }
    return kernels_copur, meta


def compute_wave_multicutoff_truth_pure(
    sim: Dict[str, np.ndarray],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    *,
    psi_boost: float,
    kin: str = "serion_2008",
) -> Dict[int, Dict[str, np.ndarray]]:
    """Pure (no mutable globals) version of u03.compute_wave_multicutoff_truth."""
    cal = sim["cal_yr"]
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]

    k_nat = kernels[kin]
    k_vax = kernels["dtap_vaccine_pt"]
    k_vax_ge6m = {}
    k_vax_ge1y = {}
    for c in (5, 40, 100):
        kv6 = k_vax[c].copy()
        kv6[:183] = 0.0
        k_vax_ge6m[c] = kv6
        kv12 = k_vax[c].copy()
        kv12[:365] = 0.0
        k_vax_ge1y[c] = kv12

    sr_nat = sim["inf_rate"] + psi_boost * sim["boost_rate"]
    vr_pt = sim["vax_pt_rate"]

    wave_truth: Dict[int, Dict[str, np.ndarray]] = {}
    for yr in range(2024, 2033):
        mk = (cal >= yr) & (cal < yr + 1.0)
        pop_a = sim["pop"][mk].mean(axis=0)
        inf_yr = (sim["inf_rate"][mk] * sim["pop"][mk]).sum(axis=0) / pop_a
        bst_yr = (sim["boost_rate"][mk] * sim["pop"][mk]).sum(axis=0) / pop_a
        sym_yr = (sim["sym_rate"][mk] * sim["pop"][mk]).sum(axis=0) / pop_a
        vax_yr = (sim["vax_pt_rate"][mk] * sim["pop"][mk]).sum(axis=0) / pop_a

        di = int(np.argmin(np.abs(cal - (yr + 0.55))))
        W8 = age8_w[yr]

        p_raw_c = {}
        p_ex6m_c = {}
        p_ex1y_c = {}
        p_nat_c = {}

        for c in (5, 40, 100):
            b0_c = B0_BY_CUTOFF[c]
            lam_b0 = -math.log(1.0 - b0_c)

            p_nat_nodes = core.convolve_cohort_nodes_day(di, sr_nat, k_nat[c], cohort_grid, b0=0.0)
            h_nat_nodes = -np.log(np.clip(1.0 - p_nat_nodes, 1e-12, 1.0))

            p_vax_all = core.convolve_cohort_nodes_day(di, vr_pt, k_vax[c], cohort_grid, b0=0.0)
            h_vax_all = -np.log(np.clip(1.0 - p_vax_all, 1e-12, 1.0))

            p_vax_6m = core.convolve_cohort_nodes_day(di, vr_pt, k_vax_ge6m[c], cohort_grid, b0=0.0)
            h_vax_6m = -np.log(np.clip(1.0 - p_vax_6m, 1e-12, 1.0))

            p_vax_1y = core.convolve_cohort_nodes_day(di, vr_pt, k_vax_ge1y[c], cohort_grid, b0=0.0)
            h_vax_1y = -np.log(np.clip(1.0 - p_vax_1y, 1e-12, 1.0))

            p_raw_c[c] = W8 @ (1.0 - np.exp(-(h_nat_nodes + h_vax_all + lam_b0)))
            p_ex6m_c[c] = W8 @ (1.0 - np.exp(-(h_nat_nodes + h_vax_6m + lam_b0)))
            p_ex1y_c[c] = W8 @ (1.0 - np.exp(-(h_nat_nodes + h_vax_1y + lam_b0)))
            p_nat_c[c] = W8 @ (1.0 - np.exp(-(h_nat_nodes + lam_b0)))

        def _to_4bins(pc: Dict[int, np.ndarray]) -> np.ndarray:
            p100 = np.clip(pc[100], 1e-7, 1.0 - 1e-7)
            p40 = np.maximum(np.clip(pc[40], 1e-7, 1.0 - 1e-7), p100 + 1e-7)
            p5 = np.maximum(np.clip(pc[5], 1e-7, 1.0 - 1e-7), p40 + 1e-7)
            bins = np.column_stack([1.0 - p5, p5 - p40, p40 - p100, p100])
            bins = np.maximum(bins, 1e-7)
            return bins / bins.sum(axis=1, keepdims=True)

        wave_truth[yr] = {
            "pop": pop_a,
            "inf_hazard_yr": inf_yr,
            "bst_hazard_yr": bst_yr,
            "sym_hazard_yr": sym_yr,
            "vax_hazard_yr": vax_yr,
            "sym_rate_100k": (1.0 - np.exp(-sym_yr)) * 1e5,
            "inf_rate_100k": (1.0 - np.exp(-inf_yr)) * 1e5,
            "bst_rate_100k": (1.0 - np.exp(-bst_yr)) * 1e5,
            "vax_rate_100k": vax_yr * 1e5,
            "p100_raw": p_raw_c[100],
            "p100_nat_only": p_nat_c[100],
            "p40_raw": p_raw_c[40],
            "p40_nat_only": p_nat_c[40],
            "bins4_raw": _to_4bins(p_raw_c),
            "bins4_ex6m": _to_4bins(p_ex6m_c),
            "bins4_ex1y": _to_4bins(p_ex1y_c),
        }
    return wave_truth


def compute_registry_vaccine_residual_expectation_pure(
    cal: np.ndarray,
    targets: Dict[str, object],
    *,
    is_new_schedule_s1: bool,
    A_vax_lit: float,
    assumed_6y_cov: float = 0.90,
) -> Dict[int, np.ndarray]:
    """Non-oracle D3 administrative-registry >1y vaccine PT-IgG hazard expectation."""
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]
    reg_vax_rate = np.zeros((len(cal), core.N_AGE), dtype=np.float64)
    reg_vax_rate[:, 1] = 0.95 / (0.75 * 365.25)
    reg_vax_rate[:, 2] = 0.90 / (4.0 * 365.25)
    if is_new_schedule_s1:
        for d_i, cy in enumerate(cal):
            if cy >= 2025.0:
                ramp = min(1.0, max(0.0, (cy - 2025.0) / 0.5))
                reg_vax_rate[d_i, 3] = ramp * assumed_6y_cov / (5.0 * 365.25)

    grid_d = np.arange(0, 3653, dtype=np.float64)
    mu_v_lit = np.log(A_vax_lit) - 1.00 * np.log1p(grid_d / 21.0)
    sig_v_lit = 0.88
    out = {
        40: np.zeros((len(OSSE_YEARS), len(SURVEY_AGE_IDXS))),
        100: np.zeros((len(OSSE_YEARS), len(SURVEY_AGE_IDXS))),
    }
    for c in (40, 100):
        kv_lit = (1.0 - np.exp(-grid_d / 7.0)) * (1.0 - stats.norm.cdf((math.log(float(c)) - mu_v_lit) / sig_v_lit))
        kv_lit[:365] = 0.0
        for w_i, yr_obs in enumerate(OSSE_YEARS):
            di = int(np.argmin(np.abs(cal - (yr_obs + 0.55))))
            W_sub = age8_w[yr_obs][SURVEY_AGE_IDXS]
            p_n = core.convolve_cohort_nodes_day(di, reg_vax_rate, kv_lit, cohort_grid, b0=0.0)
            h_n = -np.log(np.clip(1.0 - p_n, 1e-12, 1.0))
            out[c][w_i, :] = W_sub @ h_n
    return out


def compute_pre2025_historical_carryover_prior_pure(
    sim_hist_2024: Dict[str, np.ndarray],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    *,
    psi_boost: float,
    kin: str = "serion_2008",
) -> Dict[int, np.ndarray]:
    """Pre-2025 historical carryover hazard prior for D3 (zero future truth)."""
    cal = sim_hist_2024["cal_yr"]
    sr_pre25 = (sim_hist_2024["inf_rate"] + psi_boost * sim_hist_2024["boost_rate"]).copy()
    sr_pre25[cal >= 2025.0, :] = 0.0
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]
    out = {
        40: np.zeros((len(OSSE_YEARS), len(SURVEY_AGE_IDXS))),
        100: np.zeros((len(OSSE_YEARS), len(SURVEY_AGE_IDXS))),
    }
    for w_i, yr_obs in enumerate(OSSE_YEARS):
        di = int(np.argmin(np.abs(cal - (yr_obs + 0.55))))
        W_sub = age8_w[yr_obs][SURVEY_AGE_IDXS]
        for c in (40, 100):
            p_n = core.convolve_cohort_nodes_day(di, sr_pre25, kernels[kin][c], cohort_grid, b0=0.0)
            h_n = -np.log(np.clip(1.0 - p_n, 1e-12, 1.0))
            out[c][w_i, :] = W_sub @ h_n
    return out


def build_lagrangian_annual_pulse_matrices_pure(
    cal: np.ndarray,
    kernels: Dict[str, object],
    targets: Dict[str, object],
    *,
    kin: str = "serion_2008",
) -> Dict[int, np.ndarray]:
    """Precompute 8x8x6 Lagrangian birth-cohort Volterra response tensor M[c][w_obs, u_src, s_age]."""
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]
    n_w = len(OSSE_YEARS)
    n_s = len(SURVEY_AGE_IDXS)
    M_by_c = {
        40: np.zeros((n_w, n_w, n_s), dtype=np.float64),
        100: np.zeros((n_w, n_w, n_s), dtype=np.float64),
    }
    for u_i, yr_src in enumerate(OSSE_YEARS):
        pulse = np.zeros((len(cal), core.N_AGE), dtype=np.float64)
        mk = (cal >= yr_src) & (cal < yr_src + 1.0)
        pulse[mk, :] = 1.0 / 365.25
        for w_i, yr_obs in enumerate(OSSE_YEARS):
            if yr_obs < yr_src:
                continue
            di = int(np.argmin(np.abs(cal - (yr_obs + 0.55))))
            W_sub = age8_w[yr_obs][SURVEY_AGE_IDXS]
            for c in (40, 100):
                p_n = core.convolve_cohort_nodes_day(di, pulse, kernels[kin][c], cohort_grid, b0=0.0)
                h_n = -np.log(np.clip(1.0 - p_n, 1e-12, 1.0))
                M_by_c[c][w_i, u_i, :] = W_sub @ h_n
    return M_by_c


def simulate_paired_cohort_counts_one_wave_pure(
    rng: np.random.Generator,
    n_cohort: int,
    n_intervals_per_yr: int,
    inf_haz_yr: float,
    bst_haz_yr: float,
    vax_haz_yr: float,
    p40_baseline: float,
    *,
    psi_boost: float,
    A_vax: float,
    iga_inf0: float = 0.80,
    tau_iga_inf: float = 265.0,
    iga_bst0: float = 0.15,
    tau_iga_bst: float = 155.0,
    ttx_screen_sens: float = 0.93,
    epi_record_sens: float = 0.80,
) -> Tuple[int, int, int, int]:
    """Exact pure version of u03.simulate_paired_cohort_counts_one_wave with explicit psi_boost & A_vax."""
    dt_days = 365.25 / n_intervals_per_yr
    hi_c0_cut = math.log(15.0)
    inf_prob_iv = 1.0 - math.exp(-inf_haz_yr / n_intervals_per_yr)
    bst_prob_iv = 1.0 - math.exp(-(psi_boost * bst_haz_yr) / n_intervals_per_yr)
    vax_prob_iv = min(0.45, vax_haz_yr / n_intervals_per_yr)

    k_jump_clean_tot = 0
    k_jump_iga_tot = 0
    n_person_iv_clean = 0
    k_hi_c0_clean_tot = 0

    for _ in range(n_intervals_per_yr):
        mem_frac = min(0.55, max(0.04, p40_baseline * 1.8))
        is_mem = rng.random(n_cohort) < mem_frac
        ln_c0 = np.where(
            is_mem,
            rng.normal(math.log(28.0), 0.68, size=n_cohort),
            rng.normal(math.log(3.1), 0.78, size=n_cohort),
        )
        ln_c0_obs = ln_c0 + rng.normal(0.0, 0.18, size=n_cohort)

        ev_vax = rng.random(n_cohort) < vax_prob_iv
        u_draw = rng.random(n_cohort)
        ev_inf = (~ev_vax) & (u_draw < inf_prob_iv)
        ev_bst = (~ev_vax) & (~ev_inf) & (u_draw < (inf_prob_iv + (1.0 - inf_prob_iv) * bst_prob_iv))

        tau_ev = rng.uniform(3.0, dt_days, size=n_cohort)
        ln_c1 = np.where(is_mem, ln_c0 - 0.58 * (dt_days / 365.25), ln_c0)

        if np.any(ev_inf):
            n_i = int(np.sum(ev_inf))
            pk_i = rng.normal(math.log(175.0), 0.72, size=n_i)
            ln_c1[ev_inf] = np.logaddexp(ln_c0[ev_inf], pk_i - 0.90 * np.log1p(tau_ev[ev_inf] / 54.0))
        if np.any(ev_bst):
            n_b = int(np.sum(ev_bst))
            pk_b = rng.normal(math.log(65.0), 0.74, size=n_b)
            ln_c1[ev_bst] = np.logaddexp(ln_c0[ev_bst], pk_b - 1.18 * np.log1p(tau_ev[ev_bst] / 38.0))
        if np.any(ev_vax):
            n_v = int(np.sum(ev_vax))
            pk_v = rng.normal(math.log(A_vax), VAX_SIG, size=n_v)
            ln_c1[ev_vax] = np.logaddexp(ln_c0[ev_vax], pk_v - VAX_ALPHA * np.log1p(tau_ev[ev_vax] / VAX_TAU0))

        ln_c1_obs = ln_c1 + rng.normal(0.0, 0.18, size=n_cohort)

        if epi_record_sens > 0.0:
            caught_vax = ev_vax & ((rng.random(n_cohort) < epi_record_sens) | (rng.random(n_cohort) < ttx_screen_sens))
        else:
            caught_vax = ev_vax & (rng.random(n_cohort) < ttx_screen_sens)
        false_ttx = (~ev_vax) & (rng.random(n_cohort) < 0.008)
        elig_mask = (~caught_vax) & (~false_ttx)

        is_jump = elig_mask & ((ln_c1_obs - ln_c0_obs) >= math.log(4.0)) & (ln_c1_obs >= math.log(30.0))

        p_iga = np.full(n_cohort, 0.05, dtype=np.float64)
        p_iga[ev_inf] = np.clip(iga_inf0 * np.exp(-tau_ev[ev_inf] / tau_iga_inf), 0.0, 0.99)
        p_iga[ev_bst] = np.clip(iga_bst0 * np.exp(-tau_ev[ev_bst] / tau_iga_bst), 0.0, 0.99)
        p_iga[ev_vax] = 0.03
        has_iga = is_jump & (rng.random(n_cohort) < p_iga)

        n_person_iv_clean += int(np.sum(elig_mask))
        k_hi_c0_clean_tot += int(np.sum(elig_mask & (ln_c0_obs >= hi_c0_cut)))
        k_jump_clean_tot += int(np.sum(is_jump))
        k_jump_iga_tot += int(np.sum(has_iga))

    return n_person_iv_clean, k_jump_clean_tot, k_jump_iga_tot, k_hi_c0_clean_tot


# ---------------------------------------------------------------------------
# 3. Zero-Oracle Monte Carlo OSSE Worker (Exact Match to u03 + D1_ge40)
# ---------------------------------------------------------------------------
def _run_osse_scenario_worker(payload: Dict[str, object]) -> Tuple[str, pd.DataFrame, pd.DataFrame]:
    """Execute full 300-trial zero-oracle OSSE for one (param_set, formulation) configuration."""
    scenario_key = str(payload["scenario_key"])
    param_set = str(payload["param_set"])
    formulation = str(payload["booster_formulation"])
    A_vax = float(payload["A_vax"])
    day28_gmc = float(payload["day28_gmc_iu_ml"])
    psi_boost = float(payload["psi_boost"])
    om100 = float(payload["om100"])
    om40 = float(payload["om40"])
    om100_lt1y = float(payload["om100_lt1y"])
    truth_s0 = payload["truth_s0"]
    truth_s1 = payload["truth_s1"]
    pre25_carry_prior = payload["pre25_carry_prior"]
    reg_vax_s0 = payload["reg_vax_s0"]
    reg_vax_s1 = payload["reg_vax_s1"]
    pulse_M = payload["pulse_M"]
    steady_ppv_2019 = payload["steady_ppv_2019"]
    prior_inf_share_2019 = payload["prior_inf_share_2019"]
    kin_prior = payload["kin_prior"]
    n_trials = int(payload["n_trials"])
    seed = int(payload["seed"])

    rng = np.random.default_rng(seed)

    designs = [
        "D1_single_cutoff_100_xsec",
        "D1_ge40_single_cutoff_40_xsec",
        "D2_multicutoff_4bin_xsec",
        "D3_repeat_xsec_lagrangian_deconv",
        "D4_paired_12m_dual_marker",
        "D4b_paired_12m_equal_assay_cost",
        "D5_paired_6m_equal_annual_assays",
    ]

    perf_rows = []
    n_waves = len(OSSE_YEARS)
    n_s = len(SURVEY_AGE_IDXS)

    D_diff = np.zeros((n_waves - 1, n_waves), dtype=np.float64)
    for i in range(n_waves - 1):
        D_diff[i, i] = -8.0
        D_diff[i, i + 1] = 8.0

    for n_wave in SAMPLE_SIZES:
        n_by_age = np.maximum(np.round(n_wave * SURVEY_ALLOC_WEIGHTS).astype(int), 16)
        n_by_age[1] += int(n_wave - n_by_age.sum())

        est_store = {
            arm: {d: np.zeros((n_trials, n_waves, n_s), dtype=np.float64) for d in designs}
            for arm in ("S0", "S0_null", "S1")
        }
        se_store = {
            arm: {d: np.zeros((n_trials, n_waves, n_s), dtype=np.float64) for d in designs}
            for arm in ("S0", "S0_null", "S1")
        }

        boundary_mult_vec = np.clip(rng.normal(1.0, 0.10, size=n_trials), 0.75, 1.25)
        boost_prior_mult_vec = np.clip(rng.normal(1.0, 0.14, size=n_trials), 0.70, 1.30)
        reg_vax_mult_vec = np.clip(rng.normal(1.0, 0.08, size=n_trials), 0.82, 1.18)

        for arm_lbl, truth_arm, reg_vax_arm in [
            ("S0", truth_s0, reg_vax_s0),
            ("S0_null", truth_s0, reg_vax_s0),
            ("S1", truth_s1, reg_vax_s1),
        ]:
            for tr in range(n_trials):
                b_mult = float(boundary_mult_vec[tr])
                e_mult = float(boost_prior_mult_vec[tr])
                v_mult = float(reg_vax_mult_vec[tr])

                h100_d3_obs = np.zeros((n_waves, n_s), dtype=np.float64)
                h40_d3_obs = np.zeros((n_waves, n_s), dtype=np.float64)
                se_h100_d3 = np.zeros((n_waves, n_s), dtype=np.float64)
                se_h40_d3 = np.zeros((n_waves, n_s), dtype=np.float64)

                p4_nelig = np.zeros((n_waves, n_s), dtype=np.int64)
                p4_kjump = np.zeros((n_waves, n_s), dtype=np.int64)
                p4_kiga = np.zeros((n_waves, n_s), dtype=np.int64)
                p4_khic0 = np.zeros((n_waves, n_s), dtype=np.int64)

                p4b_nelig = np.zeros((n_waves, n_s), dtype=np.int64)
                p4b_kjump = np.zeros((n_waves, n_s), dtype=np.int64)
                p4b_kiga = np.zeros((n_waves, n_s), dtype=np.int64)
                p4b_khic0 = np.zeros((n_waves, n_s), dtype=np.int64)

                p5_nelig = np.zeros((n_waves, n_s), dtype=np.int64)
                p5_kjump = np.zeros((n_waves, n_s), dtype=np.int64)
                p5_kiga = np.zeros((n_waves, n_s), dtype=np.int64)
                p5_khic0 = np.zeros((n_waves, n_s), dtype=np.int64)

                for w_i, yr in enumerate(OSSE_YEARS):
                    tw = truth_arm[yr]
                    for s_i, a in enumerate(SURVEY_AGE_IDXS):
                        n_sa = int(n_by_age[s_i])
                        deff_est = 1.0 + (n_sa - 1.0) / 260.0

                        # --- (D1) Single-cutoff >=100 IU/mL & (D1_ge40) Single-cutoff >=40 IU/mL ---
                        # Derived from the exact same cross-sectional draw (preserving exact u03 RNG stream!)
                        counts_raw = sample_dirichlet_multinomial(rng, n_sa, tw["bins4_raw"][a])
                        p100_hat = counts_raw[3] / n_sa
                        p100_eff = max(p100_hat, 0.5 / n_sa)
                        se_p100 = math.sqrt(deff_est * p100_eff * (1.0 - p100_eff) / n_sa)
                        r100 = float(np.clip((1.0 - p100_hat) / (1.0 - B0_BY_CUTOFF[100]), 1e-6, 1.0))
                        lam_d1 = max(0.0, -math.log(r100) / om100)
                        inc_d1 = (1.0 - math.exp(-lam_d1)) * 1e5
                        se_lam_d1 = se_p100 / max((1.0 - p100_eff) * om100, 1e-4)
                        se_inc_d1 = math.exp(-lam_d1) * se_lam_d1 * 1e5
                        est_store[arm_lbl]["D1_single_cutoff_100_xsec"][tr, w_i, s_i] = inc_d1
                        se_store[arm_lbl]["D1_single_cutoff_100_xsec"][tr, w_i, s_i] = se_inc_d1

                        p40_hat = (counts_raw[2] + counts_raw[3]) / n_sa
                        p40_eff = max(p40_hat, 0.5 / n_sa)
                        se_p40 = math.sqrt(deff_est * p40_eff * (1.0 - p40_eff) / n_sa)
                        r40 = float(np.clip((1.0 - p40_hat) / (1.0 - B0_BY_CUTOFF[40]), 1e-6, 1.0))
                        lam_d1_40 = max(0.0, -math.log(r40) / om40)
                        inc_d1_40 = (1.0 - math.exp(-lam_d1_40)) * 1e5
                        se_lam_d1_40 = se_p40 / max((1.0 - p40_eff) * om40, 1e-4)
                        se_inc_d1_40 = math.exp(-lam_d1_40) * se_lam_d1_40 * 1e5
                        est_store[arm_lbl]["D1_ge40_single_cutoff_40_xsec"][tr, w_i, s_i] = inc_d1_40
                        se_store[arm_lbl]["D1_ge40_single_cutoff_40_xsec"][tr, w_i, s_i] = se_inc_d1_40

                        # --- (D2) Multi-cutoff 4-bin cross-sectional (<6m vax screen) ---
                        counts_ex6m = sample_dirichlet_multinomial(rng, n_sa, tw["bins4_ex6m"][a])
                        p100_d2 = counts_ex6m[3] / n_sa
                        p40_d2 = (counts_ex6m[2] + counts_ex6m[3]) / n_sa
                        h100_d2 = max(0.0, -math.log(float(np.clip((1.0 - p100_d2) / (1.0 - B0_BY_CUTOFF[100]), 1e-6, 1.0))))
                        h40_d2 = max(0.0, -math.log(float(np.clip((1.0 - p40_d2) / (1.0 - B0_BY_CUTOFF[40]), 1e-6, 1.0))))
                        lam_exp_d2 = 0.55 * (h100_d2 / om100) + 0.45 * (h40_d2 / om40)
                        ppv_spec_steady = min(0.95, float(steady_ppv_2019[a] * (om100 / max(om100_lt1y, 1e-6))))
                        lam_inf_d2 = ppv_spec_steady * lam_exp_d2
                        inc_d2 = (1.0 - math.exp(-lam_inf_d2)) * 1e5

                        p100_e2 = max(p100_d2, 0.5 / n_sa)
                        p40_e2 = max(p40_d2, 0.5 / n_sa)
                        var_h100 = deff_est * p100_e2 / (n_sa * max(1.0 - p100_e2, 0.05))
                        var_h40 = deff_est * p40_e2 / (n_sa * max(1.0 - p40_e2, 0.05))
                        cov_h = deff_est * p100_e2 / (n_sa * max(1.0 - p40_e2, 0.05))
                        var_lam_exp2 = (
                            (0.55 / om100) ** 2 * var_h100
                            + (0.45 / om40) ** 2 * var_h40
                            + 2.0 * (0.55 / om100) * (0.45 / om40) * cov_h
                        )
                        se_inc_d2 = math.exp(-lam_inf_d2) * ppv_spec_steady * math.sqrt(max(var_lam_exp2, 1e-9)) * 1e5
                        est_store[arm_lbl]["D2_multicutoff_4bin_xsec"][tr, w_i, s_i] = inc_d2
                        se_store[arm_lbl]["D2_multicutoff_4bin_xsec"][tr, w_i, s_i] = se_inc_d2

                        # --- (D3) Collect observations with non-oracle registry vax subtraction ---
                        counts_ex1y = sample_dirichlet_multinomial(rng, n_sa, tw["bins4_ex1y"][a])
                        p100_d3 = counts_ex1y[3] / n_sa
                        p40_d3 = (counts_ex1y[2] + counts_ex1y[3]) / n_sa
                        h100_raw3 = max(0.0, -math.log(float(np.clip((1.0 - p100_d3) / (1.0 - B0_BY_CUTOFF[100]), 1e-6, 1.0))))
                        h40_raw3 = max(0.0, -math.log(float(np.clip((1.0 - p40_d3) / (1.0 - B0_BY_CUTOFF[40]), 1e-6, 1.0))))
                        h100_d3_obs[w_i, s_i] = h100_raw3 - reg_vax_arm[100][w_i, s_i] * v_mult
                        h40_d3_obs[w_i, s_i] = h40_raw3 - reg_vax_arm[40][w_i, s_i] * v_mult
                        p100_e3 = max(p100_d3, 1.0 / n_sa)
                        p40_e3 = max(p40_d3, 1.0 / n_sa)
                        se_h100_d3[w_i, s_i] = math.sqrt(deff_est * p100_e3 / (n_sa * max(1.0 - p100_e3, 0.05)))
                        se_h40_d3[w_i, s_i] = math.sqrt(deff_est * p40_e3 / (n_sa * max(1.0 - p40_e3, 0.05)))

                        # --- (D4, D4b, D5) Individual-level paired cohort counts ---
                        ne4, kj4, ki4, kh4 = simulate_paired_cohort_counts_one_wave_pure(
                            rng, n_sa, 1,
                            float(tw["inf_hazard_yr"][a]), float(tw["bst_hazard_yr"][a]),
                            float(tw["vax_hazard_yr"][a]), float(tw["p40_raw"][a]),
                            psi_boost=psi_boost, A_vax=A_vax,
                        )
                        p4_nelig[w_i, s_i], p4_kjump[w_i, s_i], p4_kiga[w_i, s_i], p4_khic0[w_i, s_i] = ne4, kj4, ki4, kh4

                        n_half = max(10, n_sa // 2)
                        ne4b, kj4b, ki4b, kh4b = simulate_paired_cohort_counts_one_wave_pure(
                            rng, n_half, 1,
                            float(tw["inf_hazard_yr"][a]), float(tw["bst_hazard_yr"][a]),
                            float(tw["vax_hazard_yr"][a]), float(tw["p40_raw"][a]),
                            psi_boost=psi_boost, A_vax=A_vax,
                        )
                        p4b_nelig[w_i, s_i], p4b_kjump[w_i, s_i], p4b_kiga[w_i, s_i], p4b_khic0[w_i, s_i] = ne4b, kj4b, ki4b, kh4b

                        n_third = max(10, int(round(n_sa / 3.0)))
                        ne5, kj5, ki5, kh5 = simulate_paired_cohort_counts_one_wave_pure(
                            rng, n_third, 2,
                            float(tw["inf_hazard_yr"][a]), float(tw["bst_hazard_yr"][a]),
                            float(tw["vax_hazard_yr"][a]), float(tw["p40_raw"][a]),
                            psi_boost=psi_boost, A_vax=A_vax,
                        )
                        p5_nelig[w_i, s_i], p5_kjump[w_i, s_i], p5_kiga[w_i, s_i], p5_khic0[w_i, s_i] = ne5, kj5, ki5, kh5

                # Estimate D4, D4b, D5
                for s_i in range(n_s):
                    inc4_v, se4_v = estimate_paired_multiwave_zero_oracle(
                        p4_nelig[:, s_i], p4_kjump[:, s_i], p4_kiga[:, s_i], 1, kin_prior, p4_khic0[:, s_i]
                    )
                    est_store[arm_lbl]["D4_paired_12m_dual_marker"][tr, :, s_i] = inc4_v
                    se_store[arm_lbl]["D4_paired_12m_dual_marker"][tr, :, s_i] = se4_v

                    inc4b_v, se4b_v = estimate_paired_multiwave_zero_oracle(
                        p4b_nelig[:, s_i], p4b_kjump[:, s_i], p4b_kiga[:, s_i], 1, kin_prior, p4b_khic0[:, s_i]
                    )
                    est_store[arm_lbl]["D4b_paired_12m_equal_assay_cost"][tr, :, s_i] = inc4b_v
                    se_store[arm_lbl]["D4b_paired_12m_equal_assay_cost"][tr, :, s_i] = se4b_v

                    inc5_v, se5_v = estimate_paired_multiwave_zero_oracle(
                        p5_nelig[:, s_i], p5_kjump[:, s_i], p5_kiga[:, s_i], 2, kin_prior, p5_khic0[:, s_i]
                    )
                    est_store[arm_lbl]["D5_paired_6m_equal_annual_assays"][tr, :, s_i] = inc5_v
                    se_store[arm_lbl]["D5_paired_6m_equal_annual_assays"][tr, :, s_i] = se5_v

                # Solve D3 8-wave joint regularized nonnegative Lagrangian Volterra deconvolution
                for s_i, a in enumerate(SURVEY_AGE_IDXS):
                    y100 = h100_d3_obs[:, s_i] - pre25_carry_prior[100][:, s_i] * b_mult
                    y40 = h40_d3_obs[:, s_i] - pre25_carry_prior[40][:, s_i] * b_mult
                    w100 = 1.0 / np.maximum(se_h100_d3[:, s_i], 1e-3)
                    w40 = 1.0 / np.maximum(se_h40_d3[:, s_i], 1e-3)

                    A_stack = np.vstack([
                        pulse_M[100][:, :, s_i] * w100[:, None],
                        pulse_M[40][:, :, s_i] * w40[:, None],
                        D_diff,
                    ])
                    b_stack = np.concatenate([y100 * w100, y40 * w40, np.zeros(n_waves - 1)])
                    sol = optimize.lsq_linear(A_stack, b_stack, bounds=(0.0, 1.5))
                    exp_vec_hat = sol.x

                    A_data = np.vstack([
                        pulse_M[100][:, :, s_i] * w100[:, None],
                        pulse_M[40][:, :, s_i] * w40[:, None],
                    ])
                    ata = A_stack.T @ A_stack + 1e-4 * np.eye(n_waves)
                    ata_inv = np.linalg.inv(ata)
                    n_d = n_waves
                    S_err = np.eye(2 * n_d)
                    for k_w in range(n_d):
                        S_err[k_w, n_d + k_w] = 0.55
                        S_err[n_d + k_w, k_w] = 0.55
                    cov_exp = ata_inv @ (A_data.T @ S_err @ A_data) @ ata_inv
                    se_exp_vec = np.sqrt(np.maximum(np.diag(cov_exp), 1e-8))

                    cov_6x6 = cov_exp[2:8, 2:8]
                    se_mean_6w = math.sqrt(max(float(np.sum(cov_6x6)), 1e-10)) / 6.0
                    se_eff_per_wave = se_mean_6w * math.sqrt(6.0)

                    ppv_prior_a = float(np.clip(prior_inf_share_2019[a] * e_mult, 0.05, 0.95))
                    for w_i in range(n_waves):
                        lam_inf_3 = ppv_prior_a * float(exp_vec_hat[w_i])
                        inc_3 = (1.0 - math.exp(-lam_inf_3)) * 1e5
                        se_inc_3 = math.exp(-lam_inf_3) * ppv_prior_a * float(se_eff_per_wave if w_i >= 2 else se_exp_vec[w_i]) * 1e5
                        est_store[arm_lbl]["D3_repeat_xsec_lagrangian_deconv"][tr, w_i, s_i] = inc_3
                        se_store[arm_lbl]["D3_repeat_xsec_lagrangian_deconv"][tr, w_i, s_i] = se_inc_3

        # Summarize accuracy
        for arm_lbl, truth_arm in [("S0", truth_s0), ("S1", truth_s1)]:
            true_mat = np.zeros((n_waves, n_s), dtype=np.float64)
            pop_mat = np.zeros((n_waves, n_s), dtype=np.float64)
            for w_i, yr in enumerate(OSSE_YEARS):
                true_mat[w_i] = truth_arm[yr]["inf_rate_100k"][SURVEY_AGE_IDXS]
                pop_mat[w_i] = truth_arm[yr]["pop"][SURVEY_AGE_IDXS]
            w_comm = pop_mat / pop_mat.sum(axis=1, keepdims=True)
            true_comm = (true_mat * w_comm).sum(axis=1)

            for d_name in designs:
                arr = est_store[arm_lbl][d_name]
                se_arr = se_store[arm_lbl][d_name]
                arr_comm = (arr * w_comm[None, :, :]).sum(axis=2)
                se_comm = np.sqrt(((se_arr * w_comm[None, :, :]) ** 2).sum(axis=2))

                for win_lbl, w_slice in [
                    ("early_hangover_2025_2027", slice(0, 3)),
                    ("mature_switch_2028_2032", slice(3, 8)),
                    ("full_horizon_2025_2032", slice(0, 8)),
                ]:
                    n_win = len(range(*w_slice.indices(n_waves)))
                    for tag_s, tr_series, est_series, se_series in [
                        ("child_5_9y", true_mat[w_slice, 1], arr[:, w_slice, 1], se_arr[:, w_slice, 1]),
                        ("young_adult_18_39y", true_mat[w_slice, 3], arr[:, w_slice, 3], se_arr[:, w_slice, 3]),
                        ("community_ge1y", true_comm[w_slice], arr_comm[:, w_slice], se_comm[:, w_slice]),
                    ]:
                        tr_mean = float(np.mean(tr_series))
                        est_win_means = est_series.mean(axis=1)
                        se_win_means = np.sqrt((se_series ** 2).sum(axis=1)) / n_win
                        ci_lo = est_win_means - 1.959964 * se_win_means
                        ci_hi = est_win_means + 1.959964 * se_win_means
                        cov95_pct = float(np.mean((ci_lo <= tr_mean) & (tr_mean <= ci_hi)) * 100.0)

                        bias = float(np.mean(est_win_means) - tr_mean)
                        err_mat = est_series - tr_series[None, :]
                        rmse = float(np.sqrt(np.mean(err_mat ** 2)))
                        perf_rows.append({
                            "param_set": param_set,
                            "booster_formulation": formulation,
                            "A_vax": round(A_vax, 2),
                            "day28_gmc_iu_ml": round(day28_gmc, 2),
                            "schedule_arm": arm_lbl,
                            "sample_size_N": n_wave,
                            "design": d_name,
                            "eval_window": win_lbl,
                            "target_stratum": tag_s,
                            "true_mean_100k": tr_mean,
                            "est_mean_100k": float(np.mean(est_win_means)),
                            "bias_100k": bias,
                            "rel_bias_pct": bias / max(tr_mean, 1e-6) * 100.0,
                            "rmse_100k": rmse,
                            "rel_rmse_pct": rmse / max(tr_mean, 1e-6) * 100.0,
                            "ci95_coverage_pct": cov95_pct,
                        })

        # Summarize policy contrast power & sign reversal (2027-2032)
        eval_sl = slice(2, 8)
        n_eval_w = 6
        true_59_s0 = float(np.mean([truth_s0[yr]["inf_rate_100k"][3] for yr in OSSE_YEARS[eval_sl]]))
        true_59_s1 = float(np.mean([truth_s1[yr]["inf_rate_100k"][3] for yr in OSSE_YEARS[eval_sl]]))
        true_rr_59 = true_59_s1 / max(true_59_s0, 1e-6)

        w_comm_s0 = np.array([
            truth_s0[yr]["pop"][SURVEY_AGE_IDXS] / truth_s0[yr]["pop"][SURVEY_AGE_IDXS].sum()
            for yr in OSSE_YEARS[eval_sl]
        ])
        w_comm_s1 = np.array([
            truth_s1[yr]["pop"][SURVEY_AGE_IDXS] / truth_s1[yr]["pop"][SURVEY_AGE_IDXS].sum()
            for yr in OSSE_YEARS[eval_sl]
        ])
        true_cm_s0 = float(np.mean([
            np.dot(w_comm_s0[i], truth_s0[yr]["inf_rate_100k"][SURVEY_AGE_IDXS])
            for i, yr in enumerate(OSSE_YEARS[eval_sl])
        ]))
        true_cm_s1 = float(np.mean([
            np.dot(w_comm_s1[i], truth_s1[yr]["inf_rate_100k"][SURVEY_AGE_IDXS])
            for i, yr in enumerate(OSSE_YEARS[eval_sl])
        ]))
        true_rr_cm = true_cm_s1 / max(true_cm_s0, 1e-6)
        z_crit = float(stats.norm.ppf(0.975))

        for d_name in designs:
            e0_59 = est_store["S0"][d_name][:, eval_sl, 1]
            e0n_59 = est_store["S0_null"][d_name][:, eval_sl, 1]
            e1_59 = est_store["S1"][d_name][:, eval_sl, 1]

            s0_59 = np.sqrt((se_store["S0"][d_name][:, eval_sl, 1] ** 2).sum(axis=1)) / n_eval_w
            s0n_59 = np.sqrt((se_store["S0_null"][d_name][:, eval_sl, 1] ** 2).sum(axis=1)) / n_eval_w
            s1_59 = np.sqrt((se_store["S1"][d_name][:, eval_sl, 1] ** 2).sum(axis=1)) / n_eval_w

            e0_cm = (est_store["S0"][d_name][:, eval_sl, :] * w_comm_s0[None, :, :]).sum(axis=2)
            e0n_cm = (est_store["S0_null"][d_name][:, eval_sl, :] * w_comm_s0[None, :, :]).sum(axis=2)
            e1_cm = (est_store["S1"][d_name][:, eval_sl, :] * w_comm_s1[None, :, :]).sum(axis=2)

            s0_cm = np.sqrt(((se_store["S0"][d_name][:, eval_sl, :] * w_comm_s0[None, :, :]) ** 2).sum(axis=(1, 2))) / n_eval_w
            s0n_cm = np.sqrt(((se_store["S0_null"][d_name][:, eval_sl, :] * w_comm_s0[None, :, :]) ** 2).sum(axis=(1, 2))) / n_eval_w
            s1_cm = np.sqrt(((se_store["S1"][d_name][:, eval_sl, :] * w_comm_s1[None, :, :]) ** 2).sum(axis=(1, 2))) / n_eval_w

            for tag_p, tr_rr, m0, m0_null, m1, se0, se0_null, se1 in [
                ("policy_effect_5_9y_2027_2032", true_rr_59, e0_59, e0n_59, e1_59, s0_59, s0n_59, s1_59),
                ("policy_effect_community_ge1y_2027_2032", true_rr_cm, e0_cm, e0n_cm, e1_cm, s0_cm, s0n_cm, s1_cm),
            ]:
                mean0 = m0.mean(axis=1)
                mean0_null = m0_null.mean(axis=1)
                mean1 = m1.mean(axis=1)
                rr_hat = mean1 / np.maximum(mean0, 1e-3)

                se_diff_10 = np.maximum(np.sqrt(se0 ** 2 + se1 ** 2), 1e-3)
                se_diff_null = np.maximum(np.sqrt(se0 ** 2 + se0_null ** 2), 1e-3)

                z_stat = (mean1 - mean0) / se_diff_10
                z_null = (mean0_null - mean0) / se_diff_null

                type1_err_pct = float(np.mean(np.abs(z_null) > z_crit) * 100.0)
                power_detect_reduction = float(np.mean(z_stat < -z_crit) * 100.0)
                sign_reversal_pct = float(np.mean(rr_hat > 1.0) * 100.0)
                false_alarm_increase_pct = float(np.mean(z_stat > z_crit) * 100.0)

                perf_rows.append({
                    "param_set": param_set,
                    "booster_formulation": formulation,
                    "A_vax": round(A_vax, 2),
                    "day28_gmc_iu_ml": round(day28_gmc, 2),
                    "schedule_arm": "S1_vs_S0_contrast",
                    "sample_size_N": n_wave,
                    "design": d_name,
                    "eval_window": "policy_detection_2027_2032",
                    "target_stratum": tag_p,
                    "true_mean_100k": (1.0 - tr_rr) * 100.0,
                    "est_mean_100k": float(np.mean((1.0 - rr_hat) * 100.0)),
                    "bias_100k": float(np.mean((1.0 - rr_hat) * 100.0) - (1.0 - tr_rr) * 100.0),
                    "rel_bias_pct": float((np.mean(rr_hat) - tr_rr) / max(1.0 - tr_rr, 1e-6) * 100.0),
                    "rmse_100k": float(np.sqrt(np.mean(((1.0 - rr_hat) * 100.0 - (1.0 - tr_rr) * 100.0) ** 2))),
                    "rel_rmse_pct": power_detect_reduction,
                    "ci95_coverage_pct": 100.0 - type1_err_pct,
                    "power_two_sided_alpha05_pct": power_detect_reduction,
                    "null_type1_error_pct": type1_err_pct,
                    "sign_reversal_rr_gt1_pct": sign_reversal_pct,
                    "false_alarm_significant_increase_pct": false_alarm_increase_pct,
                    "true_rr_S1_over_S0": tr_rr,
                    "est_rr_mean_S1_over_S0": float(np.mean(rr_hat)),
                    "est_rr_median_S1_over_S0": float(np.median(rr_hat)),
                    "est_reduction_median_pct": float(np.median((1.0 - rr_hat) * 100.0)),
                    "ratio_of_means_reduction_pct": float((1.0 - float(np.mean(mean1)) / max(float(np.mean(mean0)), 1e-3)) * 100.0),
                    "n_zero_denom_s0_trials": int(np.sum(mean0 <= 1e-3)),
                })

    perf_all = pd.DataFrame(perf_rows)
    acc_df = perf_all[perf_all["eval_window"] != "policy_detection_2027_2032"].drop(
        columns=[
            "power_two_sided_alpha05_pct",
            "null_type1_error_pct",
            "sign_reversal_rr_gt1_pct",
            "false_alarm_significant_increase_pct",
            "true_rr_S1_over_S0",
            "est_rr_mean_S1_over_S0",
            "est_rr_median_S1_over_S0",
            "est_reduction_median_pct",
            "ratio_of_means_reduction_pct",
            "n_zero_denom_s0_trials",
        ],
        errors="ignore",
    ).reset_index(drop=True)

    power_df = perf_all[perf_all["eval_window"] == "policy_detection_2027_2032"][
        [
            "param_set",
            "booster_formulation",
            "A_vax",
            "day28_gmc_iu_ml",
            "sample_size_N",
            "design",
            "target_stratum",
            "true_rr_S1_over_S0",
            "est_rr_mean_S1_over_S0",
            "est_rr_median_S1_over_S0",
            "true_mean_100k",
            "est_mean_100k",
            "est_reduction_median_pct",
            "ratio_of_means_reduction_pct",
            "n_zero_denom_s0_trials",
            "bias_100k",
            "rmse_100k",
            "power_two_sided_alpha05_pct",
            "null_type1_error_pct",
            "sign_reversal_rr_gt1_pct",
            "false_alarm_significant_increase_pct",
        ]
    ].rename(
        columns={
            "true_mean_100k": "true_reduction_pct",
            "est_mean_100k": "est_reduction_mean_pct",
            "bias_100k": "reduction_bias_pp",
            "rmse_100k": "reduction_rmse_pp",
        }
    ).reset_index(drop=True)

    return scenario_key, acc_df, power_df


# ---------------------------------------------------------------------------
# 4. Schedule Impact & Booster Inversion Metrics (Exact Match to u03 & u06)
# ---------------------------------------------------------------------------
def compute_schedule_and_inversion_metrics(
    sim_s0: Dict[str, np.ndarray],
    sim_s1: Dict[str, np.ndarray],
    wt_s0_copur: Dict[int, Dict[str, np.ndarray]],
    wt_s1_copur: Dict[int, Dict[str, np.ndarray]],
    wt_s0_comp: Dict[int, Dict[str, np.ndarray]],
    wt_s1_comp: Dict[int, Dict[str, np.ndarray]],
    targets: Dict[str, object],
) -> Dict[str, float]:
    """Compute exact 2025-2032 cumulative impacts, 2027-2032 inversion shifts, and 2025 S0 hangover."""
    cal = sim_s0["cal_yr"]
    m19 = (cal >= 2019.0) & (cal < 2020.0)
    sym_r19 = (sim_s0["sym_rate"][m19] * sim_s0["pop"][m19]).sum(axis=0) / sim_s0["pop"][m19].mean(axis=0) * 1e5
    hosp_per_sym = targets["hosp_ps_rate"] / np.maximum(sym_r19, 1e-6)

    def _cum_2025_2032(sim_arm: Dict[str, np.ndarray], wt_arm: Dict[int, Dict[str, np.ndarray]]) -> Dict[str, float]:
        inf_59 = sym_59 = inf_02m = hosp_02m = hosp_lt1 = inf_all = 0.0
        for yr in range(2025, 2033):
            tw = wt_arm[yr]
            mk = (sim_arm["cal_yr"] >= yr) & (sim_arm["cal_yr"] < yr + 1.0)
            sym_cnt = (sim_arm["sym_rate"][mk] * sim_arm["pop"][mk]).sum(axis=0)
            hosp_cnt = sym_cnt * hosp_per_sym
            pop = tw["pop"]
            inf_59 += float(tw["inf_rate_100k"][3] / 1e5 * pop[3])
            sym_59 += float(tw["sym_rate_100k"][3] / 1e5 * pop[3])
            inf_02m += float(tw["inf_rate_100k"][0] / 1e5 * pop[0])
            hosp_02m += float(hosp_cnt[0])
            hosp_lt1 += float(hosp_cnt[0] + hosp_cnt[1])
            inf_all += float(np.dot(tw["inf_rate_100k"] / 1e5, pop))
        return {
            "inf_59": inf_59,
            "sym_59": sym_59,
            "inf_02m": inf_02m,
            "hosp_02m": hosp_02m,
            "hosp_lt1": hosp_lt1,
            "inf_all": inf_all,
        }

    c0 = _cum_2025_2032(sim_s0, wt_s0_comp)
    c1 = _cum_2025_2032(sim_s1, wt_s1_comp)

    eval_yrs = list(range(2027, 2033))
    a59 = 3
    inf_59_27_s0 = float(np.mean([wt_s0_comp[y]["inf_rate_100k"][a59] for y in eval_yrs]))
    inf_59_27_s1 = float(np.mean([wt_s1_comp[y]["inf_rate_100k"][a59] for y in eval_yrs]))
    inf_59_27_chg_pct = (inf_59_27_s1 / inf_59_27_s0 - 1.0) * 100.0

    p100_s0_nat = float(np.mean([wt_s0_comp[y]["p100_nat_only"][a59] * 100.0 for y in eval_yrs]))
    p100_s1_nat = float(np.mean([wt_s1_comp[y]["p100_nat_only"][a59] * 100.0 for y in eval_yrs]))
    p40_s0_nat = float(np.mean([wt_s0_comp[y]["p40_nat_only"][a59] * 100.0 for y in eval_yrs]))
    p40_s1_nat = float(np.mean([wt_s1_comp[y]["p40_nat_only"][a59] * 100.0 for y in eval_yrs]))

    def _inv_block(prefix: str, wt0: Dict[int, Dict[str, np.ndarray]], wt1: Dict[int, Dict[str, np.ndarray]]) -> Dict[str, float]:
        p100_0 = float(np.mean([wt0[y]["p100_raw"][a59] * 100.0 for y in eval_yrs]))
        p100_1 = float(np.mean([wt1[y]["p100_raw"][a59] * 100.0 for y in eval_yrs]))
        p40_0 = float(np.mean([wt0[y]["p40_raw"][a59] * 100.0 for y in eval_yrs]))
        p40_1 = float(np.mean([wt1[y]["p40_raw"][a59] * 100.0 for y in eval_yrs]))
        return {
            f"{prefix}_p100_s0_raw_pct": p100_0,
            f"{prefix}_p100_s1_raw_pct": p100_1,
            f"{prefix}_p100_raw_chg_pct": (p100_1 / p100_0 - 1.0) * 100.0,
            f"{prefix}_p100_raw_chg_pp": p100_1 - p100_0,
            f"{prefix}_p100_infl_over_nat_pct": (p100_1 / p100_s1_nat - 1.0) * 100.0,
            f"{prefix}_p40_s0_raw_pct": p40_0,
            f"{prefix}_p40_s1_raw_pct": p40_1,
            f"{prefix}_p40_raw_chg_pct": (p40_1 / p40_0 - 1.0) * 100.0,
            f"{prefix}_p40_raw_chg_pp": p40_1 - p40_0,
            f"{prefix}_p40_infl_over_nat_pct": (p40_1 / p40_s1_nat - 1.0) * 100.0,
        }

    # Unboosted (S0) 2025 5-17y and >=18y seroprevalence (exact population-weighted match to u06)
    tw25_copur = wt_s0_copur[2025]
    pop25 = tw25_copur["pop"]
    w_5_17 = pop25[[3, 4]] / pop25[[3, 4]].sum()
    w_18p = pop25[[5, 6, 7]] / pop25[[5, 6, 7]].sum()

    s0_25_517_p100_nat = float(np.dot(w_5_17, tw25_copur["p100_nat_only"][[3, 4]]) * 100.0)
    s0_25_517_p40_nat = float(np.dot(w_5_17, tw25_copur["p40_nat_only"][[3, 4]]) * 100.0)
    s0_25_517_p40_100_nat = s0_25_517_p40_nat - s0_25_517_p100_nat
    s0_25_517_p100_copur_raw = float(np.dot(w_5_17, tw25_copur["p100_raw"][[3, 4]]) * 100.0)
    s0_25_517_p40_copur_raw = float(np.dot(w_5_17, tw25_copur["p40_raw"][[3, 4]]) * 100.0)

    s0_25_18p_p100_nat = float(np.dot(w_18p, tw25_copur["p100_nat_only"][[5, 6, 7]]) * 100.0)
    s0_25_18p_p40_nat = float(np.dot(w_18p, tw25_copur["p40_nat_only"][[5, 6, 7]]) * 100.0)

    out = {
        "sym_5_9y_s0_cum": c0["sym_59"],
        "sym_5_9y_s1_cum": c1["sym_59"],
        "sym_5_9y_averted": c0["sym_59"] - c1["sym_59"],
        "sym_5_9y_red_pct": (1.0 - c1["sym_59"] / c0["sym_59"]) * 100.0,
        "inf_5_9y_s0_cum": c0["inf_59"],
        "inf_5_9y_s1_cum": c1["inf_59"],
        "inf_5_9y_averted": c0["inf_59"] - c1["inf_59"],
        "inf_5_9y_red_pct": (1.0 - c1["inf_59"] / c0["inf_59"]) * 100.0,
        "inf_0_2m_red_pct": (1.0 - c1["inf_02m"] / c0["inf_02m"]) * 100.0,
        "hosp_0_2m_s0_cum": c0["hosp_02m"],
        "hosp_0_2m_s1_cum": c1["hosp_02m"],
        "hosp_0_2m_averted": c0["hosp_02m"] - c1["hosp_02m"],
        "hosp_0_2m_red_pct": (1.0 - c1["hosp_02m"] / c0["hosp_02m"]) * 100.0,
        "hosp_lt1y_s0_cum": c0["hosp_lt1"],
        "hosp_lt1y_s1_cum": c1["hosp_lt1"],
        "hosp_lt1y_averted": c0["hosp_lt1"] - c1["hosp_lt1"],
        "hosp_lt1y_red_pct": (1.0 - c1["hosp_lt1"] / c0["hosp_lt1"]) * 100.0,
        "inf_all_s0_cum": c0["inf_all"],
        "inf_all_s1_cum": c1["inf_all"],
        "inf_all_averted": c0["inf_all"] - c1["inf_all"],
        "inf_all_red_pct": (1.0 - c1["inf_all"] / c0["inf_all"]) * 100.0,
        "inf_5_9y_2027_2032_s0_100k": inf_59_27_s0,
        "inf_5_9y_2027_2032_s1_100k": inf_59_27_s1,
        "inf_5_9y_2027_2032_chg_pct": inf_59_27_chg_pct,
        "p100_5_9y_s0_nat_pct": p100_s0_nat,
        "p100_5_9y_s1_nat_pct": p100_s1_nat,
        "p40_5_9y_s0_nat_pct": p40_s0_nat,
        "p40_5_9y_s1_nat_pct": p40_s1_nat,
        "s0_2025_5_17y_p100_nat_pct": s0_25_517_p100_nat,
        "s0_2025_5_17y_p40_nat_pct": s0_25_517_p40_nat,
        "s0_2025_5_17y_p40_100_nat_pct": s0_25_517_p40_100_nat,
        "s0_2025_5_17y_intermed_share_pct": (s0_25_517_p40_100_nat / max(s0_25_517_p40_nat, 1e-12)) * 100.0,
        "s0_2025_5_17y_p100_copur_raw_pct": s0_25_517_p100_copur_raw,
        "s0_2025_5_17y_p40_copur_raw_pct": s0_25_517_p40_copur_raw,
        "s0_2025_18plus_p100_nat_pct": s0_25_18p_p100_nat,
        "s0_2025_18plus_p40_nat_pct": s0_25_18p_p40_nat,
        "s0_2025_18plus_intermed_share_pct": ((s0_25_18p_p40_nat - s0_25_18p_p100_nat) / max(s0_25_18p_p40_nat, 1e-12)) * 100.0,
    }
    out.update(_inv_block("copur", wt_s0_copur, wt_s1_copur))
    out.update(_inv_block("comp", wt_s0_comp, wt_s1_comp))
    return out


def _prepare_osse_payload(
    scenario_key: str,
    param_set: str,
    formulation: str,
    A_vax: float,
    day28_gmc: float,
    A_vax_lit: float,
    psi_boost: float,
    sim_s0: Dict[str, np.ndarray],
    sim_s1: Dict[str, np.ndarray],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    pulse_M: Dict[int, np.ndarray],
    kin_prior: Dict[str, float],
    n_trials: int,
    seed: int,
    kin: str = "serion_2008",
) -> Dict[str, object]:
    """Precompute all deterministic inputs for one OSSE scenario (zero oracle)."""
    cal = sim_s0["cal_yr"]
    m19 = (cal >= 2019.0) & (cal < 2020.0)
    di19 = int(np.argmin(np.abs(cal - 2019.5)))
    dec19 = core.compute_dynamic_ppv_age8_day(
        di19, sim_s0["inf_rate"], sim_s0["boost_rate"], psi_boost,
        kernels[kin][100], targets["cohort_grid"],
        targets["age8_node_weights"][2019], b0=B0_BY_CUTOFF[100], recency_days=365,
    )
    steady_ppv_2019 = dec19["ppv_recent_lt1y"]
    inf19_yr = (sim_s0["inf_rate"][m19] * sim_s0["pop"][m19]).sum(axis=0) / sim_s0["pop"][m19].mean(axis=0)
    bst19_yr = (sim_s0["boost_rate"][m19] * sim_s0["pop"][m19]).sum(axis=0) / sim_s0["pop"][m19].mean(axis=0)
    prior_inf_share_2019 = inf19_yr / np.maximum(inf19_yr + psi_boost * bst19_yr, 1e-12)

    truth_s0 = compute_wave_multicutoff_truth_pure(sim_s0, kernels, targets, psi_boost=psi_boost, kin=kin)
    truth_s1 = compute_wave_multicutoff_truth_pure(sim_s1, kernels, targets, psi_boost=psi_boost, kin=kin)
    pre25_carry_prior = compute_pre2025_historical_carryover_prior_pure(
        sim_s0, kernels, targets, psi_boost=psi_boost, kin=kin
    )
    reg_vax_s0 = compute_registry_vaccine_residual_expectation_pure(
        cal, targets, is_new_schedule_s1=False, A_vax_lit=A_vax_lit
    )
    reg_vax_s1 = compute_registry_vaccine_residual_expectation_pure(
        cal, targets, is_new_schedule_s1=True, A_vax_lit=A_vax_lit, assumed_6y_cov=0.90
    )

    return {
        "scenario_key": scenario_key,
        "param_set": param_set,
        "booster_formulation": formulation,
        "A_vax": A_vax,
        "day28_gmc_iu_ml": day28_gmc,
        "psi_boost": psi_boost,
        "om100": float(kernels["omega_yr"][kin][100]),
        "om40": float(kernels["omega_yr"][kin][40]),
        "om100_lt1y": float(kernels["omega_lt1y_yr"][kin][100]),
        "truth_s0": truth_s0,
        "truth_s1": truth_s1,
        "pre25_carry_prior": pre25_carry_prior,
        "reg_vax_s0": reg_vax_s0,
        "reg_vax_s1": reg_vax_s1,
        "pulse_M": pulse_M,
        "steady_ppv_2019": steady_ppv_2019,
        "prior_inf_share_2019": prior_inf_share_2019,
        "kin_prior": kin_prior,
        "n_trials": n_trials,
        "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Workstream 4 (u07d): Co-Purified OSSE, Ridge-9 & Booster Mechanism")
    parser.add_argument("--trials", type=int, default=300, help="Monte Carlo OSSE trials per cell (default 300)")
    parser.add_argument("--seed", type=int, default=20261215, help="Master RNG seed (matches u03)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes for OSSE scenarios (<=12)")
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(12, int(args.workers)))

    print("[u07d] Loading China demography, empirical targets, and antibody kernels...", flush=True)
    demo = core.load_china_demography_and_contacts()
    targets = core.load_empirical_targets(demo, use_fulltext_serology=True)
    kernels_comp = core.load_daily_antibody_kernels()
    kernels_copur, vax_meta = build_copurified_kernels(kernels_comp)
    kin_prior = calibrate_analyst_serojump_kinetic_prior()

    print(
        f"[u07d] Co-purified DTaP kernel: A={vax_meta['A_copur']:.2f}, Day-28 GMC={vax_meta['day28_gmc_copur']:.2f} IU/mL, "
        f"omega_100={vax_meta['omega_vax_100_yr_trapz']:.4f} yr, omega_40={vax_meta['omega_vax_40_yr_trapz']:.4f} yr",
        flush=True,
    )

    lm_df = pd.read_csv(OUT_DIR / "u02_landmark_5d_generative_mle.csv")
    grid_df = pd.read_csv(OUT_DIR / "u02_orthogonal_4d_grid_results.csv").sort_values("rank_profiled").reset_index(drop=True)
    ridge9_df = grid_df[grid_df["rank_profiled"] <= 9].copy().reset_index(drop=True)
    assert len(ridge9_df) == 9, f"Expected 9 ridge cells, found {len(ridge9_df)}"

    row_rank8 = lm_df.iloc[0]  # Ridge Rank 8: D_R=50, eta=0.70, psi=0.70 (used in existing u03 Table 1)
    row_rank1 = lm_df.iloc[1]  # Rank 1 Global MLE: D_R=80, eta=0.95, psi=1.00
    assert float(row_rank8["dr_yr"]) == 50.0 and float(row_rank8["eta"]) == 0.70 and float(row_rank8["psi_boost"]) == 0.70
    assert float(row_rank1["dr_yr"]) == 80.0 and float(row_rank1["eta"]) == 0.95 and float(row_rank1["psi_boost"]) == 1.00

    # -----------------------------------------------------------------------
    # Analysis 3: Full 9-Cell 95% Confidence Ridge Schedule-Impact & Booster-Inversion Sweep
    # -----------------------------------------------------------------------
    print("[u07d] Running Analysis 3: Full 9-cell 95% confidence ridge sweep (S0 vs S1 through 2032)...", flush=True)
    ridge_rows = []
    cached_sims: Dict[int, Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = {}

    for r in ridge9_df.itertuples(index=False):
        rk = int(r.rank_profiled)
        sim0 = core.run_sveiars_model(
            float(r.beta0), float(r.pre_scale), float(r.r20), float(r.r21), float(r.r23),
            demo, dr_yr=float(r.dr_yr), eta_b=float(r.eta),
            s_W=core.S_W_BASE, rho_A=core.RHO_A_BASE,
            end_year=2033, enable_2025_switch=False,
        )
        sim1 = core.run_sveiars_model(
            float(r.beta0), float(r.pre_scale), float(r.r20), float(r.r21), float(r.r23),
            demo, dr_yr=float(r.dr_yr), eta_b=float(r.eta),
            s_W=core.S_W_BASE, rho_A=core.RHO_A_BASE,
            end_year=2033, enable_2025_switch=True, switch_year=2025.0, booster_6y_cov=0.92,
        )
        cached_sims[rk] = (sim0, sim1)

        wt0_copur = compute_wave_multicutoff_truth_pure(sim0, kernels_copur, targets, psi_boost=float(r.psi_boost))
        wt1_copur = compute_wave_multicutoff_truth_pure(sim1, kernels_copur, targets, psi_boost=float(r.psi_boost))
        wt0_comp = compute_wave_multicutoff_truth_pure(sim0, kernels_comp, targets, psi_boost=float(r.psi_boost))
        wt1_comp = compute_wave_multicutoff_truth_pure(sim1, kernels_comp, targets, psi_boost=float(r.psi_boost))

        metrics = compute_schedule_and_inversion_metrics(
            sim0, sim1, wt0_copur, wt1_copur, wt0_comp, wt1_comp, targets
        )
        ridge_rows.append({
            "rank_profiled": rk,
            "dr_yr": float(r.dr_yr),
            "eta": float(r.eta),
            "psi_boost": float(r.psi_boost),
            "kernel": str(r.kernel),
            "beta0": float(r.beta0),
            "R0": float(r.R0),
            "pre_scale": float(r.pre_scale),
            "r20": float(r.r20),
            "r21": float(r.r21),
            "r23": float(r.r23),
            "ll_joint_profiled": float(r.ll_joint_profiled),
            "delta_ll_profiled": float(r.delta_ll_profiled),
            "akaike_weight_profiled": float(r.akaike_weight_profiled),
            **metrics,
        })

    ridge9_out = pd.DataFrame(ridge_rows)
    assert not ridge9_out.isna().any().any(), "NaN detected in u07d_ridge9_schedule_and_inversion.csv!"
    ridge9_out.to_csv(OUT_DIR / "u07d_ridge9_schedule_and_inversion.csv", index=False)
    print(f"[u07d] Analysis 3 complete ({time.time() - t0:.1f}s elapsed).", flush=True)

    # -----------------------------------------------------------------------
    # Analysis 4: 6-Year Booster Protection Mechanism Sensitivity (`f_ster_5th` x `booster_6y_cov`)
    # -----------------------------------------------------------------------
    print("[u07d] Running Analysis 4: 6-year booster mechanism sensitivity (f_ster_5th x uptake)...", flush=True)
    # Verify exact match of run_sveiars_model_fster(..., f_ster_5th=0.55) against core.run_sveiars_model
    sim1_rank1_core = cached_sims[1][1]
    sim1_rank1_fster_chk = run_sveiars_model_fster(
        float(row_rank1["beta0"]), float(row_rank1["pre_scale"]),
        float(row_rank1["r20"]), float(row_rank1["r21"]), float(row_rank1["r23"]),
        demo, dr_yr=float(row_rank1["dr_yr"]), eta_b=float(row_rank1["eta"]),
        end_year=2033, enable_2025_switch=True, switch_year=2025.0,
        booster_6y_cov=0.92, f_ster_5th=0.55,
    )
    fster_verify_max_diff = float(np.max(np.abs(sim1_rank1_core["inf_rate"] - sim1_rank1_fster_chk["inf_rate"])))
    assert fster_verify_max_diff < 1e-14, f"f_ster_5th=0.55 solver mismatch: {fster_verify_max_diff}"
    print(f"[u07d] Verified f_ster_5th=0.55 ODE solver matches core identically (max diff = {fster_verify_max_diff:.2e}).", flush=True)

    mech_labels = {
        0.00: "purely_leaky",
        0.25: "low_sterilizing_hybrid",
        0.55: "baseline_hybrid",
        1.00: "all_or_nothing_sterilizing",
    }
    mech_rows = []
    for p_label, rk_id, p_row in [
        ("Rank1_Global_MLE_dr80_eta0.95_psi1.00", 1, row_rank1),
        ("Ridge_Rank8_dr50_eta0.70_psi0.70", 8, row_rank8),
    ]:
        sim0 = cached_sims[rk_id][0]
        psi_b = float(p_row["psi_boost"])
        wt0_copur = compute_wave_multicutoff_truth_pure(sim0, kernels_copur, targets, psi_boost=psi_b)
        wt0_comp = compute_wave_multicutoff_truth_pure(sim0, kernels_comp, targets, psi_boost=psi_b)
        for cov6 in (0.80, 0.92):
            for f_ster in (0.00, 0.25, 0.55, 1.00):
                sim1_m = run_sveiars_model_fster(
                    float(p_row["beta0"]), float(p_row["pre_scale"]),
                    float(p_row["r20"]), float(p_row["r21"]), float(p_row["r23"]),
                    demo, dr_yr=float(p_row["dr_yr"]), eta_b=float(p_row["eta"]),
                    end_year=2033, enable_2025_switch=True, switch_year=2025.0,
                    booster_6y_cov=cov6, f_ster_5th=f_ster,
                )
                wt1_copur = compute_wave_multicutoff_truth_pure(sim1_m, kernels_copur, targets, psi_boost=psi_b)
                wt1_comp = compute_wave_multicutoff_truth_pure(sim1_m, kernels_comp, targets, psi_boost=psi_b)
                metrics = compute_schedule_and_inversion_metrics(
                    sim0, sim1_m, wt0_copur, wt1_copur, wt0_comp, wt1_comp, targets
                )
                mech_rows.append({
                    "param_set": p_label,
                    "rank_profiled": rk_id,
                    "dr_yr": float(p_row["dr_yr"]),
                    "eta": float(p_row["eta"]),
                    "psi_boost": psi_b,
                    "booster_6y_cov": cov6,
                    "f_ster_5th": f_ster,
                    "mechanism_label": mech_labels[f_ster],
                    **metrics,
                })

    mech_out = pd.DataFrame(mech_rows)
    assert not mech_out.isna().any().any(), "NaN detected in u07d_booster_mechanism_sensitivity.csv!"
    mech_out.to_csv(OUT_DIR / "u07d_booster_mechanism_sensitivity.csv", index=False)
    print(f"[u07d] Analysis 4 complete ({time.time() - t0:.1f}s elapsed).", flush=True)

    # -----------------------------------------------------------------------
    # Analyses 1 & 2: Full 300-Trial Blinded Zero-Oracle OSSE (Parallelized across 4 scenarios)
    # -----------------------------------------------------------------------
    print(
        f"[u07d] Preparing 4 OSSE scenarios ({args.trials} trials each, seed={args.seed}, workers={n_workers})...",
        flush=True,
    )
    sim0_r1, sim1_r1 = cached_sims[1]
    sim0_r8, sim1_r8 = cached_sims[8]
    pulse_M = build_lagrangian_annual_pulse_matrices_pure(sim0_r1["cal_yr"], kernels_comp, targets, kin="serion_2008")

    payloads = [
        _prepare_osse_payload(
            scenario_key="copur_rank1",
            param_set="Rank1_Global_MLE_dr80_eta0.95_psi1.00",
            formulation="copurified_DTaP_Tang2025",
            A_vax=A_COPUR,
            day28_gmc=GMC28_COPUR,
            A_vax_lit=A_COPUR * A_LIT_RATIO,
            psi_boost=float(row_rank1["psi_boost"]),
            sim_s0=sim0_r1,
            sim_s1=sim1_r1,
            kernels=kernels_copur,
            targets=targets,
            pulse_M=pulse_M,
            kin_prior=kin_prior,
            n_trials=args.trials,
            seed=args.seed,
        ),
        _prepare_osse_payload(
            scenario_key="copur_rank8",
            param_set="Ridge_Rank8_dr50_eta0.70_psi0.70",
            formulation="copurified_DTaP_Tang2025",
            A_vax=A_COPUR,
            day28_gmc=GMC28_COPUR,
            A_vax_lit=A_COPUR * A_LIT_RATIO,
            psi_boost=float(row_rank8["psi_boost"]),
            sim_s0=sim0_r8,
            sim_s1=sim1_r8,
            kernels=kernels_copur,
            targets=targets,
            pulse_M=pulse_M,
            kin_prior=kin_prior,
            n_trials=args.trials,
            seed=args.seed,
        ),
        _prepare_osse_payload(
            scenario_key="comp_rank1",
            param_set="Rank1_Global_MLE_dr80_eta0.95_psi1.00",
            formulation="component_purified_DTaP",
            A_vax=A_COMP,
            day28_gmc=GMC28_COMP,
            A_vax_lit=310.0,
            psi_boost=float(row_rank1["psi_boost"]),
            sim_s0=sim0_r1,
            sim_s1=sim1_r1,
            kernels=kernels_comp,
            targets=targets,
            pulse_M=pulse_M,
            kin_prior=kin_prior,
            n_trials=args.trials,
            seed=args.seed,
        ),
        _prepare_osse_payload(
            scenario_key="comp_rank8_verify",
            param_set="Ridge_Rank8_dr50_eta0.70_psi0.70",
            formulation="component_purified_DTaP",
            A_vax=A_COMP,
            day28_gmc=GMC28_COMP,
            A_vax_lit=310.0,
            psi_boost=float(row_rank8["psi_boost"]),
            sim_s0=sim0_r8,
            sim_s1=sim1_r8,
            kernels=kernels_comp,
            targets=targets,
            pulse_M=pulse_M,
            kin_prior=kin_prior,
            n_trials=args.trials,
            seed=args.seed,
        ),
    ]

    t_mc = time.time()
    osse_results: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=min(n_workers, len(payloads))) as ex:
            for sc_key, acc_df, pwr_df in ex.map(_run_osse_scenario_worker, payloads):
                osse_results[sc_key] = (acc_df, pwr_df)
                print(f"[u07d] Completed OSSE scenario `{sc_key}` ({time.time() - t_mc:.1f}s).", flush=True)
    else:
        for pl in payloads:
            sc_key, acc_df, pwr_df = _run_osse_scenario_worker(pl)
            osse_results[sc_key] = (acc_df, pwr_df)
            print(f"[u07d] Completed OSSE scenario `{sc_key}` ({time.time() - t_mc:.1f}s).", flush=True)

    # Bit-for-bit verification of refactored OSSE engine vs existing u03 (Ridge Rank 8, Component-Purified)
    verify_u03_acc_max_diff = np.nan
    verify_u03_pwr_max_diff = np.nan
    u03_acc_path = OUT_DIR / "u03_osse_incidence_accuracy.csv"
    u03_pwr_path = OUT_DIR / "u03_osse_policy_power_table.csv"
    if u03_acc_path.is_file() and u03_pwr_path.is_file() and args.trials == 300 and args.seed == 20261215:
        u03_acc = pd.read_csv(u03_acc_path)
        u03_pwr = pd.read_csv(u03_pwr_path)
        chk_acc, chk_pwr = osse_results["comp_rank8_verify"]
        chk_acc6 = chk_acc[chk_acc["design"] != "D1_ge40_single_cutoff_40_xsec"].reset_index(drop=True)
        chk_pwr6 = chk_pwr[chk_pwr["design"] != "D1_ge40_single_cutoff_40_xsec"].reset_index(drop=True)
        num_cols_acc = ["true_mean_100k", "est_mean_100k", "bias_100k", "rel_bias_pct", "rmse_100k", "rel_rmse_pct", "ci95_coverage_pct"]
        num_cols_pwr = [
            "true_rr_S1_over_S0", "est_rr_mean_S1_over_S0", "true_reduction_pct", "est_reduction_mean_pct",
            "reduction_bias_pp", "reduction_rmse_pp", "power_two_sided_alpha05_pct",
            "null_type1_error_pct", "sign_reversal_rr_gt1_pct", "false_alarm_significant_increase_pct",
        ]
        m_acc = u03_acc.merge(chk_acc6, on=["schedule_arm", "sample_size_N", "design", "eval_window", "target_stratum"], suffixes=("_u03", "_u07d"))
        m_pwr = u03_pwr.merge(chk_pwr6, on=["sample_size_N", "design", "target_stratum"], suffixes=("_u03", "_u07d"))
        assert len(m_acc) == len(u03_acc) and len(m_pwr) == len(u03_pwr), "Row mismatch in u03 verification!"
        verify_u03_acc_max_diff = float(max(np.max(np.abs(m_acc[f"{c}_u03"] - m_acc[f"{c}_u07d"])) for c in num_cols_acc))
        verify_u03_pwr_max_diff = float(max(np.max(np.abs(m_pwr[f"{c}_u03"] - m_pwr[f"{c}_u07d"])) for c in num_cols_pwr))
        print(
            f"[u07d] Bit-for-bit u03 verification (Ridge Rank 8, Component-Purified): "
            f"max_acc_diff={verify_u03_acc_max_diff:.2e}, max_pwr_diff={verify_u03_pwr_max_diff:.2e}",
            flush=True,
        )
        assert verify_u03_acc_max_diff < 1e-9 and verify_u03_pwr_max_diff < 1e-9, (
            f"u03 verification failed! acc={verify_u03_acc_max_diff}, pwr={verify_u03_pwr_max_diff}"
        )

    # Save Analysis 1 CSVs (Co-Purified DTaP under BOTH Rank 1 Global MLE and Ridge Rank 8)
    copur_acc = pd.concat([osse_results["copur_rank1"][0], osse_results["copur_rank8"][0]], ignore_index=True)
    copur_pwr = pd.concat([osse_results["copur_rank1"][1], osse_results["copur_rank8"][1]], ignore_index=True)
    assert not copur_acc.isna().any().any(), "NaN detected in u07d_copurified_osse_accuracy.csv!"
    assert not copur_pwr.isna().any().any(), "NaN detected in u07d_copurified_osse_power.csv!"
    copur_acc.to_csv(OUT_DIR / "u07d_copurified_osse_accuracy.csv", index=False)
    copur_pwr.to_csv(OUT_DIR / "u07d_copurified_osse_power.csv", index=False)

    # Save Analysis 2 CSVs (Component-Purified Booster at Rank 1 Global MLE)
    comp_r1_acc, comp_r1_pwr = osse_results["comp_rank1"]
    assert not comp_r1_acc.isna().any().any(), "NaN detected in u07d_rank1_component_osse_accuracy.csv!"
    assert not comp_r1_pwr.isna().any().any(), "NaN detected in u07d_rank1_component_osse_power.csv!"
    comp_r1_acc.to_csv(OUT_DIR / "u07d_rank1_component_osse_accuracy.csv", index=False)
    comp_r1_pwr.to_csv(OUT_DIR / "u07d_rank1_component_osse_power.csv", index=False)

    # -----------------------------------------------------------------------
    # Build Comprehensive Machine-Readable Summary (`u07d_summary.json`)
    # -----------------------------------------------------------------------
    def _n1000_s1_59(df_a: pd.DataFrame) -> List[Dict[str, object]]:
        sub = df_a[
            (df_a["sample_size_N"] == 1000)
            & (df_a["schedule_arm"] == "S1")
            & (df_a["eval_window"] == "full_horizon_2025_2032")
            & (df_a["target_stratum"] == "child_5_9y")
        ]
        return sub[
            ["param_set", "design", "true_mean_100k", "est_mean_100k", "rel_bias_pct", "rel_rmse_pct", "ci95_coverage_pct"]
        ].to_dict(orient="records")

    def _n1000_pwr_59(df_p: pd.DataFrame) -> List[Dict[str, object]]:
        sub = df_p[
            (df_p["sample_size_N"] == 1000)
            & (df_p["target_stratum"] == "policy_effect_5_9y_2027_2032")
        ]
        return sub[
            [
                "param_set", "design", "true_reduction_pct", "est_reduction_mean_pct",
                "est_reduction_median_pct", "ratio_of_means_reduction_pct",
                "power_two_sided_alpha05_pct", "null_type1_error_pct",
                "sign_reversal_rr_gt1_pct", "false_alarm_significant_increase_pct",
            ]
        ].to_dict(orient="records")

    def _range_pair(series: pd.Series, ndigits: int = 2) -> List[float]:
        return [round(float(series.min()), ndigits), round(float(series.max()), ndigits)]

    ridge_ranges = {
        "n_ridge_cells": int(len(ridge9_out)),
        "sym_5_9y_red_pct_range": _range_pair(ridge9_out["sym_5_9y_red_pct"]),
        "sym_5_9y_averted_millions_range": _range_pair(ridge9_out["sym_5_9y_averted"] / 1e6, 3),
        "inf_5_9y_red_pct_range": _range_pair(ridge9_out["inf_5_9y_red_pct"]),
        "inf_5_9y_averted_millions_range": _range_pair(ridge9_out["inf_5_9y_averted"] / 1e6, 3),
        "hosp_0_2m_red_pct_range": _range_pair(ridge9_out["hosp_0_2m_red_pct"]),
        "hosp_0_2m_averted_range": _range_pair(ridge9_out["hosp_0_2m_averted"], 0),
        "hosp_lt1y_red_pct_range": _range_pair(ridge9_out["hosp_lt1y_red_pct"]),
        "hosp_lt1y_averted_range": _range_pair(ridge9_out["hosp_lt1y_averted"], 0),
        "inf_all_red_pct_range": _range_pair(ridge9_out["inf_all_red_pct"]),
        "inf_all_averted_millions_range": _range_pair(ridge9_out["inf_all_averted"] / 1e6, 3),
        "inf_5_9y_2027_2032_chg_pct_range": _range_pair(ridge9_out["inf_5_9y_2027_2032_chg_pct"]),
        "copur_p100_raw_chg_pct_range": _range_pair(ridge9_out["copur_p100_raw_chg_pct"]),
        "copur_p40_raw_chg_pct_range": _range_pair(ridge9_out["copur_p40_raw_chg_pct"]),
        "comp_p100_raw_chg_pct_range": _range_pair(ridge9_out["comp_p100_raw_chg_pct"]),
        "comp_p40_raw_chg_pct_range": _range_pair(ridge9_out["comp_p40_raw_chg_pct"]),
        "s0_2025_5_17y_p100_nat_pct_range": _range_pair(ridge9_out["s0_2025_5_17y_p100_nat_pct"]),
        "s0_2025_5_17y_p40_nat_pct_range": _range_pair(ridge9_out["s0_2025_5_17y_p40_nat_pct"]),
        "s0_2025_5_17y_intermed_share_pct_range": _range_pair(ridge9_out["s0_2025_5_17y_intermed_share_pct"], 1),
        "s0_2025_18plus_p100_nat_pct_range": _range_pair(ridge9_out["s0_2025_18plus_p100_nat_pct"]),
        "s0_2025_18plus_p40_nat_pct_range": _range_pair(ridge9_out["s0_2025_18plus_p40_nat_pct"]),
    }

    elapsed = round(time.time() - t0, 2)
    summary = {
        "module": "u07d_copurified_osse_reconciliation",
        "runtime_sec": elapsed,
        "n_monte_carlo_trials": int(args.trials),
        "seed": int(args.seed),
        "sample_sizes_per_wave": SAMPLE_SIZES,
        "booster_kernel_parameters": {
            "component_purified": {
                "A": A_COMP,
                "day28_gmc_iu_ml": round(GMC28_COMP, 2),
                "alpha": VAX_ALPHA,
                "tau0_d": VAX_TAU0,
                "sigma_ln": VAX_SIG,
                "omega_vax_100_yr": round(vax_meta["omega_vax_100_comp_yr_trapz"], 4),
                "omega_vax_40_yr": round(vax_meta["omega_vax_40_comp_yr_trapz"], 4),
                "analyst_d3_A_lit": 310.0,
            },
            "copurified_DTaP_Tang2025": {
                "A": round(A_COPUR, 2),
                "day28_gmc_iu_ml": GMC28_COPUR,
                "alpha": VAX_ALPHA,
                "tau0_d": VAX_TAU0,
                "sigma_ln": VAX_SIG,
                "omega_vax_100_yr": round(vax_meta["omega_vax_100_yr_trapz"], 4),
                "omega_vax_40_yr": round(vax_meta["omega_vax_40_yr_trapz"], 4),
                "analyst_d3_A_lit": round(A_COPUR * A_LIT_RATIO, 2),
            },
        },
        "verification": {
            "zero_nans_all_outputs": True,
            "fster_055_vs_core_max_abs_diff": fster_verify_max_diff,
            "u03_bit_for_bit_acc_max_diff": None if np.isnan(verify_u03_acc_max_diff) else verify_u03_acc_max_diff,
            "u03_bit_for_bit_pwr_max_diff": None if np.isnan(verify_u03_pwr_max_diff) else verify_u03_pwr_max_diff,
        },
        "analysis1_copurified_osse_N1000_S1_5_9y_accuracy": _n1000_s1_59(copur_acc),
        "analysis1_copurified_osse_N1000_5_9y_policy_power": _n1000_pwr_59(copur_pwr),
        "analysis2_rank1_component_osse_N1000_S1_5_9y_accuracy": _n1000_s1_59(comp_r1_acc),
        "analysis2_rank1_component_osse_N1000_5_9y_policy_power": _n1000_pwr_59(comp_r1_pwr),
        "analysis3_ridge9_summary_ranges": ridge_ranges,
        "analysis3_ridge9_cells": ridge9_out.to_dict(orient="records"),
        "analysis4_booster_mechanism_sensitivity": mech_out.to_dict(orient="records"),
    }
    with (OUT_DIR / "u07d_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[u07d] ALL 4 ANALYSES COMPLETE in {elapsed:.1f}s! Zero NaNs verified across all outputs.", flush=True)
    print("\n=== ANALYSIS 3: 9-CELL RIDGE RANGES ===")
    print(json.dumps(ridge_ranges, indent=2))
    print("\n=== ANALYSIS 1 (CO-PURIFIED, N=1000, 5-9y POLICY CONTRAST) ===")
    print(
        copur_pwr[(copur_pwr["sample_size_N"] == 1000) & (copur_pwr["target_stratum"] == "policy_effect_5_9y_2027_2032")][
            ["param_set", "design", "true_reduction_pct", "est_reduction_mean_pct", "power_two_sided_alpha05_pct", "sign_reversal_rr_gt1_pct", "false_alarm_significant_increase_pct"]
        ].to_string(index=False)
    )
    print("\n=== ANALYSIS 2 (RANK 1 COMPONENT-PURIFIED, N=1000, 5-9y POLICY CONTRAST) ===")
    print(
        comp_r1_pwr[(comp_r1_pwr["sample_size_N"] == 1000) & (comp_r1_pwr["target_stratum"] == "policy_effect_5_9y_2027_2032")][
            ["design", "true_reduction_pct", "est_reduction_mean_pct", "power_two_sided_alpha05_pct", "sign_reversal_rr_gt1_pct", "false_alarm_significant_increase_pct"]
        ].to_string(index=False)
    )
    print("\n=== ANALYSIS 4 (BOOSTER MECHANISM SENSITIVITY) ===")
    print(
        mech_out[
            [
                "param_set", "booster_6y_cov", "f_ster_5th", "mechanism_label",
                "inf_5_9y_red_pct", "hosp_0_2m_red_pct", "hosp_lt1y_red_pct",
                "copur_p100_raw_chg_pct", "copur_p40_raw_chg_pct",
                "comp_p100_raw_chg_pct", "comp_p40_raw_chg_pct",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
