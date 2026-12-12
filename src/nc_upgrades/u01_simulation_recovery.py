#!/usr/bin/env python3
"""
NC Upgrade Module 1 (`u01_simulation_recovery.py`):
Non-Equilibrium Serodynamics & Dynamic PPV Simulation-Recovery Benchmark (for NC Fig 2).

Refactored for Zero-Oracle Rigor & Epistemic Transparency:
  1. Generates synthetic ground-truth pandemic-to-resurgence trajectories (2010–2025, spun up
     from 1955: pre-pandemic endemic -> 3-yr COVID-19 PHSM suppression -> 2024 resurgence wave
     -> 2025 post-peak susceptible-exhaustion collapse) using the 8-age-group SVEIARS–SIRWS ODE
     coupled with the 163-node Lagrangian daily antibody convolution.
  2. Computes exact closed-form Aumann–Shapley 4-way Dynamic PPV attribution:
         p(x, t; c) = 1 - exp(-(Lambda_inf_<1y + Lambda_inf_1_10y + Lambda_boost + Lambda_b0))
     extending Domenech de Cellès et al. (Nature Communications 2025) from endemic steady state
     into non-equilibrium epidemic suppression, resurgence, and post-peak waves.
  3. Benchmarks FIVE estimators across M Monte Carlo realizations of noisy synthetic multi-province
     age-stratified serosurveys (Beta-Binomial) and monthly statutory notifications (NB2), with
     ZERO ground-truth dispersion or starting-point leakage:
       (E1) Static serocatalytic estimator: p = b0 + (1 - b0)*(1 - exp(-lambda * Omega(c))),
       (E2) Steady-state boosting-adjusted estimator (constant endemic PPV correction a la
            Domenech de Cellès et al. 2025 — granted exact endemic PPV as an upper-bound baseline),
       (E3) Eulerian fixed-age non-equilibrium convolution (joint NB2+BB MLE ignoring birth-cohort
            aging and pre-birth exposure truncation),
       (E4) Well-specified Lagrangian birth-cohort SVEIARS–SIRWS joint deconvolution (isolating
            cohort-convolution accuracy vs E3 when immune kinetics are known, with dispersion
            parameters kappa_NB and M_BB estimated blindly from observed data),
       (E5) Blind Epistemic-Prior Lagrangian deconvolution (ZERO knowledge of true D_R, eta_b,
            psi_boost, b0, kappa_NB, or M_BB: draws misspecified structural immune priors from
            wide literature ranges [D_R in 20..65y, eta_b in 0.35..0.90, psi_boost in 0.40..1.00,
            b0 in 0.001..0.005] and profiles over a 3-point prior ensemble per replicate).
  4. Executes a genuine Structural Misspecification / Anti-Inverse-Crime Benchmark (E6):
     generates synthetic ground truth from a structurally perturbed data-generating process
     incorporating (a) age-varying boosting efficiency (eta_b = 0.45 for <18y, 0.85 for >=18y),
     (b) a time-compressed faster-decaying antibody kernel K_c(1.22*tau) (~18% shorter mean dwell)
     with elevated nonspecific background b0 = 0.0040, and (c) non-stationary AR(1) multiplicative
     reporting drift (rho = 0.75, marginal sd = 0.18) on monthly notifications, then strips all
     truth and evaluates E1_struct_misspec_static, E2_struct_misspec_const_ppv, and
     E6_lagrangian_structural_misspec (unperturbed uniform-eta_b Lagrangian inverter with standard
     serion_2008_scaled kernel and blind uniform priors).

Outputs saved to `results/nc_upgrades/u01_*`.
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
from scipy import optimize

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from nc_upgrades import nc_model_core as core

# Ground-truth mechanistic & observation parameters (NEVER accessed inside E3/E4/E5 optimizers!)
TRUE_CONFIG = {
    "kinetics": "serion_2008_scaled",
    "dr_yr": 33.5,
    "eta_b": 0.70,
    "s_W": 0.35,
    "rho_A": 0.35,
    "psi_boost": 0.85,
    "b0": 0.0025,
    "beta0": 0.0545,
    "pre_scale": 0.90,
    "r20": 0.485,
    "r21": 0.148,
    "r23": 0.540,
    # Monotone 4-era log reporting capture gamma_rho (held strictly constant after May 2024)
    "rho_coefs": (-8.24, 1.13, 1.46, 0.69, 1.00),
    "kappa_nb_true": 12.0,
    "m_bb_true": 140.0,
}

# Structurally perturbed ground-truth config for Anti-Inverse-Crime Benchmark (E6)
# (NEVER accessed inside _fit_dynamic_estimator, _fit_blind_epistemic_ensemble, or E6 workers!)
STRUCT_MISSPEC_CONFIG = {
    "kinetics_base": "serion_2008_scaled",
    "dr_yr": 33.5,
    "eta_b_lt18": 0.45,
    "eta_b_ge18": 0.85,
    "eta_b_age_vec": (0.45, 0.45, 0.45, 0.45, 0.45, 0.85, 0.85, 0.85),
    "s_W": 0.35,
    "rho_A": 0.35,
    "psi_boost": 0.85,
    "kernel_time_compression": 1.22,
    "b0_perturbed": 0.0040,
    "beta0": 0.0545,
    "pre_scale": 0.90,
    "r20": 0.485,
    "r21": 0.148,
    "r23": 0.540,
    "rho_coefs": (-8.24, 1.13, 1.46, 0.69, 1.00),
    "reporting_ar1_rho": 0.75,
    "reporting_ar1_sd": 0.18,
    "kappa_nb_true": 12.0,
    "m_bb_true": 140.0,
}

_SIGMA_LOCAL = float(core.SIGMA)
_GAMMA_I_LOCAL = float(core.GAMMA_I)
_GAMMA_A_LOCAL = float(core.GAMMA_A)
_W_VAX_LOCAL = float(core.W_VAX)
_SEAS_AMP_LOCAL = float(core.SEAS_AMP)
_SEAS_PHASE_LOCAL = float(core.SEAS_PHASE)
_IMPORT_RATE_LOCAL = float(core.IMPORT_RATE_PER_100K_YR)


@nb.njit(cache=True)
def _rhs_sveiars_age_eta_nb(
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
    eta_b_vec: np.ndarray,
    s_W: float,
    C_h: np.ndarray,
    C_s: np.ndarray,
    C_w: np.ndarray,
    yrs: np.ndarray,
    p_wpp: np.ndarray,
    b_wpp: np.ndarray,
    vcov_s0: np.ndarray,
    tdist_s0: np.ndarray,
    sus_orig: np.ndarray,
    inf_orig: np.ndarray,
    p_sym_8x7: np.ndarray,
    aging_rate: np.ndarray,
    imp_age_w: np.ndarray,
):
    """Local SVEIARS-SIRWS ODE RHS with age-varying boosting efficiency eta_b_vec[a]
    for the E6 structural misspecification (anti-inverse-crime) synthetic DGP."""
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

    # 3-phase PHSM multiplier
    if cal_yr < 2020.06:
        ms, mo = 1.0, 1.0
    elif cal_yr < 2020.42:
        ms = max(0.05, 1.0 - r20 - 0.15)
        mo = max(0.05, 1.0 - r20)
    elif cal_yr < 2022.75:
        mv = max(0.05, 1.0 - r21)
        ms, mo = mv, mv
    elif cal_yr < 2023.17:
        ms = max(0.05, 1.0 - r23 - 0.10)
        mo = max(0.05, 1.0 - r23)
    elif cal_yr < 2023.58:
        pr = (cal_yr - 2023.17) / 0.41
        bs = max(0.05, 1.0 - r23 - 0.10)
        bo = max(0.05, 1.0 - r23)
        ms = bs + (1.0 - bs) * pr
        mo = bo + (1.0 - bo) * pr
    else:
        ms, mo = 1.0, 1.0

    # Pre-2020 smooth transition ramp
    if cal_yr <= 2016.5:
        pm = pre_scale
    elif cal_yr >= 2019.9:
        pm = 1.0
    else:
        u = (cal_yr - 2016.5) / 3.4
        pm = pre_scale + (1.0 - pre_scale) * 0.5 * (1.0 - math.cos(math.pi * u))

    seas = 1.0 + _SEAS_AMP_LOCAL * math.cos(2.0 * math.pi * (doy - _SEAS_PHASE_LOCAL) / 365.25)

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
            acc += (C_h[a, bb] + ms * C_s[a, bb] + mo * C_w[a, bb]) * J_tot[bb]
        v = beta0 * pm * seas * acc
        lam[a] = v if v > 0.0 else 0.0

    tp = 0.0
    for a in range(8):
        tp += N[a]
    ib = tp * _IMPORT_RATE_LOCAL / 1.0e5 / 365.25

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

        eb_a = eta_b_vec[a]
        bsf = eb_a * lam[a] * wv
        bkf = (1.0 - eb_a) * s_W * lam[a] * wv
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
            pr = _SIGMA_LOCAL * ev
            dY[a, 7 + o] += fao + uao + (bkf if o == 0 else 0.0) - pr

            syo = p_sym_8x7[a, o] * pr
            asyo = (1.0 - p_sym_8x7[a, o]) * pr
            sfa += syo
            dY[a, 14 + o] += syo - _GAMMA_I_LOCAL * iv
            dY[a, 21 + o] += asyo - _GAMMA_A_LOCAL * av
            rca += _GAMMA_I_LOCAL * iv + _GAMMA_A_LOCAL * av

        inf_inc[a] = ifa
        sym_inc[a] = sfa

        for ri in (1, 3, 5):
            vr = st[a, ri] if st[a, ri] > 0.0 else 0.0
            vw = st[a, ri + 1] if st[a, ri + 1] > 0.0 else 0.0
            frw = _W_VAX_LOCAL * vr
            fws = _W_VAX_LOCAL * vw
            dY[a, ri] -= frw
            dY[a, ri + 1] += frw - fws
            dY[a, 0] += fws

        dY[a, 28] += rca - alpha_r * rv + bsf
        dY[a, 29] += alpha_r * rv - alpha_w * wv - bsf - bkf
        dY[a, 0] += alpha_w * wv

        if vcov_s0[a] > 0.0:
            td = 0.0
            defs = np.zeros(7, dtype=np.float64)
            for o in range(1, 7):
                if tdist_s0[a, o] > 0.0:
                    des = N[a] * vcov_s0[a] * tdist_s0[a, o]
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

    return dY, lam, inf_inc, bst_inc, sym_inc, N


@nb.njit(cache=True)
def _integrate_sveiars_age_eta_nb(
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    dr_yr: float,
    rho_A: float,
    eta_b_vec: np.ndarray,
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
    vcov_s0: np.ndarray,
    tdist_s0: np.ndarray,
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
    rec_pop = np.zeros((n_rec, 8), dtype=np.float64)
    rec_lam = np.zeros((n_rec, 8), dtype=np.float64)

    cur_t = 0.0
    next_rec_d = float(rec_start_day)
    ridx = 0

    for step in range(n_steps + 1):
        cy = start_year + cur_t / 365.25
        doy = cur_t % 365.25

        if cur_t >= next_rec_d - 1e-9 and ridx < n_rec:
            _, lam0, inf0, bst0, sym0, N0 = _rhs_sveiars_age_eta_nb(
                cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b_vec, s_W,
                C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov_s0, tdist_s0,
                sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
            )
            rec_cal[ridx] = cy
            for a in range(8):
                rec_inf[ridx, a] = inf0[a] / N0[a]
                rec_bst[ridx, a] = bst0[a] / N0[a]
                rec_sym[ridx, a] = sym0[a] / N0[a]
                rec_pop[ridx, a] = N0[a]
                rec_lam[ridx, a] = lam0[a]
            ridx += 1
            next_rec_d += 1.0

        if step == n_steps:
            break

        k1, _, _, _, _, _ = _rhs_sveiars_age_eta_nb(
            cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b_vec, s_W,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov_s0, tdist_s0,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        tm = cur_t + 0.5 * dt_days
        cm = start_year + tm / 365.25
        dm = tm % 365.25
        k2, _, _, _, _, _ = _rhs_sveiars_age_eta_nb(
            cm, dm, Y + 0.5 * dt_days * k1, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b_vec, s_W,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov_s0, tdist_s0,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        k3, _, _, _, _, _ = _rhs_sveiars_age_eta_nb(
            cm, dm, Y + 0.5 * dt_days * k2, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b_vec, s_W,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov_s0, tdist_s0,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        te = cur_t + dt_days
        ce = start_year + te / 365.25
        de = te % 365.25
        k4, _, _, _, _, _ = _rhs_sveiars_age_eta_nb(
            ce, de, Y + dt_days * k3, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b_vec, s_W,
            C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov_s0, tdist_s0,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        Y = Y + (dt_days / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        for a in range(8):
            for j in range(30):
                if Y[a, j] < 0.0:
                    Y[a, j] = 0.0
        cur_t = te

    return (
        rec_cal[:ridx], rec_inf[:ridx], rec_bst[:ridx],
        rec_sym[:ridx], rec_pop[:ridx], rec_lam[:ridx],
    )


def run_sveiars_age_eta_model(
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    demo: Dict[str, object],
    eta_b_age_vec: np.ndarray,
    *,
    dr_yr: float = 33.5,
    rho_A: float = core.RHO_A_BASE,
    s_W: float = core.S_W_BASE,
    dt_days: float = 1.0,
    start_year: int = 1955,
    end_year: int = 2026,
    record_start_year: int = 1999,
) -> Dict[str, np.ndarray]:
    """Run local RK4 SVEIARS-SIRWS ODE with age-varying boosting efficiency vector eta_b_age_vec (len 8)."""
    eb_arr = np.asarray(eta_b_age_vec, dtype=np.float64)
    assert eb_arr.shape == (core.N_AGE,)
    cal, inf, bst, sym, pop, lam = _integrate_sveiars_age_eta_nb(
        float(beta0), float(pre_scale), float(r20), float(r21), float(r23),
        float(dr_yr), float(rho_A), eb_arr, float(s_W),
        float(dt_days), int(start_year), int(end_year), int(record_start_year),
        demo["C_home"], demo["C_school"], demo["C_work_other"],
        demo["years"], demo["pop_by_yr"], demo["births_by_yr"],
        core.VAX_COV_S0, core.TGT_DIST_S0,
        core.SUS_ORIG, core.INF_ORIG, core.P_SYM_8x7, core.AGING_RATE, core.IMPORT_AGE_W,
    )
    return {
        "cal_yr": cal,
        "inf_rate": inf,
        "boost_rate": bst,
        "sym_rate": sym,
        "pop": pop,
        "lam": lam,
    }


def build_perturbed_antibody_kernels(
    kernels: Dict[str, object],
    *,
    base_kinetics: str = "serion_2008_scaled",
    time_compression: float = 1.22,
) -> Dict[int, np.ndarray]:
    """Time-compressed faster antibody decay kernel K_pert_c(tau) = K_c(time_compression * tau)
    so mean exceedance dwell time is shortened by ~(1 - 1/time_compression) (~18% for 1.22)."""
    base_dict = kernels[base_kinetics]
    grid_d = np.arange(0, len(base_dict[100]), dtype=np.float64)
    pert: Dict[int, np.ndarray] = {}
    for c, k_std in base_dict.items():
        k_p = np.interp(float(time_compression) * grid_d, grid_d, k_std, left=0.0, right=0.0)
        k_p[0] = 0.0
        pert[int(c)] = k_p
    return pert


def build_struct_misspec_serosurvey_design(
    sim_misspec: Dict[str, np.ndarray],
    pert_kernels: Dict[int, np.ndarray],
    targets: Dict[str, object],
    *,
    psi_boost: float,
    b0_perturbed: float,
) -> List[Dict[str, object]]:
    """Construct synthetic serosurvey template under structurally perturbed DGP (age-varying eta_b,
    faster time-compressed antibody decay kernel, and elevated nonspecific background b0)."""
    cal = sim_misspec["cal_yr"]
    sr_true = sim_misspec["inf_rate"] + float(psi_boost) * sim_misspec["boost_rate"]
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]

    template: List[Dict[str, object]] = []
    for ep_key, s_yr, wpp_yr in BENCHMARK_EPOCHS:
        di = int(np.argmin(np.abs(cal - s_yr)))
        p_nodes_100 = core.convolve_cohort_nodes_day(
            di, sr_true, pert_kernels[100], cohort_grid, b0=b0_perturbed
        )
        p_eul_100 = core.convolve_eulerian_day(di, sr_true, pert_kernels[100], b0=b0_perturbed)
        for a in range(core.N_AGE):
            n_samp = 450.0 if a < 2 else 800.0
            nw = age8_w[wpp_yr][a]
            w8 = np.zeros(core.N_AGE, dtype=np.float64)
            w8[a] = 1.0
            template.append({
                "obs_id": f"MISSPEC_{ep_key}_a{a}_{core.AGE_KEYS[a]}_c100",
                "epoch_key": ep_key,
                "year_int": wpp_yr,
                "survey_yr": s_yr,
                "wpp_yr": wpp_yr,
                "age_idx": a,
                "age_key": core.AGE_KEYS[a],
                "age_lo": float(core.AGE_BIN_EDGES[a]),
                "age_hi": float(core.AGE_BIN_EDGES[a + 1]),
                "cutoff": 100,
                "n_tot": n_samp,
                "p_true": float(np.dot(nw, p_nodes_100)),
                "p_eulerian_at_truth": float(p_eul_100[a]),
                "weights": w8,
                "node_weights": nw,
                "is_primary_c100": True,
            })

    for ep_key, s_yr, wpp_yr in [
        ("2019_endemic_base", 2019.50, 2019),
        ("2024_resurgence_peak", 2024.55, 2024),
    ]:
        di = int(np.argmin(np.abs(cal - s_yr)))
        for cut in (40, 80):
            p_nodes_c = core.convolve_cohort_nodes_day(
                di, sr_true, pert_kernels[cut], cohort_grid, b0=b0_perturbed
            )
            p_eul_c = core.convolve_eulerian_day(di, sr_true, pert_kernels[cut], b0=b0_perturbed)
            for a in (3, 4, 5, 6):
                nw = age8_w[wpp_yr][a]
                w8 = np.zeros(core.N_AGE, dtype=np.float64)
                w8[a] = 1.0
                template.append({
                    "obs_id": f"MISSPEC_{ep_key}_a{a}_{core.AGE_KEYS[a]}_c{cut}",
                    "epoch_key": ep_key,
                    "year_int": wpp_yr,
                    "survey_yr": s_yr,
                    "wpp_yr": wpp_yr,
                    "age_idx": a,
                    "age_key": core.AGE_KEYS[a],
                    "age_lo": float(core.AGE_BIN_EDGES[a]),
                    "age_hi": float(core.AGE_BIN_EDGES[a + 1]),
                    "cutoff": cut,
                    "n_tot": 600.0,
                    "p_true": float(np.dot(nw, p_nodes_c)),
                    "p_eulerian_at_truth": float(p_eul_c[a]),
                    "weights": w8,
                    "node_weights": nw,
                    "is_primary_c100": False,
                })
    return template


def sample_struct_misspec_dataset(
    rng: np.random.Generator,
    template: List[Dict[str, object]],
    mu_mo_base: np.ndarray,
) -> Tuple[List[Dict[str, object]], np.ndarray, List[Dict[str, float]]]:
    """Draw one noisy structurally-perturbed realization:
      - Beta-Binomial serosurveys (with all ground-truth fields stripped),
      - NB2 monthly notifications modulated by non-stationary AR(1) multiplicative reporting drift
        (rho=0.75, marginal sd=0.18), violating both monotonicity and post-May-2024 constancy,
      - Independent blind Uniform epistemic priors for E6 (zero access to truth)."""
    m_bb = float(STRUCT_MISSPEC_CONFIG["m_bb_true"])
    sero_obs: List[Dict[str, object]] = []
    for rec in template:
        n_i = int(round(rec["n_tot"]))
        p_i = float(np.clip(rec["p_true"], 1e-6, 1.0 - 1e-6))
        p_draw = rng.beta(m_bb * p_i, m_bb * (1.0 - p_i))
        k_i = int(rng.binomial(n_i, p_draw))
        r_clean = {
            k: v
            for k, v in dict(rec).items()
            if k not in ("p_true", "p_eulerian_at_truth")
        }
        r_clean["k_pos"] = float(k_i)
        r_clean["obs_pct"] = 100.0 * k_i / n_i
        sero_obs.append(r_clean)

    # Non-stationary AR(1) multiplicative reporting drift on monthly statutory notifications
    ar_rho = float(STRUCT_MISSPEC_CONFIG["reporting_ar1_rho"])
    ar_sd = float(STRUCT_MISSPEC_CONFIG["reporting_ar1_sd"])
    n_mo = len(mu_mo_base)
    u_ar = np.empty(n_mo, dtype=np.float64)
    u_ar[0] = rng.normal(0.0, ar_sd)
    sig_innov = ar_sd * math.sqrt(max(1.0 - ar_rho * ar_rho, 1e-12))
    for t in range(1, n_mo):
        u_ar[t] = ar_rho * u_ar[t - 1] + rng.normal(0.0, sig_innov)
    mu_mo_drifted = mu_mo_base * np.exp(u_ar - 0.5 * ar_sd * ar_sd)

    kp = float(STRUCT_MISSPEC_CONFIG["kappa_nb_true"])
    lam_mo = rng.gamma(shape=kp, scale=np.maximum(mu_mo_drifted, 1e-6) / kp)
    y_mo = rng.poisson(lam_mo).astype(np.float64)

    # Blind Uniform epistemic prior draws (completely independent of STRUCT_MISSPEC_CONFIG)
    blind_priors = []
    for _ in range(3):
        blind_priors.append({
            "dr_yr": float(rng.uniform(20.0, 65.0)),
            "eta_b": float(rng.uniform(0.35, 0.90)),
            "psi_boost": float(rng.uniform(0.40, 1.00)),
            "b0": float(rng.uniform(0.0010, 0.0050)),
        })
    return sero_obs, y_mo, blind_priors

BENCHMARK_EPOCHS = [
    ("2018_endemic_pre", 2018.50, 2018),
    ("2019_endemic_base", 2019.50, 2019),
    ("2021_phsm_suppression", 2021.50, 2021),
    ("2024_resurgence_peak", 2024.55, 2024),
    ("2025_postpeak_trough", 2025.55, 2025),
]

# Uninformed multi-start Latin design over transformed 5D structural space (zero truth reference)
UNCALIBRATED_MULTISTART_GRID = np.array([
    [math.log(0.034), -0.60, -0.50, -0.80, -0.40],
    [math.log(0.041),  0.30,  0.10, -0.20,  0.20],
    [math.log(0.048), -0.20,  0.45,  0.35,  0.70],
    [math.log(0.056),  0.10, -0.10,  0.80,  0.90],
    [math.log(0.064), -0.40,  0.60,  0.10, -0.10],
    [math.log(0.072),  0.50, -0.30,  0.55,  0.40],
    [math.log(0.051),  0.00,  0.20,  1.10,  1.20],
    [math.log(0.060), -0.10,  0.30,  0.60,  1.10],
], dtype=np.float64)


def unpack_structural_theta(th: np.ndarray) -> Tuple[float, float, float, float, float]:
    b = math.exp(float(np.clip(th[0], -4.5, -2.3)))
    pre_s = 0.80 + 0.20 / (1.0 + math.exp(-float(np.clip(th[1], -6.0, 6.0))))
    r20 = 0.30 + 0.32 / (1.0 + math.exp(-float(np.clip(th[2], -6.0, 6.0))))
    r21 = 0.01 + 0.22 / (1.0 + math.exp(-float(np.clip(th[3], -6.0, 6.0))))
    r23 = 0.20 + 0.42 / (1.0 + math.exp(-float(np.clip(th[4], -6.0, 6.0))))
    return b, pre_s, r20, r21, r23


def build_synthetic_serosurvey_design(
    sim_true: Dict[str, np.ndarray],
    kernels: Dict[str, object],
    targets: Dict[str, object],
) -> List[Dict[str, object]]:
    """Construct synthetic multi-province age-stratified serosurvey template:
      - 40 primary strata: 5 benchmark epochs (2018, 2019, 2021, 2024, 2025) x 8 age groups
        at c = 100 IU/mL (N = 800 per stratum, N = 450 for infant bins).
      - 16 auxiliary multi-cutoff strata across 2019 & 2024 at c = 40 and 80 IU/mL in school-age
        and adult cohorts (5-9y, 10-17y, 18-39y, 40-64y; N = 600 per stratum).
    """
    cal = sim_true["cal_yr"]
    sr_true = sim_true["inf_rate"] + TRUE_CONFIG["psi_boost"] * sim_true["boost_rate"]
    kin = TRUE_CONFIG["kinetics"]
    b0 = TRUE_CONFIG["b0"]
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]

    template = []
    for ep_key, s_yr, wpp_yr in BENCHMARK_EPOCHS:
        di = int(np.argmin(np.abs(cal - s_yr)))
        p_nodes_100 = core.convolve_cohort_nodes_day(
            di, sr_true, kernels[kin][100], cohort_grid, b0=b0
        )
        p_eul_100 = core.convolve_eulerian_day(di, sr_true, kernels[kin][100], b0=b0)
        for a in range(core.N_AGE):
            n_samp = 450.0 if a < 2 else 800.0
            nw = age8_w[wpp_yr][a]
            w8 = np.zeros(core.N_AGE, dtype=np.float64)
            w8[a] = 1.0
            p_true = float(np.dot(nw, p_nodes_100))
            template.append({
                "obs_id": f"SYN_{ep_key}_a{a}_{core.AGE_KEYS[a]}_c100",
                "epoch_key": ep_key,
                "year_int": wpp_yr,
                "survey_yr": s_yr,
                "wpp_yr": wpp_yr,
                "age_idx": a,
                "age_key": core.AGE_KEYS[a],
                "age_lo": float(core.AGE_BIN_EDGES[a]),
                "age_hi": float(core.AGE_BIN_EDGES[a + 1]),
                "cutoff": 100,
                "n_tot": n_samp,
                "p_true": p_true,
                "p_eulerian_at_truth": float(p_eul_100[a]),
                "weights": w8,
                "node_weights": nw,
                "is_primary_c100": True,
            })

    for ep_key, s_yr, wpp_yr in [
        ("2019_endemic_base", 2019.50, 2019),
        ("2024_resurgence_peak", 2024.55, 2024),
    ]:
        di = int(np.argmin(np.abs(cal - s_yr)))
        for cut in (40, 80):
            p_nodes_c = core.convolve_cohort_nodes_day(
                di, sr_true, kernels[kin][cut], cohort_grid, b0=b0
            )
            p_eul_c = core.convolve_eulerian_day(di, sr_true, kernels[kin][cut], b0=b0)
            for a in (3, 4, 5, 6):
                nw = age8_w[wpp_yr][a]
                w8 = np.zeros(core.N_AGE, dtype=np.float64)
                w8[a] = 1.0
                p_true = float(np.dot(nw, p_nodes_c))
                template.append({
                    "obs_id": f"SYN_{ep_key}_a{a}_{core.AGE_KEYS[a]}_c{cut}",
                    "epoch_key": ep_key,
                    "year_int": wpp_yr,
                    "survey_yr": s_yr,
                    "wpp_yr": wpp_yr,
                    "age_idx": a,
                    "age_key": core.AGE_KEYS[a],
                    "age_lo": float(core.AGE_BIN_EDGES[a]),
                    "age_hi": float(core.AGE_BIN_EDGES[a + 1]),
                    "cutoff": cut,
                    "n_tot": 600.0,
                    "p_true": p_true,
                    "p_eulerian_at_truth": float(p_eul_c[a]),
                    "weights": w8,
                    "node_weights": nw,
                    "is_primary_c100": False,
                })
    return template


def sample_synthetic_dataset(
    rng: np.random.Generator,
    template: List[Dict[str, object]],
    mu_mo_true: np.ndarray,
) -> Tuple[List[Dict[str, object]], np.ndarray, List[Dict[str, float]]]:
    """Draw one noisy realization of (Beta-Binomial serosurveys, NB2 monthly notifications)
    plus an independent blind epistemic prior ensemble for E5 (with zero access to truth)."""
    m_bb = TRUE_CONFIG["m_bb_true"]
    sero_obs = []
    for rec in template:
        n_i = int(round(rec["n_tot"]))
        p_i = float(np.clip(rec["p_true"], 1e-6, 1.0 - 1e-6))
        p_draw = rng.beta(m_bb * p_i, m_bb * (1.0 - p_i))
        k_i = int(rng.binomial(n_i, p_draw))
        r_copy = dict(rec)
        # Strip ground-truth fields before passing to estimators so zero oracle leakage is structurally guaranteed
        r_clean = {
            k: v
            for k, v in r_copy.items()
            if k not in ("p_true", "p_eulerian_at_truth")
        }
        r_clean["k_pos"] = float(k_i)
        r_clean["obs_pct"] = 100.0 * k_i / n_i
        sero_obs.append(r_clean)

    kp = TRUE_CONFIG["kappa_nb_true"]
    lam_mo = rng.gamma(shape=kp, scale=np.maximum(mu_mo_true, 1e-6) / kp)
    y_mo = rng.poisson(lam_mo).astype(np.float64)

    # Blind epistemic prior draws for E5: wide literature priors independent of TRUE_CONFIG
    blind_priors = []
    for _ in range(3):
        blind_priors.append({
            "dr_yr": float(rng.uniform(20.0, 65.0)),
            "eta_b": float(rng.uniform(0.35, 0.90)),
            "psi_boost": float(rng.uniform(0.40, 1.00)),
            "b0": float(rng.uniform(0.0010, 0.0050)),
        })
    return sero_obs, y_mo, blind_priors


def compute_annual_true_rates(sim: Dict[str, np.ndarray]) -> Dict[int, Dict[str, np.ndarray]]:
    cal = sim["cal_yr"]
    out = {}
    for yr in range(2015, 2026):
        mk = (cal >= yr) & (cal < yr + 1.0)
        pop_a = sim["pop"][mk].mean(axis=0)
        inf_a = (sim["inf_rate"][mk] * sim["pop"][mk]).sum(axis=0)
        bst_a = (sim["boost_rate"][mk] * sim["pop"][mk]).sum(axis=0)
        sym_a = (sim["sym_rate"][mk] * sim["pop"][mk]).sum(axis=0)
        out[yr] = {
            "pop": pop_a,
            "inf_rate_100k": inf_a / pop_a * 1e5,
            "bst_rate_100k": bst_a / pop_a * 1e5,
            "sym_rate_100k": sym_a / pop_a * 1e5,
            "inf_all_100k": float(inf_a.sum() / pop_a.sum() * 1e5),
            "inf_lt10_100k": float(inf_a[:4].sum() / pop_a[:4].sum() * 1e5),
            "inf_ge5_100k": float(inf_a[3:].sum() / pop_a[3:].sum() * 1e5),
            "inf_18_39_100k": float(inf_a[5] / pop_a[5] * 1e5),
        }
    return out


_W_DEMO = None
_W_KERNELS = None
_W_TARGETS = None
_W_MONTH_SLICES = None
_W_DOMENECH_STEADY_PPV = None


def _init_worker(steady_ppv_arr: np.ndarray) -> None:
    global _W_DEMO, _W_KERNELS, _W_TARGETS, _W_MONTH_SLICES, _W_DOMENECH_STEADY_PPV
    _W_DEMO = core.load_china_demography_and_contacts()
    _W_KERNELS = core.load_daily_antibody_kernels()
    _W_TARGETS = core.load_empirical_targets(_W_DEMO)
    sim0 = core.run_sveiars_model(0.050, 0.90, 0.45, 0.12, 0.45, _W_DEMO, dr_yr=35.0)
    _W_MONTH_SLICES = core.compute_month_slices(sim0["cal_yr"], _W_TARGETS)
    _W_DOMENECH_STEADY_PPV = steady_ppv_arr


def _fit_dynamic_estimator(
    sero_obs: List[Dict[str, object]],
    y_mo: np.ndarray,
    *,
    use_eulerian: bool,
    assumed_dr_yr: float,
    assumed_eta_b: float,
    assumed_psi_b: float,
    assumed_b0: float,
    assumed_kinetics: str = "serion_2008_scaled",
    polish_maxiter: int = 160,
) -> Dict[str, object]:
    """
    Fit generative joint NB2 + Beta-Binomial MLE under Eulerian or Lagrangian convolution.
    ZERO ground-truth dispersion parameters or initial values are ever passed:
      - Stage 1: Evaluate 8 uncalibrated multi-start candidates across 5D parameter space,
        profiling rho(t), kappa_NB, and M_BB directly from data.
      - Stage 2: Run 5D Nelder-Mead polish from the top 2 Stage-1 seeds, updating empirical
        dispersion (kappa_NB, M_BB) dynamically mid-way and at convergence.
    """
    k_dict = _W_KERNELS[assumed_kinetics]
    cohort_grid = _W_TARGETS["cohort_grid"]
    mo_cal = _W_TARGETS["mo_cal"]

    # Generic uninformative dispersion initializations (updated purely from data, never from TRUE_CONFIG)
    kp_curr = 8.0
    m_bb_curr = 60.0

    def eval_candidate_profiled(th: np.ndarray) -> Tuple[float, float, float]:
        b, pre_s, r20, r21, r23 = unpack_structural_theta(th)
        sim = core.run_sveiars_model(
            b, pre_s, r20, r21, r23, _W_DEMO, dr_yr=assumed_dr_yr, eta_b=assumed_eta_b
        )
        sym_tot_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        nb_fit = core.fit_nb2_monotone_rho_mle(
            sym_tot_d, _W_MONTH_SLICES, y_mo, mo_cal, fixed_kappa=None
        )
        k_arr, n_arr, p_arr, _ = core.evaluate_serology_predictions(
            sim, assumed_psi_b, k_dict, sero_obs, cohort_grid, b0=assumed_b0, use_eulerian=use_eulerian
        )
        ll_bb, m_hat, _ = core.fit_betabinom_dispersion_mle(k_arr, n_arr, p_arr)
        return -(nb_fit["ll_nb2"] + ll_bb), float(nb_fit["kappa_nb"]), float(m_hat)

    # Stage 1: Multi-start global screening over 8 uncalibrated seeds + 1D beta0 sweep
    candidates: List[Tuple[float, np.ndarray, float, float]] = []
    for row in UNCALIBRATED_MULTISTART_GRID:
        nll, kp_h, m_h = eval_candidate_profiled(row)
        candidates.append((nll, row.copy(), kp_h, m_h))

    candidates.sort(key=lambda z: z[0])
    top_seed = candidates[0][1].copy()
    for b_cand in np.geomspace(0.032, 0.072, 6):
        th_c = top_seed.copy()
        th_c[0] = math.log(float(b_cand))
        nll, kp_h, m_h = eval_candidate_profiled(th_c)
        candidates.append((nll, th_c, kp_h, m_h))

    candidates.sort(key=lambda z: z[0])

    # Stage 2: Polish top 2 distinct seeds with data-estimated dispersion anchors
    best_overall_nll = 1e30
    best_x = candidates[0][1].copy()
    best_nit = 0
    best_nfev = 0

    for rank_idx in range(min(2, len(candidates))):
        _, seed_x, kp_seed, m_seed = candidates[rank_idx]
        kp_curr = float(np.clip(kp_seed, 1.0, 200.0))
        m_bb_curr = float(np.clip(m_seed, 5.0, 5000.0))

        def neg_joint_fast(th: np.ndarray) -> float:
            b, pre_s, r20, r21, r23 = unpack_structural_theta(th)
            sim = core.run_sveiars_model(
                b, pre_s, r20, r21, r23, _W_DEMO, dr_yr=assumed_dr_yr, eta_b=assumed_eta_b
            )
            sym_tot_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
            nb_fit = core.fit_nb2_monotone_rho_mle(
                sym_tot_d, _W_MONTH_SLICES, y_mo, mo_cal, fixed_kappa=kp_curr
            )
            k_arr, n_arr, p_arr, _ = core.evaluate_serology_predictions(
                sim, assumed_psi_b, k_dict, sero_obs, cohort_grid, b0=assumed_b0, use_eulerian=use_eulerian
            )
            ll_bb = core.betabinom_loglik(k_arr, n_arr, p_arr, m_bb_curr)
            return -(nb_fit["ll_nb2"] + ll_bb)

        init_simplex = np.tile(seed_x, (6, 1))
        steps_5d = [0.07, 0.35, 0.35, 0.40, 0.40]
        for j in range(5):
            init_simplex[j + 1, j] += steps_5d[j]

        n_iter_this = polish_maxiter if rank_idx == 0 else max(70, polish_maxiter // 2)
        res = optimize.minimize(
            neg_joint_fast,
            seed_x,
            method="Nelder-Mead",
            options={"initial_simplex": init_simplex, "maxiter": n_iter_this, "xatol": 1.5e-3, "fatol": 2e-2},
        )
        nll_prof, _, _ = eval_candidate_profiled(res.x)
        best_nit += int(res.nit)
        best_nfev += int(res.nfev)
        if nll_prof < best_overall_nll:
            best_overall_nll = nll_prof
            best_x = res.x.copy()

    b, pre_s, r20, r21, r23 = unpack_structural_theta(best_x)
    sim_hat = core.run_sveiars_model(
        b, pre_s, r20, r21, r23, _W_DEMO, dr_yr=assumed_dr_yr, eta_b=assumed_eta_b
    )
    sym_tot_d = (sim_hat["sym_rate"] * sim_hat["pop"]).sum(axis=1)
    nb_full = core.fit_nb2_monotone_rho_mle(sym_tot_d, _W_MONTH_SLICES, y_mo, mo_cal, fixed_kappa=None)
    k_arr, n_arr, p_arr, chi2 = core.evaluate_serology_predictions(
        sim_hat, assumed_psi_b, k_dict, sero_obs, cohort_grid, b0=assumed_b0, use_eulerian=use_eulerian
    )
    ll_bb, m_bb_hat, rho_bb_hat = core.fit_betabinom_dispersion_mle(k_arr, n_arr, p_arr)
    ann_rates = compute_annual_true_rates(sim_hat)

    return {
        "beta0": b,
        "R0": b * _W_DEMO["r0_per_beta"],
        "pre_scale": pre_s,
        "r20": r20,
        "r21": r21,
        "r23": r23,
        "assumed_dr_yr": assumed_dr_yr,
        "assumed_eta_b": assumed_eta_b,
        "assumed_psi_boost": assumed_psi_b,
        "assumed_b0": assumed_b0,
        "rho10_pct": math.exp(nb_full["rho_coefs"][0]) * 100.0,
        "rho24_pct": math.exp(sum(nb_full["rho_coefs"])) * 100.0,
        "kappa_nb": nb_full["kappa_nb"],
        "m_bb": m_bb_hat,
        "rho_bb": rho_bb_hat,
        "ll_nb2": nb_full["ll_nb2"],
        "ll_bb": ll_bb,
        "ll_joint": nb_full["ll_nb2"] + ll_bb,
        "chi2_sero": chi2,
        "pred_sero_pct": p_arr * 100.0,
        "pred_mo": nb_full["pred_mo"],
        "ann_rates": ann_rates,
        "nit": best_nit,
        "nfev": best_nfev,
    }


def _fit_blind_epistemic_ensemble(
    sero_obs: List[Dict[str, object]],
    y_mo: np.ndarray,
    blind_priors: List[Dict[str, float]],
) -> Dict[str, object]:
    """
    E5 (Blind Epistemic-Prior Lagrangian Deconvolution):
    Evaluates 3 randomly drawn misspecified structural prior tuples (D_R, eta_b, psi_boost, b0)
    with zero knowledge of TRUE_CONFIG, fits 5D dynamics under each draw, and computes
    AIC/log-likelihood-weighted model-averaged incidence estimates across the blind draws.
    """
    fits = []
    lls = []
    for pr in blind_priors:
        f_i = _fit_dynamic_estimator(
            sero_obs,
            y_mo,
            use_eulerian=False,
            assumed_dr_yr=pr["dr_yr"],
            assumed_eta_b=pr["eta_b"],
            assumed_psi_b=pr["psi_boost"],
            assumed_b0=pr["b0"],
            polish_maxiter=95,
        )
        fits.append(f_i)
        lls.append(f_i["ll_joint"])

    ll_arr = np.array(lls, dtype=np.float64)
    # Softmax Akaike weights across the 3 blind prior draws
    w_aic = np.exp(np.clip(ll_arr - np.max(ll_arr), -30.0, 0.0))
    w_aic /= np.sum(w_aic)

    best_idx = int(np.argmax(ll_arr))
    out = dict(fits[best_idx])
    # Model-average annual infection trajectories across the blind epistemic draws
    avg_ann: Dict[int, Dict[str, np.ndarray]] = {}
    for yr in range(2015, 2026):
        avg_ann[yr] = {
            "pop": fits[0]["ann_rates"][yr]["pop"],
            "inf_rate_100k": sum(
                w_aic[k] * fits[k]["ann_rates"][yr]["inf_rate_100k"] for k in range(len(fits))
            ),
        }
    out["ann_rates"] = avg_ann
    out["beta0"] = float(sum(w_aic[k] * fits[k]["beta0"] for k in range(len(fits))))
    out["R0"] = float(sum(w_aic[k] * fits[k]["R0"] for k in range(len(fits))))
    out["rho24_pct"] = float(sum(w_aic[k] * fits[k]["rho24_pct"] for k in range(len(fits))))
    return out


def _run_single_replicate_e1_to_e4(
    args: Tuple[int, List[Dict[str, object]], np.ndarray, List[Dict[str, float]]]
) -> Dict[str, object]:
    rep_idx, sero_obs, y_mo, _ = args
    kin = "serion_2008_scaled"
    # Note: E1 uses generic literature assay background b0=0.0025 & standard Serion Omega(100)
    b0_lit = 0.0025
    om100 = _W_KERNELS["omega_yr"][kin][100]
    om100_lt1y = _W_KERNELS["omega_lt1y_yr"][kin][100]

    e1_rates: Dict[int, np.ndarray] = {}
    e2_rates: Dict[int, np.ndarray] = {}
    for _, _, yr in BENCHMARK_EPOCHS:
        e1_rates[yr] = np.zeros(core.N_AGE, dtype=np.float64)
        e2_rates[yr] = np.zeros(core.N_AGE, dtype=np.float64)

    for rec in sero_obs:
        if not rec["is_primary_c100"]:
            continue
        yr = int(rec["year_int"])
        a = int(rec["age_idx"])
        p_hat = rec["k_pos"] / rec["n_tot"]
        ratio = np.clip((1.0 - p_hat) / (1.0 - b0_lit), 1e-6, 1.0)
        h_spec_hat = max(0.0, -math.log(float(ratio)))
        lam_e1 = h_spec_hat / om100
        inc_e1_100k = (1.0 - math.exp(-lam_e1)) * 1e5

        # E2: Domenech de Cellès 2025 steady-state PPV adjustment (granted exact endemic steady PPV)
        lam_e2 = (_W_DOMENECH_STEADY_PPV[a] * h_spec_hat) / max(om100_lt1y, 1e-6)
        inc_e2_100k = (1.0 - math.exp(-lam_e2)) * 1e5
        e1_rates[yr][a] = inc_e1_100k
        e2_rates[yr][a] = inc_e2_100k

    # E3: Eulerian fixed-age deconvolution (same kinetics as E4 to isolate pure cohort-aging bias)
    fit_e3 = _fit_dynamic_estimator(
        sero_obs,
        y_mo,
        use_eulerian=True,
        assumed_dr_yr=TRUE_CONFIG["dr_yr"],
        assumed_eta_b=TRUE_CONFIG["eta_b"],
        assumed_psi_b=TRUE_CONFIG["psi_boost"],
        assumed_b0=TRUE_CONFIG["b0"],
        polish_maxiter=150,
    )
    # E4: Well-specified Lagrangian birth-cohort deconvolution (blind to beta0, PHSM, rho, kappa_NB, M_BB)
    fit_e4 = _fit_dynamic_estimator(
        sero_obs,
        y_mo,
        use_eulerian=False,
        assumed_dr_yr=TRUE_CONFIG["dr_yr"],
        assumed_eta_b=TRUE_CONFIG["eta_b"],
        assumed_psi_b=TRUE_CONFIG["psi_boost"],
        assumed_b0=TRUE_CONFIG["b0"],
        polish_maxiter=160,
    )
    return {
        "rep_idx": rep_idx,
        "e1_rates": e1_rates,
        "e2_rates": e2_rates,
        "fit_e3": fit_e3,
        "fit_e4": fit_e4,
    }


def _run_single_replicate_e5(
    args: Tuple[int, List[Dict[str, object]], np.ndarray, List[Dict[str, float]]]
) -> Dict[str, object]:
    rep_idx, sero_obs, y_mo, blind_priors = args
    # E5: Completely Blind Epistemic-Prior Lagrangian deconvolution (misspecified D_R, eta_b, psi_boost, b0)
    fit_e5 = _fit_blind_epistemic_ensemble(sero_obs, y_mo, blind_priors)
    return {
        "rep_idx": rep_idx,
        "fit_e5": fit_e5,
    }


def _run_single_replicate(
    args: Tuple[int, List[Dict[str, object]], np.ndarray, List[Dict[str, float]]]
) -> Dict[str, object]:
    out = _run_single_replicate_e1_to_e4(args)
    out["fit_e5"] = _run_single_replicate_e5(args)["fit_e5"]
    return out


def _run_single_misspec_replicate(
    args: Tuple[int, List[Dict[str, object]], np.ndarray, List[Dict[str, float]]]
) -> Dict[str, object]:
    """Run zero-oracle E1_struct_misspec_static, E2_struct_misspec_const_ppv, and
    E6_lagrangian_structural_misspec on one structurally perturbed synthetic dataset.
    ZERO reference to TRUE_CONFIG or STRUCT_MISSPEC_CONFIG: uses strictly unperturbed
    standard uniform-eta_b ODE, standard serion_2008_scaled kernel, standard literature
    b0=0.0025 / steady-state PPV, and blind Uniform epistemic priors."""
    rep_idx, sero_obs, y_mo, blind_priors = args
    kin = "serion_2008_scaled"
    b0_lit = 0.0025
    om100 = _W_KERNELS["omega_yr"][kin][100]
    om100_lt1y = _W_KERNELS["omega_lt1y_yr"][kin][100]

    e1_ms_rates: Dict[int, np.ndarray] = {}
    e2_ms_rates: Dict[int, np.ndarray] = {}
    for _, _, yr in BENCHMARK_EPOCHS:
        e1_ms_rates[yr] = np.zeros(core.N_AGE, dtype=np.float64)
        e2_ms_rates[yr] = np.zeros(core.N_AGE, dtype=np.float64)

    for rec in sero_obs:
        if not rec["is_primary_c100"]:
            continue
        yr = int(rec["year_int"])
        a = int(rec["age_idx"])
        p_hat = rec["k_pos"] / rec["n_tot"]
        ratio = np.clip((1.0 - p_hat) / (1.0 - b0_lit), 1e-6, 1.0)
        h_spec_hat = max(0.0, -math.log(float(ratio)))
        lam_e1 = h_spec_hat / om100
        inc_e1_100k = (1.0 - math.exp(-lam_e1)) * 1e5

        lam_e2 = (_W_DOMENECH_STEADY_PPV[a] * h_spec_hat) / max(om100_lt1y, 1e-6)
        inc_e2_100k = (1.0 - math.exp(-lam_e2)) * 1e5
        e1_ms_rates[yr][a] = inc_e1_100k
        e2_ms_rates[yr][a] = inc_e2_100k

    # E6: Blind uniform-prior Lagrangian inverter using unperturbed standard ODE & serion_2008_scaled kernel
    fit_e6 = _fit_blind_epistemic_ensemble(sero_obs, y_mo, blind_priors)

    return {
        "rep_idx": rep_idx,
        "e1_ms_rates": e1_ms_rates,
        "e2_ms_rates": e2_ms_rates,
        "fit_e6": fit_e6,
    }


def compute_steady_state_domenech_ppv(
    sim_true: Dict[str, np.ndarray],
    kernels: Dict[str, object],
    targets: Dict[str, object],
) -> np.ndarray:
    """Compute endemic steady-state specific PPV_a (2018-2019 pre-COVID mean) corresponding to
    Domenech de Cellès et al. (2025)."""
    cal = sim_true["cal_yr"]
    kin = TRUE_CONFIG["kinetics"]
    k100 = kernels[kin][100]
    idxs = np.where((cal >= 2018.0) & (cal < 2020.0))[0][::14]
    acc = np.zeros(core.N_AGE, dtype=np.float64)
    for d in idxs:
        yr = min(max(int(math.floor(float(cal[d]))), 2010), 2025)
        dec = core.compute_dynamic_ppv_age8_day(
            int(d), sim_true["inf_rate"], sim_true["boost_rate"],
            TRUE_CONFIG["psi_boost"], k100, targets["cohort_grid"],
            targets["age8_node_weights"][yr], b0=0.0, recency_days=365,
        )
        acc += dec["ppv_recent_lt1y"]
    return acc / len(idxs)


def main() -> None:
    parser = argparse.ArgumentParser(description="NC Upgrade u01: Non-Equilibrium Dynamic PPV & Zero-Oracle Simulation-Recovery")
    parser.add_argument("--replicates", type=int, default=20, help="Number of Monte Carlo synthetic survey replicates")
    parser.add_argument("--workers", type=int, default=20, help="Parallel worker processes")
    parser.add_argument("--seed", type=int, default=20261210, help="Master RNG seed")
    args = parser.parse_args()

    t_start = time.time()
    demo = core.load_china_demography_and_contacts()
    kernels = core.load_daily_antibody_kernels()
    targets = core.load_empirical_targets(demo)

    # 1. Generate synthetic ground-truth trajectory
    sim_true = core.run_sveiars_model(
        TRUE_CONFIG["beta0"], TRUE_CONFIG["pre_scale"],
        TRUE_CONFIG["r20"], TRUE_CONFIG["r21"], TRUE_CONFIG["r23"],
        demo,
        dr_yr=TRUE_CONFIG["dr_yr"],
        rho_A=TRUE_CONFIG["rho_A"],
        eta_b=TRUE_CONFIG["eta_b"],
        s_W=TRUE_CONFIG["s_W"],
    )
    cal = sim_true["cal_yr"]
    month_slices = core.compute_month_slices(cal, targets)
    ann_true = compute_annual_true_rates(sim_true)

    sym_tot_d_true = (sim_true["sym_rate"] * sim_true["pop"]).sum(axis=1)
    sym_mo_true = np.array([sym_tot_d_true[a:z].sum() for a, z in month_slices], dtype=np.float64)
    rho_mo_true = core.eval_monotone_rho(targets["mo_cal"], TRUE_CONFIG["rho_coefs"])
    mu_mo_true = sym_mo_true * rho_mo_true

    steady_ppv = compute_steady_state_domenech_ppv(sim_true, kernels, targets)
    print(
        "Endemic steady-state PPV (>=100 IU/mL, recent <1y true infection) by age:\n  "
        + ", ".join(f"{core.AGE_LABELS_EN[a]}={steady_ppv[a]*100:.1f}%" for a in range(core.N_AGE)),
        flush=True,
    )

    # 2. Export weekly ground-truth Dynamic PPV trajectory (2015–2025) + Eulerian vs Lagrangian contrast
    kin = TRUE_CONFIG["kinetics"]
    k100 = kernels[kin][100]
    sr_true = sim_true["inf_rate"] + TRUE_CONFIG["psi_boost"] * sim_true["boost_rate"]
    wk_idxs = np.where((cal >= 2015.0) & (cal < 2026.0))[0][::7]
    wk_rows = []
    for d in wk_idxs:
        cy = float(cal[d])
        yr_key = min(max(int(math.floor(cy)), 2010), 2025)
        dec = core.compute_dynamic_ppv_age8_day(
            int(d), sim_true["inf_rate"], sim_true["boost_rate"],
            TRUE_CONFIG["psi_boost"], k100, targets["cohort_grid"],
            targets["age8_node_weights"][yr_key], b0=TRUE_CONFIG["b0"], recency_days=365,
        )
        p_eul = core.convolve_eulerian_day(int(d), sr_true, k100, b0=TRUE_CONFIG["b0"])
        pop_d = sim_true["pop"][d]
        for a in range(core.N_AGE):
            wk_rows.append({
                "cal_yr": cy,
                "age_idx": a,
                "age_key": core.AGE_KEYS[a],
                "age_label": core.AGE_LABELS_EN[a],
                "true_inf_ann_rate_100k": float(sim_true["inf_rate"][d, a] * 365.25 * 1e5),
                "true_boost_ann_rate_100k": float(sim_true["boost_rate"][d, a] * 365.25 * 1e5),
                "p100_lagrangian_pct": float(dec["p_tot"][a] * 100.0),
                "p100_eulerian_pct": float(p_eul[a] * 100.0),
                "eulerian_over_lagrangian_ratio": float(p_eul[a] / max(dec["p_tot"][a], 1e-12)),
                "ppv_recent_inf_lt1y_pct": float(dec["ppv_recent_lt1y"][a] * 100.0),
                "share_residual_inf_1_10y_pct": float(dec["share_inf_memory_1_10y"][a] * 100.0),
                "share_immune_boost_pct": float(dec["share_immune_boost"][a] * 100.0),
                "share_assay_bg_pct": float(dec["share_assay_bg"][a] * 100.0),
                "ppv_ever_inf_pct": float(dec["ppv_ever_inf"][a] * 100.0),
                "domenech_steady_ppv_pct": float(steady_ppv[a] * 100.0),
                "ppv_excursion_vs_steady_pp": float((dec["ppv_recent_lt1y"][a] - steady_ppv[a]) * 100.0),
            })
        w_pop = pop_d / pop_d.sum()
        p_all = float(np.dot(w_pop, dec["p_tot"]))
        p_eul_all = float(np.dot(w_pop, p_eul))
        p_rec_all = float(np.dot(w_pop, dec["p_inf_recent_lt1y"]))
        p_mem_all = float(np.dot(w_pop, dec["p_inf_memory_1_10y"]))
        p_bst_all = float(np.dot(w_pop, dec["p_immune_boost"]))
        p_bg_all = float(np.dot(w_pop, dec["p_assay_bg"]))
        st_all = float(np.dot(w_pop * dec["p_tot"], steady_ppv) / max(p_all, 1e-12))
        wk_rows.append({
            "cal_yr": cy,
            "age_idx": -1,
            "age_key": "all_ages",
            "age_label": "All ages",
            "true_inf_ann_rate_100k": float(np.dot(w_pop, sim_true["inf_rate"][d]) * 365.25 * 1e5),
            "true_boost_ann_rate_100k": float(np.dot(w_pop, sim_true["boost_rate"][d]) * 365.25 * 1e5),
            "p100_lagrangian_pct": p_all * 100.0,
            "p100_eulerian_pct": p_eul_all * 100.0,
            "eulerian_over_lagrangian_ratio": p_eul_all / max(p_all, 1e-12),
            "ppv_recent_inf_lt1y_pct": p_rec_all / max(p_all, 1e-12) * 100.0,
            "share_residual_inf_1_10y_pct": p_mem_all / max(p_all, 1e-12) * 100.0,
            "share_immune_boost_pct": p_bst_all / max(p_all, 1e-12) * 100.0,
            "share_assay_bg_pct": p_bg_all / max(p_all, 1e-12) * 100.0,
            "ppv_ever_inf_pct": (p_rec_all + p_mem_all) / max(p_all, 1e-12) * 100.0,
            "domenech_steady_ppv_pct": st_all * 100.0,
            "ppv_excursion_vs_steady_pp": (p_rec_all / max(p_all, 1e-12) - st_all) * 100.0,
        })
    wk_df = pd.DataFrame(wk_rows)
    wk_df.to_csv(core.NC_OUT_DIR / "u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv", index=False)

    phase_defs = [
        ("2019_endemic", 2019.0, 2020.0),
        ("2020_strict_phsm", 2020.1, 2021.0),
        ("2021_2022_suppression", 2021.0, 2023.0),
        ("2024_resurgence_peak", 2024.0, 2025.0),
        ("2025_postpeak_collapse", 2025.0, 2026.0),
    ]
    ph_rows = []
    for ph_name, y0, y1 in phase_defs:
        sub = wk_df[(wk_df["cal_yr"] >= y0) & (wk_df["cal_yr"] < y1)]
        for ak in core.AGE_KEYS + ["all_ages"]:
            sa = sub[sub["age_key"] == ak]
            ph_rows.append({
                "phase": ph_name,
                "age_key": ak,
                "true_inf_ann_rate_100k": float(sa["true_inf_ann_rate_100k"].mean()),
                "true_boost_ann_rate_100k": float(sa["true_boost_ann_rate_100k"].mean()),
                "p100_lagrangian_pct": float(sa["p100_lagrangian_pct"].mean()),
                "p100_eulerian_pct": float(sa["p100_eulerian_pct"].mean()),
                "ppv_recent_inf_lt1y_pct": float(sa["ppv_recent_inf_lt1y_pct"].mean()),
                "share_residual_inf_1_10y_pct": float(sa["share_residual_inf_1_10y_pct"].mean()),
                "share_immune_boost_pct": float(sa["share_immune_boost_pct"].mean()),
                "share_assay_bg_pct": float(sa["share_assay_bg_pct"].mean()),
                "domenech_steady_ppv_pct": float(sa["domenech_steady_ppv_pct"].mean()),
                "ppv_excursion_vs_steady_pp": float(sa["ppv_excursion_vs_steady_pp"].mean()),
            })
    ph_df = pd.DataFrame(ph_rows)
    ph_df.to_csv(core.NC_OUT_DIR / "u01_dynamic_ppv_phase_age_table.csv", index=False)

    # 3. Generate M Monte Carlo synthetic survey + monthly notification replicates for E1..E5 and E6
    template = build_synthetic_serosurvey_design(sim_true, kernels, targets)
    rng_master = np.random.default_rng(args.seed)
    rep_tasks = []
    for m in range(args.replicates):
        sero_m, y_mo_m, priors_m = sample_synthetic_dataset(rng_master, template, mu_mo_true)
        rep_tasks.append((m, sero_m, y_mo_m, priors_m))

    # 3b. Generate structurally perturbed ground-truth DGP & M replicates for Anti-Inverse-Crime E6
    sim_misspec = run_sveiars_age_eta_model(
        STRUCT_MISSPEC_CONFIG["beta0"],
        STRUCT_MISSPEC_CONFIG["pre_scale"],
        STRUCT_MISSPEC_CONFIG["r20"],
        STRUCT_MISSPEC_CONFIG["r21"],
        STRUCT_MISSPEC_CONFIG["r23"],
        demo,
        np.asarray(STRUCT_MISSPEC_CONFIG["eta_b_age_vec"], dtype=np.float64),
        dr_yr=STRUCT_MISSPEC_CONFIG["dr_yr"],
        rho_A=STRUCT_MISSPEC_CONFIG["rho_A"],
        s_W=STRUCT_MISSPEC_CONFIG["s_W"],
    )
    ann_misspec_true = compute_annual_true_rates(sim_misspec)
    pert_kernels = build_perturbed_antibody_kernels(
        kernels,
        base_kinetics=STRUCT_MISSPEC_CONFIG["kinetics_base"],
        time_compression=STRUCT_MISSPEC_CONFIG["kernel_time_compression"],
    )
    om100_std_yr = float(kernels["omega_yr"][STRUCT_MISSPEC_CONFIG["kinetics_base"]][100])
    om100_pert_yr = float(pert_kernels[100].sum() / 365.25)
    template_misspec = build_struct_misspec_serosurvey_design(
        sim_misspec,
        pert_kernels,
        targets,
        psi_boost=STRUCT_MISSPEC_CONFIG["psi_boost"],
        b0_perturbed=STRUCT_MISSPEC_CONFIG["b0_perturbed"],
    )
    month_slices_ms = core.compute_month_slices(sim_misspec["cal_yr"], targets)
    sym_tot_d_ms = (sim_misspec["sym_rate"] * sim_misspec["pop"]).sum(axis=1)
    sym_mo_ms = np.array([sym_tot_d_ms[a:z].sum() for a, z in month_slices_ms], dtype=np.float64)
    rho_mo_ms = core.eval_monotone_rho(targets["mo_cal"], STRUCT_MISSPEC_CONFIG["rho_coefs"])
    mu_mo_ms_base = sym_mo_ms * rho_mo_ms

    # Separate RNG stream so E1..E5 replicate draws remain 100% identical to prior runs
    rng_misspec = np.random.default_rng(args.seed + 10007)
    misspec_tasks = []
    for m in range(args.replicates):
        sero_ms, y_mo_ms, priors_ms = sample_struct_misspec_dataset(
            rng_misspec, template_misspec, mu_mo_ms_base
        )
        misspec_tasks.append((m, sero_ms, y_mo_ms, priors_ms))

    # Schedule 3 balanced tasks per replicate (E1-E4, E5, E6) in a single worker pool for maximal utilization
    n_workers = min(args.workers, 3 * args.replicates)
    print(
        f"Running {args.replicates} zero-oracle Monte Carlo replicates (E1..E5 + E6 structural misspecification; "
        f"{3 * args.replicates} balanced jobs) on {n_workers} workers...",
        flush=True,
    )
    t_mc = time.time()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(steady_ppv,)) as ex:
        fut_e14 = [ex.submit(_run_single_replicate_e1_to_e4, t) for t in rep_tasks]
        fut_e5 = [ex.submit(_run_single_replicate_e5, t) for t in rep_tasks]
        fut_e6 = [ex.submit(_run_single_misspec_replicate, t) for t in misspec_tasks]
        rep_results = []
        for m in range(args.replicates):
            res_14 = fut_e14[m].result()
            res_5 = fut_e5[m].result()
            res_14["fit_e5"] = res_5["fit_e5"]
            rep_results.append(res_14)
        misspec_results = [f.result() for f in fut_e6]
    print(f"Completed {args.replicates} E1..E5 + E6 replicates in {time.time() - t_mc:.1f}s.", flush=True)

    # Save canonical Replicate 0 observations & fits
    rep0_sero = rep_tasks[0][1]
    rep0_ymo = rep_tasks[0][2]
    rep0_res = rep_results[0]
    rep0_sero_rows = []
    for idx, rec in enumerate(rep0_sero):
        t_rec = template[idx]
        rep0_sero_rows.append({
            "obs_id": rec["obs_id"],
            "epoch_key": rec["epoch_key"],
            "survey_yr": rec["survey_yr"],
            "age_idx": rec["age_idx"],
            "age_key": rec["age_key"],
            "cutoff": rec["cutoff"],
            "n_tot": rec["n_tot"],
            "k_pos": rec["k_pos"],
            "true_pct": t_rec["p_true"] * 100.0,
            "eulerian_at_truth_pct": t_rec["p_eulerian_at_truth"] * 100.0,
            "obs_pct": rec["obs_pct"],
            "pred_E3_eulerian_pct": float(rep0_res["fit_e3"]["pred_sero_pct"][idx]),
            "pred_E4_lagrangian_pct": float(rep0_res["fit_e4"]["pred_sero_pct"][idx]),
            "pred_E5_epistemic_pct": float(rep0_res["fit_e5"]["pred_sero_pct"][idx]),
        })
    pd.DataFrame(rep0_sero_rows).to_csv(core.NC_OUT_DIR / "u01_synthetic_observations_rep0.csv", index=False)

    rep0_mo_df = pd.DataFrame({
        "year": targets["mo_yr"],
        "month": targets["mo_m"],
        "cal_yr": targets["mo_cal"],
        "true_expected_cases": mu_mo_true,
        "obs_synthetic_cases": rep0_ymo,
        "pred_E3_eulerian_cases": rep0_res["fit_e3"]["pred_mo"],
        "pred_E4_lagrangian_cases": rep0_res["fit_e4"]["pred_mo"],
        "pred_E5_epistemic_cases": rep0_res["fit_e5"]["pred_mo"],
    })
    rep0_mo_df.to_csv(core.NC_OUT_DIR / "u01_synthetic_monthly_rep0.csv", index=False)

    # Save parameter recovery across replicates for E3, E4, E5
    param_rows = []
    for rr in rep_results:
        for est_code, fobj in [
            ("E3_eulerian_fixed_age", rr["fit_e3"]),
            ("E4_lagrangian_sveiars_sirws", rr["fit_e4"]),
            ("E5_lagrangian_blind_epistemic", rr["fit_e5"]),
        ]:
            param_rows.append({
                "replicate": rr["rep_idx"],
                "estimator": est_code,
                "beta0_true": TRUE_CONFIG["beta0"],
                "beta0_est": fobj["beta0"],
                "R0_true": TRUE_CONFIG["beta0"] * demo["r0_per_beta"],
                "R0_est": fobj["R0"],
                "pre_scale_true": TRUE_CONFIG["pre_scale"],
                "pre_scale_est": fobj["pre_scale"],
                "r20_true": TRUE_CONFIG["r20"],
                "r20_est": fobj["r20"],
                "r21_true": TRUE_CONFIG["r21"],
                "r21_est": fobj["r21"],
                "r23_true": TRUE_CONFIG["r23"],
                "r23_est": fobj["r23"],
                "assumed_dr_yr": fobj["assumed_dr_yr"],
                "assumed_eta_b": fobj["assumed_eta_b"],
                "assumed_psi_boost": fobj["assumed_psi_boost"],
                "assumed_b0": fobj["assumed_b0"],
                "rho24_true_pct": math.exp(sum(TRUE_CONFIG["rho_coefs"])) * 100.0,
                "rho24_est_pct": fobj["rho24_pct"],
                "kappa_nb_true": TRUE_CONFIG["kappa_nb_true"],
                "kappa_nb_est": fobj["kappa_nb"],
                "m_bb_true": TRUE_CONFIG["m_bb_true"],
                "m_bb_est": fobj["m_bb"],
                "ll_joint": fobj["ll_joint"],
                "chi2_sero": fobj["chi2_sero"],
            })
    param_df = pd.DataFrame(param_rows)
    param_df.to_csv(core.NC_OUT_DIR / "u01_parameter_recovery_replicates.csv", index=False)

    # 4. Aggregate 5-estimator incidence recovery benchmark across epochs and age strata
    estimators = [
        "E1_static_serocatalytic",
        "E2_steady_state_ppv_domenech2025",
        "E3_eulerian_fixed_age_deconv",
        "E4_lagrangian_sveiars_sirws",
        "E5_lagrangian_blind_epistemic",
    ]
    bench_rows = []
    for ep_key, _, yr in BENCHMARK_EPOCHS:
        pop_yr = ann_true[yr]["pop"]
        w_all = pop_yr / pop_yr.sum()
        w_lt10 = pop_yr[:4] / pop_yr[:4].sum()
        w_ge5 = pop_yr[3:] / pop_yr[3:].sum()

        est_mats = {e: np.zeros((args.replicates, 11), dtype=np.float64) for e in estimators}
        true_vec = np.zeros(11, dtype=np.float64)
        true_vec[:8] = ann_true[yr]["inf_rate_100k"]
        true_vec[8] = ann_true[yr]["inf_all_100k"]
        true_vec[9] = ann_true[yr]["inf_lt10_100k"]
        true_vec[10] = ann_true[yr]["inf_ge5_100k"]

        for m_i, rr in enumerate(rep_results):
            r_e1 = rr["e1_rates"][yr]
            r_e2 = rr["e2_rates"][yr]
            r_e3 = rr["fit_e3"]["ann_rates"][yr]["inf_rate_100k"]
            r_e4 = rr["fit_e4"]["ann_rates"][yr]["inf_rate_100k"]
            r_e5 = rr["fit_e5"]["ann_rates"][yr]["inf_rate_100k"]
            for e_name, r_vec in zip(estimators, [r_e1, r_e2, r_e3, r_e4, r_e5]):
                est_mats[e_name][m_i, :8] = r_vec
                est_mats[e_name][m_i, 8] = float(np.dot(w_all, r_vec))
                est_mats[e_name][m_i, 9] = float(np.dot(w_lt10, r_vec[:4]))
                est_mats[e_name][m_i, 10] = float(np.dot(w_ge5, r_vec[3:]))

        stratum_labels = core.AGE_KEYS + ["all_ages", "pediatric_lt10y", "vaccine_screened_ge5y"]
        for s_idx, s_lbl in enumerate(stratum_labels):
            tr_val = float(true_vec[s_idx])
            for e_name in estimators:
                vals = est_mats[e_name][:, s_idx]
                mean_v = float(np.mean(vals))
                sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                bias_v = mean_v - tr_val
                rmse_v = float(np.sqrt(np.mean((vals - tr_val) ** 2)))
                bench_rows.append({
                    "epoch_key": ep_key,
                    "year": yr,
                    "stratum": s_lbl,
                    "estimator": e_name,
                    "true_inf_rate_100k": tr_val,
                    "est_mean_100k": mean_v,
                    "est_sd_100k": sd_v,
                    "est_q025_100k": float(np.percentile(vals, 2.5)),
                    "est_q975_100k": float(np.percentile(vals, 97.5)),
                    "bias_100k": bias_v,
                    "rel_bias_pct": bias_v / max(tr_val, 1e-6) * 100.0,
                    "rmse_100k": rmse_v,
                    "rel_rmse_pct": rmse_v / max(tr_val, 1e-6) * 100.0,
                    "fold_ratio_est_over_true": mean_v / max(tr_val, 1e-6),
                })

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(core.NC_OUT_DIR / "u01_estimator_benchmark_by_epoch_age.csv", index=False)

    # Also compute wave-ratio recovery (2024/2019 resurgence ratio & 2025/2024 collapse ratio) across E1..E5!
    wave_ratio_summary = {}
    true_24_19 = ann_true[2024]["inf_all_100k"] / ann_true[2019]["inf_all_100k"]
    true_25_24 = ann_true[2025]["inf_all_100k"] / ann_true[2024]["inf_all_100k"]
    for e_name in estimators:
        sub_e = bench_df[(bench_df["stratum"] == "all_ages") & (bench_df["estimator"] == e_name)].set_index("year")
        est_24_19 = float(sub_e.loc[2024, "est_mean_100k"] / max(sub_e.loc[2019, "est_mean_100k"], 1e-6))
        est_25_24 = float(sub_e.loc[2025, "est_mean_100k"] / max(sub_e.loc[2024, "est_mean_100k"], 1e-6))
        wave_ratio_summary[e_name] = {
            "true_ratio_2024_vs_2019": round(true_24_19, 3),
            "est_ratio_2024_vs_2019": round(est_24_19, 3),
            "true_ratio_2025_vs_2024": round(true_25_24, 3),
            "est_ratio_2025_vs_2024": round(est_25_24, 3),
        }

    # 5. Build JSON summary
    all_age_bench = bench_df[bench_df["stratum"] == "all_ages"]
    summary_est = {}
    for e_name in estimators:
        se = all_age_bench[all_age_bench["estimator"] == e_name].set_index("year")
        summary_est[e_name] = {
            "overall_mean_rel_rmse_pct": float(se["rel_rmse_pct"].mean()),
            "by_year": {
                int(yr): {
                    "true_100k": float(se.loc[yr, "true_inf_rate_100k"]),
                    "est_mean_100k": float(se.loc[yr, "est_mean_100k"]),
                    "rel_bias_pct": float(se.loc[yr, "rel_bias_pct"]),
                    "rel_rmse_pct": float(se.loc[yr, "rel_rmse_pct"]),
                    "fold_est_over_true": float(se.loc[yr, "fold_ratio_est_over_true"]),
                }
                for yr in [2018, 2019, 2021, 2024, 2025]
            },
        }

    p_e3 = param_df[param_df["estimator"] == "E3_eulerian_fixed_age"]
    p_e4 = param_df[param_df["estimator"] == "E4_lagrangian_sveiars_sirws"]
    p_e5 = param_df[param_df["estimator"] == "E5_lagrangian_blind_epistemic"]

    ppv_swing = {}
    for ak in ["child_5_9y", "young_adult_18_39y", "elderly_65plus", "all_ages"]:
        sub_p = ph_df[ph_df["age_key"] == ak].set_index("phase")
        ppv_swing[ak] = {
            ph_k: {
                "ppv_recent_lt1y_pct": float(sub_p.loc[ph_k, "ppv_recent_inf_lt1y_pct"]),
                "residual_inf_1_10y_pct": float(sub_p.loc[ph_k, "share_residual_inf_1_10y_pct"]),
                "immune_boost_pct": float(sub_p.loc[ph_k, "share_immune_boost_pct"]),
                "assay_bg_pct": float(sub_p.loc[ph_k, "share_assay_bg_pct"]),
                "p100_pct": float(sub_p.loc[ph_k, "p100_lagrangian_pct"]),
            }
            for ph_k, _, _ in phase_defs
        }

    # 4b. Aggregate E6 Structural Misspecification / Anti-Inverse-Crime Benchmark
    ms_estimators = [
        "E1_struct_misspec_static",
        "E2_struct_misspec_const_ppv",
        "E6_lagrangian_structural_misspec",
    ]
    ms_bench_rows = []
    ms_all_age_reps: Dict[str, Dict[int, np.ndarray]] = {e: {} for e in ms_estimators}
    for ep_key, _, yr in BENCHMARK_EPOCHS:
        pop_yr = ann_misspec_true[yr]["pop"]
        w_all = pop_yr / pop_yr.sum()
        w_lt10 = pop_yr[:4] / pop_yr[:4].sum()
        w_ge5 = pop_yr[3:] / pop_yr[3:].sum()

        est_mats_ms = {e: np.zeros((args.replicates, 11), dtype=np.float64) for e in ms_estimators}
        true_vec_ms = np.zeros(11, dtype=np.float64)
        true_vec_ms[:8] = ann_misspec_true[yr]["inf_rate_100k"]
        true_vec_ms[8] = ann_misspec_true[yr]["inf_all_100k"]
        true_vec_ms[9] = ann_misspec_true[yr]["inf_lt10_100k"]
        true_vec_ms[10] = ann_misspec_true[yr]["inf_ge5_100k"]

        for m_i, rr_ms in enumerate(misspec_results):
            r_e1_ms = rr_ms["e1_ms_rates"][yr]
            r_e2_ms = rr_ms["e2_ms_rates"][yr]
            r_e6_ms = rr_ms["fit_e6"]["ann_rates"][yr]["inf_rate_100k"]
            for e_name, r_vec in zip(ms_estimators, [r_e1_ms, r_e2_ms, r_e6_ms]):
                est_mats_ms[e_name][m_i, :8] = r_vec
                est_mats_ms[e_name][m_i, 8] = float(np.dot(w_all, r_vec))
                est_mats_ms[e_name][m_i, 9] = float(np.dot(w_lt10, r_vec[:4]))
                est_mats_ms[e_name][m_i, 10] = float(np.dot(w_ge5, r_vec[3:]))

        for e_name in ms_estimators:
            ms_all_age_reps[e_name][yr] = est_mats_ms[e_name][:, 8].copy()

        stratum_labels = core.AGE_KEYS + ["all_ages", "pediatric_lt10y", "vaccine_screened_ge5y"]
        for s_idx, s_lbl in enumerate(stratum_labels):
            tr_val = float(true_vec_ms[s_idx])
            for e_name in ms_estimators:
                vals = est_mats_ms[e_name][:, s_idx]
                mean_v = float(np.mean(vals))
                sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                bias_v = mean_v - tr_val
                rmse_v = float(np.sqrt(np.mean((vals - tr_val) ** 2)))
                ms_bench_rows.append({
                    "epoch_key": ep_key,
                    "year": yr,
                    "stratum": s_lbl,
                    "estimator": e_name,
                    "true_inf_rate_100k": tr_val,
                    "est_mean_100k": mean_v,
                    "est_sd_100k": sd_v,
                    "est_q025_100k": float(np.percentile(vals, 2.5)),
                    "est_q975_100k": float(np.percentile(vals, 97.5)),
                    "bias_100k": bias_v,
                    "rel_bias_pct": bias_v / max(tr_val, 1e-6) * 100.0,
                    "rmse_100k": rmse_v,
                    "rel_rmse_pct": rmse_v / max(tr_val, 1e-6) * 100.0,
                    "fold_ratio_est_over_true": mean_v / max(tr_val, 1e-6),
                })

    ms_bench_df = pd.DataFrame(ms_bench_rows)
    ms_bench_df.to_csv(core.NC_OUT_DIR / "u01_structural_misspecification_benchmark.csv", index=False)

    true_ms_24_19 = ann_misspec_true[2024]["inf_all_100k"] / ann_misspec_true[2019]["inf_all_100k"]
    true_ms_25_24 = ann_misspec_true[2025]["inf_all_100k"] / ann_misspec_true[2024]["inf_all_100k"]
    ms_wave_ratio_summary = {}
    ms_all_age_summary = {}
    ms_all_age_df = ms_bench_df[ms_bench_df["stratum"] == "all_ages"]
    for e_name in ms_estimators:
        se = ms_all_age_df[ms_all_age_df["estimator"] == e_name].set_index("year")
        est_24_19 = float(se.loc[2024, "est_mean_100k"] / max(se.loc[2019, "est_mean_100k"], 1e-6))
        est_25_24 = float(se.loc[2025, "est_mean_100k"] / max(se.loc[2024, "est_mean_100k"], 1e-6))
        rep_24_19 = ms_all_age_reps[e_name][2024] / np.maximum(ms_all_age_reps[e_name][2019], 1e-6)
        rep_25_24 = ms_all_age_reps[e_name][2025] / np.maximum(ms_all_age_reps[e_name][2024], 1e-6)
        ms_wave_ratio_summary[e_name] = {
            "true_ratio_2024_vs_2019": round(float(true_ms_24_19), 3),
            "est_ratio_2024_vs_2019": round(est_24_19, 3),
            "est_ratio_2024_vs_2019_q025": round(float(np.percentile(rep_24_19, 2.5)), 3),
            "est_ratio_2024_vs_2019_q975": round(float(np.percentile(rep_24_19, 97.5)), 3),
            "true_ratio_2025_vs_2024": round(float(true_ms_25_24), 3),
            "est_ratio_2025_vs_2024": round(est_25_24, 3),
            "est_ratio_2025_vs_2024_q025": round(float(np.percentile(rep_25_24, 2.5)), 3),
            "est_ratio_2025_vs_2024_q975": round(float(np.percentile(rep_25_24, 97.5)), 3),
        }
        ms_all_age_summary[e_name] = {
            "overall_mean_rel_rmse_pct": float(se["rel_rmse_pct"].mean()),
            "overall_4epoch_mean_rel_rmse_pct": float(se.loc[[2019, 2021, 2024, 2025], "rel_rmse_pct"].mean()),
            "by_year": {
                int(yr): {
                    "true_100k": float(se.loc[yr, "true_inf_rate_100k"]),
                    "est_mean_100k": float(se.loc[yr, "est_mean_100k"]),
                    "est_q025_100k": float(se.loc[yr, "est_q025_100k"]),
                    "est_q975_100k": float(se.loc[yr, "est_q975_100k"]),
                    "rel_bias_pct": float(se.loc[yr, "rel_bias_pct"]),
                    "rel_rmse_pct": float(se.loc[yr, "rel_rmse_pct"]),
                    "fold_est_over_true": float(se.loc[yr, "fold_ratio_est_over_true"]),
                }
                for yr in [2018, 2019, 2021, 2024, 2025]
            },
        }

    e6_stratum_summary = {}
    for st_key in ["pediatric_lt10y", "child_5_9y", "young_adult_18_39y", "vaccine_screened_ge5y"]:
        sub_st = ms_bench_df[
            (ms_bench_df["stratum"] == st_key)
            & (ms_bench_df["estimator"] == "E6_lagrangian_structural_misspec")
        ].set_index("year")
        e6_stratum_summary[st_key] = {
            "overall_mean_rel_rmse_pct": float(sub_st["rel_rmse_pct"].mean()),
            "by_year": {
                int(yr): {
                    "true_100k": float(sub_st.loc[yr, "true_inf_rate_100k"]),
                    "est_mean_100k": float(sub_st.loc[yr, "est_mean_100k"]),
                    "rel_bias_pct": float(sub_st.loc[yr, "rel_bias_pct"]),
                    "rel_rmse_pct": float(sub_st.loc[yr, "rel_rmse_pct"]),
                    "fold_est_over_true": float(sub_st.loc[yr, "fold_ratio_est_over_true"]),
                }
                for yr in [2019, 2021, 2024, 2025]
            },
        }

    structural_misspec_section = {
        "description": (
            "Anti-inverse-crime structural misspecification benchmark (E6): synthetic ground truth "
            "generated under simultaneous structural perturbations absent from the inverter: "
            "(a) age-varying boosting efficiency (eta_b=0.45 for <18y, eta_b=0.85 for >=18y vs uniform eta_b), "
            "(b) time-compressed faster antibody decay kernel K_c(1.22*tau) (~18% shorter dwell time) with "
            "elevated nonspecific background b0=0.0040 (vs standard serion_2008_scaled and b0=0.0025), and "
            "(c) non-stationary AR(1) multiplicative reporting drift (rho=0.75, marginal sd=0.18) on monthly "
            "notifications. All estimators run zero-oracle without knowledge of any perturbation."
        ),
        "n_replicates": args.replicates,
        "dgp_perturbations": {
            "eta_b_lt18": STRUCT_MISSPEC_CONFIG["eta_b_lt18"],
            "eta_b_ge18": STRUCT_MISSPEC_CONFIG["eta_b_ge18"],
            "eta_b_by_age": {
                core.AGE_KEYS[a]: float(STRUCT_MISSPEC_CONFIG["eta_b_age_vec"][a])
                for a in range(core.N_AGE)
            },
            "kernel_time_compression_factor": STRUCT_MISSPEC_CONFIG["kernel_time_compression"],
            "kernel_omega100_std_yr": round(om100_std_yr, 4),
            "kernel_omega100_perturbed_yr": round(om100_pert_yr, 4),
            "kernel_dwell_time_change_pct": round((om100_pert_yr / om100_std_yr - 1.0) * 100.0, 2),
            "b0_perturbed": STRUCT_MISSPEC_CONFIG["b0_perturbed"],
            "b0_standard": TRUE_CONFIG["b0"],
            "reporting_ar1_rho": STRUCT_MISSPEC_CONFIG["reporting_ar1_rho"],
            "reporting_ar1_sd": STRUCT_MISSPEC_CONFIG["reporting_ar1_sd"],
        },
        "wave_ratio_recovery": ms_wave_ratio_summary,
        "all_age_incidence_estimator_benchmark": ms_all_age_summary,
        "E6_stratum_diagnostics": e6_stratum_summary,
        "E6_parameter_diagnostics": {
            "beta0_true": STRUCT_MISSPEC_CONFIG["beta0"],
            "beta0_mean": float(np.mean([rr["fit_e6"]["beta0"] for rr in misspec_results])),
            "R0_true": float(STRUCT_MISSPEC_CONFIG["beta0"] * demo["r0_per_beta"]),
            "R0_mean": float(np.mean([rr["fit_e6"]["R0"] for rr in misspec_results])),
            "rho24_base_true_pct": float(math.exp(sum(STRUCT_MISSPEC_CONFIG["rho_coefs"])) * 100.0),
            "rho24_mean_pct": float(np.mean([rr["fit_e6"]["rho24_pct"] for rr in misspec_results])),
            "kappa_nb_mean": float(np.mean([rr["fit_e6"]["kappa_nb"] for rr in misspec_results])),
            "m_bb_mean": float(np.mean([rr["fit_e6"]["m_bb"] for rr in misspec_results])),
            "mean_ll_joint": float(np.mean([rr["fit_e6"]["ll_joint"] for rr in misspec_results])),
            "mean_chi2_sero": float(np.mean([rr["fit_e6"]["chi2_sero"] for rr in misspec_results])),
        },
    }

    summary = {
        "module": "u01_simulation_recovery",
        "zero_oracle_guarantees": [
            "p_true and p_eulerian_at_truth are stripped from sero_obs dictionaries before passing to estimators.",
            "kappa_nb_true and m_bb_true are never passed to _fit_dynamic_estimator; both dispersions are profiled from observed data.",
            "E5_lagrangian_blind_epistemic draws misspecified (D_R, eta_b, psi_boost, b0) blindly from wide Uniform priors [20..65y, 0.35..0.90, 0.40..1.00, 0.001..0.005].",
            "E6_lagrangian_structural_misspec runs the unperturbed uniform-eta_b Lagrangian inverter with standard serion_2008_scaled kernel and blind Uniform priors on structurally perturbed synthetic data (age-varying eta_b, 1.22x faster decay kernel, b0=0.0040, AR(1) reporting drift).",
        ],
        "runtime_sec": round(time.time() - t_start, 2),
        "n_replicates": args.replicates,
        "mathematical_definition_dynamic_ppv": (
            "Exact Aumann-Shapley competing-hazard decomposition of Lagrangian birth-cohort "
            "seroprevalence p(x,t;c) = 1 - exp(-(Lambda_inf_<1y + Lambda_inf_1_10y + Lambda_boost + Lambda_b0)) "
            "with Lambda_b0 = -ln(1 - b0), yielding p_k = p * Lambda_k / Lambda_all and "
            "PPV_recent(a,t;c) = (W_a @ p_inf_<1y) / (W_a @ p_tot)."
        ),
        "ground_truth_config": TRUE_CONFIG,
        "domenech2025_steady_ppv_pct_by_age": {
            core.AGE_KEYS[a]: round(float(steady_ppv[a] * 100.0), 2) for a in range(core.N_AGE)
        },
        "dynamic_ppv_4way_swing_pct": ppv_swing,
        "parameter_recovery_summary": {
            "E3_eulerian_fixed_age": {
                "beta0_true": TRUE_CONFIG["beta0"],
                "beta0_mean": float(p_e3["beta0_est"].mean()),
                "beta0_rel_bias_pct": float((p_e3["beta0_est"].mean() - TRUE_CONFIG["beta0"]) / TRUE_CONFIG["beta0"] * 100.0),
                "mean_ll_joint": float(p_e3["ll_joint"].mean()),
                "mean_chi2_sero": float(p_e3["chi2_sero"].mean()),
            },
            "E4_lagrangian_sveiars_sirws": {
                "beta0_true": TRUE_CONFIG["beta0"],
                "beta0_mean": float(p_e4["beta0_est"].mean()),
                "beta0_rel_bias_pct": float((p_e4["beta0_est"].mean() - TRUE_CONFIG["beta0"]) / TRUE_CONFIG["beta0"] * 100.0),
                "R0_true": float(TRUE_CONFIG["beta0"] * demo["r0_per_beta"]),
                "R0_mean": float(p_e4["R0_est"].mean()),
                "r20_mean": float(p_e4["r20_est"].mean()),
                "r21_mean": float(p_e4["r21_est"].mean()),
                "r23_mean": float(p_e4["r23_est"].mean()),
                "rho24_true_pct": float(math.exp(sum(TRUE_CONFIG["rho_coefs"])) * 100.0),
                "rho24_mean_pct": float(p_e4["rho24_est_pct"].mean()),
                "kappa_nb_mean": float(p_e4["kappa_nb_est"].mean()),
                "m_bb_mean": float(p_e4["m_bb_est"].mean()),
                "mean_ll_joint": float(p_e4["ll_joint"].mean()),
                "mean_chi2_sero": float(p_e4["chi2_sero"].mean()),
            },
            "E5_lagrangian_blind_epistemic": {
                "beta0_true": TRUE_CONFIG["beta0"],
                "beta0_mean": float(p_e5["beta0_est"].mean()),
                "beta0_rel_bias_pct": float((p_e5["beta0_est"].mean() - TRUE_CONFIG["beta0"]) / TRUE_CONFIG["beta0"] * 100.0),
                "rho24_true_pct": float(math.exp(sum(TRUE_CONFIG["rho_coefs"])) * 100.0),
                "rho24_mean_pct": float(p_e5["rho24_est_pct"].mean()),
                "mean_ll_joint": float(p_e5["ll_joint"].mean()),
                "mean_chi2_sero": float(p_e5["chi2_sero"].mean()),
            },
        },
        "wave_ratio_recovery": wave_ratio_summary,
        "all_age_incidence_estimator_benchmark": summary_est,
        "structural_misspecification_benchmark": structural_misspec_section,
    }
    with (core.NC_OUT_DIR / "u01_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== u01 Dynamic PPV 4-Way Swing (>=100 IU/mL) ===", flush=True)
    for ak in ["child_5_9y", "young_adult_18_39y", "all_ages"]:
        print(f"  [{ak}]")
        for ph_k, d_ph in ppv_swing[ak].items():
            print(
                f"    {ph_k:24s}: p100={d_ph['p100_pct']:.2f}% | PPV_recent(<1y)={d_ph['ppv_recent_lt1y_pct']:.1f}% | "
                f"Mem(1-10y)={d_ph['residual_inf_1_10y_pct']:.1f}% | Boost(W->R)={d_ph['immune_boost_pct']:.1f}% | Bg(b0)={d_ph['assay_bg_pct']:.1f}%"
            )

    print("\n=== u01 All-Age Incidence Recovery Benchmark (Rel Bias % / Rel RMSE %) ===", flush=True)
    for e_name, d_e in summary_est.items():
        s_yr = " | ".join(
            f"{yr}: bias={d_e['by_year'][yr]['rel_bias_pct']:+.1f}% ({d_e['by_year'][yr]['fold_est_over_true']:.2f}x)"
            for yr in [2019, 2021, 2024, 2025]
        )
        print(f"  {e_name:34s} [mean rRMSE={d_e['overall_mean_rel_rmse_pct']:5.1f}%]: {s_yr}")
    print("\n=== u01 Wave-Ratio Recovery (2024/2019 Resurgence & 2025/2024 Collapse) ===", flush=True)
    for e_name, wr in wave_ratio_summary.items():
        print(
            f"  {e_name:34s}: 2024/2019={wr['est_ratio_2024_vs_2019']:.2f}x (true {wr['true_ratio_2024_vs_2019']:.2f}x) | "
            f"2025/2024={wr['est_ratio_2025_vs_2024']:.3f}x (true {wr['true_ratio_2025_vs_2024']:.3f}x)"
        )
    print("\n=== u01 E6 Structural Misspecification / Anti-Inverse-Crime Benchmark ===", flush=True)
    for e_name, d_e in ms_all_age_summary.items():
        s_yr = " | ".join(
            f"{yr}: bias={d_e['by_year'][yr]['rel_bias_pct']:+.1f}% ({d_e['by_year'][yr]['fold_est_over_true']:.2f}x)"
            for yr in [2019, 2021, 2024, 2025]
        )
        print(f"  {e_name:34s} [mean rRMSE={d_e['overall_mean_rel_rmse_pct']:5.1f}%]: {s_yr}")
    for e_name, wr in ms_wave_ratio_summary.items():
        print(
            f"  {e_name:34s}: 2024/2019={wr['est_ratio_2024_vs_2019']:.2f}x (true {wr['true_ratio_2024_vs_2019']:.2f}x) | "
            f"2025/2024={wr['est_ratio_2025_vs_2024']:.3f}x (true {wr['true_ratio_2025_vs_2024']:.3f}x)"
        )
    print(f"Saved u01 outputs to {core.NC_OUT_DIR} in {summary['runtime_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
