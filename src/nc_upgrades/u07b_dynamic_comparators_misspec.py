#!/usr/bin/env python3
"""
NC Upgrade Module 7b (`u07b_dynamic_comparators_misspec.py`):
Dynamic Serocatalytic / Time-Varying FoI Comparators & Expanded Structural Misspecification (E7 / E8).

Strict Zero-Oracle Discipline:
  - Reuses the EXACT synthetic ground truth (`TRUE_CONFIG`, 20 replicates, seed `20261210`,
    56 age-stratified serology strata, 192 monthly notifications, 5 benchmark epochs) from
    `u01_simulation_recovery.py`, with all ground-truth fields (`p_true`, `p_eulerian_at_truth`)
    stripped from `sero_obs` prior to estimation.
  - Benchmark 1 (`u07b_dynamic_comparator_benchmark.csv`):
      Compares 9 estimators on the EXACT same 20 blinded replicates:
        (E1) Static serocatalytic estimator (>=100 IU/mL, no notifications)
        (E2) Domenech de Celles (2025) steady-state PPV estimator (>=100 IU/mL, no notifications)
        (E_tvFoI_100) `serofoi`-style penalized time-varying FoI birth-cohort Volterra
            deconvolution (>=100 IU/mL only, no ODE, no notifications; roughness penalty gamma
            selected objectively per replicate via Beta-Binomial AICc)
        (E_tvFoI_100_ppv) `E_tvFoI_100` scaled by baseline pre-pandemic non-boosting fraction
        (E_tvFoI_multi) `serosolver`-style multi-cutoff (40/80/100 IU/mL, all 56 strata)
            penalized birth-cohort Volterra deconvolution (no ODE, no notifications)
        (E_tvFoI_multi_ppv) `E_tvFoI_multi` scaled by baseline pre-pandemic non-boosting fraction
        (E3) Eulerian fixed-age coupled deconvolution (known kinetics)
        (E4) Lagrangian birth-cohort coupled SVEIARS-SIRWS deconvolution (known kinetics)
        (E5) Blind epistemic-prior Lagrangian birth-cohort deconvolution (zero knowledge of true
            D_R, eta_b, psi_boost, b0, kappa_NB, M_BB)
  - Benchmark 2 (`u07b_expanded_misspec_e7_e8.csv`):
      20 blinded replicates each under two expanded structural misspecification DGPs:
        (E7) Individual-level / breakthrough peak-dependent faster decay: all vaccinated
             breakthrough infections (V_{1..3}), asymptomatic infections (A), and secondary W
             breakthroughs follow a 1.8x faster post-peak heterogeneous mixture decay kernel
             (5-point Gauss-Hermite log-normal speed heterogeneity, sigma_het = 0.45), while
             unvaccinated symptomatic primary infections and natural-memory anamnestic boosting
             follow standard WHO/Serion community decay K_c(tau).
        (E8) Spatial / provincial epidemic heterogeneity (12-province metapopulation):
             12 provinces with staggered epidemic peak timing (phase shifts uniformly spanning
             -2.5 to +2.5 months) and log-normal provincial transmission intensity
             (SD(ln intensity) = 0.35, spanning ~0.5x to ~1.8x national mean, orthogonal to
             phase shift). National monthly notifications aggregate all 12 provinces, while
             each cross-sectional serosurvey stratum is sampled from a single random province.
      Evaluates blindly: E1 static, E2 steady-state PPV, E_tvFoI_100 (raw & baseline-PPV),
      and our unmodified blind-prior spatially/kinetically homogeneous birth-cohort estimator (E5).

Outputs saved to `results/nc_upgrades/`:
  - `u07b_dynamic_comparator_benchmark.csv`
  - `u07b_expanded_misspec_e7_e8.csv`
  - `u07b_summary.json`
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
from nc_upgrades import u01_simulation_recovery as u01

# ---------------------------------------------------------------------------
# Constants & Shared Design Configurations
# ---------------------------------------------------------------------------
TVFOI_YEARS = np.arange(2015, 2026, dtype=np.int64)  # 11 annual knots: <=2015, 2016, ..., 2025
TVFOI_N_T = len(TVFOI_YEARS)
TVFOI_ANCHOR_IDX = 4  # 2019 anchored at beta=0 (removes pure gauge translation alpha+c, beta-c)
TVFOI_FREE_T_IDXS = [m for m in range(TVFOI_N_T) if m != TVFOI_ANCHOR_IDX]
TVFOI_GAMMA_GRID = np.geomspace(0.05, 200.0, 15)  # objective zero-oracle penalty grid
TVFOI_B0_LIT = 0.0025  # generic literature assay background (matches E1/E2)

# Second-difference penalty matrix on beta_t (2015..2025) mapped to 18-parameter vector [alpha_0..7, beta_free]
_D2_FULL = np.zeros((TVFOI_N_T - 2, TVFOI_N_T), dtype=np.float64)
for _r in range(TVFOI_N_T - 2):
    _D2_FULL[_r, _r] = 1.0
    _D2_FULL[_r, _r + 1] = -2.0
    _D2_FULL[_r, _r + 2] = 1.0
_D2_FREE = _D2_FULL[:, TVFOI_FREE_T_IDXS]
TVFOI_S_THETA = np.zeros((core.N_AGE + TVFOI_N_T - 1, core.N_AGE + TVFOI_N_T - 1), dtype=np.float64)
TVFOI_S_THETA[core.N_AGE :, core.N_AGE :] = _D2_FREE.T @ _D2_FREE

# E7 Structural Misspecification Configuration (NEVER accessed by estimators!)
E7_CONFIG = {
    "fast_decay_mean_multiplier": 1.80,
    "decay_speed_log_sd": 0.45,
    "n_gh_quadrature": 5,
    "rise_anchor_days": 56.0,  # peak of serion_2008_scaled >=100 kernel; preserves acute rise kinetics
    "fast_channels": "V1_3_vaccinated_all_and_asymptomatic_A_and_W_breakthrough",
    "std_channels": "unvaccinated_symptomatic_S_to_I_and_natural_memory_W_to_R_boost",
}

# E8 12-Province Spatial Metapopulation Configuration (NEVER accessed by estimators!)
E8_CONFIG = {
    "n_provinces": 12,
    "phase_shift_min_months": -2.5,
    "phase_shift_max_months": 2.5,
    "intensity_log_sd": 0.35,
    # Deterministic orthogonal pairing of 12 Normal-quantile intensities with 12 uniform phase shifts
    "phase_pairing_perm": [5, 11, 2, 8, 0, 6, 9, 3, 10, 4, 1, 7],
}

_SIGMA_L = float(core.SIGMA)
_GAMMA_I_L = float(core.GAMMA_I)
_GAMMA_A_L = float(core.GAMMA_A)
_W_VAX_L = float(core.W_VAX)
_SEAS_AMP_L = float(core.SEAS_AMP)
_SEAS_PHASE_L = float(core.SEAS_PHASE)
_IMPORT_RATE_L = float(core.IMPORT_RATE_PER_100K_YR)


# ---------------------------------------------------------------------------
# Numba-Accelerated Specialized DGPs for E7 (Pathway-Split) & E8 (Phase-Shifted)
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def _rhs_sveiars_split_shifted_nb(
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
    phase_shift_yr: float,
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
    """SVEIARS-SIRWS ODE RHS returning exact pathway-split infection incidence:
      - inf_std[a]: unvaccinated symptomatic primary infections (origin o=0, fraction P_SYM[a, 0])
      - inf_fast[a]: vaccinated breakthroughs (o=1..6), asymptomatic primary infections, and W breakthroughs
      - bst_inc[a]: silent immune boosting (W -> R)
      - sym_inc[a]: symptomatic infections entering I
    Also supports provincial epidemic phase shift `phase_shift_yr` (0.0 for E7; [-2.5/12, +2.5/12] for E8).
    """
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

    # Shifted calendar clock for PHSM transitions & seasonal phase
    cy_eff = cal_yr - phase_shift_yr
    if cy_eff < 2020.06:
        ms, mo = 1.0, 1.0
    elif cy_eff < 2020.42:
        ms = max(0.05, 1.0 - r20 - 0.15)
        mo = max(0.05, 1.0 - r20)
    elif cy_eff < 2022.75:
        mv = max(0.05, 1.0 - r21)
        ms, mo = mv, mv
    elif cy_eff < 2023.17:
        ms = max(0.05, 1.0 - r23 - 0.10)
        mo = max(0.05, 1.0 - r23)
    elif cy_eff < 2023.58:
        pr = (cy_eff - 2023.17) / 0.41
        bs = max(0.05, 1.0 - r23 - 0.10)
        bo = max(0.05, 1.0 - r23)
        ms = bs + (1.0 - bs) * pr
        mo = bo + (1.0 - bo) * pr
    else:
        ms, mo = 1.0, 1.0

    if cal_yr <= 2016.5:
        pm = pre_scale
    elif cal_yr >= 2019.9:
        pm = 1.0
    else:
        u = (cal_yr - 2016.5) / 3.4
        pm = pre_scale + (1.0 - pre_scale) * 0.5 * (1.0 - math.cos(math.pi * u))

    seas = 1.0 + _SEAS_AMP_L * math.cos(
        2.0 * math.pi * (doy - (_SEAS_PHASE_L + phase_shift_yr * 365.25)) / 365.25
    )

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
    ib = tp * _IMPORT_RATE_L / 1.0e5 / 365.25

    inf_std = np.zeros(8, dtype=np.float64)
    inf_fast = np.zeros(8, dtype=np.float64)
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

        i_std_a = 0.0
        i_fast_a = bkf  # secondary breakthrough from waned memory W
        sfa = 0.0
        rca = 0.0
        for o in range(7):
            xv = st[a, o] if st[a, o] > 0.0 else 0.0
            fao = lam[a] * sus_orig[o] * xv
            uao = ia * (xv / xs)
            if uao > 0.5 * xv:
                uao = 0.5 * xv
            tot_o = fao + uao
            dY[a, o] -= tot_o
            if o == 0:
                i_std_a += p_sym_8x7[a, 0] * tot_o
                i_fast_a += (1.0 - p_sym_8x7[a, 0]) * tot_o
            else:
                i_fast_a += tot_o

            ev = st[a, 7 + o] if st[a, 7 + o] > 0.0 else 0.0
            iv = st[a, 14 + o] if st[a, 14 + o] > 0.0 else 0.0
            av = st[a, 21 + o] if st[a, 21 + o] > 0.0 else 0.0
            pr = _SIGMA_L * ev
            dY[a, 7 + o] += tot_o + (bkf if o == 0 else 0.0) - pr

            syo = p_sym_8x7[a, o] * pr
            asyo = (1.0 - p_sym_8x7[a, o]) * pr
            sfa += syo
            dY[a, 14 + o] += syo - _GAMMA_I_L * iv
            dY[a, 21 + o] += asyo - _GAMMA_A_L * av
            rca += _GAMMA_I_L * iv + _GAMMA_A_L * av

        inf_std[a] = i_std_a
        inf_fast[a] = i_fast_a
        sym_inc[a] = sfa

        for ri in (1, 3, 5):
            vr = st[a, ri] if st[a, ri] > 0.0 else 0.0
            vw = st[a, ri + 1] if st[a, ri + 1] > 0.0 else 0.0
            frw = _W_VAX_L * vr
            fws = _W_VAX_L * vw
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

    return dY, inf_std, inf_fast, bst_inc, sym_inc, N


@nb.njit(cache=True)
def _integrate_sveiars_split_shifted_nb(
    beta0: float,
    pre_scale: float,
    r20: float,
    r21: float,
    r23: float,
    dr_yr: float,
    rho_A: float,
    eta_b: float,
    s_W: float,
    phase_shift_yr: float,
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
    rec_std = np.zeros((n_rec, 8), dtype=np.float64)
    rec_fast = np.zeros((n_rec, 8), dtype=np.float64)
    rec_bst = np.zeros((n_rec, 8), dtype=np.float64)
    rec_sym = np.zeros((n_rec, 8), dtype=np.float64)
    rec_pop = np.zeros((n_rec, 8), dtype=np.float64)

    cur_t = 0.0
    next_rec_d = float(rec_start_day)
    ridx = 0

    for step in range(n_steps + 1):
        cy = start_year + cur_t / 365.25
        doy = cur_t % 365.25

        if cur_t >= next_rec_d - 1e-9 and ridx < n_rec:
            _, s0, f0, b0, sy0, N0 = _rhs_sveiars_split_shifted_nb(
                cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
                phase_shift_yr, C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov_s0, tdist_s0,
                sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
            )
            rec_cal[ridx] = cy
            for a in range(8):
                rec_std[ridx, a] = s0[a] / N0[a]
                rec_fast[ridx, a] = f0[a] / N0[a]
                rec_bst[ridx, a] = b0[a] / N0[a]
                rec_sym[ridx, a] = sy0[a] / N0[a]
                rec_pop[ridx, a] = N0[a]
            ridx += 1
            next_rec_d += 1.0

        if step == n_steps:
            break

        k1, _, _, _, _, _ = _rhs_sveiars_split_shifted_nb(
            cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            phase_shift_yr, C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov_s0, tdist_s0,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        tm = cur_t + 0.5 * dt_days
        cm = start_year + tm / 365.25
        dm = tm % 365.25
        k2, _, _, _, _, _ = _rhs_sveiars_split_shifted_nb(
            cm, dm, Y + 0.5 * dt_days * k1, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            phase_shift_yr, C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov_s0, tdist_s0,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        k3, _, _, _, _, _ = _rhs_sveiars_split_shifted_nb(
            cm, dm, Y + 0.5 * dt_days * k2, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            phase_shift_yr, C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov_s0, tdist_s0,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        te = cur_t + dt_days
        ce = start_year + te / 365.25
        de = te % 365.25
        k4, _, _, _, _, _ = _rhs_sveiars_split_shifted_nb(
            ce, de, Y + dt_days * k3, beta0, pre_scale, r20, r21, r23, dr_yr, rho_A, eta_b, s_W,
            phase_shift_yr, C_h, C_s, C_w, yrs, p_wpp, b_wpp, vcov_s0, tdist_s0,
            sus_orig, inf_orig, p_sym_8x7, aging_rate, imp_age_w,
        )
        Y = Y + (dt_days / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        for a in range(8):
            for j in range(30):
                if Y[a, j] < 0.0:
                    Y[a, j] = 0.0
        cur_t = te

    return (
        rec_cal[:ridx], rec_std[:ridx], rec_fast[:ridx],
        rec_bst[:ridx], rec_sym[:ridx], rec_pop[:ridx],
    )


@nb.njit(cache=True)
def _convolve_3channel_nodes_nb(
    day_idx: int,
    r1: np.ndarray,
    k1: np.ndarray,
    r2: np.ndarray,
    k2: np.ndarray,
    r3: np.ndarray,
    k3: np.ndarray,
    b0: float,
    seg_a: np.ndarray,
    seg_lo: np.ndarray,
    seg_hi: np.ndarray,
    seg_n: np.ndarray,
) -> np.ndarray:
    """Exact 163-node Lagrangian birth-cohort convolution combining 3 pathway-specific decay kernels."""
    k_len = len(k1)
    L = k_len if k_len < (day_idx + 1) else (day_idx + 1)
    csum = np.zeros((L + 1, 8), dtype=np.float64)
    for tau in range(L):
        w1 = k1[tau]
        w2 = k2[tau]
        w3 = k3[tau]
        sd = day_idx - tau
        for a in range(8):
            csum[tau + 1, a] = csum[tau, a] + w1 * r1[sd, a] + w2 * r2[sd, a] + w3 * r3[sd, a]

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


def run_sveiars_split_shifted(
    demo: Dict[str, object],
    *,
    phase_shift_yr: float = 0.0,
    cfg: Optional[Dict[str, object]] = None,
) -> Dict[str, np.ndarray]:
    c = u01.TRUE_CONFIG if cfg is None else cfg
    cal, r_std, r_fast, r_bst, r_sym, pop = _integrate_sveiars_split_shifted_nb(
        float(c["beta0"]), float(c["pre_scale"]), float(c["r20"]), float(c["r21"]), float(c["r23"]),
        float(c["dr_yr"]), float(c["rho_A"]), float(c["eta_b"]), float(c["s_W"]),
        float(phase_shift_yr), 1.0, 1955, 2026, 1999,
        demo["C_home"], demo["C_school"], demo["C_work_other"],
        demo["years"], demo["pop_by_yr"], demo["births_by_yr"],
        core.VAX_COV_S0, core.TGT_DIST_S0,
        core.SUS_ORIG, core.INF_ORIG, core.P_SYM_8x7, core.AGING_RATE, core.IMPORT_AGE_W,
    )
    return {
        "cal_yr": cal,
        "inf_std_rate": r_std,
        "inf_fast_rate": r_fast,
        "inf_rate": r_std + r_fast,
        "boost_rate": r_bst,
        "sym_rate": r_sym,
        "pop": pop,
    }


# ---------------------------------------------------------------------------
# E7 & E8 Synthetic Data-Generating Processes (Ground Truth + Observation Sampling)
# ---------------------------------------------------------------------------
def build_e7_heterogeneous_fast_kernels(
    kernels: Dict[str, object],
    *,
    base_kinetics: str = "serion_2008_scaled",
) -> Tuple[Dict[int, np.ndarray], Dict[str, object]]:
    """Build 5-point Gauss-Hermite heterogeneous post-peak fast-decay mixture kernels for E7:
      - Preserves acute seroconversion rise kinetics (tau <= 56 days) across all cutoffs,
      - Compresses post-peak decay by heterogeneous individual speed v ~ LogNormal(mu, sigma_het^2)
        with sigma_het = 0.45 and exact mean post-peak dwell reduction 1/1.80 (1.8x faster mean decay),
      - Guarantees strict monotone cutoff ordering K_40 >= K_80 >= K_100 at every lag tau.
    """
    n_gh = int(E7_CONFIG["n_gh_quadrature"])
    sigma_het = float(E7_CONFIG["decay_speed_log_sd"])
    mean_mult = float(E7_CONFIG["fast_decay_mean_multiplier"])
    tau_rise = float(E7_CONFIG["rise_anchor_days"])

    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_gh)
    w_q = gh_w / math.sqrt(math.pi)
    mu_lnv = math.log(mean_mult) + 0.5 * sigma_het * sigma_het
    v_q = np.exp(mu_lnv + math.sqrt(2.0) * sigma_het * gh_x)

    base_dict = kernels[base_kinetics]
    grid_d = np.arange(0, len(base_dict[100]), dtype=np.float64)
    k_fast: Dict[int, np.ndarray] = {}
    for c, k_std in base_dict.items():
        k_mix = np.zeros_like(k_std)
        for wq, vq in zip(w_q, v_q):
            tau_eff = np.where(grid_d <= tau_rise, grid_d, tau_rise + float(vq) * (grid_d - tau_rise))
            k_mix += float(wq) * np.interp(tau_eff, grid_d, k_std, left=0.0, right=0.0)
        k_mix[0] = 0.0
        k_fast[int(c)] = k_mix

    assert np.all(k_fast[40] >= k_fast[80] - 1e-12) and np.all(k_fast[80] >= k_fast[100] - 1e-12)
    diag = {
        "v_quadrature_speeds": [round(float(v), 4) for v in v_q],
        "w_quadrature_weights": [round(float(w), 4) for w in w_q],
        "omega100_std_yr": round(float(base_dict[100].sum() / 365.25), 4),
        "omega100_fast_yr": round(float(k_fast[100].sum() / 365.25), 4),
        "omega100_speedup_ratio": round(float(base_dict[100].sum() / k_fast[100].sum()), 3),
        "omega40_std_yr": round(float(base_dict[40].sum() / 365.25), 4),
        "omega40_fast_yr": round(float(k_fast[40].sum() / 365.25), 4),
    }
    return k_fast, diag


def build_e7_serosurvey_template(
    sim_e7: Dict[str, np.ndarray],
    kernels: Dict[str, object],
    k_fast: Dict[int, np.ndarray],
    targets: Dict[str, object],
) -> List[Dict[str, object]]:
    """Construct 56-stratum synthetic serosurvey template under E7 heterogeneous breakthrough decay."""
    cal = sim_e7["cal_yr"]
    kin = u01.TRUE_CONFIG["kinetics"]
    k_std = kernels[kin]
    b0 = float(u01.TRUE_CONFIG["b0"])
    psi_b = float(u01.TRUE_CONFIG["psi_boost"])
    cg = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]

    r_std = sim_e7["inf_std_rate"]
    r_fast = sim_e7["inf_fast_rate"]
    r_bst = psi_b * sim_e7["boost_rate"]

    template: List[Dict[str, object]] = []
    for ep_key, s_yr, wpp_yr in u01.BENCHMARK_EPOCHS:
        di = int(np.argmin(np.abs(cal - s_yr)))
        p_nodes = _convolve_3channel_nodes_nb(
            di, r_std, k_std[100], r_fast, k_fast[100], r_bst, k_std[100],
            b0, cg["seg_a"], cg["seg_lo"], cg["seg_hi"], cg["seg_n"],
        )
        for a in range(core.N_AGE):
            n_samp = 450.0 if a < 2 else 800.0
            nw = age8_w[wpp_yr][a]
            w8 = np.zeros(core.N_AGE, dtype=np.float64)
            w8[a] = 1.0
            template.append({
                "obs_id": f"E7_{ep_key}_a{a}_{core.AGE_KEYS[a]}_c100",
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
                "p_true": float(np.dot(nw, p_nodes)),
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
            p_nodes = _convolve_3channel_nodes_nb(
                di, r_std, k_std[cut], r_fast, k_fast[cut], r_bst, k_std[cut],
                b0, cg["seg_a"], cg["seg_lo"], cg["seg_hi"], cg["seg_n"],
            )
            for a in (3, 4, 5, 6):
                nw = age8_w[wpp_yr][a]
                w8 = np.zeros(core.N_AGE, dtype=np.float64)
                w8[a] = 1.0
                template.append({
                    "obs_id": f"E7_{ep_key}_a{a}_{core.AGE_KEYS[a]}_c{cut}",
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
                    "p_true": float(np.dot(nw, p_nodes)),
                    "weights": w8,
                    "node_weights": nw,
                    "is_primary_c100": False,
                })
    return template


def build_e8_12province_metapopulation(
    demo: Dict[str, object],
    kernels: Dict[str, object],
    targets: Dict[str, object],
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, object]], np.ndarray, Dict[str, object]]:
    """Construct 12-province heterogeneous metapopulation ground truth for E8:
      - 12 equal-population provinces with log-normal transmission intensity xi_p
        (exact SD(ln xi) = 0.35, mean(xi) = 1.0, spanning ~0.50x to ~1.78x)
      - Staggered epidemic peak timing delta_p uniformly spanning [-2.5, +2.5] months,
        orthogonally paired with xi_p
      - Returns:
          sim_nat: exact national aggregate trajectory (inf_rate, boost_rate, sym_rate, pop, cal_yr)
          template_e8: 56 strata, each storing `p_prov_12` (len-12 vector of exact provincial
                       seroprevalences so each stratum samples a single random province!)
          mu_mo_nat: national expected monthly notifications aggregating all 12 provinces
          prov_diag: JSON-serializable provincial design metadata
    """
    n_prov = int(E8_CONFIG["n_provinces"])
    z_raw = stats.norm.ppf((np.arange(n_prov) + 0.5) / n_prov)
    z_std = (z_raw - z_raw.mean()) / z_raw.std(ddof=0)
    xi_raw = np.exp(float(E8_CONFIG["intensity_log_sd"]) * z_std)
    xi_12 = xi_raw / xi_raw.mean()

    delta_base = np.linspace(
        float(E8_CONFIG["phase_shift_min_months"]),
        float(E8_CONFIG["phase_shift_max_months"]),
        n_prov,
    )
    perm = np.asarray(E8_CONFIG["phase_pairing_perm"], dtype=np.int64)
    delta_12 = delta_base[perm]

    kin = u01.TRUE_CONFIG["kinetics"]
    k_dict = kernels[kin]
    b0 = float(u01.TRUE_CONFIG["b0"])
    psi_b = float(u01.TRUE_CONFIG["psi_boost"])
    cg = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]

    prov_sims = []
    prov_meta = []
    for p_idx in range(n_prov):
        sim_p = run_sveiars_split_shifted(demo, phase_shift_yr=float(delta_12[p_idx]) / 12.0)
        # Apply provincial transmission intensity multiplier xi_p to incidence & seroconversion rates
        xp = float(xi_12[p_idx])
        sim_p["inf_rate"] = xp * sim_p["inf_rate"]
        sim_p["boost_rate"] = xp * sim_p["boost_rate"]
        sim_p["sym_rate"] = xp * sim_p["sym_rate"]
        prov_sims.append(sim_p)

        cal_p = sim_p["cal_yr"]
        mk_w = (cal_p >= 2023.5) & (cal_p < 2025.5)
        tot_d = (sim_p["inf_rate"] * sim_p["pop"]).sum(axis=1)
        pk_yr = float(cal_p[mk_w][np.argmax(tot_d[mk_w])])
        ann_p = u01.compute_annual_true_rates(sim_p)
        prov_meta.append({
            "province_id": f"P{p_idx + 1:02d}",
            "intensity_multiplier": round(xp, 4),
            "phase_shift_months": round(float(delta_12[p_idx]), 3),
            "peak_2024_cal_yr": round(pk_yr, 3),
            "inf_2019_100k": round(float(ann_p[2019]["inf_all_100k"]), 1),
            "inf_2024_100k": round(float(ann_p[2024]["inf_all_100k"]), 1),
            "inf_2025_100k": round(float(ann_p[2025]["inf_all_100k"]), 1),
        })

    # National aggregate trajectory across the 12 equal-share provinces
    cal_nat = prov_sims[0]["cal_yr"].copy()
    pop_nat = prov_sims[0]["pop"].copy()
    inf_nat = np.mean([sp["inf_rate"] for sp in prov_sims], axis=0)
    bst_nat = np.mean([sp["boost_rate"] for sp in prov_sims], axis=0)
    sym_nat = np.mean([sp["sym_rate"] for sp in prov_sims], axis=0)
    sim_nat = {
        "cal_yr": cal_nat,
        "inf_rate": inf_nat,
        "boost_rate": bst_nat,
        "sym_rate": sym_nat,
        "pop": pop_nat,
    }

    # National monthly expected notifications aggregating all 12 provinces
    month_slices = core.compute_month_slices(cal_nat, targets)
    sym_tot_d_nat = (sym_nat * pop_nat).sum(axis=1)
    sym_mo_nat = np.array([sym_tot_d_nat[a:z].sum() for a, z in month_slices], dtype=np.float64)
    rho_mo_true = core.eval_monotone_rho(targets["mo_cal"], u01.TRUE_CONFIG["rho_coefs"])
    mu_mo_nat = sym_mo_nat * rho_mo_true

    # Precompute exact provincial birth-cohort seroprevalence for all 56 strata x 12 provinces
    template_e8: List[Dict[str, object]] = []

    def _prov_p_nodes(di: int, cut: int) -> np.ndarray:
        out = np.empty((n_prov, len(cg["x_nodes"])), dtype=np.float64)
        kd = k_dict[cut]
        for p_idx in range(n_prov):
            sr_p = prov_sims[p_idx]["inf_rate"] + psi_b * prov_sims[p_idx]["boost_rate"]
            out[p_idx] = core.convolve_cohort_nodes_day(di, sr_p, kd, cg, b0=b0)
        return out

    for ep_key, s_yr, wpp_yr in u01.BENCHMARK_EPOCHS:
        di = int(np.argmin(np.abs(cal_nat - s_yr)))
        pn_12 = _prov_p_nodes(di, 100)
        for a in range(core.N_AGE):
            n_samp = 450.0 if a < 2 else 800.0
            nw = age8_w[wpp_yr][a]
            w8 = np.zeros(core.N_AGE, dtype=np.float64)
            w8[a] = 1.0
            p_prov = pn_12 @ nw  # len 12
            template_e8.append({
                "obs_id": f"E8_{ep_key}_a{a}_{core.AGE_KEYS[a]}_c100",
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
                "p_prov_12": p_prov,
                "p_true": float(np.mean(p_prov)),
                "weights": w8,
                "node_weights": nw,
                "is_primary_c100": True,
            })

    for ep_key, s_yr, wpp_yr in [
        ("2019_endemic_base", 2019.50, 2019),
        ("2024_resurgence_peak", 2024.55, 2024),
    ]:
        di = int(np.argmin(np.abs(cal_nat - s_yr)))
        for cut in (40, 80):
            pn_12 = _prov_p_nodes(di, cut)
            for a in (3, 4, 5, 6):
                nw = age8_w[wpp_yr][a]
                w8 = np.zeros(core.N_AGE, dtype=np.float64)
                w8[a] = 1.0
                p_prov = pn_12 @ nw
                template_e8.append({
                    "obs_id": f"E8_{ep_key}_a{a}_{core.AGE_KEYS[a]}_c{cut}",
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
                    "p_prov_12": p_prov,
                    "p_true": float(np.mean(p_prov)),
                    "weights": w8,
                    "node_weights": nw,
                    "is_primary_c100": False,
                })

    prov_diag = {
        "n_provinces": n_prov,
        "sd_ln_intensity": round(float(np.std(np.log(xi_12), ddof=0)), 4),
        "min_intensity": round(float(np.min(xi_12)), 4),
        "max_intensity": round(float(np.max(xi_12)), 4),
        "mean_intensity": round(float(np.mean(xi_12)), 4),
        "phase_shift_span_months": [float(np.min(delta_12)), float(np.max(delta_12))],
        "corr_ln_intensity_vs_phase": round(float(np.corrcoef(np.log(xi_12), delta_12)[0, 1]), 4),
        "provinces": prov_meta,
    }
    return sim_nat, template_e8, mu_mo_nat, prov_diag


def sample_e8_spatial_dataset(
    rng: np.random.Generator,
    template_e8: List[Dict[str, object]],
    mu_mo_nat: np.ndarray,
) -> Tuple[List[Dict[str, object]], np.ndarray, List[Dict[str, float]]]:
    """Sample one blinded E8 realization:
      - Each cross-sectional serosurvey stratum randomly selects 1 of the 12 provinces and draws
        Beta-Binomial counts from THAT province's seroprevalence (strip all truth fields!).
      - National monthly notifications drawn from NB2 around aggregated 12-province expectation.
      - Independent blind Uniform epistemic priors for E5.
    """
    m_bb = float(u01.TRUE_CONFIG["m_bb_true"])
    n_prov = int(E8_CONFIG["n_provinces"])
    sero_obs: List[Dict[str, object]] = []
    for rec in template_e8:
        p_idx = int(rng.integers(0, n_prov))
        n_i = int(round(rec["n_tot"]))
        p_i = float(np.clip(rec["p_prov_12"][p_idx], 1e-6, 1.0 - 1e-6))
        p_draw = rng.beta(m_bb * p_i, m_bb * (1.0 - p_i))
        k_i = int(rng.binomial(n_i, p_draw))
        r_clean = {
            k: v
            for k, v in dict(rec).items()
            if k not in ("p_true", "p_eulerian_at_truth", "p_prov_12")
        }
        r_clean["k_pos"] = float(k_i)
        r_clean["obs_pct"] = 100.0 * k_i / n_i
        sero_obs.append(r_clean)

    kp = float(u01.TRUE_CONFIG["kappa_nb_true"])
    lam_mo = rng.gamma(shape=kp, scale=np.maximum(mu_mo_nat, 1e-6) / kp)
    y_mo = rng.poisson(lam_mo).astype(np.float64)

    blind_priors = []
    for _ in range(3):
        blind_priors.append({
            "dr_yr": float(rng.uniform(20.0, 65.0)),
            "eta_b": float(rng.uniform(0.35, 0.90)),
            "psi_boost": float(rng.uniform(0.40, 1.00)),
            "b0": float(rng.uniform(0.0010, 0.0050)),
        })
    return sero_obs, y_mo, blind_priors


# ---------------------------------------------------------------------------
# Modern Serology-Only Time-Varying FoI Deconvolution (`E_tvFoI_100` & `E_tvFoI_multi`)
# ---------------------------------------------------------------------------
def build_volterra_padded_tensors(
    sero_records: List[Dict[str, object]],
    cal_yr_grid: np.ndarray,
    k_dict: Dict[int, np.ndarray],
    cohort_grid: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute exact 163-node Lagrangian birth-cohort Volterra basis tensors W[s, i, a, m]
    mapping annual seroconversion hazards lambda_sero(a, m) (m = <=2015, 2016, ..., 2025) to
    cumulative antibody exceedance hazard at every survey day and cutoff.
    Verified to match `core.convolve_cohort_nodes_day` to < 1e-15 machine epsilon.
    """
    seg_a = cohort_grid["seg_a"]
    seg_lo = cohort_grid["seg_lo"]
    seg_hi = cohort_grid["seg_hi"]
    seg_n = cohort_grid["seg_n"]
    n_nodes = len(seg_n)
    day_bin = np.clip(np.floor(cal_yr_grid).astype(np.int64) - int(TVFOI_YEARS[0]), 0, TVFOI_N_T - 1)

    cache: Dict[Tuple[int, int], np.ndarray] = {}
    nw_list: List[np.ndarray] = []
    w_list: List[np.ndarray] = []
    max_nz = 0

    for rec in sero_records:
        di = int(np.argmin(np.abs(cal_yr_grid - float(rec["survey_yr"]))))
        cut = int(rec["cutoff"])
        key = (di, cut)
        if key not in cache:
            kd = k_dict[cut]
            L = min(len(kd), di + 1)
            W_n = np.zeros((n_nodes, core.N_AGE, TVFOI_N_T), dtype=np.float64)
            b_tau = day_bin[di - np.arange(L)]
            w_tau = kd[:L] / 365.25
            csum = np.zeros((L + 1, TVFOI_N_T), dtype=np.float64)
            for m in range(TVFOI_N_T):
                csum[1:, m] = np.cumsum(np.where(b_tau == m, w_tau, 0.0))
            for i in range(n_nodes):
                for s in range(seg_n[i]):
                    lo = seg_lo[i, s]
                    if lo < L:
                        hi = min(seg_hi[i, s], L)
                        a = seg_a[i, s]
                        W_n[i, a, :] += csum[hi, :] - csum[lo, :]
            cache[key] = W_n
        nw = np.asarray(rec["node_weights"], dtype=np.float64)
        nz = nw > 0.0
        max_nz = max(max_nz, int(np.sum(nz)))
        nw_list.append(nw[nz])
        w_list.append(cache[key][nz])

    n_s = len(sero_records)
    NW = np.zeros((n_s, max_nz), dtype=np.float64)
    W4 = np.zeros((n_s, max_nz, core.N_AGE, TVFOI_N_T), dtype=np.float64)
    for s in range(n_s):
        k = len(nw_list[s])
        NW[s, :k] = nw_list[s]
        W4[s, :k] = w_list[s]
    return NW, W4


def _tvfoi_predict_p_and_jac(
    theta: np.ndarray,
    NW: np.ndarray,
    W4: np.ndarray,
    *,
    b0: float = TVFOI_B0_LIT,
) -> Tuple[np.ndarray, np.ndarray]:
    u = np.exp(np.clip(theta[: core.N_AGE], -12.0, 4.0))
    beta = np.zeros(TVFOI_N_T, dtype=np.float64)
    beta[TVFOI_FREE_T_IDXS] = theta[core.N_AGE :]
    v = np.exp(np.clip(beta, -8.0, 6.0))

    W_v = np.einsum("siam,m->sia", W4, v)
    H = np.einsum("sia,a->si", W_v, u)
    e_mH = np.exp(-np.clip(H, 0.0, 50.0))
    one_m_b0 = 1.0 - float(b0)
    p = np.einsum("si,si->s", NW, float(b0) + one_m_b0 * (1.0 - e_mH))

    d_H = NW * one_m_b0 * e_mH
    J = np.empty((NW.shape[0], core.N_AGE + TVFOI_N_T - 1), dtype=np.float64)
    J[:, : core.N_AGE] = np.einsum("si,sia->sa", d_H, W_v) * u[None, :]
    W_u = np.einsum("siam,a->sim", W4, u)
    d_beta_all = np.einsum("si,sim->sm", d_H, W_u) * v[None, :]
    J[:, core.N_AGE :] = d_beta_all[:, TVFOI_FREE_T_IDXS]
    return p, J


def fit_tvfoi_deconvolution(
    k_arr: np.ndarray,
    n_arr: np.ndarray,
    NW: np.ndarray,
    W4: np.ndarray,
    f_nonboost_base: np.ndarray,
    *,
    b0: float = TVFOI_B0_LIT,
    gamma_grid: np.ndarray = TVFOI_GAMMA_GRID,
) -> Dict[str, object]:
    """Fit penalized birth-cohort Volterra time-varying FoI deconvolution (serology-only, NO ODE,
    NO notifications) via Beta-Binomial penalized MLE with second-difference penalty
    0.5 * gamma * sum_t (Delta^2 beta_t)^2.
    Roughness parameter gamma is selected objectively per replicate by minimizing Beta-Binomial AICc
    using exact effective degrees of freedom edf(gamma) = tr((H + gamma * S)^{-1} H) + 1.
    Returns both raw seroconversion-hazard rates and baseline pre-pandemic non-boosting adjusted rates.
    """
    n_params = core.N_AGE + TVFOI_N_T - 1
    bounds = [(-10.0, 2.0)] * core.N_AGE + [(-6.0, 4.0)] * (TVFOI_N_T - 1)
    x_warm = np.zeros(n_params, dtype=np.float64)
    x_warm[: core.N_AGE] = -3.0

    N_obs = len(k_arr)
    eye_p = 1e-9 * np.eye(n_params, dtype=np.float64)
    best_rec: Optional[Tuple[float, float, np.ndarray, float, float, float]] = None

    # Sweep gamma high -> low for smooth warm-started continuation
    for g_val in sorted([float(x) for x in gamma_grid], reverse=True):
        # Stage 1: Binomial penalized warm start
        def obj_binom(th: np.ndarray) -> Tuple[float, np.ndarray]:
            p, J = _tvfoi_predict_p_and_jac(th, NW, W4, b0=b0)
            p_c = np.clip(p, 1e-8, 1.0 - 1e-8)
            ll = float(np.sum(k_arr * np.log(p_c) + (n_arr - k_arr) * np.log(1.0 - p_c)))
            d_p = k_arr / p_c - (n_arr - k_arr) / (1.0 - p_c)
            pen = 0.5 * g_val * float(th @ (TVFOI_S_THETA @ th))
            grad_pen = g_val * (TVFOI_S_THETA @ th)
            return -(ll - pen), -(d_p @ J - grad_pen)

        res_b = optimize.minimize(
            obj_binom, x_warm, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 300},
        )
        th_h = res_b.x.copy()
        p_h, J_h = _tvfoi_predict_p_and_jac(th_h, NW, W4, b0=b0)
        ll_bb, m_hat, _ = core.fit_betabinom_dispersion_mle(k_arr, n_arr, p_h)
        m_c = float(np.clip(m_hat, 5.0, 5000.0))

        # Stage 2: Alternating Beta-Binomial penalized MLE & exact dispersion profiling
        for _ in range(3):
            def obj_bb(th: np.ndarray) -> Tuple[float, np.ndarray]:
                p, J = _tvfoi_predict_p_and_jac(th, NW, W4, b0=b0)
                p_c = np.clip(p, 1e-7, 1.0 - 1e-7)
                a = m_c * p_c
                b = m_c * (1.0 - p_c)
                ll = float(np.sum(special.betaln(k_arr + a, n_arr - k_arr + b) - special.betaln(a, b)))
                d_p = m_c * (
                    special.digamma(k_arr + a)
                    - special.digamma(n_arr - k_arr + b)
                    - special.digamma(a)
                    + special.digamma(b)
                )
                pen = 0.5 * g_val * float(th @ (TVFOI_S_THETA @ th))
                grad_pen = g_val * (TVFOI_S_THETA @ th)
                return -(ll - pen), -(d_p @ J - grad_pen)

            res = optimize.minimize(
                obj_bb, th_h, jac=True, method="L-BFGS-B", bounds=bounds,
                options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 300},
            )
            th_h = res.x.copy()
            p_h, J_h = _tvfoi_predict_p_and_jac(th_h, NW, W4, b0=b0)
            ll_bb, m_new, _ = core.fit_betabinom_dispersion_mle(k_arr, n_arr, p_h)
            m_new_c = float(np.clip(m_new, 5.0, 5000.0))
            if abs(math.log(m_new_c) - math.log(m_c)) < 0.01:
                m_c = m_new_c
                break
            m_c = m_new_c

        x_warm = th_h.copy()
        p_c = np.clip(p_h, 1e-7, 1.0 - 1e-7)
        phi_i = (m_c + n_arr) / (m_c + 1.0)
        w_f = n_arr / (p_c * (1.0 - p_c) * phi_i)
        H = J_h.T @ (w_f[:, None] * J_h)
        edf = float(np.trace(np.linalg.solve(H + g_val * TVFOI_S_THETA + eye_p, H)))
        k_eff = edf + 1.0  # +1 for profiled M_BB
        aicc = -2.0 * ll_bb + 2.0 * k_eff + 2.0 * k_eff * (k_eff + 1.0) / max(N_obs - k_eff - 1.0, 1.0)

        if best_rec is None or aicc < best_rec[0]:
            best_rec = (aicc, g_val, th_h.copy(), edf, m_c, ll_bb)

    assert best_rec is not None
    aicc_b, g_b, th_b, edf_b, m_b, ll_b = best_rec
    alpha_hat = th_b[: core.N_AGE]
    beta_hat = np.zeros(TVFOI_N_T, dtype=np.float64)
    beta_hat[TVFOI_FREE_T_IDXS] = th_b[core.N_AGE :]
    lam_raw_100k = np.outer(np.exp(alpha_hat), np.exp(beta_hat)) * 1e5  # 8 x 11
    lam_ppv_100k = lam_raw_100k * f_nonboost_base[:, None]

    rates_raw = {int(yr): lam_raw_100k[:, int(yr) - 2015].copy() for _, _, yr in u01.BENCHMARK_EPOCHS}
    rates_ppv = {int(yr): lam_ppv_100k[:, int(yr) - 2015].copy() for _, _, yr in u01.BENCHMARK_EPOCHS}
    return {
        "rates_raw": rates_raw,
        "rates_ppv": rates_ppv,
        "gamma_star": float(g_b),
        "edf": float(edf_b),
        "m_bb": float(m_b),
        "ll_bb": float(ll_b),
        "aicc": float(aicc_b),
    }


def compute_e1_e2_rates(
    sero_obs: List[Dict[str, object]],
    steady_ppv: np.ndarray,
    kernels: Dict[str, object],
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Compute E1 (static serocatalytic) and E2 (Domenech steady-state PPV) identical to u01."""
    kin = "serion_2008_scaled"
    b0_lit = TVFOI_B0_LIT
    om100 = kernels["omega_yr"][kin][100]
    om100_lt1y = kernels["omega_lt1y_yr"][kin][100]

    e1_rates: Dict[int, np.ndarray] = {}
    e2_rates: Dict[int, np.ndarray] = {}
    for _, _, yr in u01.BENCHMARK_EPOCHS:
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
        e1_rates[yr][a] = (1.0 - math.exp(-lam_e1)) * 1e5

        lam_e2 = (steady_ppv[a] * h_spec_hat) / max(om100_lt1y, 1e-6)
        e2_rates[yr][a] = (1.0 - math.exp(-lam_e2)) * 1e5

    return e1_rates, e2_rates


# ---------------------------------------------------------------------------
# Worker Pool Initialization & Parallel Replicate Runners
# ---------------------------------------------------------------------------
_W_F_NONBOOST: Optional[np.ndarray] = None
_W_NW100: Optional[np.ndarray] = None
_W_W4_100: Optional[np.ndarray] = None
_W_NWALL: Optional[np.ndarray] = None
_W_W4_ALL: Optional[np.ndarray] = None


def _init_u07b_worker(
    steady_ppv: np.ndarray,
    f_nonboost: np.ndarray,
    nw100: np.ndarray,
    w4_100: np.ndarray,
    nwall: np.ndarray,
    w4_all: np.ndarray,
) -> None:
    global _W_F_NONBOOST, _W_NW100, _W_W4_100, _W_NWALL, _W_W4_ALL
    u01._init_worker(steady_ppv)
    _W_F_NONBOOST = f_nonboost
    _W_NW100 = nw100
    _W_W4_100 = w4_100
    _W_NWALL = nwall
    _W_W4_ALL = w4_all


def _run_base_e1_e2_e3_tvfoi(
    args: Tuple[int, List[Dict[str, object]], np.ndarray, List[Dict[str, float]]]
) -> Dict[str, object]:
    rep_idx, sero_obs, y_mo, _ = args
    e1_rates, e2_rates = compute_e1_e2_rates(sero_obs, u01._W_DOMENECH_STEADY_PPV, u01._W_KERNELS)

    # E3: Eulerian fixed-age deconvolution (exact match to u01)
    fit_e3 = u01._fit_dynamic_estimator(
        sero_obs,
        y_mo,
        use_eulerian=True,
        assumed_dr_yr=u01.TRUE_CONFIG["dr_yr"],
        assumed_eta_b=u01.TRUE_CONFIG["eta_b"],
        assumed_psi_b=u01.TRUE_CONFIG["psi_boost"],
        assumed_b0=u01.TRUE_CONFIG["b0"],
        polish_maxiter=150,
    )

    # E_tvFoI_100 (40 primary >=100 IU/mL strata) & E_tvFoI_multi (all 56 multi-cutoff strata)
    sub100 = [r for r in sero_obs if r["is_primary_c100"]]
    k100 = np.array([r["k_pos"] for r in sub100], dtype=np.float64)
    n100 = np.array([r["n_tot"] for r in sub100], dtype=np.float64)
    fit_tv100 = fit_tvfoi_deconvolution(k100, n100, _W_NW100, _W_W4_100, _W_F_NONBOOST)

    kall = np.array([r["k_pos"] for r in sero_obs], dtype=np.float64)
    nall = np.array([r["n_tot"] for r in sero_obs], dtype=np.float64)
    fit_tvm = fit_tvfoi_deconvolution(kall, nall, _W_NWALL, _W_W4_ALL, _W_F_NONBOOST)

    return {
        "rep_idx": rep_idx,
        "e1_rates": e1_rates,
        "e2_rates": e2_rates,
        "fit_e3": fit_e3,
        "fit_tv100": fit_tv100,
        "fit_tvm": fit_tvm,
    }


def _run_base_e4(
    args: Tuple[int, List[Dict[str, object]], np.ndarray, List[Dict[str, float]]]
) -> Dict[str, object]:
    rep_idx, sero_obs, y_mo, _ = args
    # E4: Well-specified Lagrangian birth-cohort deconvolution (exact match to u01)
    fit_e4 = u01._fit_dynamic_estimator(
        sero_obs,
        y_mo,
        use_eulerian=False,
        assumed_dr_yr=u01.TRUE_CONFIG["dr_yr"],
        assumed_eta_b=u01.TRUE_CONFIG["eta_b"],
        assumed_psi_b=u01.TRUE_CONFIG["psi_boost"],
        assumed_b0=u01.TRUE_CONFIG["b0"],
        polish_maxiter=160,
    )
    return {"rep_idx": rep_idx, "fit_e4": fit_e4}


def _run_base_e5(
    args: Tuple[int, List[Dict[str, object]], np.ndarray, List[Dict[str, float]]]
) -> Dict[str, object]:
    return u01._run_single_replicate_e5(args)


def _run_misspec_e7_or_e8_replicate(
    args: Tuple[int, List[Dict[str, object]], np.ndarray, List[Dict[str, float]]]
) -> Dict[str, object]:
    """Run zero-oracle E1, E2, E_tvFoI_100 (raw & baseline-PPV), and unmodified blind-prior E5
    on one E7 or E8 synthetic replicate."""
    rep_idx, sero_obs, y_mo, blind_priors = args
    e1_rates, e2_rates = compute_e1_e2_rates(sero_obs, u01._W_DOMENECH_STEADY_PPV, u01._W_KERNELS)

    sub100 = [r for r in sero_obs if r["is_primary_c100"]]
    k100 = np.array([r["k_pos"] for r in sub100], dtype=np.float64)
    n100 = np.array([r["n_tot"] for r in sub100], dtype=np.float64)
    fit_tv100 = fit_tvfoi_deconvolution(k100, n100, _W_NW100, _W_W4_100, _W_F_NONBOOST)

    # Unmodified blind-prior spatially/kinetically homogeneous coupled birth-cohort estimator (E5)
    fit_e5 = u01._fit_blind_epistemic_ensemble(sero_obs, y_mo, blind_priors)

    return {
        "rep_idx": rep_idx,
        "e1_rates": e1_rates,
        "e2_rates": e2_rates,
        "fit_tv100": fit_tv100,
        "fit_e5": fit_e5,
    }


# ---------------------------------------------------------------------------
# Aggregation & Summary Metrics (Exact rRMSE, Wave Ratios, 95% Empirical Intervals)
# ---------------------------------------------------------------------------
def aggregate_benchmark_metrics(
    ann_true: Dict[int, Dict[str, np.ndarray]],
    estimator_order: List[str],
    est_rate_extractor,
    n_replicates: int,
    *,
    scenario_name: str,
) -> Tuple[pd.DataFrame, Dict[str, object], Dict[str, object]]:
    """Aggregate epoch x stratum metrics, all-age rRMSE, and wave ratios (2021/2019 trough,
    2024/2019 peak, 2025/2024 collapse) with 95% empirical intervals across replicates."""
    stratum_labels = core.AGE_KEYS + ["all_ages", "pediatric_lt10y", "vaccine_screened_ge5y"]
    bench_rows: List[Dict[str, object]] = []
    all_age_reps: Dict[str, Dict[int, np.ndarray]] = {e: {} for e in estimator_order}

    for ep_key, _, yr in u01.BENCHMARK_EPOCHS:
        pop_yr = ann_true[yr]["pop"]
        w_all = pop_yr / pop_yr.sum()
        w_lt10 = pop_yr[:4] / pop_yr[:4].sum()
        w_ge5 = pop_yr[3:] / pop_yr[3:].sum()

        true_vec = np.zeros(11, dtype=np.float64)
        true_vec[:8] = ann_true[yr]["inf_rate_100k"]
        true_vec[8] = ann_true[yr]["inf_all_100k"]
        true_vec[9] = ann_true[yr]["inf_lt10_100k"]
        true_vec[10] = ann_true[yr]["inf_ge5_100k"]

        est_mats = {e: np.zeros((n_replicates, 11), dtype=np.float64) for e in estimator_order}
        for m_i in range(n_replicates):
            for e_name in estimator_order:
                r_vec = np.asarray(est_rate_extractor(m_i, e_name, yr), dtype=np.float64)
                est_mats[e_name][m_i, :8] = r_vec
                est_mats[e_name][m_i, 8] = float(np.dot(w_all, r_vec))
                est_mats[e_name][m_i, 9] = float(np.dot(w_lt10, r_vec[:4]))
                est_mats[e_name][m_i, 10] = float(np.dot(w_ge5, r_vec[3:]))

        for e_name in estimator_order:
            all_age_reps[e_name][yr] = est_mats[e_name][:, 8].copy()

        for s_idx, s_lbl in enumerate(stratum_labels):
            tr_val = float(true_vec[s_idx])
            for e_name in estimator_order:
                vals = est_mats[e_name][:, s_idx]
                mean_v = float(np.mean(vals))
                sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                med_v = float(np.median(vals))
                bias_v = mean_v - tr_val
                rmse_v = float(np.sqrt(np.mean((vals - tr_val) ** 2)))
                bench_rows.append({
                    "scenario": scenario_name,
                    "epoch_key": ep_key,
                    "year": int(yr),
                    "stratum": s_lbl,
                    "estimator": e_name,
                    "true_inf_rate_100k": tr_val,
                    "est_mean_100k": mean_v,
                    "est_sd_100k": sd_v,
                    "est_median_100k": med_v,
                    "est_q025_100k": float(np.percentile(vals, 2.5)),
                    "est_q975_100k": float(np.percentile(vals, 97.5)),
                    "bias_100k": bias_v,
                    "rel_bias_pct": bias_v / max(tr_val, 1e-6) * 100.0,
                    "rmse_100k": rmse_v,
                    "rel_rmse_pct": rmse_v / max(tr_val, 1e-6) * 100.0,
                    "fold_ratio_est_over_true": mean_v / max(tr_val, 1e-6),
                })

    bench_df = pd.DataFrame(bench_rows)

    # All-age summary & wave ratios (2021/2019 trough, 2024/2019 peak, 2025/2024 collapse) with 95% empirical intervals
    true_21_19 = float(ann_true[2021]["inf_all_100k"] / ann_true[2019]["inf_all_100k"])
    true_24_19 = float(ann_true[2024]["inf_all_100k"] / ann_true[2019]["inf_all_100k"])
    true_25_24 = float(ann_true[2025]["inf_all_100k"] / ann_true[2024]["inf_all_100k"])

    all_age_df = bench_df[bench_df["stratum"] == "all_ages"]
    summary_by_est: Dict[str, object] = {}
    wave_summary: Dict[str, object] = {}

    epochs_5 = [2018, 2019, 2021, 2024, 2025]
    true_5 = np.array([ann_true[y]["inf_all_100k"] for y in epochs_5], dtype=np.float64)

    for e_name in estimator_order:
        se = all_age_df[all_age_df["estimator"] == e_name].set_index("year")
        # Per-replicate 5-epoch relative absolute/RMS error across epochs
        rep_mat = np.column_stack([all_age_reps[e_name][y] for y in epochs_5])  # M x 5
        rep_rel_err_5 = np.abs(rep_mat - true_5[None, :]) / true_5[None, :] * 100.0
        rep_mean_rerr = np.mean(rep_rel_err_5, axis=1)

        r19 = np.maximum(all_age_reps[e_name][2019], 1e-6)
        r21 = all_age_reps[e_name][2021]
        r24 = np.maximum(all_age_reps[e_name][2024], 1e-6)
        r25 = all_age_reps[e_name][2025]

        rep_21_19 = r21 / r19
        rep_24_19 = all_age_reps[e_name][2024] / r19
        rep_25_24 = r25 / r24

        wave_summary[e_name] = {
            "true_trough_2021_vs_2019": round(true_21_19, 4),
            "est_trough_2021_vs_2019_ratio_of_means": round(
                float(se.loc[2021, "est_mean_100k"] / max(se.loc[2019, "est_mean_100k"], 1e-6)), 4
            ),
            "est_trough_2021_vs_2019_rep_mean": round(float(np.mean(rep_21_19)), 4),
            "est_trough_2021_vs_2019_rep_median": round(float(np.median(rep_21_19)), 4),
            "est_trough_2021_vs_2019_q025": round(float(np.percentile(rep_21_19, 2.5)), 4),
            "est_trough_2021_vs_2019_q975": round(float(np.percentile(rep_21_19, 97.5)), 4),
            "true_peak_2024_vs_2019": round(true_24_19, 4),
            "est_peak_2024_vs_2019_ratio_of_means": round(
                float(se.loc[2024, "est_mean_100k"] / max(se.loc[2019, "est_mean_100k"], 1e-6)), 4
            ),
            "est_peak_2024_vs_2019_rep_mean": round(float(np.mean(rep_24_19)), 4),
            "est_peak_2024_vs_2019_rep_median": round(float(np.median(rep_24_19)), 4),
            "est_peak_2024_vs_2019_q025": round(float(np.percentile(rep_24_19, 2.5)), 4),
            "est_peak_2024_vs_2019_q975": round(float(np.percentile(rep_24_19, 97.5)), 4),
            "true_collapse_2025_vs_2024": round(true_25_24, 4),
            "est_collapse_2025_vs_2024_ratio_of_means": round(
                float(se.loc[2025, "est_mean_100k"] / max(se.loc[2024, "est_mean_100k"], 1e-6)), 4
            ),
            "est_collapse_2025_vs_2024_rep_mean": round(float(np.mean(rep_25_24)), 4),
            "est_collapse_2025_vs_2024_rep_median": round(float(np.median(rep_25_24)), 4),
            "est_collapse_2025_vs_2024_q025": round(float(np.percentile(rep_25_24, 2.5)), 4),
            "est_collapse_2025_vs_2024_q975": round(float(np.percentile(rep_25_24, 97.5)), 4),
        }

        summary_by_est[e_name] = {
            "overall_mean_rel_rmse_pct": float(se["rel_rmse_pct"].mean()),
            "overall_4epoch_mean_rel_rmse_pct": float(se.loc[[2019, 2021, 2024, 2025], "rel_rmse_pct"].mean()),
            "rep_mean_abs_rel_err_pct_mean": float(np.mean(rep_mean_rerr)),
            "rep_mean_abs_rel_err_pct_q025": float(np.percentile(rep_mean_rerr, 2.5)),
            "rep_mean_abs_rel_err_pct_q975": float(np.percentile(rep_mean_rerr, 97.5)),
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
                for yr in epochs_5
            },
        }

    return bench_df, summary_by_est, wave_summary


def _tvfoi_diag_summary(fits: List[Dict[str, object]]) -> Dict[str, float]:
    gammas = np.array([f["gamma_star"] for f in fits], dtype=np.float64)
    edfs = np.array([f["edf"] for f in fits], dtype=np.float64)
    m_bbs = np.array([f["m_bb"] for f in fits], dtype=np.float64)
    return {
        "gamma_star_median": round(float(np.median(gammas)), 4),
        "gamma_star_q025": round(float(np.percentile(gammas, 2.5)), 4),
        "gamma_star_q975": round(float(np.percentile(gammas, 97.5)), 4),
        "edf_mean": round(float(np.mean(edfs)), 2),
        "m_bb_mean": round(float(np.mean(m_bbs)), 2),
    }


def _e5_param_diag_summary(fits: List[Dict[str, object]], demo: Dict[str, object]) -> Dict[str, float]:
    return {
        "beta0_true": float(u01.TRUE_CONFIG["beta0"]),
        "beta0_mean": float(np.mean([f["beta0"] for f in fits])),
        "R0_true": float(u01.TRUE_CONFIG["beta0"] * demo["r0_per_beta"]),
        "R0_mean": float(np.mean([f["R0"] for f in fits])),
        "rho24_true_pct": float(math.exp(sum(u01.TRUE_CONFIG["rho_coefs"])) * 100.0),
        "rho24_mean_pct": float(np.mean([f["rho24_pct"] for f in fits])),
        "kappa_nb_mean": float(np.mean([f["kappa_nb"] for f in fits])),
        "m_bb_mean": float(np.mean([f["m_bb"] for f in fits])),
        "mean_ll_joint": float(np.mean([f["ll_joint"] for f in fits])),
        "mean_chi2_sero": float(np.mean([f["chi2_sero"] for f in fits])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NC Upgrade u07b: Time-Varying FoI Comparators & Expanded Misspecification E7/E8"
    )
    parser.add_argument("--replicates", type=int, default=20, help="Number of blinded Monte Carlo replicates")
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker processes (<= 16)")
    parser.add_argument("--seed", type=int, default=20261210, help="Master RNG seed (matches u01)")
    args = parser.parse_args()

    t_start = time.time()
    n_workers = min(int(args.workers), 16)
    demo = core.load_china_demography_and_contacts()
    kernels = core.load_daily_antibody_kernels()
    targets = core.load_empirical_targets(demo)
    cfg = u01.TRUE_CONFIG

    # -----------------------------------------------------------------------
    # 1. Exact Baseline Ground Truth & 20 Blinded Replicates (100% identical to u01)
    # -----------------------------------------------------------------------
    sim_true = core.run_sveiars_model(
        cfg["beta0"], cfg["pre_scale"], cfg["r20"], cfg["r21"], cfg["r23"],
        demo, dr_yr=cfg["dr_yr"], rho_A=cfg["rho_A"], eta_b=cfg["eta_b"], s_W=cfg["s_W"],
    )
    cal = sim_true["cal_yr"]
    ann_true = u01.compute_annual_true_rates(sim_true)
    month_slices = core.compute_month_slices(cal, targets)
    sym_tot_d_true = (sim_true["sym_rate"] * sim_true["pop"]).sum(axis=1)
    sym_mo_true = np.array([sym_tot_d_true[a:z].sum() for a, z in month_slices], dtype=np.float64)
    rho_mo_true = core.eval_monotone_rho(targets["mo_cal"], cfg["rho_coefs"])
    mu_mo_true = sym_mo_true * rho_mo_true

    # Pre-pandemic (2018-2019) steady-state Domenech PPV & non-boosting fraction by age
    steady_ppv = u01.compute_steady_state_domenech_ppv(sim_true, kernels, targets)
    mk_base = (cal >= 2018.0) & (cal < 2020.0)
    inf_base = sim_true["inf_rate"][mk_base].mean(axis=0)
    bst_base = sim_true["boost_rate"][mk_base].mean(axis=0)
    f_nonboost_base = inf_base / (inf_base + float(cfg["psi_boost"]) * bst_base)

    template_base = u01.build_synthetic_serosurvey_design(sim_true, kernels, targets)
    rng_base = np.random.default_rng(args.seed)
    base_tasks = []
    for m in range(args.replicates):
        sero_m, y_mo_m, priors_m = u01.sample_synthetic_dataset(rng_base, template_base, mu_mo_true)
        base_tasks.append((m, sero_m, y_mo_m, priors_m))

    # Precompute exact Volterra birth-cohort basis tensors ONCE (shared by all 56-stratum designs)
    k_std_dict = kernels["serion_2008_scaled"]
    nw100, w4_100 = build_volterra_padded_tensors(
        [r for r in template_base if r["is_primary_c100"]], cal, k_std_dict, targets["cohort_grid"]
    )
    nwall, w4_all = build_volterra_padded_tensors(
        template_base, cal, k_std_dict, targets["cohort_grid"]
    )

    # -----------------------------------------------------------------------
    # 2. E7 Ground Truth (Breakthrough / Asymptomatic 1.8x Faster Heterogeneous Decay)
    # -----------------------------------------------------------------------
    sim_e7 = run_sveiars_split_shifted(demo, phase_shift_yr=0.0)
    # Verify pathway split reproduces baseline total infection rate identically
    max_split_diff = float(np.max(np.abs(sim_e7["inf_rate"] - sim_true["inf_rate"])))
    assert max_split_diff < 1e-10, f"E7 split ODE mismatch: {max_split_diff}"
    ann_e7_true = u01.compute_annual_true_rates(sim_e7)
    k_fast, e7_kernel_diag = build_e7_heterogeneous_fast_kernels(kernels, base_kinetics=cfg["kinetics"])
    template_e7 = build_e7_serosurvey_template(sim_e7, kernels, k_fast, targets)

    mk24 = (sim_e7["cal_yr"] >= 2024.0) & (sim_e7["cal_yr"] < 2025.0)
    e7_fast_share_2024 = {
        core.AGE_KEYS[a]: round(
            float(
                sim_e7["inf_fast_rate"][mk24, a].sum()
                / max(sim_e7["inf_rate"][mk24, a].sum(), 1e-15)
                * 100.0
            ),
            2,
        )
        for a in range(core.N_AGE)
    }

    rng_e7 = np.random.default_rng(args.seed + 20011)
    e7_tasks = []
    for m in range(args.replicates):
        sero_m, y_mo_m, priors_m = u01.sample_synthetic_dataset(rng_e7, template_e7, mu_mo_true)
        e7_tasks.append((m, sero_m, y_mo_m, priors_m))

    # -----------------------------------------------------------------------
    # 3. E8 Ground Truth (12-Province Heterogeneous Metapopulation)
    # -----------------------------------------------------------------------
    sim_e8_nat, template_e8, mu_mo_e8_nat, e8_prov_diag = build_e8_12province_metapopulation(
        demo, kernels, targets
    )
    ann_e8_true = u01.compute_annual_true_rates(sim_e8_nat)

    rng_e8 = np.random.default_rng(args.seed + 30013)
    e8_tasks = []
    for m in range(args.replicates):
        sero_m, y_mo_m, priors_m = sample_e8_spatial_dataset(rng_e8, template_e8, mu_mo_e8_nat)
        e8_tasks.append((m, sero_m, y_mo_m, priors_m))

    # -----------------------------------------------------------------------
    # 4. Run All Jobs in One Balanced ProcessPool (up to 16 workers)
    # -----------------------------------------------------------------------
    total_jobs = 5 * args.replicates
    print(
        f"Launching u07b ({args.replicates} reps: Base E1..E5+tvFoI, E7 fast-decay, E8 12-province; "
        f"{total_jobs} balanced jobs) on {n_workers} workers...",
        flush=True,
    )
    t_pool = time.time()
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_u07b_worker,
        initargs=(steady_ppv, f_nonboost_base, nw100, w4_100, nwall, w4_all),
    ) as ex:
        fut_base_13 = [ex.submit(_run_base_e1_e2_e3_tvfoi, t) for t in base_tasks]
        fut_base_e4 = [ex.submit(_run_base_e4, t) for t in base_tasks]
        fut_base_e5 = [ex.submit(_run_base_e5, t) for t in base_tasks]
        fut_e7 = [ex.submit(_run_misspec_e7_or_e8_replicate, t) for t in e7_tasks]
        fut_e8 = [ex.submit(_run_misspec_e7_or_e8_replicate, t) for t in e8_tasks]

        base_results = []
        for m in range(args.replicates):
            r13 = fut_base_13[m].result()
            r4 = fut_base_e4[m].result()
            r5 = fut_base_e5[m].result()
            r13["fit_e4"] = r4["fit_e4"]
            r13["fit_e5"] = r5["fit_e5"]
            base_results.append(r13)
        e7_results = [f.result() for f in fut_e7]
        e8_results = [f.result() for f in fut_e8]

    print(f"Completed all {total_jobs} jobs in {time.time() - t_pool:.1f}s.", flush=True)

    # -----------------------------------------------------------------------
    # 5. Aggregate Benchmark 1 (9 Estimators on Exact u01 20 Replicates)
    # -----------------------------------------------------------------------
    b1_estimators = [
        "E1_static_serocatalytic",
        "E2_steady_state_ppv_domenech2025",
        "E_tvFoI_100",
        "E_tvFoI_100_ppv",
        "E_tvFoI_multi",
        "E_tvFoI_multi_ppv",
        "E3_eulerian_fixed_age_deconv",
        "E4_lagrangian_sveiars_sirws",
        "E5_lagrangian_blind_epistemic",
    ]

    def _b1_extract(m_i: int, e_name: str, yr: int) -> np.ndarray:
        rr = base_results[m_i]
        if e_name == "E1_static_serocatalytic":
            return rr["e1_rates"][yr]
        if e_name == "E2_steady_state_ppv_domenech2025":
            return rr["e2_rates"][yr]
        if e_name == "E_tvFoI_100":
            return rr["fit_tv100"]["rates_raw"][yr]
        if e_name == "E_tvFoI_100_ppv":
            return rr["fit_tv100"]["rates_ppv"][yr]
        if e_name == "E_tvFoI_multi":
            return rr["fit_tvm"]["rates_raw"][yr]
        if e_name == "E_tvFoI_multi_ppv":
            return rr["fit_tvm"]["rates_ppv"][yr]
        if e_name == "E3_eulerian_fixed_age_deconv":
            return rr["fit_e3"]["ann_rates"][yr]["inf_rate_100k"]
        if e_name == "E4_lagrangian_sveiars_sirws":
            return rr["fit_e4"]["ann_rates"][yr]["inf_rate_100k"]
        if e_name == "E5_lagrangian_blind_epistemic":
            return rr["fit_e5"]["ann_rates"][yr]["inf_rate_100k"]
        raise KeyError(e_name)

    b1_df, b1_all_age_sum, b1_wave_sum = aggregate_benchmark_metrics(
        ann_true, b1_estimators, _b1_extract, args.replicates, scenario_name="baseline_u01_exact"
    )
    assert not b1_df.isna().any().any(), "NaN detected in Benchmark 1 DataFrame!"
    b1_csv = core.NC_OUT_DIR / "u07b_dynamic_comparator_benchmark.csv"
    b1_df.to_csv(b1_csv, index=False)

    # -----------------------------------------------------------------------
    # 6. Aggregate Benchmark 2 (E7 & E8 Expanded Structural Misspecification)
    # -----------------------------------------------------------------------
    b2_estimators = [
        "E1_static_serocatalytic",
        "E2_steady_state_ppv_domenech2025",
        "E_tvFoI_100",
        "E_tvFoI_100_ppv",
        "E5_lagrangian_blind_epistemic",
    ]

    def _make_b2_extractor(res_list: List[Dict[str, object]]):
        def _ext(m_i: int, e_name: str, yr: int) -> np.ndarray:
            rr = res_list[m_i]
            if e_name == "E1_static_serocatalytic":
                return rr["e1_rates"][yr]
            if e_name == "E2_steady_state_ppv_domenech2025":
                return rr["e2_rates"][yr]
            if e_name == "E_tvFoI_100":
                return rr["fit_tv100"]["rates_raw"][yr]
            if e_name == "E_tvFoI_100_ppv":
                return rr["fit_tv100"]["rates_ppv"][yr]
            if e_name == "E5_lagrangian_blind_epistemic":
                return rr["fit_e5"]["ann_rates"][yr]["inf_rate_100k"]
            raise KeyError(e_name)
        return _ext

    e7_df, e7_all_age_sum, e7_wave_sum = aggregate_benchmark_metrics(
        ann_e7_true, b2_estimators, _make_b2_extractor(e7_results), args.replicates,
        scenario_name="E7_breakthrough_fast_decay",
    )
    e8_df, e8_all_age_sum, e8_wave_sum = aggregate_benchmark_metrics(
        ann_e8_true, b2_estimators, _make_b2_extractor(e8_results), args.replicates,
        scenario_name="E8_spatial_12prov_metapop",
    )
    b2_df = pd.concat([e7_df, e8_df], ignore_index=True)
    assert not b2_df.isna().any().any(), "NaN detected in Benchmark 2 (E7/E8) DataFrame!"
    b2_csv = core.NC_OUT_DIR / "u07b_expanded_misspec_e7_e8.csv"
    b2_df.to_csv(b2_csv, index=False)

    # Cross-check E1..E5 against u01_summary.json if running canonical 20 reps & seed 20261210
    u01_crosscheck = {}
    u01_json_path = core.NC_OUT_DIR / "u01_summary.json"
    if args.replicates == 20 and args.seed == 20261210 and u01_json_path.is_file():
        with u01_json_path.open("r", encoding="utf-8") as f:
            u01_s = json.load(f)
        for e_k in [
            "E1_static_serocatalytic",
            "E2_steady_state_ppv_domenech2025",
            "E3_eulerian_fixed_age_deconv",
            "E4_lagrangian_sveiars_sirws",
            "E5_lagrangian_blind_epistemic",
        ]:
            ref_v = float(u01_s["all_age_incidence_estimator_benchmark"][e_k]["overall_mean_rel_rmse_pct"])
            new_v = float(b1_all_age_sum[e_k]["overall_mean_rel_rmse_pct"])
            u01_crosscheck[e_k] = {
                "u01_rrmse_pct": round(ref_v, 4),
                "u07b_rrmse_pct": round(new_v, 4),
                "abs_diff_pct": round(abs(new_v - ref_v), 6),
            }

    # -----------------------------------------------------------------------
    # 7. Save Comprehensive JSON Summary
    # -----------------------------------------------------------------------
    summary = {
        "module": "u07b_dynamic_comparators_misspec",
        "runtime_sec": round(time.time() - t_start, 2),
        "n_replicates": int(args.replicates),
        "seed": int(args.seed),
        "workers": int(n_workers),
        "zero_oracle_guarantees": [
            "All synthetic sero_obs dictionaries have p_true, p_eulerian_at_truth, and p_prov_12 stripped prior to estimation.",
            "E_tvFoI_100 and E_tvFoI_multi use serology counts ONLY (zero ODE, zero monthly notifications), generic b0=0.0025 and serion_2008_scaled kernels, selecting second-difference roughness penalty gamma objectively per replicate via Beta-Binomial AICc.",
            "E_tvFoI_100_ppv and E_tvFoI_multi_ppv apply the fixed pre-pandemic (2018-2019) age-specific non-boosting fraction (analogous to Domenech steady-state PPV E2) as an upper-bound serology-only baseline.",
            "E5 in Baseline, E7, and E8 invokes the exact unmodified blind-prior spatially/kinetically homogeneous coupled birth-cohort estimator from u01.",
        ],
        "baseline_prepandemic_nonboost_fraction_by_age": {
            core.AGE_KEYS[a]: round(float(f_nonboost_base[a]), 4) for a in range(core.N_AGE)
        },
        "u01_exact_reproducibility_crosscheck": u01_crosscheck,
        "benchmark1_dynamic_comparators": {
            "description": (
                "Apples-to-apples comparison of 9 estimators (static E1/E2, serology-only time-varying FoI "
                "E_tvFoI_100 and E_tvFoI_multi both raw and baseline-PPV-adjusted, and coupled E3/E4/E5) "
                "on the exact 20 blinded replicates from u01."
            ),
            "wave_ratio_recovery": b1_wave_sum,
            "all_age_incidence_benchmark": b1_all_age_sum,
            "tvfoi_diagnostics": {
                "E_tvFoI_100": _tvfoi_diag_summary([r["fit_tv100"] for r in base_results]),
                "E_tvFoI_multi": _tvfoi_diag_summary([r["fit_tvm"] for r in base_results]),
            },
        },
        "benchmark2_E7_breakthrough_fast_decay": {
            "description": (
                "Individual-level / breakthrough peak-dependent faster antibody decay: all vaccinated "
                "(V1..V3), asymptomatic (A), and waned-memory (W) breakthrough infections follow a 1.8x "
                "faster post-peak heterogeneous mixture decay kernel (5-point Gauss-Hermite, sigma_het=0.45), "
                "while unvaccinated symptomatic primary infections and natural-memory boosting follow "
                "standard WHO/Serion community decay K_c(tau)."
            ),
            "dgp_config": E7_CONFIG,
            "kernel_diagnostics": e7_kernel_diag,
            "fast_pathway_share_of_2024_infections_pct_by_age": e7_fast_share_2024,
            "wave_ratio_recovery": e7_wave_sum,
            "all_age_incidence_benchmark": e7_all_age_sum,
            "tvfoi_diagnostics": _tvfoi_diag_summary([r["fit_tv100"] for r in e7_results]),
            "E5_parameter_diagnostics": _e5_param_diag_summary([r["fit_e5"] for r in e7_results], demo),
        },
        "benchmark2_E8_spatial_12prov_metapop": {
            "description": (
                "12-province spatial metapopulation with staggered epidemic peak timing (-2.5 to +2.5 months) "
                "and log-normal provincial transmission intensity (SD(ln intensity)=0.35, spanning 0.50x to 1.78x). "
                "National monthly notifications aggregate all 12 provinces; each cross-sectional serosurvey "
                "stratum is sampled from a single random province."
            ),
            "dgp_config": E8_CONFIG,
            "metapopulation_diagnostics": e8_prov_diag,
            "wave_ratio_recovery": e8_wave_sum,
            "all_age_incidence_benchmark": e8_all_age_sum,
            "tvfoi_diagnostics": _tvfoi_diag_summary([r["fit_tv100"] for r in e8_results]),
            "E5_parameter_diagnostics": _e5_param_diag_summary([r["fit_e5"] for r in e8_results], demo),
        },
    }
    sum_json = core.NC_OUT_DIR / "u07b_summary.json"
    with sum_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # -----------------------------------------------------------------------
    # 8. Print Clean Summary Tables
    # -----------------------------------------------------------------------
    def _print_table(title: str, est_list: List[str], all_sum: Dict[str, object], w_sum: Dict[str, object]) -> None:
        print(f"\n=== {title} ===", flush=True)
        w0 = w_sum[est_list[0]]
        print(
            f"  Ground-truth wave ratios: 2021/2019={w0['true_trough_2021_vs_2019']:.3f}x | "
            f"2024/2019={w0['true_peak_2024_vs_2019']:.3f}x | "
            f"2025/2024={w0['true_collapse_2025_vs_2024']:.3f}x",
            flush=True,
        )
        for e in est_list:
            d = all_sum[e]
            w = w_sum[e]
            print(
                f"  {e:34s} | rRMSE={d['overall_mean_rel_rmse_pct']:6.1f}% | "
                f"21/19={w['est_trough_2021_vs_2019_ratio_of_means']:.3f} [{w['est_trough_2021_vs_2019_q025']:.3f},{w['est_trough_2021_vs_2019_q975']:.3f}] | "
                f"24/19={w['est_peak_2024_vs_2019_ratio_of_means']:.3f} [{w['est_peak_2024_vs_2019_q025']:.3f},{w['est_peak_2024_vs_2019_q975']:.3f}] | "
                f"25/24={w['est_collapse_2025_vs_2024_ratio_of_means']:.3f} [{w['est_collapse_2025_vs_2024_q025']:.3f},{w['est_collapse_2025_vs_2024_q975']:.3f}]",
                flush=True,
            )

    _print_table("Benchmark 1: Dynamic Comparators (Exact u01 Replicates)", b1_estimators, b1_all_age_sum, b1_wave_sum)
    _print_table("Benchmark 2a: E7 Breakthrough / Asymptomatic 1.8x Faster Decay", b2_estimators, e7_all_age_sum, e7_wave_sum)
    _print_table("Benchmark 2b: E8 12-Province Spatial Metapopulation", b2_estimators, e8_all_age_sum, e8_wave_sum)

    if u01_crosscheck:
        print("\n=== Exact Reproducibility Check vs u01_summary.json ===", flush=True)
        for e_k, chk in u01_crosscheck.items():
            print(f"  {e_k:34s}: u01={chk['u01_rrmse_pct']:.4f}% vs u07b={chk['u07b_rrmse_pct']:.4f}% (|diff|={chk['abs_diff_pct']:.6f}%)", flush=True)

    print(f"\nSaved u07b outputs to {core.NC_OUT_DIR} in {summary['runtime_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
