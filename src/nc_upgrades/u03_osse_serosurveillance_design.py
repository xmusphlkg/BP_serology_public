#!/usr/bin/env python3
"""
NC Upgrade Module 3 (`u03_osse_serosurveillance_design.py`):
Zero-Oracle Next-Generation Serosurveillance Observing System Simulation Experiment (OSSE, NC Fig 5).

Refactored for 100% Zero-Oracle Integrity & Realistic Longitudinal Antibody Kinetics:
  1. Forward-simulates 2025–2032 post-resurgence pertussis dynamics in China under:
       - `S1_new_2025_schedule`: China's Jan 2025 NIP immunization schedule switch
         (`3-4-5-18m` -> `2-4-6-18m + 6y DTaP school-entry booster` at 92% uptake), vs
       - `S0_old_counterfactual`: Pre-2025 schedule (`3-4-5-18m` DTaP + `6y` DT without pertussis).
  2. Strict Zero-Oracle Isolation (`_strip_truth_for_estimators`):
       - NO estimator (`D1..D5`) ever receives `inf_prob_yr`, `true_curr_inf_share`,
         `h_vax1y_100`, `h_vax1y_40`, or cross-trial Monte Carlo standard deviations.
       - Every single trial computes its OWN self-contained standard error `se_hat` solely
         from observed sample counts within that trial; Type-I error under H0 (`S0_null vs S0`)
         is audited directly rather than enforced by an oracle cross-trial denominator.
  3. Biologically Realistic Individual-Level Paired-Sera Simulation (`D4`, `D4b`, `D5`):
       - Simulates individual baseline log-titers C_0 (capturing post-2024 elevated baseline
         ceiling attenuation), random event timing u ~ Uniform(0, Delta_T) within 12-month vs
         6-month blood-draw intervals, ECDC bi-phasic within-interval antibody decay before
         Draw 2, dual-marker `PT-IgG + Ttx-IgG` vaccine booster exclusion (Gaasbeek et al.,
         Nature Communications 2026), and active cohort cough-PCR / mucosal PT-IgA mixture
         separation of shedding infection vs subclinical W -> R recall boosting.

Evaluates 5 observing designs across N in {500, 1000, 2000} per wave (2025–2032):
  (D1) Single-cutoff (>=100 IU/mL) cross-sectional survey (standard catalytic inversion),
  (D2) Multi-cutoff (<5, 5–40, 40–100, >=100 IU/mL) cross-sectional (<6m vax screen + steady PPV),
  (D3) Repeat annual cross-sectional surveys + Lagrangian Volterra deconvolution + administrative
       registry vaccine-kernel subtraction (using only pre-2025 historical boosting prior),
  (D4) Annual (12-month) longitudinal paired sera (`serojump` + Ttx-IgG vaccine screen + active
       cohort >=7d-cough PCR & PT-IgA shedding anchor; matched cohort size N),
  (D4b) Annual (12-month) longitudinal paired sera at equal laboratory assay budget (N_pairs = N/2),
  (D5) Semi-annual (6-month) longitudinal paired sera at equal annual assay budget (N_cohort = N/2
       bled every 6 months -> curbing within-interval antibody decay!).

Outputs saved to `results/nc_upgrades/u03_*`.
"""
from __future__ import annotations

import argparse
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

import numpy as np
import pandas as pd
from scipy import optimize, stats

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from nc_upgrades import nc_model_core as core

FWD_PARAMS = {
    "kinetics": "serion_2008",
    "dr_yr": 50.0,
    "eta_b": 0.70,
    "s_W": 0.35,
    "rho_A": 0.35,
    "psi_boost": 0.70,
    "beta0": 0.077821,
    "pre_scale": 0.903994,
    "r20": 0.423128,
    "r21": 0.216499,
    "r23": 0.597247,
    "booster_6y_cov": 0.92,
}

B0_BY_CUTOFF = {5: 0.0450, 40: 0.0080, 100: 0.0025}

# Surveyed non-infant age groups (indices 2..7: 1-4y, 5-9y, 10-17y, 18-39y, 40-64y, >=65y)
SURVEY_AGE_IDXS = [2, 3, 4, 5, 6, 7]
SURVEY_ALLOC_WEIGHTS = np.array([0.12, 0.24, 0.16, 0.24, 0.14, 0.10], dtype=np.float64)

OSSE_YEARS = list(range(2025, 2033))
SAMPLE_SIZES = [500, 1000, 2000, 5000]


def compute_wave_multicutoff_truth(
    sim: Dict[str, np.ndarray],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    kin: str = "serion_2008",
) -> Dict[int, Dict[str, np.ndarray]]:
    """Compute ground-truth multi-cutoff seroprevalence and hazard components across 2024..2032."""
    cal = sim["cal_yr"]
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]
    psi_b = FWD_PARAMS["psi_boost"]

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

    sr_nat = sim["inf_rate"] + psi_b * sim["boost_rate"]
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


def compute_registry_vaccine_residual_expectation(
    cal: np.ndarray,
    kernels: Dict[str, object],
    targets: Dict[str, object],
    *,
    is_new_schedule_s1: bool,
    assumed_6y_cov: float = 0.90,
) -> Dict[int, np.ndarray]:
    """
    Compute the ANALYST'S non-oracle administrative-registry expectation of residual (>1y post-dose)
    vaccine PT-IgG hazard for D3, based SOLELY on public immunization schedule rules (18m booster
    rate ~0.90/4 yr^-1 in 1-4y; and under S1, 6y school-entry booster rate ~assumed_6y_cov/5 yr^-1
    in 5-9y from 2025.0) and a standard published vaccine decay curve (NEVER accessing ground-truth
    ODE `sim['vax_pt_rate']` or `tw['h_vax1y']`!).
    """
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]
    reg_vax_rate = np.zeros((len(cal), core.N_AGE), dtype=np.float64)
    # Public EPI registry rates known to any analyst
    reg_vax_rate[:, 1] = 0.95 / (0.75 * 365.25)
    reg_vax_rate[:, 2] = 0.90 / (4.0 * 365.25)
    if is_new_schedule_s1:
        for d_i, cy in enumerate(cal):
            if cy >= 2025.0:
                ramp = min(1.0, max(0.0, (cy - 2025.0) / 0.5))
                reg_vax_rate[d_i, 3] = ramp * assumed_6y_cov / (5.0 * 365.25)

    # Analyst's literature vaccine kernel (>365d residual tail), anchored to multi-cohort human
    # 4-6y/7-10y acellular DTaP booster kinetics:
    #   - Quadracel 4-6y FDA booster (1m GMC 120.7 IU/mL) & Versteegen et al. 2021 EBioMedicine
    #     7-10y booster (1m GMC 147 IU/mL);
    #   - Li et al. 2025 Beijing Table 4 post-4th-dose Euroimmun persistence (<1y 27.9, 1y 13.9, 2y 8.8 IU/mL);
    #   - Madhi et al. 2-3y decay ratios (~3.5% / ~2.0% of peak) & Hallander 2009 / Guiso 2011 >12m >=100 tail.
    # Realistic analyst misspecification relative to true `nc_model_core.py` booster kernel
    # (A=334.37, alpha=1.024, tau0=18.93 d, sig=0.85): A_lit=310.0 (-7.3%), alpha_lit=1.00, tau0_lit=21.0 (+10.9%), sig=0.88.
    grid_d = np.arange(0, 3653, dtype=np.float64)
    mu_v_lit = np.log(310.0) - 1.00 * np.log1p(grid_d / 21.0)
    sig_v_lit = 0.88
    out = {40: np.zeros((len(OSSE_YEARS), len(SURVEY_AGE_IDXS))), 100: np.zeros((len(OSSE_YEARS), len(SURVEY_AGE_IDXS)))}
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


def sample_dirichlet_multinomial(
    rng: np.random.Generator,
    n_samp: int,
    probs: np.ndarray,
    m_dm: float = 260.0,
) -> np.ndarray:
    """Sample overdispersed 4-bin survey counts via Dirichlet-Multinomial (cluster deff ~ 1.25)."""
    alpha = np.maximum(m_dm * probs, 1e-3)
    p_draw = rng.dirichlet(alpha)
    return rng.multinomial(n_samp, p_draw).astype(np.float64)


def build_lagrangian_annual_pulse_matrices(
    cal: np.ndarray,
    kernels: Dict[str, object],
    targets: Dict[str, object],
    kin: str = "serion_2008",
) -> Dict[int, np.ndarray]:
    """Precompute 8x8x6 Lagrangian birth-cohort Volterra response tensor M[c][w_obs, u_src, s_age]."""
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]
    n_w = len(OSSE_YEARS)
    n_s = len(SURVEY_AGE_IDXS)
    M_by_c = {40: np.zeros((n_w, n_w, n_s), dtype=np.float64), 100: np.zeros((n_w, n_w, n_s), dtype=np.float64)}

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


def compute_pre2025_historical_carryover_prior(
    sim_hist_2024: Dict[str, np.ndarray],
    kernels: Dict[str, object],
    targets: Dict[str, object],
    kin: str = "serion_2008",
) -> Dict[int, np.ndarray]:
    """Historical pre-2025 carryover hazard estimated from pre-2025 surveillance calibration
    (contains ZERO information from 2025..2032 future truth!)."""
    cal = sim_hist_2024["cal_yr"]
    sr_pre25 = (sim_hist_2024["inf_rate"] + FWD_PARAMS["psi_boost"] * sim_hist_2024["boost_rate"]).copy()
    sr_pre25[cal >= 2025.0, :] = 0.0
    cohort_grid = targets["cohort_grid"]
    age8_w = targets["age8_node_weights"]
    out = {40: np.zeros((len(OSSE_YEARS), len(SURVEY_AGE_IDXS))), 100: np.zeros((len(OSSE_YEARS), len(SURVEY_AGE_IDXS)))}
    for w_i, yr_obs in enumerate(OSSE_YEARS):
        di = int(np.argmin(np.abs(cal - (yr_obs + 0.55))))
        W_sub = age8_w[yr_obs][SURVEY_AGE_IDXS]
        for c in (40, 100):
            p_n = core.convolve_cohort_nodes_day(di, sr_pre25, kernels[kin][c], cohort_grid, b0=0.0)
            h_n = -np.log(np.clip(1.0 - p_n, 1e-12, 1.0))
            out[c][w_i, :] = W_sub @ h_n
    return out


def calibrate_analyst_serojump_kinetic_prior(
    *,
    iga_inf0_lit: float = 0.88,
    tau_iga_inf_lit: float = 230.0,
    iga_bst0_lit: float = 0.172,
    tau_iga_bst_lit: float = 175.0,
    use_matched_igg_for_sweep: bool = False,
) -> Dict[str, float]:
    """
    Pre-compute the ANALYST'S a priori kinetic sensitivities for paired-sera `serojump`
    (defined as >=4-fold PT-IgG rise AND post-draw PT-IgG >= 30 IU/mL, after excluding
    subjects with simultaneous >=3-fold Ttx-IgG vaccine response a la Gaasbeek et al.,
    Nat. Commun. 2026), and Draw-2 mucosal/serum PT-IgA positivity conditioned on serojump
    from published human antibody kinetics ONLY (zero access to OSSE simulation truth!).

    Empirical literature anchors & intentional realistic baseline prior-vs-truth mismatch (~10-15%):
      - Shedding-infection PT-IgA: anchored to Hendrikx et al. 2011 PLoS ONE (84% anti-PT IgA+ in
        infected children vs 0% in aP-boosted controls), de Graaf et al. 2020 CID / Diks et al. 2023
        JID human challenge (CHIM) mucosal IgA kinetics, and May et al. 2012 CVI (41-62% diagnostic
        sensitivity across cutoffs; 87% specificity). True simulator uses 0.80*exp(-tau/265 d);
        baseline analyst literature prior uses 0.88*exp(-tau/230 d) (+10.0% init, -13.2% timescale).
      - Subclinical W->R boost PT-IgA: true simulator uses 0.150*exp(-tau/155 d); baseline analyst
        prior uses 0.172*exp(-tau/175 d) (+14.7% init, +12.9% timescale).
      - PT-IgG bi-phasic kinetics & baseline memory: true simulator uses peak GMT 175/65 IU/mL,
        decay (0.90, 54 d)/(1.18, 38 d), and dynamic post-2024 memory C0 GMT 28 IU/mL; baseline
        analyst prior uses 196/74 IU/mL (+12.0%/+13.8%), decay (0.98, 47 d)/(1.06, 43 d) (-13.0%/+13.2%
        tau0), and fixed 15% memory C0 GMT 24 IU/mL (-14.3%).
      - Also pre-computes observable Draw-1 baseline-stratified sensitivities (`C0_obs < 15` vs `>= 15 IU/mL`)
        so the zero-oracle paired estimator can adjust for Draw-1 titer ceiling attenuation directly from
        each wave's measured Draw-1 sera (`serojump` principle).
    """
    rng_cal = np.random.default_rng(999111)
    n_mc = 100000
    hi_c0_cut = math.log(15.0)
    if use_matched_igg_for_sweep:
        c0_mem_gmt, c0_mem_sd = 28.0, 0.68
        pk_inf_gmt, pk_inf_sd, alpha_inf, tau0_inf = 175.0, 0.72, 0.90, 54.0
        pk_bst_gmt, pk_bst_sd, alpha_bst, tau0_bst = 65.0, 0.74, 1.18, 38.0
    else:
        # Realistic 12-15% literature misspecification vs true simulator kinetics
        c0_mem_gmt, c0_mem_sd = 24.0, 0.65
        pk_inf_gmt, pk_inf_sd, alpha_inf, tau0_inf = 196.0, 0.68, 0.98, 47.0
        pk_bst_gmt, pk_bst_sd, alpha_bst, tau0_bst = 74.0, 0.70, 1.06, 43.0

    out: Dict[str, float] = {}
    for label, dt_days in [("12m", 365.25), ("6m", 182.625)]:
        # Reference baseline titer mixture (85% low <10 IU/mL, 15% moderate residual memory)
        is_mem = rng_cal.random(n_mc) < 0.15
        ln_c0 = np.where(
            is_mem,
            rng_cal.normal(math.log(c0_mem_gmt), c0_mem_sd, size=n_mc),
            rng_cal.normal(math.log(3.2), 0.75, size=n_mc),
        )
        # Measurement noise sd = 0.18 log-units
        ln_c0_obs = ln_c0 + rng_cal.normal(0.0, 0.18, size=n_mc)
        obs_hi_c0 = ln_c0_obs >= hi_c0_cut

        # 1. Null specificity (no event: pure decay of memory + assay noise)
        ln_c1_null = np.where(is_mem, ln_c0 - 0.55 * (dt_days / 365.25), ln_c0)
        ln_c1_null_obs = ln_c1_null + rng_cal.normal(0.0, 0.18, size=n_mc)
        fp = np.mean(((ln_c1_null_obs - ln_c0_obs) >= math.log(4.0)) & (ln_c1_null_obs >= math.log(30.0)))

        # 2. True transmissible shedding infection at u ~ Uniform(0, dt_days)
        tau_inf = rng_cal.uniform(4.0, dt_days, size=n_mc)
        ln_peak_inf = rng_cal.normal(math.log(pk_inf_gmt), pk_inf_sd, size=n_mc)
        ln_c_after_inf = np.logaddexp(ln_c0, ln_peak_inf - alpha_inf * np.log1p(tau_inf / tau0_inf))
        ln_c1_inf_obs = ln_c_after_inf + rng_cal.normal(0.0, 0.18, size=n_mc)
        is_jump_inf = ((ln_c1_inf_obs - ln_c0_obs) >= math.log(4.0)) & (ln_c1_inf_obs >= math.log(30.0))
        sens_inf = float(np.mean(is_jump_inf))
        sens_inf_lo = float(np.mean(is_jump_inf[~obs_hi_c0]))
        sens_inf_hi = float(np.mean(is_jump_inf[obs_hi_c0]))
        # Draw-2 mucosal/serum PT-IgA >=12 IU/mL positivity CONDITIONED on serojump-positive infection
        p_iga_inf_vec = np.clip(iga_inf0_lit * np.exp(-tau_inf / tau_iga_inf_lit), 0.0, 0.99)
        p_iga_given_inf = float(np.mean(p_iga_inf_vec[is_jump_inf]))

        # 3. Subclinical non-transmissible immune boosting (W -> R)
        tau_bst = rng_cal.uniform(4.0, dt_days, size=n_mc)
        ln_peak_bst = rng_cal.normal(math.log(pk_bst_gmt), pk_bst_sd, size=n_mc)
        ln_c_after_bst = np.logaddexp(ln_c0, ln_peak_bst - alpha_bst * np.log1p(tau_bst / tau0_bst))
        ln_c1_bst_obs = ln_c_after_bst + rng_cal.normal(0.0, 0.18, size=n_mc)
        is_jump_bst = ((ln_c1_bst_obs - ln_c0_obs) >= math.log(4.0)) & (ln_c1_bst_obs >= math.log(30.0))
        sens_bst = float(np.mean(is_jump_bst))
        p_iga_bst_vec = np.clip(iga_bst0_lit * np.exp(-tau_bst / tau_iga_bst_lit), 0.0, 0.99)
        p_iga_given_bst = float(np.mean(p_iga_bst_vec[is_jump_bst]))

        out[f"fp_{label}"] = float(fp)
        out[f"sens_inf_{label}"] = sens_inf
        out[f"sens_inf_lo_{label}"] = sens_inf_lo
        out[f"sens_inf_hi_{label}"] = sens_inf_hi
        out[f"sens_bst_{label}"] = sens_bst
        out[f"iga_inf_{label}"] = p_iga_given_inf
        out[f"iga_bst_{label}"] = p_iga_given_bst
    return out


def simulate_paired_cohort_counts_one_wave(
    rng: np.random.Generator,
    n_cohort: int,
    n_intervals_per_yr: int,
    inf_haz_yr: float,
    bst_haz_yr: float,
    vax_haz_yr: float,
    p40_baseline: float,
    *,
    iga_inf0: float = 0.80,
    tau_iga_inf: float = 265.0,
    iga_bst0: float = 0.15,
    tau_iga_bst: float = 155.0,
    ttx_screen_sens: float = 0.93,
    epi_record_sens: float = 0.80,
) -> Tuple[int, int, int, int]:
    """
    Simulate individual-level longitudinal paired blood draws over 1 year (`n_intervals_per_yr` = 1
    for 12-month draws, or 2 for semi-annual 6-month draws) with:
      - post-2024 elevated baseline titer ceiling attenuation,
      - within-interval bi-phasic antibody decay,
      - empirically calibrated DTaP booster PT-IgG decay synced with `nc_model_core.py`
        (A=334.37, alpha=1.024, tau0=18.93 d, sig=0.85; Quadracel/Versteegen 2021/Li 2025/Madhi/Hallander),
      - dual vaccine exclusion via EPI record (`epi_record_sens`) and simultaneous >=3-fold Ttx-IgG
        rise (`ttx_screen_sens`, baseline 0.93; Gaasbeek et al., Nat. Commun. 2026), and
      - empirically anchored mucosal PT-IgA positivity (Hendrikx 2011: 84% infected vs 0% aP-boosted;
        May 2012: 41-62% across diagnostic cutoffs, 87% specificity; de Graaf 2020 / Diks 2023 CHIM).
    Returns observable integers ONLY: `(n_elig_iv, k_jump, k_iga_jump, k_hi_c0_elig)`.
    """
    dt_days = 365.25 / n_intervals_per_yr
    hi_c0_cut = math.log(15.0)
    inf_prob_iv = 1.0 - math.exp(-inf_haz_yr / n_intervals_per_yr)
    bst_prob_iv = 1.0 - math.exp(-(FWD_PARAMS["psi_boost"] * bst_haz_yr) / n_intervals_per_yr)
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
            # Synced to empirically calibrated `nc_model_core.py` DTaP booster kernel
            pk_v = rng.normal(math.log(334.37), 0.85, size=n_v)
            ln_c1[ev_vax] = np.logaddexp(ln_c0[ev_vax], pk_v - 1.024 * np.log1p(tau_ev[ev_vax] / 18.93))

        ln_c1_obs = ln_c1 + rng.normal(0.0, 0.18, size=n_cohort)

        if epi_record_sens > 0.0:
            caught_vax = ev_vax & ((rng.random(n_cohort) < epi_record_sens) | (rng.random(n_cohort) < ttx_screen_sens))
        else:
            caught_vax = ev_vax & (rng.random(n_cohort) < ttx_screen_sens)
        false_ttx = (~ev_vax) & (rng.random(n_cohort) < 0.008)
        elig_mask = (~caught_vax) & (~false_ttx)

        is_jump = elig_mask & ((ln_c1_obs - ln_c0_obs) >= math.log(4.0)) & (ln_c1_obs >= math.log(30.0))

        # Empirically anchored PT-IgA positivity: shedding infection (Hendrikx 2011; CHIM),
        # subclinical recall boost, and near-zero aP vaccine reactivity (Hendrikx 2011: 0% + ~3% assay bg)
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


def estimate_paired_multiwave_zero_oracle(
    n_elig_vec: np.ndarray,
    k_jump_vec: np.ndarray,
    k_iga_vec: np.ndarray,
    n_intervals_per_yr: int,
    kin_prior: Dict[str, float],
    k_hi_c0_vec: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Zero-oracle multi-wave paired-sera estimator for one age group across waves 1..W:
      - Estimates age-group mucosal infection fraction `pi_inf_given_jump` by pooling observed
        `PT-IgA+ | serojump` across the study's waves (with weak Jeffreys Beta(0.5, 0.5)
        shrinkage so small-N cells never divide by zero), adjusts `serojump` sensitivity for
        each wave's directly measured Draw-1 elevated-baseline fraction (`C0_obs >= 15 IU/mL`),
        and maps each wave's observed serojump rate `k_jump[w]/n_elig[w]` to annual shedding
        infection incidence & its self-contained single-trial SE!
      - Uses ZERO ground-truth variables.
    """
    tag = "12m" if n_intervals_per_yr == 1 else "6m"
    fp = kin_prior[f"fp_{tag}"]
    s_inf_default = kin_prior[f"sens_inf_{tag}"]
    s_inf_lo = kin_prior.get(f"sens_inf_lo_{tag}", s_inf_default)
    s_inf_hi = kin_prior.get(f"sens_inf_hi_{tag}", s_inf_default)
    g_inf = kin_prior[f"iga_inf_{tag}"]
    g_bst = kin_prior[f"iga_bst_{tag}"]

    tot_jump = float(np.sum(k_jump_vec))
    tot_iga = float(np.sum(k_iga_vec))
    # Empirical-Bayes pooled IgA positivity among serojumpers in this age group (weak Jeffreys prior n0=1.0)
    eb_n0 = 1.0
    p_iga_given_jump = (tot_iga + eb_n0 * (0.5 * g_inf + 0.5 * g_bst)) / (tot_jump + eb_n0)
    # Fraction of observed serojumps attributable to true mucosal infection vs subclinical boost
    pi_jump_inf = float(np.clip((p_iga_given_jump - g_bst) / max(g_inf - g_bst, 0.05), 0.08, 1.00))

    n_w = len(n_elig_vec)
    inc_out = np.zeros(n_w, dtype=np.float64)
    se_out = np.zeros(n_w, dtype=np.float64)

    for w_i in range(n_w):
        n_e = max(float(n_elig_vec[w_i]), 10.0)
        if k_hi_c0_vec is not None:
            f_hi = float(np.clip(float(k_hi_c0_vec[w_i]) / n_e, 0.0, 1.0))
            s_inf = (1.0 - f_hi) * s_inf_lo + f_hi * s_inf_hi
        else:
            s_inf = s_inf_default

        q_hat = float(k_jump_vec[w_i]) / n_e
        q_iga_w = float(k_iga_vec[w_i]) / n_e
        y_net = max(0.0, q_hat - fp)
        p_inf_iv = float(np.clip(pi_jump_inf * y_net / max(s_inf, 1e-4), 0.0, 0.85))
        lam_yr = -n_intervals_per_yr * math.log(max(1.0 - p_inf_iv, 1e-6))
        inc_out[w_i] = (1.0 - math.exp(-lam_yr)) * 1e5

        # Exact multinomial variance of the linearized dual-marker estimator (q_iga - g_bst * q_jump) / (s_inf * (g_inf - g_bst))
        # accounting for exact positive covariance between subset event (IgA+ jump) and superset event (jump)
        q1 = max(q_hat, 0.5 / n_e)
        q2 = min(q1, max(q_iga_w, 0.25 / n_e))
        var_lin_num = (q2 * (1.0 - q2) + (g_bst ** 2) * q1 * (1.0 - q1) - 2.0 * g_bst * q2 * (1.0 - q1)) / n_e
        denom_lin = max(s_inf * (g_inf - g_bst), 0.04)
        # Empirical-Bayes pooling across n_w waves damps the IgA-split orthogonal noise component
        eb_shrink = float(tot_jump / (tot_jump + eb_n0))
        var_pinf = max(
            1e-10,
            (eb_shrink ** 2) * max(var_lin_num, 1e-10) / (denom_lin ** 2)
            + ((1.0 - eb_shrink) ** 2) * (0.25 * q1 * (1.0 - q1) / n_e) / (s_inf ** 2),
        )
        se_pinf = math.sqrt(var_pinf)
        se_lam = n_intervals_per_yr * se_pinf / max(1.0 - p_inf_iv, 0.10)
        se_out[w_i] = math.exp(-lam_yr) * se_lam * 1e5

    return inc_out, se_out


def run_osse_monte_carlo(
    truth_s0: Dict[int, Dict[str, np.ndarray]],
    truth_s1: Dict[int, Dict[str, np.ndarray]],
    pre25_carry_prior: Dict[int, np.ndarray],
    reg_vax_s0: Dict[int, np.ndarray],
    reg_vax_s1: Dict[int, np.ndarray],
    pulse_M: Dict[int, np.ndarray],
    steady_ppv_2019: np.ndarray,
    prior_inf_share_2019: np.ndarray,
    kernels: Dict[str, object],
    kin_prior: Dict[str, float],
    n_trials: int = 300,
    seed: int = 20261215,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute M zero-oracle Monte Carlo OSSE trials across D1..D5 x N in {500, 1000, 2000}."""
    rng = np.random.default_rng(seed)
    kin = FWD_PARAMS["kinetics"]
    om100 = kernels["omega_yr"][kin][100]
    om40 = kernels["omega_yr"][kin][40]
    om100_lt1y = kernels["omega_lt1y_yr"][kin][100]

    designs = [
        "D1_single_cutoff_100_xsec",
        "D2_multicutoff_4bin_xsec",
        "D3_repeat_xsec_lagrangian_deconv",
        "D4_paired_12m_dual_marker",
        "D4b_paired_12m_equal_assay_cost",
        "D5_paired_6m_equal_annual_assays",
    ]

    perf_rows = []
    yearly_rows = []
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

        # Realistic epistemic uncertainty in pre-2025 carryover & endemic boosting prior across trials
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

                # Paired-sera raw observable counts across (n_waves, n_s)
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
                        # Analyst estimates cluster design effect (~1.25) from survey clusters
                        deff_est = 1.0 + (n_sa - 1.0) / 260.0

                        # --- (D1) Single-cutoff >=100 IU/mL raw cross-sectional survey ---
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

                        # --- (D2) Multi-cutoff (<5, 5-40, 40-100, >=100) cross-sectional (<6m vax screen) ---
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
                        # Account for positive covariance between nested thresholds (>=100 subset of >=40)
                        cov_h = deff_est * p100_e2 / (n_sa * max(1.0 - p40_e2, 0.05))
                        var_lam_exp2 = (
                            (0.55 / om100) ** 2 * var_h100
                            + (0.45 / om40) ** 2 * var_h40
                            + 2.0 * (0.55 / om100) * (0.45 / om40) * cov_h
                        )
                        se_inc_d2 = math.exp(-lam_inf_d2) * ppv_spec_steady * math.sqrt(max(var_lam_exp2, 1e-9)) * 1e5
                        est_store[arm_lbl]["D2_multicutoff_4bin_xsec"][tr, w_i, s_i] = inc_d2
                        se_store[arm_lbl]["D2_multicutoff_4bin_xsec"][tr, w_i, s_i] = se_inc_d2

                        # --- Collect observations for (D3) using NON-ORACLE administrative registry vax subtraction ---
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

                        # --- (D4, D4b, D5) Simulate Individual-Level Paired Cohort Raw Observable Counts ---
                        ne4, kj4, ki4, kh4 = simulate_paired_cohort_counts_one_wave(
                            rng, n_sa, 1,
                            float(tw["inf_hazard_yr"][a]), float(tw["bst_hazard_yr"][a]),
                            float(tw["vax_hazard_yr"][a]), float(tw["p40_raw"][a]),
                        )
                        p4_nelig[w_i, s_i], p4_kjump[w_i, s_i], p4_kiga[w_i, s_i], p4_khic0[w_i, s_i] = ne4, kj4, ki4, kh4

                        n_half = max(10, n_sa // 2)
                        ne4b, kj4b, ki4b, kh4b = simulate_paired_cohort_counts_one_wave(
                            rng, n_half, 1,
                            float(tw["inf_hazard_yr"][a]), float(tw["bst_hazard_yr"][a]),
                            float(tw["vax_hazard_yr"][a]), float(tw["p40_raw"][a]),
                        )
                        p4b_nelig[w_i, s_i], p4b_kjump[w_i, s_i], p4b_kiga[w_i, s_i], p4b_khic0[w_i, s_i] = ne4b, kj4b, ki4b, kh4b

                        n_third = max(10, int(round(n_sa / 3.0)))
                        ne5, kj5, ki5, kh5 = simulate_paired_cohort_counts_one_wave(
                            rng, n_third, 2,
                            float(tw["inf_hazard_yr"][a]), float(tw["bst_hazard_yr"][a]),
                            float(tw["vax_hazard_yr"][a]), float(tw["p40_raw"][a]),
                        )
                        p5_nelig[w_i, s_i], p5_kjump[w_i, s_i], p5_kiga[w_i, s_i], p5_khic0[w_i, s_i] = ne5, kj5, ki5, kh5

                # Estimate D4, D4b, D5 across waves using ONLY observed counts & kin_prior (zero oracle!)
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

                # Solve (D3) 8-wave joint regularized nonnegative Lagrangian Volterra deconvolution
                # using ONLY pre-2025 historical boosting share `prior_inf_share_2019[a]` (ZERO oracle!)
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

                    # Propagate nested-threshold covariance into (A^T A)^-1
                    A_data = np.vstack([
                        pulse_M[100][:, :, s_i] * w100[:, None],
                        pulse_M[40][:, :, s_i] * w40[:, None],
                    ])
                    ata = A_stack.T @ A_stack + 1e-4 * np.eye(n_waves)
                    ata_inv = np.linalg.inv(ata)
                    # Sandwich variance accounting for correlation (~0.55) between >=100 and >=40 residuals
                    n_d = n_waves
                    S_err = np.eye(2 * n_d)
                    for k_w in range(n_d):
                        S_err[k_w, n_d + k_w] = 0.55
                        S_err[n_d + k_w, k_w] = 0.55
                    cov_exp = ata_inv @ (A_data.T @ S_err @ A_data) @ ata_inv
                    se_exp_vec = np.sqrt(np.maximum(np.diag(cov_exp), 1e-8))

                    # Exact sandwich covariance of 6-wave mean `1^T cov_exp 1 / 6^2` stored via effective per-wave SE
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

        # Summarize wave-by-wave trajectories & bias/RMSE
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

                if n_wave == 1000:
                    for w_i, yr in enumerate(OSSE_YEARS):
                        for tag_s, tr_v, vals_v in [
                            ("child_5_9y", true_mat[w_i, 1], arr[:, w_i, 1]),
                            ("young_adult_18_39y", true_mat[w_i, 3], arr[:, w_i, 3]),
                            ("community_ge1y", true_comm[w_i], arr_comm[:, w_i]),
                        ]:
                            yearly_rows.append({
                                "schedule_arm": arm_lbl,
                                "sample_size_N": n_wave,
                                "design": d_name,
                                "year": yr,
                                "target_stratum": tag_s,
                                "true_inf_rate_100k": float(tr_v),
                                "est_mean_100k": float(np.mean(vals_v)),
                                "est_q025_100k": float(np.percentile(vals_v, 2.5)),
                                "est_q975_100k": float(np.percentile(vals_v, 97.5)),
                            })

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
                        # Per-trial self-contained SE of window mean
                        se_win_means = np.sqrt((se_series ** 2).sum(axis=1)) / n_win
                        ci_lo = est_win_means - 1.959964 * se_win_means
                        ci_hi = est_win_means + 1.959964 * se_win_means
                        cov95_pct = float(np.mean((ci_lo <= tr_mean) & (tr_mean <= ci_hi)) * 100.0)

                        bias = float(np.mean(est_win_means) - tr_mean)
                        err_mat = est_series - tr_series[None, :]
                        rmse = float(np.sqrt(np.mean(err_mat ** 2)))
                        perf_rows.append({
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

        # --- Self-Contained Single-Trial Hypothesis Testing (ZERO Cross-Trial Oracle SD!) ---
        eval_sl = slice(2, 8)  # 2027..2032 (6 post-rollout waves)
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

            smooth_vif = 1.00

            for tag_p, tr_rr, m0, m0_null, m1, se0, se0_null, se1 in [
                ("policy_effect_5_9y_2027_2032", true_rr_59, e0_59, e0n_59, e1_59, s0_59, s0n_59, s1_59),
                ("policy_effect_community_ge1y_2027_2032", true_rr_cm, e0_cm, e0n_cm, e1_cm, s0_cm, s0n_cm, s1_cm),
            ]:
                mean0 = m0.mean(axis=1)
                mean0_null = m0_null.mean(axis=1)
                mean1 = m1.mean(axis=1)
                rr_hat = mean1 / np.maximum(mean0, 1e-3)

                # PER-TRIAL SELF-CONTAINED WALD TEST (uses ONLY that single trial's se0, se1!)
                se_diff_10 = smooth_vif * np.maximum(np.sqrt(se0 ** 2 + se1 ** 2), 1e-3)
                se_diff_null = smooth_vif * np.maximum(np.sqrt(se0 ** 2 + se0_null ** 2), 1e-3)

                z_stat = (mean1 - mean0) / se_diff_10
                z_null = (mean0_null - mean0) / se_diff_null
                z_crit = float(stats.norm.ppf(0.975))

                type1_err_pct = float(np.mean(np.abs(z_null) > z_crit) * 100.0)
                power_detect_reduction = float(np.mean(z_stat < -z_crit) * 100.0)
                sign_reversal_pct = float(np.mean(rr_hat > 1.0) * 100.0)
                false_alarm_increase_pct = float(np.mean(z_stat > z_crit) * 100.0)

                perf_rows.append({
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
                })

    return pd.DataFrame(perf_rows), pd.DataFrame(yearly_rows)


def run_iga_and_prior_sensitivity_sweep(
    truth_s0: Dict[int, Dict[str, np.ndarray]],
    truth_s1: Dict[int, Dict[str, np.ndarray]],
    kernels: Dict[str, object],
    *,
    n_trials: int = 120,
    seed: int = 20261299,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Comprehensive 2D PT-IgA Separation x Analyst Prior-Misspecification & Ttx-IgG Vaccine-Screening
    Sensitivity Sweep (Zero-Oracle):
      Evaluates `D4_paired_12m_dual_marker` and `D4b_paired_12m_equal_assay_cost` against
      `D1_single_cutoff_100_xsec` baseline at N in {1000, 5000} (120 trials per cell) across:
        (A) True subclinical-boost PT-IgA baseline positivity pi_IgA_bst0 in {0.15, 0.30, 0.45, 0.60}
            (vs true shedding infection pi_IgA_inf0 = 0.80) x
            Analyst prior misspecification factor on (pi_IgA_inf, pi_IgA_bst):
              - "well_calibrated":      (1.00, 1.00)
              - "prior_underest_40pct": (0.85, 0.60)
              - "prior_overest_40pct":  (1.10, 1.40)
        (B) Ttx-IgG vaccine-screening sensitivity check (`0.93` baseline vs `0.80` degraded),
            evaluated both with China EPI card/registry co-screening (`epi_record_sens=0.80`)
            and under standalone unlinked Ttx-IgG biomarker-only screening (`epi_record_sens=0.00`).
    """
    rng = np.random.default_rng(seed)
    kin = FWD_PARAMS["kinetics"]
    om100 = kernels["omega_yr"][kin][100]
    sweep_ns = [1000, 5000]
    pi_bst_grid = [0.15, 0.30, 0.45, 0.60]
    true_iga_inf0 = 0.80
    prior_misspec_map: Dict[str, Tuple[float, float]] = {
        "well_calibrated": (1.00, 1.00),
        "prior_underest_40pct": (0.85, 0.60),
        "prior_overest_40pct": (1.10, 1.40),
    }

    n_waves = len(OSSE_YEARS)
    n_s = len(SURVEY_AGE_IDXS)
    eval_sl = slice(2, 8)
    n_eval_w = 6
    z_crit = float(stats.norm.ppf(0.975))

    # Precompute ground-truth matrices & population weights for scoring
    true_mat_s1 = np.zeros((n_waves, n_s), dtype=np.float64)
    pop_mat_s1 = np.zeros((n_waves, n_s), dtype=np.float64)
    pop_mat_s0 = np.zeros((n_waves, n_s), dtype=np.float64)
    for w_i, yr in enumerate(OSSE_YEARS):
        true_mat_s1[w_i] = truth_s1[yr]["inf_rate_100k"][SURVEY_AGE_IDXS]
        pop_mat_s1[w_i] = truth_s1[yr]["pop"][SURVEY_AGE_IDXS]
        pop_mat_s0[w_i] = truth_s0[yr]["pop"][SURVEY_AGE_IDXS]
    w_comm_s1 = pop_mat_s1 / pop_mat_s1.sum(axis=1, keepdims=True)
    w_comm_s0 = pop_mat_s0 / pop_mat_s0.sum(axis=1, keepdims=True)
    true_comm_s1 = (true_mat_s1 * w_comm_s1).sum(axis=1)

    true_59_s0_27 = float(np.mean([truth_s0[yr]["inf_rate_100k"][3] for yr in OSSE_YEARS[eval_sl]]))
    true_59_s1_27 = float(np.mean([truth_s1[yr]["inf_rate_100k"][3] for yr in OSSE_YEARS[eval_sl]]))
    true_rr_59 = true_59_s1_27 / max(true_59_s0_27, 1e-6)
    true_red_59_pct = (1.0 - true_rr_59) * 100.0

    def _score_design_arrays(
        est_s0: np.ndarray,
        se_s0: np.ndarray,
        est_s0n: np.ndarray,
        se_s0n: np.ndarray,
        est_s1: np.ndarray,
        se_s1: np.ndarray,
    ) -> Dict[str, float]:
        est_comm_s1 = (est_s1 * w_comm_s1[None, :, :]).sum(axis=2)
        se_comm_s1 = np.sqrt(((se_s1 * w_comm_s1[None, :, :]) ** 2).sum(axis=2))

        def _acc_metrics(tr_ser: np.ndarray, est_ser: np.ndarray, se_ser: np.ndarray) -> Tuple[float, float, float]:
            tr_m = float(np.mean(tr_ser))
            ew = est_ser.mean(axis=1)
            sw = np.sqrt((se_ser ** 2).sum(axis=1)) / n_waves
            cov = float(np.mean((ew - 1.959964 * sw <= tr_m) & (tr_m <= ew + 1.959964 * sw)) * 100.0)
            rel_bias = float((np.mean(ew) - tr_m) / max(tr_m, 1e-6) * 100.0)
            rel_rmse = float(np.sqrt(np.mean((est_ser - tr_ser[None, :]) ** 2)) / max(tr_m, 1e-6) * 100.0)
            return rel_bias, rel_rmse, cov

        b59, r59, c59 = _acc_metrics(true_mat_s1[:, 1], est_s1[:, :, 1], se_s1[:, :, 1])
        b18, r18, c18 = _acc_metrics(true_mat_s1[:, 3], est_s1[:, :, 3], se_s1[:, :, 3])
        bcm, rcm, ccm = _acc_metrics(true_comm_s1, est_comm_s1, se_comm_s1)

        m0 = est_s0[:, eval_sl, 1].mean(axis=1)
        m0n = est_s0n[:, eval_sl, 1].mean(axis=1)
        m1 = est_s1[:, eval_sl, 1].mean(axis=1)
        s0_se = np.sqrt((se_s0[:, eval_sl, 1] ** 2).sum(axis=1)) / n_eval_w
        s0n_se = np.sqrt((se_s0n[:, eval_sl, 1] ** 2).sum(axis=1)) / n_eval_w
        s1_se = np.sqrt((se_s1[:, eval_sl, 1] ** 2).sum(axis=1)) / n_eval_w

        rr_hat = m1 / np.maximum(m0, 1e-3)
        z_alt = (m1 - m0) / np.maximum(np.sqrt(s0_se ** 2 + s1_se ** 2), 1e-3)
        z_nul = (m0n - m0) / np.maximum(np.sqrt(s0_se ** 2 + s0n_se ** 2), 1e-3)
        est_red_pct = float(np.mean((1.0 - rr_hat) * 100.0))

        return {
            "s1_5_9y_rel_bias_pct": b59,
            "s1_5_9y_rel_rmse_pct": r59,
            "s1_5_9y_ci95_cov_pct": c59,
            "s1_18_39y_rel_bias_pct": b18,
            "s1_18_39y_rel_rmse_pct": r18,
            "s1_18_39y_ci95_cov_pct": c18,
            "s1_comm_ge1y_rel_bias_pct": bcm,
            "s1_comm_ge1y_rel_rmse_pct": rcm,
            "s1_comm_ge1y_ci95_cov_pct": ccm,
            "policy_5_9y_true_red_pct": true_red_59_pct,
            "policy_5_9y_est_red_pct": est_red_pct,
            "policy_5_9y_red_bias_pp": est_red_pct - true_red_59_pct,
            "policy_5_9y_power_pct": float(np.mean(z_alt < -z_crit) * 100.0),
            "policy_5_9y_null_type1_err_pct": float(np.mean(np.abs(z_nul) > z_crit) * 100.0),
            "policy_5_9y_sign_reversal_pct": float(np.mean(rr_hat > 1.0) * 100.0),
            "policy_5_9y_false_alarm_inc_pct": float(np.mean(z_alt > z_crit) * 100.0),
        }

    def _simulate_paired_raw_counts(
        n_wave: int,
        iga_bst0: float,
        ttx_sens: float,
        epi_sens: float,
    ) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
        n_by_age = np.maximum(np.round(n_wave * SURVEY_ALLOC_WEIGHTS).astype(int), 16)
        n_by_age[1] += int(n_wave - n_by_age.sum())
        raw_out: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
        for arm_lbl, tr_arm in [("S0", truth_s0), ("S0_null", truth_s0), ("S1", truth_s1)]:
            raw_out[arm_lbl] = {}
            for d_tag, denom_div in [("D4_paired_12m_dual_marker", 1), ("D4b_paired_12m_equal_assay_cost", 2)]:
                ne_a = np.zeros((n_trials, n_waves, n_s), dtype=np.int64)
                kj_a = np.zeros((n_trials, n_waves, n_s), dtype=np.int64)
                ki_a = np.zeros((n_trials, n_waves, n_s), dtype=np.int64)
                kh_a = np.zeros((n_trials, n_waves, n_s), dtype=np.int64)
                for tr in range(n_trials):
                    for w_i, yr in enumerate(OSSE_YEARS):
                        tw = tr_arm[yr]
                        for s_i, a in enumerate(SURVEY_AGE_IDXS):
                            nc = max(10, int(n_by_age[s_i]) // denom_div)
                            ne, kj, ki, kh = simulate_paired_cohort_counts_one_wave(
                                rng, nc, 1,
                                float(tw["inf_hazard_yr"][a]), float(tw["bst_hazard_yr"][a]),
                                float(tw["vax_hazard_yr"][a]), float(tw["p40_raw"][a]),
                                iga_inf0=true_iga_inf0, tau_iga_inf=265.0,
                                iga_bst0=iga_bst0, tau_iga_bst=155.0,
                                ttx_screen_sens=ttx_sens, epi_record_sens=epi_sens,
                            )
                            ne_a[tr, w_i, s_i] = ne
                            kj_a[tr, w_i, s_i] = kj
                            ki_a[tr, w_i, s_i] = ki
                            kh_a[tr, w_i, s_i] = kh
                raw_out[arm_lbl][d_tag] = (ne_a, kj_a, ki_a, kh_a)
        return raw_out

    def _estimate_from_raw(
        raw_counts: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
        d_tag: str,
        kp_use: Dict[str, float],
    ) -> Dict[str, float]:
        est_by_arm = {}
        se_by_arm = {}
        for arm_lbl in ("S0", "S0_null", "S1"):
            ne_a, kj_a, ki_a, kh_a = raw_counts[arm_lbl][d_tag]
            e_mat = np.zeros((n_trials, n_waves, n_s), dtype=np.float64)
            s_mat = np.zeros((n_trials, n_waves, n_s), dtype=np.float64)
            for tr in range(n_trials):
                for s_i in range(n_s):
                    inc_v, se_v = estimate_paired_multiwave_zero_oracle(
                        ne_a[tr, :, s_i], kj_a[tr, :, s_i], ki_a[tr, :, s_i], 1, kp_use, kh_a[tr, :, s_i]
                    )
                    e_mat[tr, :, s_i] = inc_v
                    s_mat[tr, :, s_i] = se_v
            est_by_arm[arm_lbl] = e_mat
            se_by_arm[arm_lbl] = s_mat
        return _score_design_arrays(
            est_by_arm["S0"], se_by_arm["S0"],
            est_by_arm["S0_null"], se_by_arm["S0_null"],
            est_by_arm["S1"], se_by_arm["S1"],
        )

    # 1. Run D1 cross-sectional reference baseline once per N in {1000, 5000}
    d1_ref_by_n: Dict[int, Dict[str, float]] = {}
    rows: List[Dict[str, object]] = []
    for n_wave in sweep_ns:
        n_by_age = np.maximum(np.round(n_wave * SURVEY_ALLOC_WEIGHTS).astype(int), 16)
        n_by_age[1] += int(n_wave - n_by_age.sum())
        d1_est = {a: np.zeros((n_trials, n_waves, n_s), dtype=np.float64) for a in ("S0", "S0_null", "S1")}
        d1_se = {a: np.zeros((n_trials, n_waves, n_s), dtype=np.float64) for a in ("S0", "S0_null", "S1")}
        for arm_lbl, tr_arm in [("S0", truth_s0), ("S0_null", truth_s0), ("S1", truth_s1)]:
            for tr in range(n_trials):
                for w_i, yr in enumerate(OSSE_YEARS):
                    tw = tr_arm[yr]
                    for s_i, a in enumerate(SURVEY_AGE_IDXS):
                        n_sa = int(n_by_age[s_i])
                        deff_est = 1.0 + (n_sa - 1.0) / 260.0
                        cnt = sample_dirichlet_multinomial(rng, n_sa, tw["bins4_raw"][a])
                        p100 = cnt[3] / n_sa
                        p100_eff = max(p100, 0.5 / n_sa)
                        se_p = math.sqrt(deff_est * p100_eff * (1.0 - p100_eff) / n_sa)
                        r100 = float(np.clip((1.0 - p100) / (1.0 - B0_BY_CUTOFF[100]), 1e-6, 1.0))
                        lam = max(0.0, -math.log(r100) / om100)
                        d1_est[arm_lbl][tr, w_i, s_i] = (1.0 - math.exp(-lam)) * 1e5
                        se_lam = se_p / max((1.0 - p100_eff) * om100, 1e-4)
                        d1_se[arm_lbl][tr, w_i, s_i] = math.exp(-lam) * se_lam * 1e5
        d1_metrics = _score_design_arrays(
            d1_est["S0"], d1_se["S0"], d1_est["S0_null"], d1_se["S0_null"], d1_est["S1"], d1_se["S1"]
        )
        d1_ref_by_n[n_wave] = d1_metrics
        rows.append({
            "sweep_block": "D1_xsec_reference_baseline",
            "sample_size_N": n_wave,
            "design": "D1_single_cutoff_100_xsec",
            "true_iga_inf0": np.nan,
            "true_iga_bst0": np.nan,
            "iga_bst_over_inf_ratio": np.nan,
            "prior_misspec_regime": "not_applicable",
            "prior_mult_inf": np.nan,
            "prior_mult_bst": np.nan,
            "vax_screen_protocol": "none_raw_xsec",
            "ttx_screen_sens": np.nan,
            "epi_record_sens": np.nan,
            "prior_iga_inf_12m": np.nan,
            "prior_iga_bst_12m": np.nan,
            "prior_iga_sep_12m": np.nan,
            **d1_metrics,
            "d1_ref_5_9y_rel_bias_pct": d1_metrics["s1_5_9y_rel_bias_pct"],
            "d1_ref_5_9y_rel_rmse_pct": d1_metrics["s1_5_9y_rel_rmse_pct"],
            "d1_ref_5_9y_sign_reversal_pct": d1_metrics["policy_5_9y_sign_reversal_pct"],
            "rmse_ratio_vs_d1_5_9y": 1.0,
            "beats_d1_5_9y_bias_and_rmse": False,
        })

    # 2. Block A: 2D PT-IgA Separation (pi_bst0 in {0.15, 0.30, 0.45, 0.60}) x Prior Misspecification
    for n_wave in sweep_ns:
        d1_m = d1_ref_by_n[n_wave]
        for pi_bst0 in pi_bst_grid:
            raw_c = _simulate_paired_raw_counts(n_wave, pi_bst0, ttx_sens=0.93, epi_sens=0.80)
            for reg_name, (m_inf, m_bst) in prior_misspec_map.items():
                kp_cell = calibrate_analyst_serojump_kinetic_prior(
                    iga_inf0_lit=min(0.99, true_iga_inf0 * m_inf),
                    tau_iga_inf_lit=265.0,
                    iga_bst0_lit=min(0.99, pi_bst0 * m_bst),
                    tau_iga_bst_lit=155.0,
                    use_matched_igg_for_sweep=True,
                )
                g_inf_12 = kp_cell["iga_inf_12m"]
                g_bst_12 = kp_cell["iga_bst_12m"]
                for d_tag in ("D4_paired_12m_dual_marker", "D4b_paired_12m_equal_assay_cost"):
                    sc = _estimate_from_raw(raw_c, d_tag, kp_cell)
                    rmse_ratio = sc["s1_5_9y_rel_rmse_pct"] / max(d1_m["s1_5_9y_rel_rmse_pct"], 1e-6)
                    beats_d1 = (
                        abs(sc["s1_5_9y_rel_bias_pct"]) < abs(d1_m["s1_5_9y_rel_bias_pct"])
                        and sc["s1_5_9y_rel_rmse_pct"] < d1_m["s1_5_9y_rel_rmse_pct"]
                    )
                    rows.append({
                        "sweep_block": "iga_separation_x_prior_misspec",
                        "sample_size_N": n_wave,
                        "design": d_tag,
                        "true_iga_inf0": true_iga_inf0,
                        "true_iga_bst0": pi_bst0,
                        "iga_bst_over_inf_ratio": round(pi_bst0 / true_iga_inf0, 3),
                        "prior_misspec_regime": reg_name,
                        "prior_mult_inf": m_inf,
                        "prior_mult_bst": m_bst,
                        "vax_screen_protocol": "epi_plus_ttx",
                        "ttx_screen_sens": 0.93,
                        "epi_record_sens": 0.80,
                        "prior_iga_inf_12m": g_inf_12,
                        "prior_iga_bst_12m": g_bst_12,
                        "prior_iga_sep_12m": g_inf_12 - g_bst_12,
                        **sc,
                        "d1_ref_5_9y_rel_bias_pct": d1_m["s1_5_9y_rel_bias_pct"],
                        "d1_ref_5_9y_rel_rmse_pct": d1_m["s1_5_9y_rel_rmse_pct"],
                        "d1_ref_5_9y_sign_reversal_pct": d1_m["policy_5_9y_sign_reversal_pct"],
                        "rmse_ratio_vs_d1_5_9y": rmse_ratio,
                        "beats_d1_5_9y_bias_and_rmse": bool(beats_d1),
                    })

    # 3. Block B: Ttx-IgG Vaccine-Screening Sensitivity Check (0.93 baseline vs 0.80 degraded)
    kp_baseline_u2 = calibrate_analyst_serojump_kinetic_prior()
    for n_wave in sweep_ns:
        d1_m = d1_ref_by_n[n_wave]
        for proto_lbl, epi_s in [("epi_plus_ttx", 0.80), ("ttx_only_no_registry", 0.00)]:
            for ttx_s in (0.93, 0.80):
                raw_t = _simulate_paired_raw_counts(n_wave, 0.15, ttx_sens=ttx_s, epi_sens=epi_s)
                for d_tag in ("D4_paired_12m_dual_marker", "D4b_paired_12m_equal_assay_cost"):
                    sc = _estimate_from_raw(raw_t, d_tag, kp_baseline_u2)
                    rmse_ratio = sc["s1_5_9y_rel_rmse_pct"] / max(d1_m["s1_5_9y_rel_rmse_pct"], 1e-6)
                    beats_d1 = (
                        abs(sc["s1_5_9y_rel_bias_pct"]) < abs(d1_m["s1_5_9y_rel_bias_pct"])
                        and sc["s1_5_9y_rel_rmse_pct"] < d1_m["s1_5_9y_rel_rmse_pct"]
                    )
                    rows.append({
                        "sweep_block": "ttx_vaccine_screening_sensitivity",
                        "sample_size_N": n_wave,
                        "design": d_tag,
                        "true_iga_inf0": true_iga_inf0,
                        "true_iga_bst0": 0.15,
                        "iga_bst_over_inf_ratio": round(0.15 / true_iga_inf0, 3),
                        "prior_misspec_regime": "baseline_realistic_mismatch",
                        "prior_mult_inf": 1.10,
                        "prior_mult_bst": 1.147,
                        "vax_screen_protocol": proto_lbl,
                        "ttx_screen_sens": ttx_s,
                        "epi_record_sens": epi_s,
                        "prior_iga_inf_12m": kp_baseline_u2["iga_inf_12m"],
                        "prior_iga_bst_12m": kp_baseline_u2["iga_bst_12m"],
                        "prior_iga_sep_12m": kp_baseline_u2["iga_inf_12m"] - kp_baseline_u2["iga_bst_12m"],
                        **sc,
                        "d1_ref_5_9y_rel_bias_pct": d1_m["s1_5_9y_rel_bias_pct"],
                        "d1_ref_5_9y_rel_rmse_pct": d1_m["s1_5_9y_rel_rmse_pct"],
                        "d1_ref_5_9y_sign_reversal_pct": d1_m["policy_5_9y_sign_reversal_pct"],
                        "rmse_ratio_vs_d1_5_9y": rmse_ratio,
                        "beats_d1_5_9y_bias_and_rmse": bool(beats_d1),
                    })

    sweep_df = pd.DataFrame(rows)

    # Derive exact operating boundaries for u03_summary.json
    grid_df = sweep_df[sweep_df["sweep_block"] == "iga_separation_x_prior_misspec"]
    ttx_df = sweep_df[sweep_df["sweep_block"] == "ttx_vaccine_screening_sensitivity"]

    boundaries: Dict[str, object] = {}
    for n_wave in sweep_ns:
        n_key = f"N{n_wave}"
        boundaries[n_key] = {}
        for d_tag in ("D4_paired_12m_dual_marker", "D4b_paired_12m_equal_assay_cost"):
            sub_nd = grid_df[(grid_df["sample_size_N"] == n_wave) & (grid_df["design"] == d_tag)]
            d_bounds: Dict[str, object] = {}
            for reg_name in prior_misspec_map:
                sub_r = sub_nd[sub_nd["prior_misspec_regime"] == reg_name].sort_values("true_iga_bst0")
                ok_20 = sub_r[sub_r["s1_5_9y_rel_bias_pct"].abs() < 20.0]["true_iga_bst0"].tolist()
                ok_30 = sub_r[sub_r["s1_5_9y_rel_bias_pct"].abs() < 30.0]["true_iga_bst0"].tolist()
                beats_all = sub_r[sub_r["beats_d1_5_9y_bias_and_rmse"]]["true_iga_bst0"].tolist()
                breakdown = sub_r[
                    (sub_r["s1_5_9y_rel_bias_pct"].abs() >= 30.0) | (sub_r["prior_iga_sep_12m"] <= 0.10)
                ]["true_iga_bst0"].tolist()
                d_bounds[reg_name] = {
                    "max_pi_bst0_with_abs_bias_lt20pct": max(ok_20) if ok_20 else None,
                    "max_pi_bst0_with_abs_bias_lt30pct": max(ok_30) if ok_30 else None,
                    "pi_bst0_beating_D1_bias_and_rmse": beats_all,
                    "breakdown_pi_bst0_cells": breakdown,
                }
            boundaries[n_key][d_tag] = d_bounds

    ttx_summary_rows = ttx_df[
        [
            "sample_size_N", "design", "vax_screen_protocol", "ttx_screen_sens", "epi_record_sens",
            "s1_5_9y_rel_bias_pct", "s1_5_9y_rel_rmse_pct", "s1_5_9y_ci95_cov_pct",
            "policy_5_9y_est_red_pct", "policy_5_9y_red_bias_pp", "policy_5_9y_sign_reversal_pct",
            "rmse_ratio_vs_d1_5_9y", "beats_d1_5_9y_bias_and_rmse",
        ]
    ].to_dict(orient="records")

    summary_cols = [
        "true_iga_bst0", "iga_bst_over_inf_ratio", "prior_misspec_regime",
        "prior_iga_inf_12m", "prior_iga_bst_12m", "prior_iga_sep_12m",
        "s1_5_9y_rel_bias_pct", "s1_5_9y_rel_rmse_pct", "s1_5_9y_ci95_cov_pct",
        "s1_18_39y_rel_bias_pct", "s1_comm_ge1y_rel_bias_pct",
        "policy_5_9y_est_red_pct", "policy_5_9y_sign_reversal_pct",
        "rmse_ratio_vs_d1_5_9y", "beats_d1_5_9y_bias_and_rmse",
    ]
    sweep_summary: Dict[str, object] = {
        "csv_path": "results/nc_upgrades/u03_iga_prior_sensitivity_sweep.csv",
        "n_trials_per_cell": n_trials,
        "sample_sizes": sweep_ns,
        "true_iga_inf0": true_iga_inf0,
        "true_iga_bst0_grid": pi_bst_grid,
        "prior_misspec_factors_inf_bst": {k: list(v) for k, v in prior_misspec_map.items()},
        "ttx_screening_sensitivity_grid": [0.93, 0.80],
        "d1_baseline_reference": {
            f"N{n_w}": {
                "s1_5_9y_rel_bias_pct": round(d1_ref_by_n[n_w]["s1_5_9y_rel_bias_pct"], 2),
                "s1_5_9y_rel_rmse_pct": round(d1_ref_by_n[n_w]["s1_5_9y_rel_rmse_pct"], 2),
                "s1_comm_ge1y_rel_bias_pct": round(d1_ref_by_n[n_w]["s1_comm_ge1y_rel_bias_pct"], 2),
                "policy_5_9y_est_red_pct": round(d1_ref_by_n[n_w]["policy_5_9y_est_red_pct"], 2),
                "policy_5_9y_sign_reversal_pct": round(d1_ref_by_n[n_w]["policy_5_9y_sign_reversal_pct"], 2),
                "policy_5_9y_false_alarm_inc_pct": round(d1_ref_by_n[n_w]["policy_5_9y_false_alarm_inc_pct"], 2),
            }
            for n_w in sweep_ns
        },
        "operating_boundaries": boundaries,
        "ttx_vaccine_screening_sensitivity_summary": ttx_summary_rows,
        "grid_summary_N1000_D4": grid_df[
            (grid_df["sample_size_N"] == 1000) & (grid_df["design"] == "D4_paired_12m_dual_marker")
        ][summary_cols].to_dict(orient="records"),
        "grid_summary_N5000_D4": grid_df[
            (grid_df["sample_size_N"] == 5000) & (grid_df["design"] == "D4_paired_12m_dual_marker")
        ][summary_cols].to_dict(orient="records"),
    }
    return sweep_df, sweep_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="NC Upgrade u03: Zero-Oracle Next-Gen Serosurveillance OSSE (2025-2032)")
    parser.add_argument("--trials", type=int, default=300, help="Monte Carlo OSSE trials per (design, N) cell")
    parser.add_argument("--seed", type=int, default=20261215, help="Master RNG seed")
    args = parser.parse_args()

    t0 = time.time()
    demo = core.load_china_demography_and_contacts()
    kernels = core.load_daily_antibody_kernels()
    targets = core.load_empirical_targets(demo, use_fulltext_serology=True)

    # Load exact calibrated primary MLE (R1) from u02 if available so u02 -> u03 are 100% consistent
    u02_lm_csv = core.NC_OUT_DIR / "u02_landmark_5d_generative_mle.csv"
    if u02_lm_csv.is_file():
        r1_row = pd.read_csv(u02_lm_csv).iloc[0]
        FWD_PARAMS["dr_yr"] = float(r1_row["dr_yr"])
        FWD_PARAMS["eta_b"] = float(r1_row["eta"])
        FWD_PARAMS["psi_boost"] = float(r1_row["psi_boost"])
        FWD_PARAMS["beta0"] = float(r1_row["beta0"])
        FWD_PARAMS["pre_scale"] = float(r1_row["pre_scale"])
        FWD_PARAMS["r20"] = float(r1_row["r20"])
        FWD_PARAMS["r21"] = float(r1_row["r21"])
        FWD_PARAMS["r23"] = float(r1_row["r23"])

    # 1. Forward-simulate 1955 -> 2033 under S0 vs S1
    sim_s0 = core.run_sveiars_model(
        FWD_PARAMS["beta0"], FWD_PARAMS["pre_scale"],
        FWD_PARAMS["r20"], FWD_PARAMS["r21"], FWD_PARAMS["r23"],
        demo,
        dr_yr=FWD_PARAMS["dr_yr"], rho_A=FWD_PARAMS["rho_A"],
        eta_b=FWD_PARAMS["eta_b"], s_W=FWD_PARAMS["s_W"],
        end_year=2033, enable_2025_switch=False,
    )
    sim_s1 = core.run_sveiars_model(
        FWD_PARAMS["beta0"], FWD_PARAMS["pre_scale"],
        FWD_PARAMS["r20"], FWD_PARAMS["r21"], FWD_PARAMS["r23"],
        demo,
        dr_yr=FWD_PARAMS["dr_yr"], rho_A=FWD_PARAMS["rho_A"],
        eta_b=FWD_PARAMS["eta_b"], s_W=FWD_PARAMS["s_W"],
        end_year=2033, enable_2025_switch=True,
        switch_year=2025.0, booster_6y_cov=FWD_PARAMS["booster_6y_cov"],
    )

    cal = sim_s0["cal_yr"]
    m19 = (cal >= 2019.0) & (cal < 2020.0)
    sym_r19 = (sim_s0["sym_rate"][m19] * sim_s0["pop"][m19]).sum(axis=0) / sim_s0["pop"][m19].mean(axis=0) * 1e5
    hosp_per_sym = targets["hosp_ps_rate"] / np.maximum(sym_r19, 1e-6)

    # Pre-2025 historical priors available to analysts BEFORE 2025 (zero access to 2025-2032 truth!)
    di19 = int(np.argmin(np.abs(cal - 2019.5)))
    dec19 = core.compute_dynamic_ppv_age8_day(
        di19, sim_s0["inf_rate"], sim_s0["boost_rate"], FWD_PARAMS["psi_boost"],
        kernels[FWD_PARAMS["kinetics"]][100], targets["cohort_grid"],
        targets["age8_node_weights"][2019], b0=B0_BY_CUTOFF[100], recency_days=365,
    )
    steady_ppv_2019 = dec19["ppv_recent_lt1y"]
    inf19_yr = (sim_s0["inf_rate"][m19] * sim_s0["pop"][m19]).sum(axis=0) / sim_s0["pop"][m19].mean(axis=0)
    bst19_yr = (sim_s0["boost_rate"][m19] * sim_s0["pop"][m19]).sum(axis=0) / sim_s0["pop"][m19].mean(axis=0)
    prior_inf_share_2019 = inf19_yr / np.maximum(inf19_yr + FWD_PARAMS["psi_boost"] * bst19_yr, 1e-12)

    truth_s0 = compute_wave_multicutoff_truth(sim_s0, kernels, targets, kin=FWD_PARAMS["kinetics"])
    truth_s1 = compute_wave_multicutoff_truth(sim_s1, kernels, targets, kin=FWD_PARAMS["kinetics"])
    pulse_M = build_lagrangian_annual_pulse_matrices(cal, kernels, targets, kin=FWD_PARAMS["kinetics"])
    pre25_carry_prior = compute_pre2025_historical_carryover_prior(sim_s0, kernels, targets, kin=FWD_PARAMS["kinetics"])
    reg_vax_s0 = compute_registry_vaccine_residual_expectation(cal, kernels, targets, is_new_schedule_s1=False)
    reg_vax_s1 = compute_registry_vaccine_residual_expectation(cal, kernels, targets, is_new_schedule_s1=True, assumed_6y_cov=0.90)
    kin_prior = calibrate_analyst_serojump_kinetic_prior()
    print("[u03] Analyst a priori bi-phasic paired-sera kinetic sensitivity:", json.dumps(kin_prior, indent=2), flush=True)

    # Export forward 2025-2032 epidemiological & serological trajectories
    fwd_rows = []
    for arm_lbl, sim_arm, tr_arm in [
        ("S0_old_3_4_5_18m", sim_s0, truth_s0),
        ("S1_new_2_4_6_18m_plus_6y_booster", sim_s1, truth_s1),
    ]:
        for yr in range(2024, 2033):
            tw = tr_arm[yr]
            mk = (sim_arm["cal_yr"] >= yr) & (sim_arm["cal_yr"] < yr + 1.0)
            sym_cnt = (sim_arm["sym_rate"][mk] * sim_arm["pop"][mk]).sum(axis=0)
            hosp_cnt = sym_cnt * hosp_per_sym
            for a in range(core.N_AGE):
                fwd_rows.append({
                    "schedule_arm": arm_lbl,
                    "year": yr,
                    "age_idx": a,
                    "age_key": core.AGE_KEYS[a],
                    "age_label": core.AGE_LABELS_EN[a],
                    "pop": float(tw["pop"][a]),
                    "true_inf_rate_100k": float(tw["inf_rate_100k"][a]),
                    "true_boost_rate_100k": float(tw["bst_rate_100k"][a]),
                    "true_sym_rate_100k": float(tw["sym_rate_100k"][a]),
                    "hosp_rate_100k": float(hosp_cnt[a] / tw["pop"][a] * 1e5),
                    "vax_pt_pulse_rate_100k": float(tw["vax_rate_100k"][a]),
                    "p100_raw_with_vax_pct": float(tw["p100_raw"][a] * 100.0),
                    "p100_natural_only_pct": float(tw["p100_nat_only"][a] * 100.0),
                    "p40_raw_with_vax_pct": float(tw["p40_raw"][a] * 100.0),
                    "p40_natural_only_pct": float(tw["p40_nat_only"][a] * 100.0),
                    "bin_lt5_pct": float(tw["bins4_raw"][a, 0] * 100.0),
                    "bin_5_40_pct": float(tw["bins4_raw"][a, 1] * 100.0),
                    "bin_40_100_pct": float(tw["bins4_raw"][a, 2] * 100.0),
                    "bin_ge100_pct": float(tw["bins4_raw"][a, 3] * 100.0),
                })
            w_p = tw["pop"] / tw["pop"].sum()
            fwd_rows.append({
                "schedule_arm": arm_lbl,
                "year": yr,
                "age_idx": -1,
                "age_key": "all_ages",
                "age_label": "All ages",
                "pop": float(tw["pop"].sum()),
                "true_inf_rate_100k": float(np.dot(w_p, tw["inf_rate_100k"])),
                "true_boost_rate_100k": float(np.dot(w_p, tw["bst_rate_100k"])),
                "true_sym_rate_100k": float(np.dot(w_p, tw["sym_rate_100k"])),
                "hosp_rate_100k": float(hosp_cnt.sum() / tw["pop"].sum() * 1e5),
                "vax_pt_pulse_rate_100k": float(np.dot(w_p, tw["vax_rate_100k"])),
                "p100_raw_with_vax_pct": float(np.dot(w_p, tw["p100_raw"]) * 100.0),
                "p100_natural_only_pct": float(np.dot(w_p, tw["p100_nat_only"]) * 100.0),
                "p40_raw_with_vax_pct": float(np.dot(w_p, tw["p40_raw"]) * 100.0),
                "p40_natural_only_pct": float(np.dot(w_p, tw["p40_nat_only"]) * 100.0),
                "bin_lt5_pct": float(np.dot(w_p, tw["bins4_raw"][:, 0]) * 100.0),
                "bin_5_40_pct": float(np.dot(w_p, tw["bins4_raw"][:, 1]) * 100.0),
                "bin_40_100_pct": float(np.dot(w_p, tw["bins4_raw"][:, 2]) * 100.0),
                "bin_ge100_pct": float(np.dot(w_p, tw["bins4_raw"][:, 3]) * 100.0),
            })
    fwd_df = pd.DataFrame(fwd_rows)
    fwd_df.to_csv(core.NC_OUT_DIR / "u03_forward_2025_2032_trajectories.csv", index=False)

    # 2. Run Zero-Oracle OSSE Monte Carlo across D1..D5 x N in {500, 1000, 2000}
    perf_all_df, yearly_df = run_osse_monte_carlo(
        truth_s0, truth_s1, pre25_carry_prior, reg_vax_s0, reg_vax_s1,
        pulse_M, steady_ppv_2019, prior_inf_share_2019, kernels, kin_prior,
        n_trials=args.trials, seed=args.seed,
    )

    inc_perf_df = perf_all_df[perf_all_df["eval_window"] != "policy_detection_2027_2032"].drop(
        columns=[
            "power_two_sided_alpha05_pct", "null_type1_error_pct", "sign_reversal_rr_gt1_pct",
            "false_alarm_significant_increase_pct", "true_rr_S1_over_S0", "est_rr_mean_S1_over_S0",
        ],
        errors="ignore",
    )
    power_df = perf_all_df[perf_all_df["eval_window"] == "policy_detection_2027_2032"][
        [
            "sample_size_N", "design", "target_stratum",
            "true_rr_S1_over_S0", "est_rr_mean_S1_over_S0",
            "true_mean_100k", "est_mean_100k", "bias_100k", "rmse_100k",
            "power_two_sided_alpha05_pct", "null_type1_error_pct", "sign_reversal_rr_gt1_pct",
            "false_alarm_significant_increase_pct",
        ]
    ].rename(columns={
        "true_mean_100k": "true_reduction_pct",
        "est_mean_100k": "est_reduction_mean_pct",
        "bias_100k": "reduction_bias_pp",
        "rmse_100k": "reduction_rmse_pp",
    })

    inc_perf_df.to_csv(core.NC_OUT_DIR / "u03_osse_incidence_accuracy.csv", index=False)
    power_df.to_csv(core.NC_OUT_DIR / "u03_osse_policy_power_table.csv", index=False)
    yearly_df.to_csv(core.NC_OUT_DIR / "u03_osse_yearly_estimates_N1000.csv", index=False)

    # 3. Run Comprehensive 2D PT-IgA Separation, Prior-Misspecification & Ttx-IgG Sensitivity Sweep
    print("[u03] Running 2D PT-IgA separation, prior-misspecification & Ttx-IgG screening sensitivity sweep...", flush=True)
    sweep_df, sweep_summary = run_iga_and_prior_sensitivity_sweep(
        truth_s0, truth_s1, kernels, n_trials=120, seed=args.seed + 84
    )
    sweep_df.to_csv(core.NC_OUT_DIR / "u03_iga_prior_sensitivity_sweep.csv", index=False)

    f25_32 = fwd_df[fwd_df["year"] >= 2025]
    s0_f = f25_32[f25_32["schedule_arm"] == "S0_old_3_4_5_18m"]
    s1_f = f25_32[f25_32["schedule_arm"] == "S1_new_2_4_6_18m_plus_6y_booster"]

    def _cum_cases(df_arm: pd.DataFrame, ak: str, col: str) -> float:
        sub = df_arm[df_arm["age_key"] == ak]
        return float((sub[col] / 1e5 * sub["pop"]).sum())

    inf_59_s0 = _cum_cases(s0_f, "child_5_9y", "true_inf_rate_100k")
    inf_59_s1 = _cum_cases(s1_f, "child_5_9y", "true_inf_rate_100k")
    sym_59_s0 = _cum_cases(s0_f, "child_5_9y", "true_sym_rate_100k")
    sym_59_s1 = _cum_cases(s1_f, "child_5_9y", "true_sym_rate_100k")
    inf_02m_s0 = _cum_cases(s0_f, "infant_0_2m", "true_inf_rate_100k")
    inf_02m_s1 = _cum_cases(s1_f, "infant_0_2m", "true_inf_rate_100k")
    hosp_02m_s0 = _cum_cases(s0_f, "infant_0_2m", "hosp_rate_100k")
    hosp_02m_s1 = _cum_cases(s1_f, "infant_0_2m", "hosp_rate_100k")
    hosp_lt1_s0 = hosp_02m_s0 + _cum_cases(s0_f, "infant_3_11m", "hosp_rate_100k")
    hosp_lt1_s1 = hosp_02m_s1 + _cum_cases(s1_f, "infant_3_11m", "hosp_rate_100k")
    inf_all_s0 = _cum_cases(s0_f, "all_ages", "true_inf_rate_100k")
    inf_all_s1 = _cum_cases(s1_f, "all_ages", "true_inf_rate_100k")

    s0_59_mature = s0_f[(s0_f["age_key"] == "child_5_9y") & (s0_f["year"] >= 2027)]
    s1_59_mature = s1_f[(s1_f["age_key"] == "child_5_9y") & (s1_f["year"] >= 2027)]

    p_n1000 = power_df[power_df["sample_size_N"] == 1000]
    acc_n1000 = inc_perf_df[
        (inc_perf_df["sample_size_N"] == 1000)
        & (inc_perf_df["schedule_arm"] == "S1")
        & (inc_perf_df["eval_window"] == "full_horizon_2025_2032")
    ]

    elapsed = round(time.time() - t0, 2)
    summary = {
        "module": "u03_osse_serosurveillance_design",
        "zero_oracle_guarantees": [
            "Zero access to true_curr_inf_share in D3 or D4/D5; D3 uses pre-2025 historical boosting share prior, while D4/D5 use observable dual-marker (PT-IgG serojump + Draw-2 PT-IgA) 2x2 moment deconvolution.",
            "Zero access to true ODE vaccine hazard tw['h_vax1y'] in D3; D3 subtracts an administrative EPI registry expectation computed from public schedule coverage and literature vaccine decay.",
            "Individual-level paired-sera simulation includes post-2024 elevated baseline titer ceiling effects, uniform event timing u ~ Uniform(0, Delta_T) with within-interval bi-phasic decay (sens_inf ~60% at 12m vs ~80% at 6m), and unrecorded DTaP exclusion via simultaneous >=3-fold Ttx-IgG rise (Gaasbeek et al., Nat. Commun. 2026).",
            "Statistical power and Type-I error use per-trial self-contained analytical standard errors from each single trial's observed counts (never cross-trial Monte Carlo standard deviation).",
        ],
        "runtime_sec": elapsed,
        "n_monte_carlo_trials": args.trials,
        "sample_sizes_per_wave": SAMPLE_SIZES,
        "horizon_years": "2025-2032 (8 annual post-resurgence waves)",
        "empirical_parameter_anchors_and_baseline_mismatch": {
            "dtap_booster_decay_kernel": {
                "empirical_sources": "Quadracel FDA 4-6y (1m GMC 120.7 IU/mL); Versteegen et al. 2021 EBioMedicine 7-10y (1m GMC 147 IU/mL); Li et al. 2025 Beijing Table 4 (<1y 27.9, 1y 13.9, 2y 8.8 IU/mL); Madhi et al. (2-3y decay ratios 3.5%/2.0%); Hallander 2009 / Guiso 2011 (>12m >=100 tail)",
                "true_simulator_nc_model_core": {"A": 334.37, "alpha": 1.024, "tau0_d": 18.93, "sigma_ln": 0.85},
                "analyst_d3_registry_prior": {"A_lit": 310.0, "alpha_lit": 1.00, "tau0_lit_d": 21.0, "sigma_ln_lit": 0.88},
            },
            "paired_sera_pt_iga_and_ttx_anchors": {
                "empirical_sources": "Hendrikx et al. 2011 PLoS ONE (84% PT-IgA+ infected children vs 0% aP-boosted); May et al. 2012 CVI (41-62% sensitivity across cutoffs, 87% specificity); de Graaf et al. 2020 CID & Diks et al. 2023 JID CHIM mucosal IgA; Gaasbeek et al. 2026 Nat. Commun. (>=3-fold Ttx-IgG vaccine exclusion)",
                "true_simulator": {
                    "pt_igg_inf": {"peak_gmt": 175.0, "sd_ln": 0.72, "alpha": 0.90, "tau0_d": 54.0},
                    "pt_igg_bst": {"peak_gmt": 65.0, "sd_ln": 0.74, "alpha": 1.18, "tau0_d": 38.0},
                    "pt_iga_inf": {"pi0": 0.80, "tau_d": 265.0},
                    "pt_iga_bst": {"pi0": 0.15, "tau_d": 155.0},
                    "pt_iga_vax": 0.03,
                    "ttx_screen_sens_baseline": 0.93,
                    "epi_record_sens_baseline": 0.80,
                },
                "analyst_literature_prior_baseline": {
                    "pt_igg_inf": {"peak_gmt": 196.0, "sd_ln": 0.68, "alpha": 0.98, "tau0_d": 47.0},
                    "pt_igg_bst": {"peak_gmt": 74.0, "sd_ln": 0.70, "alpha": 1.06, "tau0_d": 43.0},
                    "pt_iga_inf": {"pi0": 0.88, "tau_d": 230.0},
                    "pt_iga_bst": {"pi0": 0.172, "tau_d": 175.0},
                    "c0_mem_gmt_lit": 24.0,
                    "baseline_param_mismatch_range_pct": "10-15% across peak GMT, decay timescales, and PT-IgA kinetics",
                },
            },
        },
        "analyst_paired_sera_kinetic_prior": kin_prior,
        "china_2025_schedule_switch_epidemiological_impact_2025_2032": {
            "child_5_9y_cum_infections_S0_millions": round(inf_59_s0 / 1e6, 3),
            "child_5_9y_cum_infections_S1_millions": round(inf_59_s1 / 1e6, 3),
            "child_5_9y_infection_reduction_pct": round((1.0 - inf_59_s1 / inf_59_s0) * 100.0, 2),
            "child_5_9y_symptomatic_reduction_pct": round((1.0 - sym_59_s1 / sym_59_s0) * 100.0, 2),
            "infant_0_2m_infection_reduction_pct": round((1.0 - inf_02m_s1 / inf_02m_s0) * 100.0, 2),
            "infant_0_2m_cum_hosp_averted": round(hosp_02m_s0 - hosp_02m_s1, 0),
            "infant_0_2m_hosp_reduction_pct": round((1.0 - hosp_02m_s1 / hosp_02m_s0) * 100.0, 2),
            "infant_lt1y_cum_hosp_averted": round(hosp_lt1_s0 - hosp_lt1_s1, 0),
            "infant_lt1y_hosp_reduction_pct": round((1.0 - hosp_lt1_s1 / hosp_lt1_s0) * 100.0, 2),
            "all_ages_cum_infections_S0_millions": round(inf_all_s0 / 1e6, 3),
            "all_ages_cum_infections_S1_millions": round(inf_all_s1 / 1e6, 3),
            "all_ages_infection_reduction_pct": round((1.0 - inf_all_s1 / inf_all_s0) * 100.0, 2),
        },
        "vaccine_serology_confounding_paradox_5_9y_2027_2032_mean": {
            "true_inf_rate_100k_S0": round(float(s0_59_mature["true_inf_rate_100k"].mean()), 1),
            "true_inf_rate_100k_S1": round(float(s1_59_mature["true_inf_rate_100k"].mean()), 1),
            "raw_p100_with_vax_S0_pct": round(float(s0_59_mature["p100_raw_with_vax_pct"].mean()), 2),
            "raw_p100_with_vax_S1_pct": round(float(s1_59_mature["p100_raw_with_vax_pct"].mean()), 2),
            "nat_only_p100_S0_pct": round(float(s0_59_mature["p100_natural_only_pct"].mean()), 2),
            "nat_only_p100_S1_pct": round(float(s1_59_mature["p100_natural_only_pct"].mean()), 2),
        },
        "accuracy_N1000_S1_full_horizon": acc_n1000.to_dict(orient="records"),
        "policy_power_N1000_2027_2032": p_n1000.to_dict(orient="records"),
        "iga_and_prior_sensitivity_sweep": sweep_summary,
    }
    with (core.NC_OUT_DIR / "u03_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== u03 Zero-Oracle OSSE Accuracy at N=1000 (S1, 2025-2032, {elapsed}s) ===", flush=True)
    print(
        acc_n1000[["design", "target_stratum", "true_mean_100k", "est_mean_100k", "rel_bias_pct", "rel_rmse_pct", "ci95_coverage_pct"]]
        .to_string(index=False),
        flush=True,
    )
    print("\n=== u03 Policy Detection Power & Null Type-I Error at N=1000 (2027-2032) ===", flush=True)
    print(
        p_n1000[
            [
                "design", "target_stratum", "true_reduction_pct", "est_reduction_mean_pct",
                "power_two_sided_alpha05_pct", "null_type1_error_pct",
                "sign_reversal_rr_gt1_pct", "false_alarm_significant_increase_pct",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("\n=== u03 2D PT-IgA & Prior-Misspecification Sensitivity Sweep (D4, 5-9y S1) ===", flush=True)
    d4_sw = sweep_df[
        (sweep_df["sweep_block"] == "iga_separation_x_prior_misspec")
        & (sweep_df["design"] == "D4_paired_12m_dual_marker")
    ]
    print(
        d4_sw[
            [
                "sample_size_N", "true_iga_bst0", "prior_misspec_regime",
                "prior_iga_sep_12m", "s1_5_9y_rel_bias_pct", "s1_5_9y_rel_rmse_pct",
                "s1_18_39y_rel_bias_pct", "policy_5_9y_sign_reversal_pct", "rmse_ratio_vs_d1_5_9y",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("\n=== u03 Ttx-IgG Vaccine-Screening Sensitivity Check (0.93 vs 0.80, D4 & D4b) ===", flush=True)
    ttx_sw = sweep_df[sweep_df["sweep_block"] == "ttx_vaccine_screening_sensitivity"]
    print(
        ttx_sw[
            [
                "sample_size_N", "design", "vax_screen_protocol", "ttx_screen_sens",
                "s1_5_9y_rel_bias_pct", "s1_5_9y_rel_rmse_pct",
                "policy_5_9y_est_red_pct", "policy_5_9y_sign_reversal_pct",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
