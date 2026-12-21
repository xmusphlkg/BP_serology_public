#!/usr/bin/env python3
"""
NC Upgrade Module 7e (`u07e_rank1_fig6_export.py`):
Rank 1 Global MLE (`D_R=80, eta_b=0.95, psi=1.00`) Unification Export for Main Figure 6 & Source Data.

Reuses the exact pure simulation, convolution, deconvolution, and zero-oracle paired-sera
functions from `u03_osse_serosurveillance_design.py` and `u07d_copurified_osse_reconciliation.py`,
anchored strictly at **Rank 1 Global MLE** (`u02_landmark_5d_generative_mle.csv` row 1:
`D_R=80 yr, eta_b=0.95, psi_boost=1.00, serion_2008`), without modifying `u00`–`u06`.

Exports 3 tidy zero-NaN/zero-Inf CSVs + machine-readable summary JSON:
  1. `results/nc_upgrades/u07e_rank1_forward_2025_2032_trajectories.csv`
     Exact annual 2025–2032 trajectories for S0 and S1 across all 8 age groups (+ all_ages),
     including `true_inf_rate_100k`, `p100_natural_only_pct`, `p100_raw_with_vax_pct`
     (component-purified), and `p100_copurified_raw_pct` (exact co-purified DTaP convolution,
     matching `u07d_ridge9_schedule_and_inversion.csv` row 1: 4.67% -> 5.18%).
  2. `results/nc_upgrades/u07e_rank1_yearly_estimates_N1000.csv`
     Exact 300-trial (`seed=20261215`, RNG-aligned bit-for-bit with `u07d`) annual estimates
     (`est_mean_100k`, `est_q025_100k`, `est_q975_100k`, `true_inf_rate_100k`) for S0 & S1
     under BOTH component-purified AND co-purified DTaP across all 7 designs (including
     `D1_single_cutoff_100_xsec`, `D1_single_cutoff_40_xsec`, `D3_repeat_xsec_lagrangian_deconv`,
     `D4_paired_12m_dual_marker`).
  3. `results/nc_upgrades/u07e_rank1_iga_prior_sensitivity_sweep.csv`
     Exact 66-regime operating-boundary sweep (`120 trials/cell`, `seed=20261215`) at
     Rank 1 Global MLE (identical 36-column schema to `u03_iga_prior_sensitivity_sweep.csv`,
     with zero NaNs/Infs).
  4. `results/nc_upgrades/u07e_summary.json`
     Complete Rank 1 Global MLE schedule impacts, cross-file numerical verification checks,
     and operating-boundary summaries.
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
    SURVEY_AGE_IDXS,
    SURVEY_ALLOC_WEIGHTS,
    calibrate_analyst_serojump_kinetic_prior,
    estimate_paired_multiwave_zero_oracle,
    sample_dirichlet_multinomial,
)
from nc_upgrades.u07d_copurified_osse_reconciliation import (
    A_COMP,
    A_COPUR,
    A_LIT_RATIO,
    GMC28_COMP,
    GMC28_COPUR,
    _prepare_osse_payload,
    build_copurified_kernels,
    build_lagrangian_annual_pulse_matrices_pure,
    compute_schedule_and_inversion_metrics,
    compute_wave_multicutoff_truth_pure,
    simulate_paired_cohort_counts_one_wave_pure,
)

OUT_DIR = REPO_ROOT / "results" / "nc_upgrades"
PARAM_SET_R1 = "Rank1_Global_MLE_dr80_eta0.95_psi1.00"


def _assert_zero_nan_inf(df: pd.DataFrame, label: str) -> None:
    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise ValueError(f"NaN detected in {label} columns: {bad}")
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] > 0 and np.isinf(num.to_numpy()).any():
        raise ValueError(f"Inf detected in {label}")


def export_rank1_forward_trajectories(
    sim_s0: Dict[str, np.ndarray],
    sim_s1: Dict[str, np.ndarray],
    wt_s0_comp: Dict[int, Dict[str, np.ndarray]],
    wt_s1_comp: Dict[int, Dict[str, np.ndarray]],
    wt_s0_copur: Dict[int, Dict[str, np.ndarray]],
    wt_s1_copur: Dict[int, Dict[str, np.ndarray]],
    targets: Dict[str, object],
) -> pd.DataFrame:
    """Build exact annual 2025-2032 trajectories for S0 and S1 across all 8 age groups + all_ages."""
    cal = sim_s0["cal_yr"]
    m19 = (cal >= 2019.0) & (cal < 2020.0)
    sym_r19 = (sim_s0["sym_rate"][m19] * sim_s0["pop"][m19]).sum(axis=0) / sim_s0["pop"][m19].mean(axis=0) * 1e5
    hosp_per_sym = targets["hosp_ps_rate"] / np.maximum(sym_r19, 1e-6)

    fwd_rows: List[Dict[str, object]] = []
    for arm_lbl, sim_arm, tr_comp, tr_copur in [
        ("S0_old_3_4_5_18m", sim_s0, wt_s0_comp, wt_s0_copur),
        ("S1_new_2_4_6_18m_plus_6y_booster", sim_s1, wt_s1_comp, wt_s1_copur),
    ]:
        for yr in OSSE_YEARS:
            tw = tr_comp[yr]
            tw_c = tr_copur[yr]
            mk = (sim_arm["cal_yr"] >= yr) & (sim_arm["cal_yr"] < yr + 1.0)
            sym_cnt = (sim_arm["sym_rate"][mk] * sim_arm["pop"][mk]).sum(axis=0)
            hosp_cnt = sym_cnt * hosp_per_sym

            for a in range(core.N_AGE):
                fwd_rows.append({
                    "param_set": PARAM_SET_R1,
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
                    "p100_natural_only_pct": float(tw["p100_nat_only"][a] * 100.0),
                    "p100_raw_with_vax_pct": float(tw["p100_raw"][a] * 100.0),
                    "p100_copurified_raw_pct": float(tw_c["p100_raw"][a] * 100.0),
                    "p40_natural_only_pct": float(tw["p40_nat_only"][a] * 100.0),
                    "p40_raw_with_vax_pct": float(tw["p40_raw"][a] * 100.0),
                    "p40_copurified_raw_pct": float(tw_c["p40_raw"][a] * 100.0),
                    "bin_lt5_pct": float(tw["bins4_raw"][a, 0] * 100.0),
                    "bin_5_40_pct": float(tw["bins4_raw"][a, 1] * 100.0),
                    "bin_40_100_pct": float(tw["bins4_raw"][a, 2] * 100.0),
                    "bin_ge100_pct": float(tw["bins4_raw"][a, 3] * 100.0),
                })

            w_p = tw["pop"] / tw["pop"].sum()
            fwd_rows.append({
                "param_set": PARAM_SET_R1,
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
                "p100_natural_only_pct": float(np.dot(w_p, tw["p100_nat_only"]) * 100.0),
                "p100_raw_with_vax_pct": float(np.dot(w_p, tw["p100_raw"]) * 100.0),
                "p100_copurified_raw_pct": float(np.dot(w_p, tw_c["p100_raw"]) * 100.0),
                "p40_natural_only_pct": float(np.dot(w_p, tw["p40_nat_only"]) * 100.0),
                "p40_raw_with_vax_pct": float(np.dot(w_p, tw["p40_raw"]) * 100.0),
                "p40_copurified_raw_pct": float(np.dot(w_p, tw_c["p40_raw"]) * 100.0),
                "bin_lt5_pct": float(np.dot(w_p, tw["bins4_raw"][:, 0]) * 100.0),
                "bin_5_40_pct": float(np.dot(w_p, tw["bins4_raw"][:, 1]) * 100.0),
                "bin_40_100_pct": float(np.dot(w_p, tw["bins4_raw"][:, 2]) * 100.0),
                "bin_ge100_pct": float(np.dot(w_p, tw["bins4_raw"][:, 3]) * 100.0),
            })

    fwd_df = pd.DataFrame(fwd_rows)
    _assert_zero_nan_inf(fwd_df, "u07e_rank1_forward_2025_2032_trajectories.csv")
    return fwd_df


def _run_yearly_n1000_worker(payload: Dict[str, object]) -> Tuple[str, pd.DataFrame]:
    """
    Run exact u07d OSSE RNG sequence across N in [500, 1000] and export yearly N=1000
    estimates so N=1000 trial realizations match `u07d_*_osse_accuracy.csv` bit-for-bit.
    """
    scenario_key = str(payload["scenario_key"])
    param_set = str(payload["param_set"])
    formulation = str(payload["booster_formulation"])
    A_vax = float(payload["A_vax"])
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
        "D1_single_cutoff_40_xsec",
        "D2_multicutoff_4bin_xsec",
        "D3_repeat_xsec_lagrangian_deconv",
        "D4_paired_12m_dual_marker",
        "D4b_paired_12m_equal_assay_cost",
        "D5_paired_6m_equal_annual_assays",
    ]

    n_waves = len(OSSE_YEARS)
    n_s = len(SURVEY_AGE_IDXS)
    D_diff = np.zeros((n_waves - 1, n_waves), dtype=np.float64)
    for i in range(n_waves - 1):
        D_diff[i, i] = -8.0
        D_diff[i, i + 1] = 8.0

    yearly_rows: List[Dict[str, object]] = []

    # Step through N=500 first to keep RNG state 100% identical to u07d at N=1000
    for n_wave in (500, 1000):
        n_by_age = np.maximum(np.round(n_wave * SURVEY_ALLOC_WEIGHTS).astype(int), 16)
        n_by_age[1] += int(n_wave - n_by_age.sum())

        est_store = {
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

                        # D1 (>=100 & >=40)
                        counts_raw = sample_dirichlet_multinomial(rng, n_sa, tw["bins4_raw"][a])
                        if n_wave == 1000 and arm_lbl != "S0_null":
                            p100_hat = counts_raw[3] / n_sa
                            r100 = float(np.clip((1.0 - p100_hat) / (1.0 - B0_BY_CUTOFF[100]), 1e-6, 1.0))
                            lam_d1 = max(0.0, -math.log(r100) / om100)
                            est_store[arm_lbl]["D1_single_cutoff_100_xsec"][tr, w_i, s_i] = (1.0 - math.exp(-lam_d1)) * 1e5

                            p40_hat = (counts_raw[2] + counts_raw[3]) / n_sa
                            r40 = float(np.clip((1.0 - p40_hat) / (1.0 - B0_BY_CUTOFF[40]), 1e-6, 1.0))
                            lam_d1_40 = max(0.0, -math.log(r40) / om40)
                            est_store[arm_lbl]["D1_single_cutoff_40_xsec"][tr, w_i, s_i] = (1.0 - math.exp(-lam_d1_40)) * 1e5

                        # D2
                        counts_ex6m = sample_dirichlet_multinomial(rng, n_sa, tw["bins4_ex6m"][a])
                        if n_wave == 1000 and arm_lbl != "S0_null":
                            p100_d2 = counts_ex6m[3] / n_sa
                            p40_d2 = (counts_ex6m[2] + counts_ex6m[3]) / n_sa
                            h100_d2 = max(0.0, -math.log(float(np.clip((1.0 - p100_d2) / (1.0 - B0_BY_CUTOFF[100]), 1e-6, 1.0))))
                            h40_d2 = max(0.0, -math.log(float(np.clip((1.0 - p40_d2) / (1.0 - B0_BY_CUTOFF[40]), 1e-6, 1.0))))
                            lam_exp_d2 = 0.55 * (h100_d2 / om100) + 0.45 * (h40_d2 / om40)
                            ppv_spec_steady = min(0.95, float(steady_ppv_2019[a] * (om100 / max(om100_lt1y, 1e-6))))
                            lam_inf_d2 = ppv_spec_steady * lam_exp_d2
                            est_store[arm_lbl]["D2_multicutoff_4bin_xsec"][tr, w_i, s_i] = (1.0 - math.exp(-lam_inf_d2)) * 1e5

                        # D3 observations
                        counts_ex1y = sample_dirichlet_multinomial(rng, n_sa, tw["bins4_ex1y"][a])
                        if n_wave == 1000 and arm_lbl != "S0_null":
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

                        # D4, D4b, D5 individual paired counts (always executed to keep exact RNG sync)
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

                if n_wave != 1000 or arm_lbl == "S0_null":
                    continue

                # Paired estimators (zero RNG consumption)
                for s_i in range(n_s):
                    inc4_v, _ = estimate_paired_multiwave_zero_oracle(
                        p4_nelig[:, s_i], p4_kjump[:, s_i], p4_kiga[:, s_i], 1, kin_prior, p4_khic0[:, s_i]
                    )
                    est_store[arm_lbl]["D4_paired_12m_dual_marker"][tr, :, s_i] = inc4_v

                    inc4b_v, _ = estimate_paired_multiwave_zero_oracle(
                        p4b_nelig[:, s_i], p4b_kjump[:, s_i], p4b_kiga[:, s_i], 1, kin_prior, p4b_khic0[:, s_i]
                    )
                    est_store[arm_lbl]["D4b_paired_12m_equal_assay_cost"][tr, :, s_i] = inc4b_v

                    inc5_v, _ = estimate_paired_multiwave_zero_oracle(
                        p5_nelig[:, s_i], p5_kjump[:, s_i], p5_kiga[:, s_i], 2, kin_prior, p5_khic0[:, s_i]
                    )
                    est_store[arm_lbl]["D5_paired_6m_equal_annual_assays"][tr, :, s_i] = inc5_v

                # D3 Volterra deconvolution (zero RNG consumption)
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
                    ppv_prior_a = float(np.clip(prior_inf_share_2019[a] * e_mult, 0.05, 0.95))
                    for w_i in range(n_waves):
                        lam_inf_3 = ppv_prior_a * float(exp_vec_hat[w_i])
                        est_store[arm_lbl]["D3_repeat_xsec_lagrangian_deconv"][tr, w_i, s_i] = (1.0 - math.exp(-lam_inf_3)) * 1e5

        if n_wave == 1000:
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
                    arr_comm = (arr * w_comm[None, :, :]).sum(axis=2)
                    for w_i, yr in enumerate(OSSE_YEARS):
                        for tag_s, tr_v, vals_v in [
                            ("child_5_9y", true_mat[w_i, 1], arr[:, w_i, 1]),
                            ("young_adult_18_39y", true_mat[w_i, 3], arr[:, w_i, 3]),
                            ("community_ge1y", true_comm[w_i], arr_comm[:, w_i]),
                        ]:
                            yearly_rows.append({
                                "param_set": param_set,
                                "booster_formulation": formulation,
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

    return scenario_key, pd.DataFrame(yearly_rows)


def run_rank1_iga_prior_sensitivity_sweep(
    truth_s0: Dict[int, Dict[str, np.ndarray]],
    truth_s1: Dict[int, Dict[str, np.ndarray]],
    kernels: Dict[str, object],
    *,
    psi_boost: float,
    A_vax: float,
    kin: str = "serion_2008",
    n_trials: int = 120,
    seed: int = 20261215,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Pure zero-global Rank 1 Global MLE 66-regime PT-IgA x Prior-Misspecification x Ttx-Screening
    operating-boundary sweep (identical 36-column schema to `u03_iga_prior_sensitivity_sweep.csv`,
    with zero NaNs/Infs).
    """
    rng = np.random.default_rng(seed)
    om100 = float(kernels["omega_yr"][kin][100])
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

    true_mat_s1 = np.zeros((n_waves, n_s), dtype=np.float64)
    pop_mat_s1 = np.zeros((n_waves, n_s), dtype=np.float64)
    for w_i, yr in enumerate(OSSE_YEARS):
        true_mat_s1[w_i] = truth_s1[yr]["inf_rate_100k"][SURVEY_AGE_IDXS]
        pop_mat_s1[w_i] = truth_s1[yr]["pop"][SURVEY_AGE_IDXS]
    w_comm_s1 = pop_mat_s1 / pop_mat_s1.sum(axis=1, keepdims=True)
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
                            ne, kj, ki, kh = simulate_paired_cohort_counts_one_wave_pure(
                                rng, nc, 1,
                                float(tw["inf_hazard_yr"][a]), float(tw["bst_hazard_yr"][a]),
                                float(tw["vax_hazard_yr"][a]), float(tw["p40_raw"][a]),
                                psi_boost=psi_boost, A_vax=A_vax,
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

    # 1. D1 cross-sectional reference baseline at N in {1000, 5000} (0.0 for unused IgA/prior/screen cols -> 0 NaNs)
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
            "true_iga_inf0": 0.0,
            "true_iga_bst0": 0.0,
            "iga_bst_over_inf_ratio": 0.0,
            "prior_misspec_regime": "not_applicable",
            "prior_mult_inf": 0.0,
            "prior_mult_bst": 0.0,
            "vax_screen_protocol": "none_raw_xsec",
            "ttx_screen_sens": 0.0,
            "epi_record_sens": 0.0,
            "prior_iga_inf_12m": 0.0,
            "prior_iga_bst_12m": 0.0,
            "prior_iga_sep_12m": 0.0,
            **d1_metrics,
            "d1_ref_5_9y_rel_bias_pct": d1_metrics["s1_5_9y_rel_bias_pct"],
            "d1_ref_5_9y_rel_rmse_pct": d1_metrics["s1_5_9y_rel_rmse_pct"],
            "d1_ref_5_9y_sign_reversal_pct": d1_metrics["policy_5_9y_sign_reversal_pct"],
            "rmse_ratio_vs_d1_5_9y": 1.0,
            "beats_d1_5_9y_bias_and_rmse": False,
        })

    # Precompute the 12 kinetic priors once (saves redundant 100k MC calibration calls across N)
    kp_cache: Dict[Tuple[float, str], Dict[str, float]] = {}
    for pi_bst0 in pi_bst_grid:
        for reg_name, (m_inf, m_bst) in prior_misspec_map.items():
            kp_cache[(pi_bst0, reg_name)] = calibrate_analyst_serojump_kinetic_prior(
                iga_inf0_lit=min(0.99, true_iga_inf0 * m_inf),
                tau_iga_inf_lit=265.0,
                iga_bst0_lit=min(0.99, pi_bst0 * m_bst),
                tau_iga_bst_lit=155.0,
                use_matched_igg_for_sweep=True,
            )

    # 2. Block A: 2D PT-IgA Separation x Prior Misspecification (48 rows)
    for n_wave in sweep_ns:
        d1_m = d1_ref_by_n[n_wave]
        for pi_bst0 in pi_bst_grid:
            raw_c = _simulate_paired_raw_counts(n_wave, pi_bst0, ttx_sens=0.93, epi_sens=0.80)
            for reg_name, (m_inf, m_bst) in prior_misspec_map.items():
                kp_cell = kp_cache[(pi_bst0, reg_name)]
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

    # 3. Block B: Ttx-IgG Vaccine-Screening Sensitivity Check (16 rows)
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
    _assert_zero_nan_inf(sweep_df, "u07e_rank1_iga_prior_sensitivity_sweep.csv")
    assert len(sweep_df) == 66, f"Expected 66 rows in sweep_df, got {len(sweep_df)}"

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

    summary_cols = [
        "true_iga_bst0", "iga_bst_over_inf_ratio", "prior_misspec_regime",
        "prior_iga_inf_12m", "prior_iga_bst_12m", "prior_iga_sep_12m",
        "s1_5_9y_rel_bias_pct", "s1_5_9y_rel_rmse_pct", "s1_5_9y_ci95_cov_pct",
        "s1_18_39y_rel_bias_pct", "s1_comm_ge1y_rel_bias_pct",
        "policy_5_9y_est_red_pct", "policy_5_9y_sign_reversal_pct",
        "rmse_ratio_vs_d1_5_9y", "beats_d1_5_9y_bias_and_rmse",
    ]
    ttx_cols = [
        "sample_size_N", "design", "vax_screen_protocol", "ttx_screen_sens", "epi_record_sens",
        "s1_5_9y_rel_bias_pct", "s1_5_9y_rel_rmse_pct", "s1_5_9y_ci95_cov_pct",
        "policy_5_9y_est_red_pct", "policy_5_9y_red_bias_pp", "policy_5_9y_sign_reversal_pct",
        "rmse_ratio_vs_d1_5_9y", "beats_d1_5_9y_bias_and_rmse",
    ]

    sweep_summary: Dict[str, object] = {
        "csv_path": "results/nc_upgrades/u07e_rank1_iga_prior_sensitivity_sweep.csv",
        "n_trials_per_cell": n_trials,
        "seed": seed,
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
        "ttx_vaccine_screening_sensitivity_summary": ttx_df[ttx_cols].to_dict(orient="records"),
        "grid_summary_N1000_D4": grid_df[
            (grid_df["sample_size_N"] == 1000) & (grid_df["design"] == "D4_paired_12m_dual_marker")
        ][summary_cols].to_dict(orient="records"),
        "grid_summary_N5000_D4": grid_df[
            (grid_df["sample_size_N"] == 5000) & (grid_df["design"] == "D4_paired_12m_dual_marker")
        ][summary_cols].to_dict(orient="records"),
    }
    return sweep_df, sweep_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="NC Upgrade u07e: Rank 1 Global MLE Figure 6 Unification Export")
    parser.add_argument("--trials", type=int, default=300, help="OSSE trials for N=1000 yearly tracking (default: 300)")
    parser.add_argument("--sweep-trials", type=int, default=120, help="Trials per cell for 66-regime IgA sweep (default: 120)")
    parser.add_argument("--seed", type=int, default=20261215, help="Master RNG seed (default: 20261215)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker processes for N=1000 formulations (default: 2)")
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(4, int(args.workers)))

    print("[u07e] Loading demography, empirical targets, antibody kernels, and Rank 1 Global MLE...", flush=True)
    demo = core.load_china_demography_and_contacts()
    targets = core.load_empirical_targets(demo, use_fulltext_serology=True)
    kernels_comp = core.load_daily_antibody_kernels()
    kernels_copur, vax_meta = build_copurified_kernels(kernels_comp)
    kin_prior = calibrate_analyst_serojump_kinetic_prior()

    lm_df = pd.read_csv(OUT_DIR / "u02_landmark_5d_generative_mle.csv")
    row_r1 = lm_df.iloc[1]
    assert float(row_r1["dr_yr"]) == 80.0 and float(row_r1["eta"]) == 0.95 and float(row_r1["psi_boost"]) == 1.00, (
        f"Row 1 of u02_landmark_5d_generative_mle.csv is not Rank 1 Global MLE: {row_r1.to_dict()}"
    )
    psi_r1 = float(row_r1["psi_boost"])

    # 1. Forward ODE simulations at Rank 1 Global MLE (S0 vs S1, 92% 6y booster uptake)
    sim_s0 = core.run_sveiars_model(
        float(row_r1["beta0"]), float(row_r1["pre_scale"]),
        float(row_r1["r20"]), float(row_r1["r21"]), float(row_r1["r23"]),
        demo, dr_yr=float(row_r1["dr_yr"]), eta_b=float(row_r1["eta"]),
        s_W=core.S_W_BASE, rho_A=core.RHO_A_BASE,
        end_year=2033, enable_2025_switch=False,
    )
    sim_s1 = core.run_sveiars_model(
        float(row_r1["beta0"]), float(row_r1["pre_scale"]),
        float(row_r1["r20"]), float(row_r1["r21"]), float(row_r1["r23"]),
        demo, dr_yr=float(row_r1["dr_yr"]), eta_b=float(row_r1["eta"]),
        s_W=core.S_W_BASE, rho_A=core.RHO_A_BASE,
        end_year=2033, enable_2025_switch=True, switch_year=2025.0, booster_6y_cov=0.92,
    )

    wt_s0_comp = compute_wave_multicutoff_truth_pure(sim_s0, kernels_comp, targets, psi_boost=psi_r1)
    wt_s1_comp = compute_wave_multicutoff_truth_pure(sim_s1, kernels_comp, targets, psi_boost=psi_r1)
    wt_s0_copur = compute_wave_multicutoff_truth_pure(sim_s0, kernels_copur, targets, psi_boost=psi_r1)
    wt_s1_copur = compute_wave_multicutoff_truth_pure(sim_s1, kernels_copur, targets, psi_boost=psi_r1)

    # Deliverable 1: Exact annual 2025-2032 trajectories (both comp & co-purified)
    fwd_df = export_rank1_forward_trajectories(
        sim_s0, sim_s1, wt_s0_comp, wt_s1_comp, wt_s0_copur, wt_s1_copur, targets
    )
    fwd_df.to_csv(OUT_DIR / "u07e_rank1_forward_2025_2032_trajectories.csv", index=False)

    # Exact cross-check against u07d_ridge9_schedule_and_inversion.csv row 1
    metrics_r1 = compute_schedule_and_inversion_metrics(
        sim_s0, sim_s1, wt_s0_copur, wt_s1_copur, wt_s0_comp, wt_s1_comp, targets
    )
    s0_59_m = fwd_df[(fwd_df["schedule_arm"] == "S0_old_3_4_5_18m") & (fwd_df["age_key"] == "child_5_9y") & (fwd_df["year"] >= 2027)]
    s1_59_m = fwd_df[(fwd_df["schedule_arm"] == "S1_new_2_4_6_18m_plus_6y_booster") & (fwd_df["age_key"] == "child_5_9y") & (fwd_df["year"] >= 2027)]
    copur_s0_mean = float(s0_59_m["p100_copurified_raw_pct"].mean())
    copur_s1_mean = float(s1_59_m["p100_copurified_raw_pct"].mean())
    comp_s0_mean = float(s0_59_m["p100_raw_with_vax_pct"].mean())
    comp_s1_mean = float(s1_59_m["p100_raw_with_vax_pct"].mean())
    nat_s0_mean = float(s0_59_m["p100_natural_only_pct"].mean())
    nat_s1_mean = float(s1_59_m["p100_natural_only_pct"].mean())

    ridge9_path = OUT_DIR / "u07d_ridge9_schedule_and_inversion.csv"
    ridge9_max_diff = 0.0
    if ridge9_path.is_file():
        r9_row1 = pd.read_csv(ridge9_path).iloc[0]
        checks = [
            abs(copur_s0_mean - float(r9_row1["copur_p100_s0_raw_pct"])),
            abs(copur_s1_mean - float(r9_row1["copur_p100_s1_raw_pct"])),
            abs(comp_s0_mean - float(r9_row1["comp_p100_s0_raw_pct"])),
            abs(comp_s1_mean - float(r9_row1["comp_p100_s1_raw_pct"])),
            abs(nat_s0_mean - float(r9_row1["p100_5_9y_s0_nat_pct"])),
            abs(nat_s1_mean - float(r9_row1["p100_5_9y_s1_nat_pct"])),
        ]
        ridge9_max_diff = float(max(checks))
        assert ridge9_max_diff < 1e-10, f"Mismatch vs u07d_ridge9 row 1: max_diff={ridge9_max_diff}"
    print(
        f"[u07e] Deliverable 1 complete ({time.time() - t0:.1f}s): "
        f"co-purified 5-9y 2027-32 p100 {copur_s0_mean:.2f}% -> {copur_s1_mean:.2f}%, "
        f"component {comp_s0_mean:.2f}% -> {comp_s1_mean:.2f}% (vs u07d max_diff={ridge9_max_diff:.2e}).",
        flush=True,
    )

    # Deliverable 2: Exact 300-trial N=1000 yearly estimates (component-purified AND co-purified)
    pulse_M = build_lagrangian_annual_pulse_matrices_pure(sim_s0["cal_yr"], kernels_comp, targets, kin="serion_2008")
    payloads = [
        _prepare_osse_payload(
            scenario_key="comp_rank1",
            param_set=PARAM_SET_R1,
            formulation="component_purified_DTaP",
            A_vax=A_COMP,
            day28_gmc=GMC28_COMP,
            A_vax_lit=310.0,
            psi_boost=psi_r1,
            sim_s0=sim_s0,
            sim_s1=sim_s1,
            kernels=kernels_comp,
            targets=targets,
            pulse_M=pulse_M,
            kin_prior=kin_prior,
            n_trials=args.trials,
            seed=args.seed,
        ),
        _prepare_osse_payload(
            scenario_key="copur_rank1",
            param_set=PARAM_SET_R1,
            formulation="copurified_DTaP_Tang2025",
            A_vax=A_COPUR,
            day28_gmc=GMC28_COPUR,
            A_vax_lit=A_COPUR * A_LIT_RATIO,
            psi_boost=psi_r1,
            sim_s0=sim_s0,
            sim_s1=sim_s1,
            kernels=kernels_copur,
            targets=targets,
            pulse_M=pulse_M,
            kin_prior=kin_prior,
            n_trials=args.trials,
            seed=args.seed,
        ),
    ]

    t_y = time.time()
    yearly_parts: Dict[str, pd.DataFrame] = {}
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=min(n_workers, len(payloads))) as ex:
            for sc_key, df_y in ex.map(_run_yearly_n1000_worker, payloads):
                yearly_parts[sc_key] = df_y
    else:
        for pl in payloads:
            sc_key, df_y = _run_yearly_n1000_worker(pl)
            yearly_parts[sc_key] = df_y

    yearly_df = pd.concat([yearly_parts["comp_rank1"], yearly_parts["copur_rank1"]], ignore_index=True)
    _assert_zero_nan_inf(yearly_df, "u07e_rank1_yearly_estimates_N1000.csv")
    yearly_df.to_csv(OUT_DIR / "u07e_rank1_yearly_estimates_N1000.csv", index=False)

    # Verify bit-for-bit consistency of N=1000 full-horizon mean against u07d accuracy CSVs
    u07d_yearly_max_diff = 0.0
    if args.trials == 300 and args.seed == 20261215:
        for form_lbl, acc_fname in [
            ("component_purified_DTaP", "u07d_rank1_component_osse_accuracy.csv"),
            ("copurified_DTaP_Tang2025", "u07d_copurified_osse_accuracy.csv"),
        ]:
            acc_p = OUT_DIR / acc_fname
            if not acc_p.is_file():
                continue
            acc_df = pd.read_csv(acc_p)
            acc_sub = acc_df[
                (acc_df["param_set"] == PARAM_SET_R1)
                & (acc_df["sample_size_N"] == 1000)
                & (acc_df["eval_window"] == "full_horizon_2025_2032")
            ].copy()
            acc_sub["design"] = acc_sub["design"].replace({"D1_ge40_single_cutoff_40_xsec": "D1_single_cutoff_40_xsec"})
            y_sub = yearly_df[yearly_df["booster_formulation"] == form_lbl]
            y_mean = y_sub.groupby(["schedule_arm", "design", "target_stratum"], as_index=False)[
                ["true_inf_rate_100k", "est_mean_100k"]
            ].mean()
            m = y_mean.merge(
                acc_sub[["schedule_arm", "design", "target_stratum", "true_mean_100k", "est_mean_100k"]],
                on=["schedule_arm", "design", "target_stratum"],
                suffixes=("_u07e", "_u07d"),
            )
            assert len(m) == len(acc_sub), f"Design merge mismatch for {acc_fname}: {len(m)} vs {len(acc_sub)}"
            d_max = float(
                max(
                    np.max(np.abs(m["est_mean_100k_u07e"] - m["est_mean_100k_u07d"])),
                    np.max(np.abs(m["true_inf_rate_100k"] - m["true_mean_100k"])),
                )
            )
            u07d_yearly_max_diff = max(u07d_yearly_max_diff, d_max)
        assert u07d_yearly_max_diff < 1e-9, f"Yearly N=1000 mismatch vs u07d: {u07d_yearly_max_diff}"
    print(
        f"[u07e] Deliverable 2 complete ({time.time() - t_y:.1f}s): "
        f"{len(yearly_df)} rows, vs u07d N=1000 accuracy max_diff={u07d_yearly_max_diff:.2e}.",
        flush=True,
    )

    # Deliverable 3: Exact 66-regime PT-IgA x Prior x Ttx operating-boundary sweep at Rank 1 Global MLE
    t_s = time.time()
    print(
        f"[u07e] Running 66-regime IgA x Prior x Ttx operating-boundary sweep "
        f"({args.sweep_trials} trials/cell, seed={args.seed}, Rank 1 Global MLE)...",
        flush=True,
    )
    sweep_df, sweep_summary = run_rank1_iga_prior_sensitivity_sweep(
        wt_s0_comp,
        wt_s1_comp,
        kernels_comp,
        psi_boost=psi_r1,
        A_vax=A_COMP,
        kin="serion_2008",
        n_trials=args.sweep_trials,
        seed=args.seed,
    )
    sweep_df.to_csv(OUT_DIR / "u07e_rank1_iga_prior_sensitivity_sweep.csv", index=False)
    print(f"[u07e] Deliverable 3 complete ({time.time() - t_s:.1f}s): {len(sweep_df)} rows.", flush=True)

    # Deliverable 4: Summary JSON (compatible with Fig 6b and Source_Data.xlsx)
    impact_block = {
        "child_5_9y_cum_infections_S0_millions": round(metrics_r1["inf_5_9y_s0_cum"] / 1e6, 3),
        "child_5_9y_cum_infections_S1_millions": round(metrics_r1["inf_5_9y_s1_cum"] / 1e6, 3),
        "child_5_9y_cum_infections_averted_millions": round(metrics_r1["inf_5_9y_averted"] / 1e6, 3),
        "child_5_9y_infection_reduction_pct": round(metrics_r1["inf_5_9y_red_pct"], 2),
        "child_5_9y_symptomatic_reduction_pct": round(metrics_r1["sym_5_9y_red_pct"], 2),
        "child_5_9y_cum_symptomatic_averted": round(metrics_r1["sym_5_9y_averted"], 0),
        "infant_0_2m_infection_reduction_pct": round(metrics_r1["inf_0_2m_red_pct"], 2),
        "infant_0_2m_cum_hosp_averted": round(metrics_r1["hosp_0_2m_averted"], 0),
        "infant_0_2m_hosp_reduction_pct": round(metrics_r1["hosp_0_2m_red_pct"], 2),
        "infant_lt1y_cum_hosp_averted": round(metrics_r1["hosp_lt1y_averted"], 0),
        "infant_lt1y_hosp_reduction_pct": round(metrics_r1["hosp_lt1y_red_pct"], 2),
        "all_ages_cum_infections_S0_millions": round(metrics_r1["inf_all_s0_cum"] / 1e6, 3),
        "all_ages_cum_infections_S1_millions": round(metrics_r1["inf_all_s1_cum"] / 1e6, 3),
        "all_ages_cum_infections_averted_millions": round(metrics_r1["inf_all_averted"] / 1e6, 3),
        "all_ages_infection_reduction_pct": round(metrics_r1["inf_all_red_pct"], 2),
    }

    elapsed = round(time.time() - t0, 2)
    summary = {
        "module": "u07e_rank1_fig6_export",
        "runtime_sec": elapsed,
        "param_set": PARAM_SET_R1,
        "rank1_parameters": {
            "dr_yr": float(row_r1["dr_yr"]),
            "eta_b": float(row_r1["eta"]),
            "psi_boost": psi_r1,
            "kernel": str(row_r1["kernel"]),
            "beta0": float(row_r1["beta0"]),
            "R0": float(row_r1["R0"]),
            "pre_scale": float(row_r1["pre_scale"]),
            "r20": float(row_r1["r20"]),
            "r21": float(row_r1["r21"]),
            "r23": float(row_r1["r23"]),
            "booster_6y_cov": 0.92,
        },
        "verification": {
            "zero_nans_infs_all_outputs": True,
            "ridge9_row1_inversion_max_abs_diff": ridge9_max_diff,
            "u07d_n1000_yearly_vs_accuracy_max_abs_diff": u07d_yearly_max_diff,
            "copurified_omega_vax_100_yr": round(vax_meta["omega_vax_100_yr_trapz"], 4),
            "component_omega_vax_100_yr": round(vax_meta["omega_vax_100_comp_yr_trapz"], 4),
        },
        "china_2025_schedule_switch_epidemiological_impact_2025_2032": impact_block,
        "mature_2027_2032_5_9y_seropositivity_inversion": {
            "true_inf_5_9y_2027_2032_s0_100k": round(metrics_r1["inf_5_9y_2027_2032_s0_100k"], 2),
            "true_inf_5_9y_2027_2032_s1_100k": round(metrics_r1["inf_5_9y_2027_2032_s1_100k"], 2),
            "true_inf_5_9y_2027_2032_chg_pct": round(metrics_r1["inf_5_9y_2027_2032_chg_pct"], 2),
            "p100_natural_only_s0_pct": round(nat_s0_mean, 2),
            "p100_natural_only_s1_pct": round(nat_s1_mean, 2),
            "p100_copurified_s0_pct": round(copur_s0_mean, 2),
            "p100_copurified_s1_pct": round(copur_s1_mean, 2),
            "p100_copurified_chg_pct": round(metrics_r1["copur_p100_raw_chg_pct"], 2),
            "p100_component_s0_pct": round(comp_s0_mean, 2),
            "p100_component_s1_pct": round(comp_s1_mean, 2),
            "p100_component_chg_pct": round(metrics_r1["comp_p100_raw_chg_pct"], 2),
        },
        "iga_prior_sensitivity_sweep": sweep_summary,
    }
    with (OUT_DIR / "u07e_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[u07e] ALL DELIVERABLES COMPLETE in {elapsed:.1f}s!", flush=True)
    print("\n=== RANK 1 GLOBAL MLE SCHEDULE IMPACT (2025-2032) ===")
    print(json.dumps(impact_block, indent=2))
    print("\n=== RANK 1 GLOBAL MLE IgA x PRIOR SWEEP (D4, N=5000 & N=1000) ===")
    g_d4 = sweep_df[
        (sweep_df["sweep_block"] == "iga_separation_x_prior_misspec")
        & (sweep_df["design"] == "D4_paired_12m_dual_marker")
    ][["sample_size_N", "true_iga_bst0", "prior_misspec_regime", "s1_5_9y_rel_bias_pct", "s1_5_9y_rel_rmse_pct", "s1_5_9y_ci95_cov_pct", "policy_5_9y_sign_reversal_pct"]]
    print(g_d4.to_string(index=False))
    print("\n=== RANK 1 GLOBAL MLE REGISTRY / Ttx SCREENING SWEEP (D4, N=5000 & N=1000) ===")
    t_d4 = sweep_df[
        (sweep_df["sweep_block"] == "ttx_vaccine_screening_sensitivity")
        & (sweep_df["design"] == "D4_paired_12m_dual_marker")
    ][["sample_size_N", "vax_screen_protocol", "ttx_screen_sens", "epi_record_sens", "s1_5_9y_rel_bias_pct", "s1_5_9y_rel_rmse_pct", "s1_5_9y_ci95_cov_pct", "policy_5_9y_sign_reversal_pct"]]
    print(t_d4.to_string(index=False))


if __name__ == "__main__":
    main()
