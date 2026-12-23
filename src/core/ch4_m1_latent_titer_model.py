#!/usr/bin/env python3
"""
Chapter 4 Module 1 (Methodological Revision Wave 1A):
Joint Multi-Cutoff Interval-Censored Latent Log-Titer &
ECDC-Anchored Bimodal Immunological Mixture Hierarchical Model.

Key Methodological Revisions Addressing External Review Items 5–10 & Fig. 4-11/4-12:
  1. Joint Study-Shared Dispersion Censored Likelihood & Stage-1 GOF Audit (Item 6):
     - Retains penalized exact multinomial interval-censored log-likelihood + exact Hessian.
     - Exports complete study-level & stratum-bin-level Stage-1 goodness-of-fit deviance
       and observed-vs-predicted residuals (`ch4_m1_stage1_gof.csv`).
     - Preserves direct observed `<5 IU/mL` proportions (`obs_lt5_pct`, `has_direct_obs_lt5`),
       lowest directly measured cutoff, `deff`, and effective sample size `eff_n = N / deff`
       in `ch4_m1_chinese_lifespan_strata.csv` for Figure 4-11.
  2. Full-Sample Jiangsu 6-City Recovery & Strict Separation of Mixture Weight vs P(C >= 80) (Item 7):
     - Fixes the `sinomed:2026293908` (JS6_2024) row-selection bug by filtering to the unified
       full-sample definition (`vaccine_rule == '未报告近期接种排除'`), restoring all 10 age
       strata with `<5`, `≥20`, and `≥80 IU/mL` observations; runs parallel vaccine-excluded
       sensitivity (`近期感染定义要求1年内无百日咳疫苗接种史`) and exact-count-only sensitivity
       excluding summary-rate equal-denominator cohorts (`JS6_2024`, `BJ8_2025`).
     - Audits `BJ8_2025` single-cutoff `<5` anchored extrapolation vs published overall GMC (9.24 IU/mL).
     - Strictly separates `omega_boost_pct` (high-titer mixture component weight, uniformly filtered
       at `age_mid >= 5.0`), true two-component population tail probability `p_ge80_mix_pct`
       = (1 - omega)*P_wane(C>=80) + omega*P_boost(C>=80), unimodal `pred_ge80_pct`, and direct
       observed `obs_ge80_pct` across UN WPP 2024 >=5y age-standardized benchmarks and study-level
       heterogeneity ranges (`ch4_m1_high_titer_ge80_comparison.csv`).
  3. Full Leave-One-Study-Out (LOO) Sensitivity with Free tau_ab Re-Optimization & Serial Surveys (Item 6):
     - Executes complete 11-study LOO + exact-9 + exact-8 (drop ZJ2020) + JS6 vaccine-excluded
       sensitivity, ALWAYS freely re-optimizing `tau_ab` over [1.0, 6.0] (never holding full-sample
       `tau_ab` fixed), documenting `ZJ2020` leverage (`ch4_m1_loo_sensitivity.csv`).
     - Reads `ch1_denovo_serial.csv` directly to export same-site, same-assay, comparable-frame
       serial survey contrasts (`ch4_m1_serial_surveys_summary.csv`) highlighting regional
       directional divergence (Shandong >=3y vs Jiangsu >=15y vs Beijing Haidian 20–39y).
  4. Accurate Decay Naming, Hangzhou Interval Reference, Curve Comparison & True CRVE Bands (Item 5):
     - Renames `tau_ab * ln(2)` to `log_titer_vax_component_halving_yr` (cross-sectional age-curve
       vaccine log-titer component halving time) and reports the corresponding GMT multiplier drop,
       explicitly distinguished from individual antibody concentration half-life.
     - Reports exact Hangzhou post-dose interval 4-group slope & 95% CIs (`n = 870`; longest two
       groups `n = 24`) and reframes S3 1–14y Pearson r strictly as two-model curve shape comparison.
     - Computes Figure 4-11 95% confidence bands in `ch4_m1_lifespan_predicted_curves.csv` using
       true cluster-robust covariance `cov_crve` with `t_{0.975, df_crve}` (while retaining
       conventional model-based bands in `*_model` columns for direct comparison).
  5. Cross-National Deduplication (20 Countries, 30 Batches, n = 21,780), Uniform Cutoff Spans,
     Shaanxi Sensitivity Framing & Clean PT-IgG Age-Stratum Regression (Items 8, 9, 10):
     - Merges duplicate Beijing 2019 20–39y hospital adults (`n = 735`, PMC8779665 `<5: 485/735`,
       `>=40: 15/735` + PMID:35746480/PMC9227865 `>=40: 15/735`, `>=100: 1/735`) into one 3-cutoff
       (`5/40/100 IU/mL`) sampling batch; eliminates duplicate `CN_SY2018_AD` and removes non-existent
       Australia from country metadata (`ch4_m1_multicutoff_30cohorts.csv`, removing stale 31-cohort CSV).
     - Computes BOTH `100->50 IU/mL` and `100->40 IU/mL` (plus `100->20`) inflation factors in parallel
       for EU18 and China11, distinguishing individual-cohort medians (IQR) vs pooled-curve ratios,
       direct observed vs model-interpolated endpoints, and `>` vs `>=` operators.
     - Labels Shaanxi nominal observation (`53/4307 = 1.23%`) vs historical Serion 2008 reference
       stress scenario (`3.93%`) explicitly as a sensitivity contrast rather than confirmed bias removal.
     - Restricts `ch4_user_serology_observations.csv` cutoff regression strictly to explicit PT-IgG
       age-stratified rows (`486` rows, `41` studies; plus within-study centered slope across `22`
       multi-cutoff studies), retiring the confounded 739-row "23.9% single-factor variance" claim
       in favor of Module 4C's 60-study three-level Shapley decomposition.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".bp_serology_root").is_file())
TABLES = ROOT / "data/tables"
S3_DIR = ROOT / "data/demography_contact"
OUT_DIR = ROOT / "results/fusion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REG_LAMBDA_MU = 1e-3
REG_LAMBDA_ETA = 0.10
REG_ETA0 = math.log(1.30)
Z_975 = float(stats.norm.ppf(0.975))
TAU_AB_BOUNDS = (1.0, 6.0)


# ---------------------------------------------------------------------------
# 1. Joint Study-Shared Dispersion & Single-Cohort Censored Probit-Log-Titer
# ---------------------------------------------------------------------------
def fit_joint_study_censored_lognormal(
    strata_counts: List[List[float]],
    strata_cutoffs: List[List[float]],
    assay_delta: float = 0.0,
) -> Dict[str, object]:
    """
    Jointly estimate mu_1..mu_G and shared log-dispersion eta = ln(sigma_s) across G age strata
    of study s via penalized exact multinomial interval-censored log-likelihood + exact Hessian.
    When G == 1, reduces cleanly to single-cohort multi-cutoff estimation.
    """
    G = len(strata_counts)
    assert len(strata_cutoffs) == G and G >= 1
    n_arrays = [np.asarray(c, dtype=np.float64) for c in strata_counts]
    log_c_arrays = [np.log(np.asarray(cut, dtype=np.float64)) - assay_delta for cut in strata_cutoffs]
    totals = [float(np.sum(arr)) for arr in n_arrays]

    def neg_obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        mus = params[:G]
        eta = float(np.clip(params[G], -2.0, 2.0))
        sigma = math.exp(eta)

        ll = 0.0
        grad = np.zeros(G + 1, dtype=np.float64)
        for g in range(G):
            mu_g = float(mus[g])
            lc = log_c_arrays[g]
            nv = n_arrays[g]
            z = (lc - mu_g) / sigma
            cdf = stats.norm.cdf(z)
            pdf = stats.norm.pdf(z)

            cdf_ext = np.concatenate(([0.0], cdf, [1.0]))
            pdf_ext = np.concatenate(([0.0], pdf, [0.0]))
            zpdf_ext = np.concatenate(([0.0], z * pdf, [0.0]))

            pi = np.maximum(cdf_ext[1:] - cdf_ext[:-1], 1e-15)
            dpi_dmu = -(pdf_ext[1:] - pdf_ext[:-1]) / sigma
            dpi_deta = -(zpdf_ext[1:] - zpdf_ext[:-1])

            ll += float(np.sum(nv * np.log(pi)))
            w = nv / pi
            grad[g] = float(np.sum(w * dpi_dmu)) - REG_LAMBDA_MU * mu_g
            grad[G] += float(np.sum(w * dpi_deta))

        pen = 0.5 * REG_LAMBDA_MU * float(np.sum(mus ** 2)) + 0.5 * REG_LAMBDA_ETA * ((params[G] - REG_ETA0) ** 2)
        grad[G] -= REG_LAMBDA_ETA * (params[G] - REG_ETA0)
        return -(ll - pen), -grad

    # Initialize from pooled empirical probit slope
    all_z, all_lc = [], []
    for g in range(G):
        N_g = totals[g]
        cp = np.cumsum(n_arrays[g][:-1]) / N_g
        cp_c = np.clip(cp, 0.5 / (N_g + 1.0), 1.0 - 0.5 / (N_g + 1.0))
        all_z.extend(stats.norm.ppf(cp_c).tolist())
        all_lc.extend(log_c_arrays[g].tolist())
    sigma_init = 1.30
    if len(all_z) >= 2 and np.std(all_z) > 1e-3:
        slp, _ = np.polyfit(np.asarray(all_z), np.asarray(all_lc), 1)
        sigma_init = float(np.clip(slp, 0.65, 2.20))

    mu_inits = []
    for g in range(G):
        N_g = totals[g]
        cp = np.clip(np.cumsum(n_arrays[g][:-1]) / N_g, 0.5 / (N_g + 1.0), 1.0 - 0.5 / (N_g + 1.0))
        z_g = stats.norm.ppf(cp)
        mu_inits.append(float(np.clip(np.mean(log_c_arrays[g] - sigma_init * z_g), -2.5, 5.0)))

    x0 = np.array(mu_inits + [math.log(sigma_init)], dtype=np.float64)
    res = optimize.minimize(
        neg_obj_and_grad, x0=x0, jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 800}
    )
    opt_p = res.x
    mus_hat = opt_p[:G]
    eta_hat = float(opt_p[G])
    sigma_hat = math.exp(eta_hat)

    # Central-difference exact Hessian of objective
    eps = 1e-6
    dim = G + 1
    H = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim):
        step = np.zeros(dim, dtype=np.float64)
        step[j] = eps
        _, gp = neg_obj_and_grad(opt_p + step)
        _, gm = neg_obj_and_grad(opt_p - step)
        H[:, j] = (gp - gm) / (2.0 * eps)
    H = 0.5 * (H + H.T)
    cov = np.linalg.inv(H)
    se_mus = np.sqrt(np.maximum(np.diag(cov)[:G], 1e-12))
    se_sigma = sigma_hat * float(math.sqrt(max(cov[G, G], 1e-12)))

    # Per-stratum and total G^2 deviance + expected counts across strata
    g2_total = 0.0
    total_bins = 0
    g2_strata: List[float] = []
    exp_counts_list: List[np.ndarray] = []
    pred_probs_list: List[np.ndarray] = []
    for g in range(G):
        z_f = (log_c_arrays[g] - mus_hat[g]) / sigma_hat
        cdf_f = np.concatenate(([0.0], stats.norm.cdf(z_f), [1.0]))
        pi_f = np.maximum(cdf_f[1:] - cdf_f[:-1], 1e-15)
        exp_c = totals[g] * pi_f
        nv = n_arrays[g]
        pos = nv > 0
        g2_g = float(2.0 * np.sum(nv[pos] * np.log(nv[pos] / exp_c[pos])))
        g2_total += g2_g
        g2_strata.append(g2_g)
        exp_counts_list.append(exp_c)
        pred_probs_list.append(pi_f)
        total_bins += len(nv)
    df_gof = max(0, total_bins - G - (G + 1))

    return {
        "mus_hat": mus_hat,
        "se_mus": se_mus,
        "sigma_hat": sigma_hat,
        "se_sigma": se_sigma,
        "g2_deviance": g2_total,
        "g2_strata": g2_strata,
        "exp_counts": exp_counts_list,
        "pred_probs": pred_probs_list,
        "df_gof": df_gof,
        "p_gof": float(1.0 - stats.chi2.cdf(g2_total, df=df_gof)) if df_gof > 0 else np.nan,
    }


# ---------------------------------------------------------------------------
# 2. ECDC-Anchored Two-Component Immunological Mixture Model
# ---------------------------------------------------------------------------
def calibrate_ecdc_boosted_component() -> Tuple[float, float]:
    """
    Derive boosted recent-infection log-titer component N(mu_boost, sigma_boost^2)
    directly from registered ECDC Model-4 14-365d post-infection antibody trajectory
    (ch4_ecdc_model4_response_categories.csv, time-weighted across [14, 365.25] days).
    """
    ecdc = pd.read_csv(TABLES / "ch4_ecdc_model4_response_categories.csv")
    sub = ecdc[
        (ecdc["days_since_source_model_origin"] >= 14.0)
        & (ecdc["days_since_source_model_origin"] <= 365.25)
    ].copy()
    t = sub["days_since_source_model_origin"].to_numpy(dtype=np.float64)
    dt = np.zeros_like(t)
    dt[0] = 0.5 * (t[1] - t[0])
    dt[-1] = 0.5 * (t[-1] - t[-2])
    dt[1:-1] = 0.5 * (t[2:] - t[:-2])
    w = dt / np.sum(dt)

    p_le40 = float(np.sum(w * sub["p_le40"].to_numpy()))
    p_40_80 = float(np.sum(w * sub["p_gt40_le80"].to_numpy()))
    p_80_100 = float(np.sum(w * sub["p_gt80_le100"].to_numpy()))
    p_gt100 = float(np.sum(w * sub["p_gt100"].to_numpy()))

    fit_b = fit_joint_study_censored_lognormal(
        [[1000.0 * p_le40, 1000.0 * p_40_80, 1000.0 * p_80_100, 1000.0 * p_gt100]],
        [[40.0, 80.0, 100.0]],
    )
    return float(fit_b["mus_hat"][0]), float(fit_b["sigma_hat"])


def fit_bimodal_mixture_stratum(
    counts: List[float],
    cutoffs_iu: List[float],
    sigma_base: float,
    mu_boost: float,
    sigma_boost: float,
) -> Dict[str, float]:
    """
    Fit two-component latent mixture on multi-cutoff counts (>=3 bins):
      f(y) = (1 - omega) * N(y | mu_wane, sigma_base^2) + omega * N(y | mu_boost, sigma_boost^2)
    Returns BOTH:
      - omega_boost_pct: mixing weight of the ECDC-anchored boosted component (NOT P(C >= 80))
      - p_ge80_mix_pct:  true population probability P_mix(C >= 80) = (1 - omega)*P_wane(C>=80) + omega*P_boost(C>=80)
      - p_ge100_mix_pct: true population probability P_mix(C >= 100)
    """
    nv = np.asarray(counts, dtype=np.float64)
    lc = np.log(np.asarray(cutoffs_iu, dtype=np.float64))
    eta_w0 = math.log(0.04 / 0.96)

    cdf_b = np.concatenate(([0.0], stats.norm.cdf((lc - mu_boost) / sigma_boost), [1.0]))
    pi_boost = np.maximum(cdf_b[1:] - cdf_b[:-1], 1e-15)

    def neg_ll(params: np.ndarray) -> float:
        mu_w, eta_w = float(params[0]), float(np.clip(params[1], -8.0, 4.0))
        omega = 1.0 / (1.0 + math.exp(-eta_w))
        z_w = (lc - mu_w) / sigma_base
        cdf_w = np.concatenate(([0.0], stats.norm.cdf(z_w), [1.0]))
        pi_w = np.maximum(cdf_w[1:] - cdf_w[:-1], 1e-15)
        pi_mix = np.maximum((1.0 - omega) * pi_w + omega * pi_boost, 1e-15)
        ll = float(np.sum(nv * np.log(pi_mix)))
        pen = 0.5 * 1e-3 * (mu_w ** 2) + 0.5 * (1.0 / (2.5 ** 2)) * ((eta_w - eta_w0) ** 2)
        return -(ll - pen)

    res = optimize.minimize(
        neg_ll, x0=np.array([1.2, eta_w0], dtype=np.float64), method="BFGS", options={"gtol": 1e-9}
    )
    mu_w_hat, eta_w_hat = float(res.x[0]), float(res.x[1])
    omega_hat = 1.0 / (1.0 + math.exp(-eta_w_hat))

    p80_w = 1.0 - float(stats.norm.cdf((math.log(80.0) - mu_w_hat) / sigma_base))
    p80_b = 1.0 - float(stats.norm.cdf((math.log(80.0) - mu_boost) / sigma_boost))
    p100_w = 1.0 - float(stats.norm.cdf((math.log(100.0) - mu_w_hat) / sigma_base))
    p100_b = 1.0 - float(stats.norm.cdf((math.log(100.0) - mu_boost) / sigma_boost))

    return {
        "mu_wane_hat": mu_w_hat,
        "omega_boost_pct": omega_hat * 100.0,
        "p_ge80_mix_pct": ((1.0 - omega_hat) * p80_w + omega_hat * p80_b) * 100.0,
        "p_ge100_mix_pct": ((1.0 - omega_hat) * p100_w + omega_hat * p100_b) * 100.0,
    }


def _format_bin_labels(cutoffs: List[float]) -> List[Tuple[str, float, float]]:
    bins: List[Tuple[str, float, float]] = []
    bins.append((f"<{int(cutoffs[0])}", 0.0, float(cutoffs[0])))
    for k in range(len(cutoffs) - 1):
        bins.append((f"{int(cutoffs[k])}-{int(cutoffs[k+1])}", float(cutoffs[k]), float(cutoffs[k + 1])))
    bins.append((f">={int(cutoffs[-1])}", float(cutoffs[-1]), float("inf")))
    return bins


# ---------------------------------------------------------------------------
# 3. Build All Chinese Lifespan Strata with Joint Study-Shared Dispersion & Stage-1 GOF
# ---------------------------------------------------------------------------
def build_chinese_lifespan_strata(
    mu_boost: float,
    sigma_boost: float,
    js6_rule: str = "full_sample",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, object]]]:
    """
    Build the 11-study (75-stratum) Chinese lifespan table and full Stage-1 GOF table.
    js6_rule:
      - 'full_sample': unified `vaccine_rule == '未报告近期接种排除'` across all 10 age strata
                       (restores all 10 `>=80 IU/mL` observations matching `<5` and `>=20`).
      - 'vax_excluded_ge3y': sensitivity replacing `3-4岁`..`≥40岁` `>=80 IU/mL` with the
                             1-year vaccine-excluded recent-infection definition.
    """
    assert js6_rule in ("full_sample", "vax_excluded_ge3y")
    study_specs = []

    # 1. Zhejiang 11 cities 2020 (10 strata, 5 bins: <5, 5-20, 20-80, 80-100, >=100)
    zj_mid = {
        "<1": 0.5, "1–2": 1.8, "3–4": 3.8, "5–6": 5.8, "7–9": 8.2,
        "10–14": 12.2, "15–19": 17.2, "20–29": 24.8, "30–39": 34.8, "40–59": 49.5,
    }
    zj = pd.read_csv(TABLES / "ch4_zhejiang_serology_2020.csv")
    zj = zj[zj["age_group_raw"] != "Total"]
    zj_counts, zj_cuts, zj_meta = [], [], []
    for _, r in zj.iterrows():
        ag = str(r["age_group_raw"])
        n = int(r["tested"])
        lt5, ge20, ge80, ge100 = (
            int(r["anti_pt_lt5_n"]), int(r["anti_pt_ge20_n"]),
            int(r["anti_pt_ge80_n"]), int(r["anti_pt_ge100_n"]),
        )
        bins = [lt5, n - lt5 - ge20, ge20 - ge80, ge80 - ge100, ge100]
        assert sum(bins) == n and all(x >= 0 for x in bins), (ag, bins, n)
        zj_counts.append(bins)
        zj_cuts.append([5.0, 20.0, 80.0, 100.0])
        zj_meta.append((ag, zj_mid[ag], n, lt5 / n * 100.0, 5.0, lt5 / n * 100.0, ge80 / n * 100.0, ge100 / n * 100.0))
    study_specs.append((
        "ZJ2020", "浙江11市（2020）", 2020.5, "PHSM_2020_2022", "exact_multicutoff",
        "Commercial_IU_ELISA", 1.0, "<5;>=20;>=80;>=100", zj_counts, zj_cuts, zj_meta,
    ))

    # 2. Huzhou 2023.09-10 (9 strata, 4 bins: <5, 5-40, 40-100, >=100)
    hz_mid = {
        "0-3M": 0.15, "4-23M": 1.15, "3-4Y": 3.8, "5-9Y": 7.2, "10-19Y": 14.5,
        "20-29Y": 24.8, "30-39Y": 34.8, "40-49Y": 44.8, "≥50Y": 56.0,
    }
    hz = pd.read_csv(TABLES / "ch4_huzhou_serology_2024.csv")
    hz = hz[hz["age_group"] != "Total"]
    hz_counts, hz_cuts, hz_meta = [], [], []
    for _, r in hz.iterrows():
        ag = str(r["age_group"])
        n = int(r["sample_n"])
        lt5, ge40, ge100 = int(r["anti_pt_lt5_n"]), int(r["anti_pt_ge40_n"]), int(r["anti_pt_ge100_n"])
        bins = [lt5, n - lt5 - ge40, ge40 - ge100, ge100]
        assert sum(bins) == n and all(x >= 0 for x in bins), (ag, bins, n)
        hz_counts.append(bins)
        hz_cuts.append([5.0, 40.0, 100.0])
        hz_meta.append((ag, hz_mid[ag], n, lt5 / n * 100.0, 5.0, lt5 / n * 100.0, np.nan, ge100 / n * 100.0))
    study_specs.append((
        "HZ2023", "浙江湖州（2023）", 2023.75, "Resurgence_2023_2025", "exact_multicutoff",
        "EUROIMMUN_IU_ELISA", 1.0, "<5;>=40;>=100", hz_counts, hz_cuts, hz_meta,
    ))

    # 3. Shaanxi 2017 adults (4 strata, 3 bins: <40, 40-100, >=100)
    sx_mid = {"18–29": 23.8, "30–39": 34.8, "40–49": 44.8, "50–59": 54.8}
    sx = pd.read_csv(TABLES / "ch4_shaanxi_serology_2017.csv")
    sx = sx[sx["age_group_raw"] != "Total"]
    sx_counts, sx_cuts, sx_meta = [], [], []
    for _, r in sx.iterrows():
        ag = str(r["age_group_raw"])
        n = int(r["tested"])
        b1, b2, b3 = int(r["anti_pt_lt40_n"]), int(r["anti_pt_40_100_n"]), int(r["anti_pt_ge100_n"])
        assert b1 + b2 + b3 == n
        sx_counts.append([b1, b2, b3])
        sx_cuts.append([40.0, 100.0])
        sx_meta.append((ag, sx_mid[ag], n, np.nan, 40.0, b1 / n * 100.0, np.nan, b3 / n * 100.0))
    study_specs.append((
        "SX2017", "陕西30点（2017）", 2017.85, "PreCOVID_2010_2019", "exact_multicutoff",
        "Serion_IU_ELISA", 1.0, "<40;>=40;>=100", sx_counts, sx_cuts, sx_meta,
    ))

    # 4. Chongqing 2015 (6 strata, 3 bins: <40, 40-100, >100)
    cq_mid = {"1–2": 1.8, "3–4": 3.8, "5–6": 5.8, "7–14": 10.5, "15–19": 17.2, "≥20": 36.0}
    cq = pd.read_csv(TABLES / "ch4_chongqing_serology_2015_fulltext.csv")
    cq_counts, cq_cuts, cq_meta = [], [], []
    for ag, g in cq.groupby("age_group_raw", sort=False):
        n = int(g["tested"].iloc[0])
        b1 = int(g.loc[g["antibody_category"] == "negative", "positive"].iloc[0])
        b2 = int(g.loc[g["antibody_category"] == "intermediate", "positive"].iloc[0])
        b3 = int(g.loc[g["antibody_category"] == "recent_infection", "positive"].iloc[0])
        assert b1 + b2 + b3 == n
        cq_counts.append([b1, b2, b3])
        cq_cuts.append([40.0, 100.0])
        cq_meta.append((str(ag), cq_mid[str(ag)], n, np.nan, 40.0, b1 / n * 100.0, np.nan, b3 / n * 100.0))
    study_specs.append((
        "CQ2015", "重庆6区县（2015）", 2015.5, "PreCOVID_2010_2019", "exact_multicutoff",
        "Serion_IU_ELISA", 1.0, "<40;40-100;>100", cq_counts, cq_cuts, cq_meta,
    ))

    # 5. Gaobeidian 2012-2013 (3 strata, 3 bins: <40, [40,100], >100)
    gbd_mid = {"3–6": 4.8, "7–11": 9.2, "12–18": 15.0}
    gbd = pd.read_csv(TABLES / "ch4_gaobeidian_serology_2012_2013_ordered_categories.csv")
    gbd_counts, gbd_cuts, gbd_meta = [], [], []
    for ag, g in gbd.groupby("age_group_raw", sort=False):
        g_s = g.sort_values("category_order")
        bins = g_s["category_count"].astype(int).tolist()
        n = int(g_s["tested"].iloc[0])
        assert sum(bins) == n
        gbd_counts.append(bins)
        gbd_cuts.append([40.0, 100.0])
        gbd_meta.append((str(ag), gbd_mid[str(ag)], n, np.nan, 40.0, bins[0] / n * 100.0, np.nan, bins[2] / n * 100.0))
    study_specs.append((
        "GBD2013", "河北高碑店（2012—2013）", 2013.1, "PreCOVID_2010_2019", "exact_multicutoff",
        "Serion_IU_ELISA", 1.0, "<40;[40,100];>100", gbd_counts, gbd_cuts, gbd_meta,
    ))

    # 6. Zhengzhou 2011 (9 strata, 3 bins: 0-30, 30-80, >=80)
    zz_mid = {
        "<2": 1.0, "2–3": 2.8, "4–6": 5.2, "7–10": 8.5, "11–20": 15.5,
        "21–30": 25.5, "31–40": 35.5, "41–60": 50.0, "≥61": 68.0,
    }
    zz = pd.read_csv(TABLES / "ch4_zhengzhou_serology_2011.csv")
    zz_counts, zz_cuts, zz_meta = [], [], []
    for ag, g in zz.groupby("age_group_raw", sort=False):
        n = int(g["tested"].iloc[0])
        b1 = int(g.loc[g["antibody_category"] == "0_to_30", "positive"].iloc[0])
        b2 = int(g.loc[g["antibody_category"] == "30_to_80", "positive"].iloc[0])
        b3 = int(g.loc[g["antibody_category"] == "ge80", "positive"].iloc[0])
        assert b1 + b2 + b3 == n
        zz_counts.append([b1, b2, b3])
        zz_cuts.append([30.0, 80.0])
        zz_meta.append((str(ag), zz_mid[str(ag)], n, np.nan, 30.0, b1 / n * 100.0, b3 / n * 100.0, np.nan))
    study_specs.append((
        "ZZ2011", "河南郑州（2011）", 2011.5, "PreCOVID_2010_2019", "exact_multicutoff",
        "Serion_IU_ELISA", 1.0, "0-30;30-80;>=80", zz_counts, zz_cuts, zz_meta,
    ))

    # 7. Guangdong 2010 (9 strata, exact 3 bins: <30, [30,100), >=100)
    gd = pd.read_csv(TABLES / "ch4_guangdong_serology_2010.csv")
    gd = gd[gd["age_group"] != "Total"]
    gd_counts, gd_cuts, gd_meta = [], [], []
    for ag, g in gd.groupby("age_group", sort=False):
        n = int(g["sample_n"].iloc[0])
        avg_age = float(g["average_age_years"].iloc[0])
        b1 = int(g.loc[g["published_band_label"] == "<30 IU/mL", "numerator"].iloc[0])
        ge30 = int(g.loc[g["published_band_label"] == "published >=30 IU/mL column", "numerator"].iloc[0])
        b3 = int(g.loc[g["published_band_label"] == ">=100 IU/mL", "numerator"].iloc[0])
        b2 = ge30 - b3
        assert b1 + b2 + b3 == n and b2 >= 0, (ag, b1, b2, b3, n)
        gd_counts.append([b1, b2, b3])
        gd_cuts.append([30.0, 100.0])
        gd_meta.append((str(ag), avg_age, n, np.nan, 30.0, b1 / n * 100.0, np.nan, b3 / n * 100.0))
    study_specs.append((
        "GD2010", "广东全省（2010）", 2010.7, "PreCOVID_2010_2019", "exact_multicutoff",
        "Commercial_IU_ELISA", 1.0, "<30;>=30;>=100", gd_counts, gd_cuts, gd_meta,
    ))

    # 8. Jiangsu adult 2018-2021 (4 strata, 3 bins: <40, 40-100, >=100)
    jsa_mid = {"15-19": 17.2, "20-29": 24.8, "30-39": 34.8, "40+": 50.0}
    jsa = pd.read_csv(TABLES / "ch4_jiangsu_adult_serology_2018_2021.csv")
    jsa_counts, jsa_cuts, jsa_meta = [], [], []
    for _, r in jsa.iterrows():
        ag = str(r["age_group"])
        n = int(r["sample_n"])
        ge40, ge100 = int(r["anti_pt_ge40_n"]), int(r["anti_pt_ge100_n"])
        bins = [n - ge40, ge40 - ge100, ge100]
        assert sum(bins) == n and all(x >= 0 for x in bins)
        jsa_counts.append(bins)
        jsa_cuts.append([40.0, 100.0])
        jsa_meta.append((ag, jsa_mid[ag], n, np.nan, 40.0, (n - ge40) / n * 100.0, np.nan, ge100 / n * 100.0))
    study_specs.append((
        "JSA2020", "江苏两市成人（2018—2021）", 2020.0, "PHSM_2020_2022", "exact_multicutoff",
        "Commercial_IU_ELISA", 1.0, "<40;>=40;>=100", jsa_counts, jsa_cuts, jsa_meta,
    ))

    # 9. Shanghai third-trimester pregnant 2024 (n=556, 4 bins: <5, 5-40, 40-100, >100)
    study_specs.append((
        "SHP2024", "上海孕晚期（2024）", 2024.6, "Resurgence_2023_2025", "exact_multicutoff",
        "Commercial_IU_ELISA", 1.0, "<5;>40;>100",
        [[139, 388, 26, 3]], [[5.0, 40.0, 100.0]],
        [("孕晚期育龄", 30.5, 556, 139 / 556 * 100.0, 5.0, 139 / 556 * 100.0, np.nan, 3 / 556 * 100.0)],
    ))

    # 10. Jiangsu 6 cities 2023-2024 summary-rate multi-cutoff (n=2,698 total, 10 strata, DEFF=1.5)
    # FIX (Item 7): Explicitly filter by `vaccine_rule == '未报告近期接种排除'` to match the common
    # full-sample denominator of `<5` and `>=20`, restoring all 10 `>=80 IU/mL` strata (previously 7
    # strata were skipped because two `>=80` definitions matched simultaneously!).
    denovo = pd.read_csv(TABLES / "ch1_denovo_china.csv")
    js6_all_rows = denovo[denovo["record_id"] == "sinomed:2026293908"].copy()
    js6_full = js6_all_rows[js6_all_rows["vaccine_rule"] == "未报告近期接种排除"].copy()
    js6_vax = js6_all_rows[js6_all_rows["vaccine_rule"] == "近期感染定义要求1年内无百日咳疫苗接种史"].copy()

    js6_mid = {
        "<1岁": 0.5, "1–2岁": 1.8, "3–4岁": 3.8, "5–6岁": 5.8, "7–9岁": 8.2,
        "10–14岁": 12.2, "15–19岁": 17.2, "20–29岁": 24.8, "30–39岁": 34.8, "≥40岁": 49.0,
    }
    n_eq_js6 = 2698.0 / 10.0  # equal-split nominal denominator across 10 strata; DEFF=1.5 reflects unknown stratum n
    js6_counts, js6_cuts, js6_meta = [], [], []
    for ag, amid in js6_mid.items():
        p_lt5 = float(js6_full.loc[(js6_full["age_group"] == ag) & (js6_full["threshold"] == "<5 IU/mL"), "estimate"].iloc[0]) / 100.0
        p_ge20 = float(js6_full.loc[(js6_full["age_group"] == ag) & (js6_full["threshold"] == "≥20 IU/mL"), "estimate"].iloc[0]) / 100.0
        if js6_rule == "full_sample":
            sub80 = js6_full.loc[(js6_full["age_group"] == ag) & (js6_full["threshold"] == "≥80 IU/mL"), "estimate"]
            assert len(sub80) == 1, f"Expected unique full-sample >=80 row for JS6 {ag}, got {len(sub80)}"
            p_ge80 = float(sub80.iloc[0]) / 100.0
        else:
            if ag in ("<1岁", "1–2岁"):
                # <3y not reported under 1y-vaccine-excluded rule; retain full-sample >=80 for infant/toddler fit
                p_ge80 = float(js6_full.loc[(js6_full["age_group"] == ag) & (js6_full["threshold"] == "≥80 IU/mL"), "estimate"].iloc[0]) / 100.0
            elif ag == "≥40岁":
                # Vaccine-excluded splits ≥40岁 into 40–49岁 (1.57%) and ≥50岁 (1.95%); equal-mean = 1.76%
                p40_49 = float(js6_vax.loc[(js6_vax["age_group"] == "40–49岁") & (js6_vax["threshold"] == "≥80 IU/mL"), "estimate"].iloc[0]) / 100.0
                p50p = float(js6_vax.loc[(js6_vax["age_group"] == "≥50岁") & (js6_vax["threshold"] == "≥80 IU/mL"), "estimate"].iloc[0]) / 100.0
                p_ge80 = 0.5 * (p40_49 + p50p)
            else:
                sub80_v = js6_vax.loc[(js6_vax["age_group"] == ag) & (js6_vax["threshold"] == "≥80 IU/mL"), "estimate"]
                assert len(sub80_v) == 1, f"Expected unique vax-excluded >=80 row for JS6 {ag}"
                p_ge80 = float(sub80_v.iloc[0]) / 100.0

        assert p_ge80 < p_ge20 and (p_lt5 + p_ge20) < 1.0, (ag, p_lt5, p_ge20, p_ge80)
        js6_counts.append([
            n_eq_js6 * p_lt5,
            n_eq_js6 * (1.0 - p_lt5 - p_ge20),
            n_eq_js6 * (p_ge20 - p_ge80),
            n_eq_js6 * p_ge80,
        ])
        js6_cuts.append([5.0, 20.0, 80.0])
        js6_meta.append((ag, amid, n_eq_js6, p_lt5 * 100.0, 5.0, p_lt5 * 100.0, p_ge80 * 100.0, np.nan))
    study_specs.append((
        "JS6_2024", "江苏6市（2023—2024*）", 2024.0, "Resurgence_2023_2025", "summary_multicutoff_rate",
        "Commercial_IU_ELISA", 1.5, "<5;>=20;>=80", js6_counts, js6_cuts, js6_meta,
    ))

    # 11. Beijing 8 districts 2024-2025 summary-rate anchored by overall 4-bin dispersion (n=1,884 total, DEFF=1.5)
    bj8 = denovo[denovo["record_id"] == "sinomed:2026214959"]
    bj8_overall_counts = [1884.0 * 0.3206, 1884.0 * 0.5626, 1884.0 * 0.0982, 1884.0 * 0.0186]
    fit_bj_all = fit_joint_study_censored_lognormal([bj8_overall_counts], [[5.0, 40.0, 100.0]])
    sig_bj = float(fit_bj_all["sigma_hat"])
    bj8_mid = {
        "0岁": 0.5, "1–4岁": 2.8, "5–9岁": 7.2, "10–14岁": 12.2, "15–19岁": 17.2,
        "20–24岁": 22.5, "25–29岁": 27.5, "30–34岁": 32.5, "35–39岁": 37.5, "≥40岁": 49.0,
    }
    n_eq_bj8 = 1884.0 / 10.0

    rows: List[Dict[str, object]] = []
    gof_rows: List[Dict[str, object]] = []
    stage1_gof_summary: Dict[str, Dict[str, object]] = {}

    for sid, scn, ymid, phase, grade, assay, deff, op_str, c_list, cut_list, m_list in study_specs:
        jfit = fit_joint_study_censored_lognormal(c_list, cut_list)
        sig_s = float(jfit["sigma_hat"])
        g2_s = float(jfit["g2_deviance"])
        df_s = int(jfit["df_gof"])
        p_s = float(jfit["p_gof"]) if not math.isnan(float(jfit["p_gof"])) else np.nan
        max_abs_resid = 0.0

        for g_idx, (ag_lbl, amid, n_val, obs5, low_cut_iu, obs_lt_low, obs80, obs100) in enumerate(m_list):
            mu_g = float(jfit["mus_hat"][g_idx])
            se_g = float(jfit["se_mus"][g_idx]) * math.sqrt(deff)
            eff_n = float(n_val) / float(deff)
            mix_res = fit_bimodal_mixture_stratum(
                c_list[g_idx], cut_list[g_idx], min(sig_s, 1.15), mu_boost, sigma_boost
            )
            pred_lt5 = float(stats.norm.cdf((math.log(5.0) - mu_g) / sig_s) * 100.0)
            pred_ge20 = float((1.0 - stats.norm.cdf((math.log(20.0) - mu_g) / sig_s)) * 100.0)
            pred_ge40 = float((1.0 - stats.norm.cdf((math.log(40.0) - mu_g) / sig_s)) * 100.0)
            pred_ge80 = float((1.0 - stats.norm.cdf((math.log(80.0) - mu_g) / sig_s)) * 100.0)
            pred_ge100 = float((1.0 - stats.norm.cdf((math.log(100.0) - mu_g) / sig_s)) * 100.0)

            rows.append({
                "study_id": sid,
                "study_cn": scn,
                "year_mid": ymid,
                "epi_phase": phase,
                "data_grade": grade,
                "assay_group": assay,
                "deff": deff,
                "age_label": ag_lbl,
                "age_mid": amid,
                "N": round(float(n_val), 4),
                "eff_n": round(eff_n, 4),
                "K_bins": len(c_list[g_idx]),
                "cutoffs_str": "/".join(str(int(c)) for c in cut_list[g_idx]),
                "endpoint_operator": op_str,
                "mu_hat": round(mu_g, 6),
                "se_mu": round(se_g, 6),
                "sigma_study": round(sig_s, 6),
                "se_sigma_study": round(float(jfit["se_sigma"]), 6),
                "gmt_iu_ml": round(math.exp(mu_g), 4),
                "mu_wane_mix": round(mix_res["mu_wane_hat"], 6),
                "omega_boost_pct": round(mix_res["omega_boost_pct"], 4),
                "p_ge80_mix_pct": round(mix_res["p_ge80_mix_pct"], 4),
                "p_ge100_mix_pct": round(mix_res["p_ge100_mix_pct"], 4),
                "has_direct_obs_lt5": not math.isnan(obs5),
                "obs_lt5_pct": round(obs5, 4) if not math.isnan(obs5) else np.nan,
                "obs_low_cutoff_iu": low_cut_iu,
                "obs_lt_low_cutoff_pct": round(obs_lt_low, 4),
                "has_direct_obs_ge80": not math.isnan(obs80),
                "obs_ge80_pct": round(obs80, 4) if not math.isnan(obs80) else np.nan,
                "p_ge80_obs_pct": round(obs80, 4) if not math.isnan(obs80) else np.nan,
                "has_direct_obs_ge100": not math.isnan(obs100),
                "obs_ge100_pct": round(obs100, 4) if not math.isnan(obs100) else np.nan,
                "pred_lt5_pct": round(pred_lt5, 4),
                "pred_ge20_pct": round(pred_ge20, 4),
                "pred_ge40_pct": round(pred_ge40, 4),
                "pred_ge80_pct": round(pred_ge80, 4),
                "pred_ge100_pct": round(pred_ge100, 4),
                "resid_lt5_pp": round(obs5 - pred_lt5, 4) if not math.isnan(obs5) else np.nan,
                "resid_ge80_unimodal_pp": round(obs80 - pred_ge80, 4) if not math.isnan(obs80) else np.nan,
                "resid_ge80_mix_pp": round(obs80 - mix_res["p_ge80_mix_pct"], 4) if not math.isnan(obs80) else np.nan,
                "resid_ge100_pp": round(obs100 - pred_ge100, 4) if not math.isnan(obs100) else np.nan,
            })

            # Bin-level Stage-1 GOF rows
            bin_defs = _format_bin_labels(cut_list[g_idx])
            obs_arr = np.asarray(c_list[g_idx], dtype=np.float64)
            exp_arr = jfit["exp_counts"][g_idx]
            prob_arr = jfit["pred_probs"][g_idx]
            tot_g = float(np.sum(obs_arr))
            for b_i, (b_lbl, b_lo, b_hi) in enumerate(bin_defs):
                o_c = float(obs_arr[b_i])
                e_c = float(exp_arr[b_i])
                o_pct = o_c / tot_g * 100.0
                p_pct = float(prob_arr[b_i]) * 100.0
                r_pp = o_pct - p_pct
                max_abs_resid = max(max_abs_resid, abs(r_pp))
                p_res = (o_c - e_c) / math.sqrt(max(e_c, 1e-12))
                gof_rows.append({
                    "study_id": sid,
                    "study_cn": scn,
                    "data_grade": grade,
                    "age_label": ag_lbl,
                    "age_mid": amid,
                    "bin_label": b_lbl,
                    "bin_lower_iu": b_lo,
                    "bin_upper_iu": b_hi if math.isfinite(b_hi) else np.nan,
                    "obs_count": round(o_c, 4),
                    "exp_count": round(e_c, 4),
                    "obs_pct": round(o_pct, 4),
                    "pred_pct": round(p_pct, 4),
                    "resid_pp": round(r_pp, 4),
                    "pearson_resid": round(p_res, 4),
                    "stratum_g2_deviance": round(float(jfit["g2_strata"][g_idx]), 4),
                    "study_g2_deviance": round(g2_s, 4),
                    "study_df_gof": df_s,
                    "study_p_gof": round(p_s, 8) if not math.isnan(p_s) else np.nan,
                    "study_g2_per_df": round(g2_s / df_s, 4) if df_s > 0 else np.nan,
                })

        stage1_gof_summary[sid] = {
            "study_cn": scn,
            "data_grade": grade,
            "n_strata": len(m_list),
            "sigma_hat": round(sig_s, 6),
            "se_sigma": round(float(jfit["se_sigma"]), 6),
            "g2_deviance": round(g2_s, 4),
            "df_gof": df_s,
            "p_gof": float(p_s) if not math.isnan(p_s) else None,
            "g2_per_df": round(g2_s / df_s, 4) if df_s > 0 else None,
            "max_abs_bin_resid_pp": round(max_abs_resid, 4),
        }

    # Append BJ8_2025 overall 4-bin GOF + 10 single-cutoff anchored strata
    bj8_g2 = float(fit_bj_all["g2_deviance"])
    bj8_df = int(fit_bj_all["df_gof"])
    bj8_p = float(fit_bj_all["p_gof"])
    bj8_bin_defs = _format_bin_labels([5.0, 40.0, 100.0])
    bj8_max_resid = 0.0
    for b_i, (b_lbl, b_lo, b_hi) in enumerate(bj8_bin_defs):
        o_c = float(bj8_overall_counts[b_i])
        e_c = float(fit_bj_all["exp_counts"][0][b_i])
        o_pct = o_c / 1884.0 * 100.0
        p_pct = float(fit_bj_all["pred_probs"][0][b_i]) * 100.0
        r_pp = o_pct - p_pct
        bj8_max_resid = max(bj8_max_resid, abs(r_pp))
        gof_rows.append({
            "study_id": "BJ8_2025",
            "study_cn": "北京8区（2024—2025*，全样本4箱）",
            "data_grade": "summary_anchored_rate",
            "age_label": "All_Overall_4bin",
            "age_mid": np.nan,
            "bin_label": b_lbl,
            "bin_lower_iu": b_lo,
            "bin_upper_iu": b_hi if math.isfinite(b_hi) else np.nan,
            "obs_count": round(o_c, 4),
            "exp_count": round(e_c, 4),
            "obs_pct": round(o_pct, 4),
            "pred_pct": round(p_pct, 4),
            "resid_pp": round(r_pp, 4),
            "pearson_resid": round((o_c - e_c) / math.sqrt(max(e_c, 1e-12)), 4),
            "stratum_g2_deviance": round(bj8_g2, 4),
            "study_g2_deviance": round(bj8_g2, 4),
            "study_df_gof": bj8_df,
            "study_p_gof": round(bj8_p, 8),
            "study_g2_per_df": round(bj8_g2 / bj8_df, 4),
        })

    stage1_gof_summary["BJ8_2025"] = {
        "study_cn": "北京8区（2024—2025*）",
        "data_grade": "summary_anchored_rate",
        "n_strata": 10,
        "sigma_hat": round(sig_bj, 6),
        "se_sigma": round(float(fit_bj_all["se_sigma"]), 6),
        "overall_4bin_g2_deviance": round(bj8_g2, 4),
        "overall_4bin_df_gof": bj8_df,
        "overall_4bin_p_gof": float(bj8_p),
        "overall_4bin_gmt_pred_iu": round(math.exp(float(fit_bj_all["mus_hat"][0])), 4),
        "published_overall_gmc_iu": 9.24,
        "stratum_level_df_gof": 0,
        "precision_note": "10个年龄层均仅由单个<5 IU/mL比例与全样本共享σ反推，且分母按总样本1884/10均分（DEFF=1.5无法恢复真实分层精度）",
        "max_abs_overall_bin_resid_pp": round(bj8_max_resid, 4),
    }

    for ag, amid in bj8_mid.items():
        p_lt5 = float(bj8.loc[(bj8["age_group"] == ag) & (bj8["threshold"] == "<5 IU/mL"), "estimate"].iloc[0]) / 100.0
        z5 = float(stats.norm.ppf(p_lt5))
        mu_g = math.log(5.0) - sig_bj * z5
        se_p = math.sqrt(p_lt5 * (1.0 - p_lt5) / n_eq_bj8)
        se_g = (sig_bj / max(float(stats.norm.pdf(z5)), 1e-8)) * se_p * math.sqrt(1.5)
        rows.append({
            "study_id": "BJ8_2025",
            "study_cn": "北京8区（2024—2025*）",
            "year_mid": 2024.9,
            "epi_phase": "Resurgence_2023_2025",
            "data_grade": "summary_anchored_rate",
            "assay_group": "Commercial_IU_ELISA",
            "deff": 1.5,
            "age_label": ag,
            "age_mid": amid,
            "N": round(n_eq_bj8, 4),
            "eff_n": round(n_eq_bj8 / 1.5, 4),
            "K_bins": 2,
            "cutoffs_str": "5",
            "endpoint_operator": "<5 (anchored by overall 5/40/100 sigma)",
            "mu_hat": round(mu_g, 6),
            "se_mu": round(se_g, 6),
            "sigma_study": round(sig_bj, 6),
            "se_sigma_study": round(float(fit_bj_all["se_sigma"]), 6),
            "gmt_iu_ml": round(math.exp(mu_g), 4),
            "mu_wane_mix": round(mu_g, 6),
            "omega_boost_pct": np.nan,
            "p_ge80_mix_pct": np.nan,
            "p_ge100_mix_pct": np.nan,
            "has_direct_obs_lt5": True,
            "obs_lt5_pct": round(p_lt5 * 100.0, 4),
            "obs_low_cutoff_iu": 5.0,
            "obs_lt_low_cutoff_pct": round(p_lt5 * 100.0, 4),
            "has_direct_obs_ge80": False,
            "obs_ge80_pct": np.nan,
            "p_ge80_obs_pct": np.nan,
            "has_direct_obs_ge100": False,
            "obs_ge100_pct": np.nan,
            "pred_lt5_pct": round(p_lt5 * 100.0, 4),
            "pred_ge20_pct": round(float((1.0 - stats.norm.cdf((math.log(20.0) - mu_g) / sig_bj)) * 100.0), 4),
            "pred_ge40_pct": round(float((1.0 - stats.norm.cdf((math.log(40.0) - mu_g) / sig_bj)) * 100.0), 4),
            "pred_ge80_pct": round(float((1.0 - stats.norm.cdf((math.log(80.0) - mu_g) / sig_bj)) * 100.0), 4),
            "pred_ge100_pct": round(float((1.0 - stats.norm.cdf((math.log(100.0) - mu_g) / sig_bj)) * 100.0), 4),
            "resid_lt5_pp": 0.0,
            "resid_ge80_unimodal_pp": np.nan,
            "resid_ge80_mix_pp": np.nan,
            "resid_ge100_pp": np.nan,
        })

    return pd.DataFrame(rows), pd.DataFrame(gof_rows), stage1_gof_summary


# ---------------------------------------------------------------------------
# 4. Two-Level REML + CRVE Mechanistic Lifespan, LOO & High-Titer Comparison
# ---------------------------------------------------------------------------
def build_immunological_basis(age_years: np.ndarray, tau_ab: float) -> np.ndarray:
    """
    Collinearity-free cross-sectional age-curve basis under China's 3-4-5-18m DTaP schedule:
      - At a <= 0.22y: B_vax = 0, B_nat = 0 -> unprimed baseline beta_0
      - B_vax(a): (1 - exp(-max(a - 0.22, 0)/0.16)) * exp(-max(a - 1.60, 0)/tau_ab)
      - B_nat(a): ln(1 + max(a - 3.0, 0)/5.0)
    Note (Item 5): tau_ab governs exponential decay of the LOG-TITER vaccine component along
    the cross-sectional age curve, NOT individual antibody concentration half-life.
    """
    a = np.asarray(age_years, dtype=np.float64)
    rise = 1.0 - np.exp(-np.maximum(a - 0.22, 0.0) / 0.16)
    decay = np.exp(-np.maximum(a - 1.60, 0.0) / tau_ab)
    b_vax = rise * decay
    b_nat = np.log1p(np.maximum(a - 3.0, 0.0) / 5.0)
    return np.column_stack([b_vax, b_nat])


def fit_two_level_reml_crve(
    y: np.ndarray,
    v: np.ndarray,
    X: np.ndarray,
    cluster_ids: np.ndarray,
) -> Dict[str, object]:
    unique_c = list(dict.fromkeys(cluster_ids))
    clusters = [(cid, y[cluster_ids == cid], v[cluster_ids == cid], X[cluster_ids == cid, :]) for cid in unique_c]
    G = len(clusters)
    N, p = X.shape

    def neg_reml_ll(tau2: float) -> Tuple[float, np.ndarray, np.ndarray]:
        t2 = max(0.0, float(tau2))
        XtWX = np.zeros((p, p), dtype=np.float64)
        XtWy = np.zeros(p, dtype=np.float64)
        logdet_V = 0.0
        ytVy = 0.0
        for _, yc, vc, Xc in clusters:
            inv_d = 1.0 / vc
            sd = float(np.sum(inv_d))
            den = 1.0 + t2 * sd
            logdet_V += float(np.sum(np.log(vc))) + math.log(den)
            DX = inv_d[:, None] * Xc
            Dy = inv_d * yc
            s_DX = np.sum(DX, axis=0)
            s_Dy = float(np.sum(Dy))
            XtWX += Xc.T @ DX - (t2 / den) * np.outer(s_DX, s_DX)
            XtWy += Xc.T @ Dy - (t2 / den) * s_DX * s_Dy
            ytVy += float(np.sum(yc * Dy)) - (t2 / den) * (s_Dy ** 2)
        sign, logdet_XtWX = np.linalg.slogdet(XtWX)
        if sign <= 0:
            return 1e12, np.zeros(p), np.eye(p)
        beta = np.linalg.solve(XtWX, XtWy)
        q_quad = ytVy - float(beta @ XtWy)
        reml_ll = -0.5 * ((N - p) * math.log(2.0 * math.pi) + logdet_V + logdet_XtWX + q_quad)
        return -reml_ll, beta, np.linalg.inv(XtWX)

    opt = optimize.minimize_scalar(lambda x: neg_reml_ll(x)[0], bounds=(0.0, 5.0), method="bounded", options={"xatol": 1e-10})
    tau2_hat = float(opt.x)
    neg_ll, beta_hat, cov_model = neg_reml_ll(tau2_hat)

    # Null model for R^2_between
    def neg_reml_null(t2_val: float) -> float:
        t2 = max(0.0, float(t2_val))
        xwx, xwy, ldv, yvy = 0.0, 0.0, 0.0, 0.0
        for _, yc, vc, _ in clusters:
            inv_d = 1.0 / vc
            sd = float(np.sum(inv_d))
            den = 1.0 + t2 * sd
            ldv += float(np.sum(np.log(vc))) + math.log(den)
            s_dy = float(np.sum(inv_d * yc))
            xwx += sd - (t2 / den) * (sd ** 2)
            xwy += s_dy - (t2 / den) * sd * s_dy
            yvy += float(np.sum(yc * inv_d * yc)) - (t2 / den) * (s_dy ** 2)
        b0 = xwy / xwx
        return 0.5 * ((N - 1) * math.log(2.0 * math.pi) + ldv + math.log(xwx) + (yvy - b0 * xwy))

    opt0 = optimize.minimize_scalar(neg_reml_null, bounds=(0.0, 5.0), method="bounded", options={"xatol": 1e-10})
    tau2_null = float(opt0.x)
    r2_between = max(0.0, (tau2_null - tau2_hat) / tau2_null) if tau2_null > 1e-10 else 1.0

    # Nakagawa & Schielzeth (2013) marginal & conditional R^2
    yhat = X @ beta_hat
    var_fixed = float(np.var(yhat, ddof=1)) if len(yhat) > 1 else 0.0
    v_typ = float((N - 1) * np.sum(1.0 / v) / ((np.sum(1.0 / v) ** 2) - np.sum(1.0 / (v ** 2)))) if N > 1 else float(np.mean(v))
    denom_ns = var_fixed + tau2_hat + v_typ
    r2_marginal = var_fixed / denom_ns if denom_ns > 0 else 0.0
    r2_conditional = (var_fixed + tau2_hat) / denom_ns if denom_ns > 0 else 0.0

    meat = np.zeros((p, p), dtype=np.float64)
    for _, yc, vc, Xc in clusters:
        rc = yc - Xc @ beta_hat
        inv_d = 1.0 / vc
        sd = float(np.sum(inv_d))
        den = 1.0 + tau2_hat * sd
        s_dr = float(np.sum(inv_d * rc))
        Vinv_r = inv_d * rc - (tau2_hat / den) * inv_d * s_dr
        score_c = Xc.T @ Vinv_r
        meat += np.outer(score_c, score_c)

    cr1_scale = (G / max(G - 1, 1)) * ((N - 1) / max(N - p, 1))
    cov_crve = cr1_scale * (cov_model @ meat @ cov_model)
    se_model = np.sqrt(np.maximum(np.diag(cov_model), 1e-14))
    se_crve = np.sqrt(np.maximum(np.diag(cov_crve), 1e-14))
    df_crve = max(G - p, 1)
    t_stat = beta_hat / se_crve
    p_crve = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stat), df=df_crve))

    return {
        "N_obs": N, "G_clusters": G, "p_params": p, "df_crve": df_crve,
        "reml_loglik": -neg_ll, "tau2_hat": tau2_hat, "tau_hat": math.sqrt(tau2_hat),
        "tau2_null": tau2_null, "r2_between_pct": r2_between * 100.0,
        "r2_marginal_pct": r2_marginal * 100.0, "r2_conditional_pct": r2_conditional * 100.0,
        "beta": beta_hat, "se_model": se_model, "se_crve": se_crve,
        "t_crve": t_stat, "p_crve": p_crve, "cov_model": cov_model, "cov_crve": cov_crve,
    }


def _fit_lifespan_model_free_tau(
    df: pd.DataFrame,
    tau_bounds: Tuple[float, float] = TAU_AB_BOUNDS,
) -> Tuple[float, Dict[str, object]]:
    """Profile-optimize tau_ab freely over `tau_bounds` and return (tau_ab_hat, reml_crve_fit)."""
    y = df["mu_hat"].to_numpy(dtype=np.float64)
    v = (df["se_mu"].to_numpy(dtype=np.float64)) ** 2
    clusters = df["study_id"].to_numpy()
    ages = df["age_mid"].to_numpy(dtype=np.float64)
    is_resurg_post5 = ((df["epi_phase"] == "Resurgence_2023_2025") & (df["age_mid"] >= 5.0)).astype(np.float64).to_numpy()
    is_serion = (df["assay_group"] == "Serion_IU_ELISA").astype(np.float64).to_numpy()

    def build_X(t_ab: float) -> np.ndarray:
        B = build_immunological_basis(ages, t_ab)
        return np.column_stack([np.ones(len(ages)), B, is_resurg_post5, is_serion])

    opt_tau = optimize.minimize_scalar(
        lambda t_ab: -fit_two_level_reml_crve(y, v, build_X(t_ab), clusters)["reml_loglik"],
        bounds=tau_bounds, method="bounded", options={"xatol": 1e-6},
    )
    tau_hat = float(opt_tau.x)
    # Check boundary endpoints explicitly so bounded search never misses boundary optimum
    ll_opt = fit_two_level_reml_crve(y, v, build_X(tau_hat), clusters)["reml_loglik"]
    for bnd in tau_bounds:
        ll_b = fit_two_level_reml_crve(y, v, build_X(bnd), clusters)["reml_loglik"]
        if ll_b > ll_opt:
            tau_hat, ll_opt = float(bnd), ll_b
    fit = fit_two_level_reml_crve(y, v, build_X(tau_hat), clusters)
    return tau_hat, fit


def _load_wpp2024_ge5_weights() -> Dict[str, float]:
    """Load UN WPP 2024 China >=5y standard population weights across 6 canonical bands."""
    wpp = pd.read_csv(TABLES / "ch7_wpp2024_single_age_population_2010_2025.csv")
    bands = ["y05_06", "y07_09", "y10_14", "y15_19", "y20_39", "y40_plus"]
    sub = wpp[(wpp["date"] == "2024-01-01") & (wpp["age_id"].isin(bands))].set_index("age_id")["population"]
    tot = float(sub.sum())
    return {b: float(sub.loc[b]) / tot for b in bands}


def _standardize_study_ge5(
    sub_df: pd.DataFrame,
    study_id: str,
    col: str,
    wpp_w: Dict[str, float],
) -> Optional[float]:
    """Compute UN WPP 2024 China >=5y age-standardized metric for full->=5y lifespan studies."""
    vals = sub_df.set_index("age_label")[col].to_dict()
    if any(pd.isna(v) for v in vals.values()):
        return None
    if study_id == "ZJ2020":
        return (
            wpp_w["y05_06"] * vals["5–6"]
            + wpp_w["y07_09"] * vals["7–9"]
            + wpp_w["y10_14"] * vals["10–14"]
            + wpp_w["y15_19"] * vals["15–19"]
            + wpp_w["y20_39"] * 0.5 * (vals["20–29"] + vals["30–39"])
            + wpp_w["y40_plus"] * vals["40–59"]
        )
    if study_id == "JS6_2024":
        return (
            wpp_w["y05_06"] * vals["5–6岁"]
            + wpp_w["y07_09"] * vals["7–9岁"]
            + wpp_w["y10_14"] * vals["10–14岁"]
            + wpp_w["y15_19"] * vals["15–19岁"]
            + wpp_w["y20_39"] * 0.5 * (vals["20–29岁"] + vals["30–39岁"])
            + wpp_w["y40_plus"] * vals["≥40岁"]
        )
    if study_id == "HZ2023":
        return (
            (wpp_w["y05_06"] + wpp_w["y07_09"]) * vals["5-9Y"]
            + (wpp_w["y10_14"] + wpp_w["y15_19"]) * vals["10-19Y"]
            + wpp_w["y20_39"] * 0.5 * (vals["20-29Y"] + vals["30-39Y"])
            + wpp_w["y40_plus"] * 0.5 * (vals["40-49Y"] + vals["≥50Y"])
        )
    if study_id == "ZZ2011":
        return (
            wpp_w["y05_06"] * vals["4–6"]
            + wpp_w["y07_09"] * vals["7–10"]
            + (wpp_w["y10_14"] + wpp_w["y15_19"]) * vals["11–20"]
            + wpp_w["y20_39"] * 0.5 * (vals["21–30"] + vals["31–40"])
            + wpp_w["y40_plus"] * 0.5 * (vals["41–60"] + vals["≥61"])
        )
    if study_id == "GD2010":
        return (
            wpp_w["y05_06"] * vals["5-6y"]
            + (wpp_w["y07_09"] + 0.6 * wpp_w["y10_14"]) * vals["7-12y"]
            + (0.4 * wpp_w["y10_14"] + wpp_w["y15_19"]) * vals["13-19y"]
            + wpp_w["y20_39"] * 0.5 * (vals["20-30y"] + vals["31-40y"])
            + wpp_w["y40_plus"] * 0.5 * (vals["41-50y"] + vals["gt51y"])
        )
    if study_id == "CQ2015":
        return (
            wpp_w["y05_06"] * vals["5–6"]
            + (wpp_w["y07_09"] + wpp_w["y10_14"]) * vals["7–14"]
            + wpp_w["y15_19"] * vals["15–19"]
            + (wpp_w["y20_39"] + wpp_w["y40_plus"]) * vals["≥20"]
        )
    return None


def build_high_titer_ge80_comparison(
    strata_df: pd.DataFrame,
    strata_vax_df: pd.DataFrame,
    main_fit: Dict[str, object],
    tau_ab_hat: float,
    sigma_pool: float,
    mu_boost: float,
    sigma_boost: float,
    omega_base_ge5: float,
    omega_res_ge5: float,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Build Item 7 comprehensive comparison table distinguishing:
      - omega_boost_pct (ECDC-anchored high-titer mixture component weight, strictly age_mid >= 5.0)
      - p_ge80_mix_pct  (true two-component population P(C >= 80 IU/mL))
      - pred_ge80_pct   (unimodal lognormal P(C >= 80 IU/mL))
      - obs_ge80_pct    (direct observed >=80 IU/mL where measured)
    Standardized to UN WPP 2024 China >=5y age structure where full >=5y age spans are available.
    """
    wpp_w = _load_wpp2024_ge5_weights()
    s5 = strata_df[strata_df["age_mid"] >= 5.0].copy()
    s5_vax = strata_vax_df[strata_vax_df["age_mid"] >= 5.0].copy()

    comp_rows: List[Dict[str, object]] = []

    def _summ_series(sr: pd.Series) -> Tuple[int, float, float, float, float, float]:
        clean = sr.dropna()
        if len(clean) == 0:
            return 0, np.nan, np.nan, np.nan, np.nan, np.nan
        return (
            int(len(clean)),
            round(float(clean.median()), 4),
            round(float(clean.quantile(0.25)), 4),
            round(float(clean.quantile(0.75)), 4),
            round(float(clean.min()), 4),
            round(float(clean.max()), 4),
        )

    # 1. Per-study >=5y summaries
    for sid, g in s5.groupby("study_id", sort=False):
        ph = str(g["epi_phase"].iloc[0])
        grade = str(g["data_grade"].iloc[0])
        scn = str(g["study_cn"].iloc[0])
        for metric_code, col in [
            ("omega_boost_weight", "omega_boost_pct"),
            ("p_ge80_mix_model", "p_ge80_mix_pct"),
            ("p_ge80_unimodal_model", "pred_ge80_pct"),
            ("p_ge80_direct_obs", "obs_ge80_pct"),
        ]:
            n_st, med, q25, q75, mn, mx = _summ_series(g[col])
            if n_st == 0:
                continue
            wpp_val = _standardize_study_ge5(g, sid, col, wpp_w)
            comp_rows.append({
                "level": "study_ge5y",
                "group_id": sid,
                "group_label_cn": scn,
                "epi_phase": ph,
                "data_scope": grade,
                "metric_type": metric_code,
                "n_studies": 1,
                "n_strata_ge5y": n_st,
                "median_pct": med,
                "iqr_lo_pct": q25,
                "iqr_hi_pct": q75,
                "stratum_min_pct": mn,
                "stratum_max_pct": mx,
                "study_median_min_pct": med,
                "study_median_max_pct": med,
                "wpp2024_ge5y_std_pct": round(float(wpp_val), 4) if wpp_val is not None else np.nan,
            })

    # Add JS6_2024 vaccine-excluded sensitivity rows (Item 7)
    js6_v5 = s5_vax[s5_vax["study_id"] == "JS6_2024"]
    for metric_code, col in [
        ("omega_boost_weight", "omega_boost_pct"),
        ("p_ge80_mix_model", "p_ge80_mix_pct"),
        ("p_ge80_direct_obs", "obs_ge80_pct"),
    ]:
        n_st, med, q25, q75, mn, mx = _summ_series(js6_v5[col])
        wpp_val = _standardize_study_ge5(js6_v5, "JS6_2024", col, wpp_w)
        comp_rows.append({
            "level": "study_ge5y_sensitivity",
            "group_id": "JS6_2024_VaxExcluded",
            "group_label_cn": "江苏6市（2023—2024*，排除近1年接种敏感性）",
            "epi_phase": "Resurgence_2023_2025",
            "data_scope": "summary_multicutoff_rate_vax_excluded",
            "metric_type": metric_code,
            "n_studies": 1,
            "n_strata_ge5y": n_st,
            "median_pct": med,
            "iqr_lo_pct": q25,
            "iqr_hi_pct": q75,
            "stratum_min_pct": mn,
            "stratum_max_pct": mx,
            "study_median_min_pct": med,
            "study_median_max_pct": med,
            "wpp2024_ge5y_std_pct": round(float(wpp_val), 4) if wpp_val is not None else np.nan,
        })

    # 2. Pooled phase summaries (all multi-bin studies vs exact-count-only studies)
    phase_specs = [
        ("Baseline_PHSM_All", "常态/抑降基线期（2010—2022，全部多界值层）", s5[s5["epi_phase"] != "Resurgence_2023_2025"], "all_multicutoff"),
        ("Resurgence_All", "百日咳复燃期（2023—2025，含江苏6市摘要层）", s5[s5["epi_phase"] == "Resurgence_2023_2025"], "all_multicutoff"),
        ("Resurgence_ExactOnly", "百日咳复燃期（2023—2025，仅精确计数层：湖州+上海）", s5[(s5["epi_phase"] == "Resurgence_2023_2025") & (s5["data_grade"] == "exact_multicutoff")], "exact_multicutoff_only"),
    ]
    for gid, glbl, sub_df, scope_lbl in phase_specs:
        ph_tag = "Baseline_PreResurg" if "Baseline" in gid else "Resurgence_2023_2025"
        for metric_code, col in [
            ("omega_boost_weight", "omega_boost_pct"),
            ("p_ge80_mix_model", "p_ge80_mix_pct"),
            ("p_ge80_unimodal_model", "pred_ge80_pct"),
            ("p_ge80_direct_obs", "obs_ge80_pct"),
        ]:
            n_st, med, q25, q75, mn, mx = _summ_series(sub_df[col])
            if n_st == 0:
                continue
            st_meds = sub_df.groupby("study_id")[col].median().dropna()
            comp_rows.append({
                "level": "phase_pooled_ge5y",
                "group_id": gid,
                "group_label_cn": glbl,
                "epi_phase": ph_tag,
                "data_scope": scope_lbl,
                "metric_type": metric_code,
                "n_studies": int(len(st_meds)),
                "n_strata_ge5y": n_st,
                "median_pct": med,
                "iqr_lo_pct": q25,
                "iqr_hi_pct": q75,
                "stratum_min_pct": mn,
                "stratum_max_pct": mx,
                "study_median_min_pct": round(float(st_meds.min()), 4) if len(st_meds) > 0 else np.nan,
                "study_median_max_pct": round(float(st_meds.max()), 4) if len(st_meds) > 0 else np.nan,
                "wpp2024_ge5y_std_pct": np.nan,
            })

    # 3. Continuous hierarchical lifespan model WPP 2024 >=5y age-standardized P(C >= 80)
    band_ages = np.array([5.8, 8.2, 12.2, 17.2, 29.8, 52.0], dtype=np.float64)
    band_weights = np.array([
        wpp_w["y05_06"], wpp_w["y07_09"], wpp_w["y10_14"],
        wpp_w["y15_19"], wpp_w["y20_39"], wpp_w["y40_plus"],
    ], dtype=np.float64)
    p80_boost = 1.0 - float(stats.norm.cdf((math.log(80.0) - mu_boost) / sigma_boost))
    model_std_summary: Dict[str, float] = {}

    for ph_code, ph_cn, mult_res, om_frac in [
        ("Baseline_PreResurg", "分层潜变量模型：基线/抑降期（UN WPP 2024 ≥5岁标化）", 0.0, omega_base_ge5 / 100.0),
        ("Resurgence_2023_2025", "分层潜变量模型：复燃期（UN WPP 2024 ≥5岁标化）", 1.0, omega_res_ge5 / 100.0),
    ]:
        B = build_immunological_basis(band_ages, tau_ab_hat)
        Xg = np.column_stack([np.ones(len(band_ages)), B, np.full(len(band_ages), mult_res), np.zeros(len(band_ages))])
        mu_g = Xg @ main_fit["beta"]
        p80_uni = (1.0 - stats.norm.cdf((math.log(80.0) - mu_g) / sigma_pool)) * 100.0
        p80_mix = ((1.0 - om_frac) * (p80_uni / 100.0) + om_frac * p80_boost) * 100.0
        std_uni = float(np.sum(band_weights * p80_uni))
        std_mix = float(np.sum(band_weights * p80_mix))
        model_std_summary[f"{ph_code}_unimodal_ge80_wpp_std_pct"] = round(std_uni, 4)
        model_std_summary[f"{ph_code}_mixture_ge80_wpp_std_pct"] = round(std_mix, 4)
        for m_code, arr, std_v in [
            ("p_ge80_mix_model", p80_mix, std_mix),
            ("p_ge80_unimodal_model", p80_uni, std_uni),
        ]:
            comp_rows.append({
                "level": "hierarchical_model_wpp2024_ge5y",
                "group_id": f"Model_{ph_code}",
                "group_label_cn": ph_cn,
                "epi_phase": ph_code,
                "data_scope": "hierarchical_reml_wpp2024_6bands",
                "metric_type": m_code,
                "n_studies": 11,
                "n_strata_ge5y": 6,
                "median_pct": round(float(np.median(arr)), 4),
                "iqr_lo_pct": round(float(np.quantile(arr, 0.25)), 4),
                "iqr_hi_pct": round(float(np.quantile(arr, 0.75)), 4),
                "stratum_min_pct": round(float(np.min(arr)), 4),
                "stratum_max_pct": round(float(np.max(arr)), 4),
                "study_median_min_pct": np.nan,
                "study_median_max_pct": np.nan,
                "wpp2024_ge5y_std_pct": round(std_v, 4),
            })

    comp_df = pd.DataFrame(comp_rows)

    # Extract concise summary metrics for JSON
    def _pick(gid: str, mtype: str) -> Dict[str, object]:
        row = comp_df[(comp_df["group_id"] == gid) & (comp_df["metric_type"] == mtype)].iloc[0]
        return {
            "n_studies": int(row["n_studies"]),
            "n_strata": int(row["n_strata_ge5y"]),
            "median_pct": float(row["median_pct"]),
            "iqr_pct": [float(row["iqr_lo_pct"]), float(row["iqr_hi_pct"])],
            "stratum_range_pct": [float(row["stratum_min_pct"]), float(row["stratum_max_pct"])],
            "study_median_range_pct": (
                None if pd.isna(row["study_median_min_pct"])
                else [float(row["study_median_min_pct"]), float(row["study_median_max_pct"])]
            ),
            "wpp2024_ge5y_std_pct": None if pd.isna(row["wpp2024_ge5y_std_pct"]) else float(row["wpp2024_ge5y_std_pct"]),
        }

    ge80_meta = {
        "age_filter": "age_mid >= 5.0 (corrected from old >= 3.5)",
        "ecdc_boost_component_p_ge80_pct": round(p80_boost * 100.0, 4),
        "omega_boost_weight_ge5y": {
            "definition": "高滴度ECDC混合分量权重 ω（非人群实际 >=80 IU/mL 比例）",
            "baseline_phsm_all": _pick("Baseline_PHSM_All", "omega_boost_weight"),
            "resurgence_all": _pick("Resurgence_All", "omega_boost_weight"),
            "resurgence_exact_only": _pick("Resurgence_ExactOnly", "omega_boost_weight"),
        },
        "true_p_ge80_mix_model_ge5y": {
            "definition": "双分量加权真实人群阈上概率 P_mix(C >= 80) = (1-ω)*P_wane(>=80) + ω*P_boost(>=80)",
            "baseline_phsm_all": _pick("Baseline_PHSM_All", "p_ge80_mix_model"),
            "resurgence_all": _pick("Resurgence_All", "p_ge80_mix_model"),
            "resurgence_exact_only": _pick("Resurgence_ExactOnly", "p_ge80_mix_model"),
        },
        "direct_obs_ge80_ge5y": {
            "definition": "研究直接实测 >=80 IU/mL 比例（基线：浙江2020 + 郑州2011；复燃：江苏6市2023-2024）",
            "baseline_zj2020": _pick("ZJ2020", "p_ge80_direct_obs"),
            "baseline_zz2011": _pick("ZZ2011", "p_ge80_direct_obs"),
            "baseline_pooled": _pick("Baseline_PHSM_All", "p_ge80_direct_obs"),
            "resurgence_js6_full_sample": _pick("JS6_2024", "p_ge80_direct_obs"),
            "resurgence_js6_vax_excluded_sens": _pick("JS6_2024_VaxExcluded", "p_ge80_direct_obs"),
        },
        "hierarchical_model_wpp2024_ge5y_std": model_std_summary,
    }
    return comp_df, ge80_meta


def build_serial_surveys_summary() -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Item 6: Read registered same-site, same-assay, comparable-sampling-frame serial surveys
    directly from `data/tables/ch1_denovo_serial.csv` as primary direct evidence of
    temporal change (highlighting regional directional divergence across Shandong, Jiangsu, Beijing).
    """
    ser_df = pd.read_csv(TABLES / "ch1_denovo_serial.csv")
    out_rows: List[Dict[str, object]] = []
    for _, r in ser_df.iterrows():
        e1, n1 = int(r["first_events"]), int(r["first_n"])
        e2, n2 = int(r["second_events"]), int(r["second_n"])
        p1, p2 = float(r["first_pct"]), float(r["second_pct"])
        diff_pp = float(r["difference_pp"])
        _, p_fisher = stats.fisher_exact([[e2, n2 - e2], [e1, n1 - e1]], alternative="two-sided")
        pr = p2 / p1 if p1 > 0 else np.nan
        if abs(diff_pp) < 0.10:
            direction = "基本持平"
        elif diff_pp > 0:
            direction = "显著上升" if p_fisher < 0.05 else "非显著上升"
        else:
            direction = "显著下降" if p_fisher < 0.05 else "非显著下降"

        out_rows.append({
            "pmid": str(r["pmid"]),
            "comparison_type": str(r["comparison"]),
            "location": str(r["location"]),
            "age_years": str(r["age_years"]),
            "analyte": str(r["analyte"]),
            "cutoff": f"{r['cutoff']} {r['unit']}",
            "first_period": str(r["first_period"]),
            "first_events": e1,
            "first_n": n1,
            "first_pct": round(p1, 4),
            "first_ci95_lo_pct": round(float(r["first_low95"]), 4),
            "first_ci95_hi_pct": round(float(r["first_high95"]), 4),
            "second_period": str(r["second_period"]),
            "second_events": e2,
            "second_n": n2,
            "second_pct": round(p2, 4),
            "second_ci95_lo_pct": round(float(r["second_low95"]), 4),
            "second_ci95_hi_pct": round(float(r["second_high95"]), 4),
            "difference_pp": round(diff_pp, 4),
            "diff_ci95_lo_pp": round(float(r["diff_low95"]), 4),
            "diff_ci95_hi_pp": round(float(r["diff_high95"]), 4),
            "prevalence_ratio": round(float(pr), 4) if not math.isnan(pr) else np.nan,
            "fisher_exact_p": float(p_fisher),
            "direction_cn": direction,
            "standardized_first_pct": round(float(r["standardized_first_pct"]), 4) if pd.notna(r["standardized_first_pct"]) else np.nan,
            "standardized_second_pct": round(float(r["standardized_second_pct"]), 4) if pd.notna(r["standardized_second_pct"]) else np.nan,
            "standardized_difference_pp": round(float(r["standardized_difference_pp"]), 4) if pd.notna(r["standardized_difference_pp"]) else np.nan,
            "sampling_frame": str(r["sampling"]),
            "vaccination_rule": str(r["vaccination"]),
        })
    res_df = pd.DataFrame(out_rows)
    sd_p0 = float(ser_df.loc[0, "first_pct"])
    sd_p1 = float(ser_df.loc[0, "second_pct"])
    sd_p2 = float(ser_df.loc[2, "second_pct"])
    sd_d01 = float(ser_df.loc[0, "difference_pp"])
    sd_d01_std = float(ser_df.loc[0, "standardized_difference_pp"])
    sd_d12 = float(ser_df.loc[2, "difference_pp"])
    sd_p_f01 = float(res_df.loc[0, "fisher_exact_p"])
    sd_p_f12 = float(res_df.loc[2, "fisher_exact_p"])
    js_p0 = float(ser_df.loc[1, "first_pct"])
    js_p1 = float(ser_df.loc[1, "second_pct"])
    js_d01 = float(ser_df.loc[1, "difference_pp"])
    js_p_f01 = float(res_df.loc[1, "fisher_exact_p"])
    bj_p0 = float(ser_df.loc[5, "first_pct"])
    bj_p1 = float(ser_df.loc[5, "second_pct"])

    serial_meta = {
        "source_table": "data/tables/ch1_denovo_serial.csv",
        "n_paired_contrasts": int(len(res_df)),
        "shandong_ge3y_ge100_2018_19_to_2020_21_to_2022_23_pct": [
            round(sd_p0, 2), round(sd_p1, 2), round(sd_p2, 2),
        ],
        "shandong_ge3y_2018_19_to_2020_21_diff_pp": round(sd_d01, 2),
        "shandong_ge3y_2018_19_to_2020_21_fisher_p": sd_p_f01,
        "shandong_ge3y_2020_21_to_2022_23_diff_pp": round(sd_d12, 2),
        "shandong_ge3y_2020_21_to_2022_23_fisher_p": sd_p_f12,
        "jiangsu_ge15y_ge100_2018_19_to_2020_21_pct": [round(js_p0, 2), round(js_p1, 2)],
        "jiangsu_ge15y_2018_19_to_2020_21_diff_pp": round(js_d01, 2),
        "jiangsu_ge15y_2018_19_to_2020_21_fisher_p": js_p_f01,
        "beijing_haidian_20_39y_ge100_2019_to_2020_pct": [round(bj_p0, 2), round(bj_p1, 2)],
        "regional_divergence_note": (
            f"同地同试剂重复调查在疫情初期方向已显著分化：2018—2019→2020—2021年山东≥3岁由{sd_p0:.2f}%降至{sd_p1:.2f}%"
            f"（{sd_d01:+.2f}百分点，标化{sd_d01_std:+.2f}，Fisher P<0.001），随后2022—2023年回升至{sd_p2:.2f}%"
            f"（{sd_d12:+.2f}百分点，Fisher P={sd_p_f12:.4f}）；"
            f"同期江苏盐城/淮安≥15岁反由{js_p0:.2f}%升至{js_p1:.2f}%（{js_d01:+.2f}百分点，Fisher P<0.001）；"
            f"北京海淀20—39岁2019→2020年维持{bj_p0:.2f}%→{bj_p1:.2f}%。"
        ),
    }
    return res_df, serial_meta


def run_lifespan_and_mixture_synthesis(
    strata_df: pd.DataFrame,
    strata_vax_df: pd.DataFrame,
    stage1_gof_summary: Dict[str, Dict[str, object]],
    mu_boost: float,
    sigma_boost: float,
) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # 1. Main full 11-study (75-stratum) model with free tau_ab optimization
    tau_ab_hat, main_fit = _fit_lifespan_model_free_tau(strata_df, TAU_AB_BOUNDS)
    log_titer_halving_yr = tau_ab_hat * math.log(2.0)

    # Item 5: Clarify GMT multiplier drop across one log-titer halving period vs 50% concentration halving
    beta_vax_hat = float(main_fit["beta"][1])
    peak_gmt_mult = math.exp(beta_vax_hat)
    half_log_gmt_mult = math.exp(0.5 * beta_vax_hat)
    # Time from post-18m peak for vaccine-component GMT multiplier itself to halve (Delta mu = -ln 2)
    conc_halving_from_peak_yr = (
        tau_ab_hat * math.log(beta_vax_hat / (beta_vax_hat - math.log(2.0)))
        if beta_vax_hat > math.log(2.0) else np.nan
    )

    # 2. Full LOO Sensitivity (Item 6 & Item 7) — ALWAYS freely re-optimizing tau_ab!
    loo_rows: List[Dict[str, object]] = []

    def _record_loo(scen_id: str, dropped: str, sub_df: pd.DataFrame) -> Tuple[float, Dict[str, object]]:
        t_hat, f_res = _fit_lifespan_model_free_tau(sub_df, TAU_AB_BOUNDS)
        t_c = float(stats.t.ppf(0.975, df=f_res["df_crve"]))
        g_b = float(f_res["beta"][3])
        g_se_m = float(f_res["se_model"][3])
        g_se_c = float(f_res["se_crve"][3])
        g_p_m = float(2.0 * (1.0 - stats.norm.cdf(abs(g_b / g_se_m))))
        loo_rows.append({
            "scenario_id": scen_id,
            "dropped_studies": dropped,
            "G_clusters": int(f_res["G_clusters"]),
            "N_strata": int(f_res["N_obs"]),
            "df_crve": int(f_res["df_crve"]),
            "tau_ab_years": round(t_hat, 6),
            "tau_ab_at_upper_bound": bool(abs(t_hat - TAU_AB_BOUNDS[1]) < 1e-4),
            "log_titer_vax_component_halving_yr": round(t_hat * math.log(2.0), 6),
            "tau2_between": round(float(f_res["tau2_hat"]), 6),
            "r2_marginal_pct": round(float(f_res["r2_marginal_pct"]), 4),
            "reml_loglik": round(float(f_res["reml_loglik"]), 6),
            "beta0": round(float(f_res["beta"][0]), 6),
            "beta_vax": round(float(f_res["beta"][1]), 6),
            "beta_vax_se_crve": round(float(f_res["se_crve"][1]), 6),
            "beta_vax_p_crve": round(float(f_res["p_crve"][1]), 6),
            "beta_nat": round(float(f_res["beta"][2]), 6),
            "beta_nat_se_crve": round(float(f_res["se_crve"][2]), 6),
            "beta_nat_p_crve": round(float(f_res["p_crve"][2]), 6),
            "gamma_res": round(g_b, 6),
            "gamma_res_se_model": round(g_se_m, 6),
            "gamma_res_se_crve": round(g_se_c, 6),
            "gamma_res_ci95_lo_crve": round(g_b - t_c * g_se_c, 6),
            "gamma_res_ci95_hi_crve": round(g_b + t_c * g_se_c, 6),
            "gamma_res_p_model": round(g_p_m, 6),
            "gamma_res_p_crve": round(float(f_res["p_crve"][3]), 6),
            "delta_serion": round(float(f_res["beta"][4]), 6),
            "delta_serion_se_crve": round(float(f_res["se_crve"][4]), 6),
            "delta_serion_p_crve": round(float(f_res["p_crve"][4]), 6),
        })
        return t_hat, f_res

    _record_loo("Full_11_Studies", "None", strata_df)
    drop_zj_tau, drop_zj_fit = np.nan, {}
    for sid in strata_df["study_id"].unique():
        t_i, f_i = _record_loo(f"LOO_drop_{sid}", str(sid), strata_df[strata_df["study_id"] != sid])
        if sid == "ZJ2020":
            drop_zj_tau, drop_zj_fit = t_i, f_i

    # Exact-9 subset (excluding summary-rate JS6_2024 & BJ8_2025) WITH FREE tau_ab RE-OPTIMIZATION!
    exact_df = strata_df[strata_df["data_grade"] == "exact_multicutoff"].copy()
    tau_exact9, exact_fit = _record_loo("Exact_9_Studies", "JS6_2024,BJ8_2025", exact_df)
    # Exact-8 subset (also dropping ZJ2020)
    tau_exact8, exact8_fit = _record_loo("Exact_8_Drop_ZJ2020", "JS6_2024,BJ8_2025,ZJ2020", exact_df[exact_df["study_id"] != "ZJ2020"])
    # JS6 vaccine-excluded sensitivity
    tau_js6vax, js6vax_fit = _record_loo("JS6_VaxExcluded_Sens", "None (JS6 >=80 vax-excluded >=3y)", strata_vax_df)

    loo_df = pd.DataFrame(loo_rows)

    # 3. Pooled within-study dispersion across full-lifespan 4/5-bin exact studies (ZJ2020, HZ2023, SHP2024)
    st_uniq = strata_df[strata_df["study_id"].isin(["ZJ2020", "HZ2023", "SHP2024"])].drop_duplicates("study_id")
    w_sig = 1.0 / (st_uniq["se_sigma_study"].to_numpy() ** 2)
    sigma_pool = float(np.sum(w_sig * st_uniq["sigma_study"].to_numpy()) / np.sum(w_sig))

    # 4. Bimodal mixture component weight strictly at age_mid >= 5.0 (Item 7 fix)
    post5 = strata_df[(strata_df["age_mid"] >= 5.0) & strata_df["omega_boost_pct"].notna()].copy()
    omega_pre_phsm_ge5 = float(post5.loc[post5["epi_phase"] != "Resurgence_2023_2025", "omega_boost_pct"].median())
    omega_resurg_ge5 = float(post5.loc[post5["epi_phase"] == "Resurgence_2023_2025", "omega_boost_pct"].median())

    ge80_comp_df, ge80_meta = build_high_titer_ge80_comparison(
        strata_df, strata_vax_df, main_fit, tau_ab_hat, sigma_pool,
        mu_boost, sigma_boost, omega_pre_phsm_ge5, omega_resurg_ge5,
    )

    # 5. Serial paired surveys summary (Item 6)
    serial_df, serial_meta = build_serial_surveys_summary()

    # 6. Hangzhou post-dose interval decay reference (>50 U/mL; Item 5)
    hz_df = pd.read_csv(TABLES / "ch4_hangzhou_serology_2021_2024.csv")
    hz_iv = hz_df[(hz_df["stratum_type"] == "dose_interval") & (hz_df["stratum"] != "Unvaccinated")].copy()
    iv_mid = {"<1": 0.5, "1~": 1.5, "2~": 2.5, "≥3": 4.0}
    hz_iv["t_mid"] = hz_iv["stratum"].map(iv_mid)
    hz_n_tot = int(hz_iv["tested"].sum())
    hz_n_longest2 = int(hz_iv.loc[hz_iv["stratum"].isin(["2~", "≥3"]), "tested"].sum())
    assert hz_n_tot == 870 and hz_n_longest2 == 24, (hz_n_tot, hz_n_longest2)

    hz_mus, hz_ses = [], []
    for _, r in hz_iv.iterrows():
        p_i = float(r["positive"]) / float(r["tested"])
        z_i = float(stats.norm.ppf(1.0 - p_i))
        m_i = math.log(50.0) - sigma_pool * z_i
        s_i = (sigma_pool / float(stats.norm.pdf(z_i))) * math.sqrt(p_i * (1.0 - p_i) / float(r["tested"]))
        hz_mus.append(m_i)
        hz_ses.append(s_i)
    hz_w = 1.0 / (np.asarray(hz_ses) ** 2)
    t_vec = hz_iv["t_mid"].to_numpy()
    X_hz = np.column_stack([np.ones(len(t_vec)), t_vec])
    beta_hz = np.linalg.solve(X_hz.T @ (hz_w[:, None] * X_hz), X_hz.T @ (hz_w * np.asarray(hz_mus)))
    cov_hz = np.linalg.inv(X_hz.T @ (hz_w[:, None] * X_hz))
    hz_slope = float(beta_hz[1])
    hz_slope_se = float(math.sqrt(cov_hz[1, 1]))
    hz_ci95_wald = [hz_slope - Z_975 * hz_slope_se, hz_slope + Z_975 * hz_slope_se]
    t_hz_df2 = float(stats.t.ppf(0.975, df=len(t_vec) - 2))
    hz_ci95_t = [hz_slope - t_hz_df2 * hz_slope_se, hz_slope + t_hz_df2 * hz_slope_se]
    hz_p_wald = float(2.0 * (1.0 - stats.norm.cdf(abs(hz_slope / hz_slope_se))))

    # 7. Curve-shape comparison with S3 China single-age cohort model (1..14y; Item 5: NOT external validation!)
    s3_coh = pd.read_csv(S3_DIR / "pertussis_selected_single_age_cohorts.csv")
    s3_chn = s3_coh[(s3_coh["country"] == "CHN") & (s3_coh["observation_year"] == 2023)].sort_values("age")
    chn_ages = s3_chn["age"].to_numpy(dtype=np.float64)
    B_1_14 = build_immunological_basis(chn_ages, tau_ab_hat)
    X_1_14 = np.column_stack([np.ones(len(chn_ages)), B_1_14, np.zeros(len(chn_ages)), np.zeros(len(chn_ages))])
    mu_1_14 = X_1_14 @ main_fit["beta"]
    pred_lt5_1_14 = stats.norm.cdf((math.log(5.0) - mu_1_14) / sigma_pool) * 100.0
    s3_gap_1_14 = s3_chn["gap_waning_strict"].to_numpy(dtype=np.float64) * 100.0
    r_s3_shape = float(np.corrcoef(pred_lt5_1_14, s3_gap_1_14)[0, 1])

    # 8. Smooth lifespan curves across [0.08, 60] years with TRUE CRVE 95% CI bands (Item 4 / Fig 4-11 fix!)
    age_grid = np.unique(np.round(np.concatenate([
        np.linspace(0.08, 2.0, 40),
        np.linspace(2.0, 15.0, 66),
        np.linspace(15.0, 60.0, 46),
    ]), 4))
    smooth_post5 = 1.0 / (1.0 + np.exp(-(age_grid - 5.0) / 0.8))
    curve_rows: List[Dict[str, object]] = []
    t_crit = float(stats.t.ppf(0.975, df=main_fit["df_crve"]))
    p_ge80_boost = 1.0 - float(stats.norm.cdf((math.log(80.0) - mu_boost) / sigma_boost))

    for ph_code, ph_cn, mult_res, omega_base in [
        ("Baseline_PreResurg", "常态/抑降基线期（2010—2022年）", 0.0, omega_pre_phsm_ge5 / 100.0),
        ("Resurgence_2023_2025", "百日咳复燃期（2023—2025年）", 1.0, omega_resurg_ge5 / 100.0),
    ]:
        B_g = build_immunological_basis(age_grid, tau_ab_hat)
        Xg = np.column_stack([np.ones(len(age_grid)), B_g, mult_res * smooth_post5, np.zeros_like(age_grid)])
        mu_g = Xg @ main_fit["beta"]
        # True CRVE covariance band (primary, matching Figure 4-11 caption!) + model-based comparison band
        se_crve_g = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Xg, main_fit["cov_crve"], Xg), 1e-14))
        se_mod_g = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Xg, main_fit["cov_model"], Xg), 1e-14))

        mu_lo_crve = mu_g - t_crit * se_crve_g
        mu_hi_crve = mu_g + t_crit * se_crve_g
        mu_lo_mod = mu_g - Z_975 * se_mod_g
        mu_hi_mod = mu_g + Z_975 * se_mod_g

        for i, a_val in enumerate(age_grid):
            m = float(mu_g[i])
            m_lo_c, m_hi_c = float(mu_lo_crve[i]), float(mu_hi_crve[i])
            m_lo_m, m_hi_m = float(mu_lo_mod[i]), float(mu_hi_mod[i])
            w_eff = omega_base * float(smooth_post5[i])
            p_lt5_base = float(stats.norm.cdf((math.log(5.0) - m) / sigma_pool))
            p_ge80_base = float(1.0 - stats.norm.cdf((math.log(80.0) - m) / sigma_pool))
            p_lt5_mix = ((1.0 - w_eff) * p_lt5_base + w_eff * float(stats.norm.cdf((math.log(5.0) - mu_boost) / sigma_boost))) * 100.0
            p_ge80_mix = ((1.0 - w_eff) * p_ge80_base + w_eff * p_ge80_boost) * 100.0

            lt5_lo_crve = float(stats.norm.cdf((math.log(5.0) - m_hi_c) / sigma_pool) * 100.0)
            lt5_hi_crve = float(stats.norm.cdf((math.log(5.0) - m_lo_c) / sigma_pool) * 100.0)
            lt5_lo_mod = float(stats.norm.cdf((math.log(5.0) - m_hi_m) / sigma_pool) * 100.0)
            lt5_hi_mod = float(stats.norm.cdf((math.log(5.0) - m_lo_m) / sigma_pool) * 100.0)

            curve_rows.append({
                "epi_phase": ph_code,
                "phase_label_cn": ph_cn,
                "age_years": float(a_val),
                "mu_pred": round(m, 6),
                "se_mu_crve": round(float(se_crve_g[i]), 6),
                "se_mu_model": round(float(se_mod_g[i]), 6),
                # Primary CI columns now strictly use CRVE (cov_crve, t_crit with df=G-p)
                "mu_ci_lo": round(m_lo_c, 6),
                "mu_ci_hi": round(m_hi_c, 6),
                "mu_ci_lo_crve": round(m_lo_c, 6),
                "mu_ci_hi_crve": round(m_hi_c, 6),
                "mu_ci_lo_model": round(m_lo_m, 6),
                "mu_ci_hi_model": round(m_hi_m, 6),
                "gmt_pred_iu": round(math.exp(m), 4),
                "gmt_ci_lo_iu": round(math.exp(m_lo_c), 4),
                "gmt_ci_hi_iu": round(math.exp(m_hi_c), 4),
                "lt5_pred_pct": round(p_lt5_base * 100.0, 4),
                "lt5_ci_lo_pct": round(lt5_lo_crve, 4),
                "lt5_ci_hi_pct": round(lt5_hi_crve, 4),
                "lt5_ci_lo_crve_pct": round(lt5_lo_crve, 4),
                "lt5_ci_hi_crve_pct": round(lt5_hi_crve, 4),
                "lt5_ci_lo_model_pct": round(lt5_lo_mod, 4),
                "lt5_ci_hi_model_pct": round(lt5_hi_mod, 4),
                "lt20_pred_pct": round(float(stats.norm.cdf((math.log(20.0) - m) / sigma_pool) * 100.0), 4),
                "ge80_unimodal_pct": round(p_ge80_base * 100.0, 4),
                "lt5_mixture_pct": round(p_lt5_mix, 4),
                "ge80_mixture_pct": round(p_ge80_mix, 4),
            })

    # 9. Hierarchical parameters table
    param_names = [
        ("Intercept_Unprimed_Waned", "首剂前及衰减底值基线 β0（log IU/mL）"),
        ("Active_Vax_Surge_Decay", "初免/加强对数滴度跃升幅度 β_vax（峰值增量）"),
        ("Cumulative_Natural_Boost", "大龄累积自然暴露斜率 β_nat（ln(1+(a-3)+/5)）"),
        ("Resurgence_Post5y_Shift", "2023—2025复燃期≥5岁人群均值偏移 γ_res"),
        ("Assay_Serion_Offset", "Serion平台系统标定偏移 δ_Serion"),
    ]
    param_rows: List[Dict[str, object]] = []
    for j, (p_code, p_cn) in enumerate(param_names):
        b_m = float(main_fit["beta"][j])
        se_mod = float(main_fit["se_model"][j])
        se_c = float(main_fit["se_crve"][j])
        p_mod = float(2.0 * (1.0 - stats.norm.cdf(abs(b_m / se_mod))))
        param_rows.append({
            "param_code": p_code,
            "param_label_cn": p_cn,
            "beta_main": round(b_m, 6),
            "se_model_main": round(se_mod, 6),
            "se_crve_main": round(se_c, 6),
            "ci95_lo_model": round(b_m - Z_975 * se_mod, 6),
            "ci95_hi_model": round(b_m + Z_975 * se_mod, 6),
            "ci95_lo_crve": round(b_m - t_crit * se_c, 6),
            "ci95_hi_crve": round(b_m + t_crit * se_c, 6),
            "gmt_ratio_main": round(math.exp(b_m), 4),
            "p_model_main": round(p_mod, 6),
            "p_crve_main": round(float(main_fit["p_crve"][j]), 6),
            "beta_exact_sens": round(float(exact_fit["beta"][j]), 6),
            "se_model_exact_sens": round(float(exact_fit["se_model"][j]), 6),
            "se_crve_exact_sens": round(float(exact_fit["se_crve"][j]), 6),
            "p_crve_exact_sens": round(float(exact_fit["p_crve"][j]), 6),
            "beta_drop_zj2020": round(float(drop_zj_fit["beta"][j]), 6),
            "se_crve_drop_zj2020": round(float(drop_zj_fit["se_crve"][j]), 6),
            "p_crve_drop_zj2020": round(float(drop_zj_fit["p_crve"][j]), 6),
        })

    summary_meta = {
        "ecdc_mu_boost": round(mu_boost, 6),
        "ecdc_gmt_boost_iu": round(math.exp(mu_boost), 2),
        "ecdc_sigma_boost": round(sigma_boost, 6),
        "tau_ab_years": round(tau_ab_hat, 6),
        "log_titer_vax_component_halving_yr": round(log_titer_halving_yr, 6),
        "log_titer_vax_component_halving_definition": (
            "横断面年龄曲线上疫苗相关对数滴度分量 β_vax*exp(-(a-1.6)+/τ_ab) 的半减时间（τ_ab*ln2），"
            "非个体抗体浓度半衰期；经此时间后对数增量减半、对应几何均值乘数由 exp(β_vax) 降至 exp(β_vax/2)"
        ),
        "vax_component_peak_gmt_multiplier": round(peak_gmt_mult, 4),
        "vax_component_gmt_multiplier_after_one_log_halving": round(half_log_gmt_mult, 4),
        "vax_component_gmt_fold_drop_per_log_halving": round(peak_gmt_mult / half_log_gmt_mult, 4),
        "vax_component_50pct_conc_drop_from_peak_yr": round(conc_halving_from_peak_yr, 4),
        "sigma_pool": round(sigma_pool, 6),
        "N_strata_main": int(main_fit["N_obs"]),
        "G_cohorts_main": int(main_fit["G_clusters"]),
        "df_crve_main": int(main_fit["df_crve"]),
        "t_crit_crve_main": round(t_crit, 6),
        "curve_ci_method_primary": "CRVE_t_df_G_minus_p (cov_crve; model-based Wald bands stored in *_model columns)",
        "tau2_between_main": round(float(main_fit["tau2_hat"]), 6),
        "tau2_null_main": round(float(main_fit["tau2_null"]), 6),
        "r2_between_pct_main": round(float(main_fit["r2_between_pct"]), 4),
        "r2_marginal_pct_main": round(float(main_fit["r2_marginal_pct"]), 4),
        "exact9_free_tau_sensitivity": {
            "N_strata": int(exact_fit["N_obs"]),
            "G_cohorts": int(exact_fit["G_clusters"]),
            "tau_ab_years": round(tau_exact9, 6),
            "log_titer_vax_component_halving_yr": round(tau_exact9 * math.log(2.0), 6),
            "r2_marginal_pct": round(float(exact_fit["r2_marginal_pct"]), 4),
            "gamma_res": round(float(exact_fit["beta"][3]), 6),
            "gamma_res_se_crve": round(float(exact_fit["se_crve"][3]), 6),
            "gamma_res_p_crve": round(float(exact_fit["p_crve"][3]), 6),
        },
        "loo_drop_zj2020_diagnostic": {
            "G_cohorts": int(drop_zj_fit["G_clusters"]),
            "N_strata": int(drop_zj_fit["N_obs"]),
            "tau_ab_years": round(drop_zj_tau, 6),
            "tau_ab_at_upper_bound": bool(abs(drop_zj_tau - TAU_AB_BOUNDS[1]) < 1e-4),
            "beta_vax": round(float(drop_zj_fit["beta"][1]), 6),
            "gamma_res": round(float(drop_zj_fit["beta"][3]), 6),
            "gamma_res_se_crve": round(float(drop_zj_fit["se_crve"][3]), 6),
            "gamma_res_p_crve": round(float(drop_zj_fit["p_crve"][3]), 6),
            "exact8_drop_zj2020_tau_ab": round(tau_exact8, 6),
            "exact8_drop_zj2020_gamma_res": round(float(exact8_fit["beta"][3]), 6),
            "exact8_drop_zj2020_p_crve": round(float(exact8_fit["p_crve"][3]), 6),
            "interpretation_note": (
                "剔除浙江11市（2020）基线队列并自由重估τ_ab后，复燃期偏移γ_res转为负值且不显著、τ_ab触及6年搜索上界；"
                "提示跨研究时期系数高度依赖单项基线调查，不能单独证实全国复燃期广泛自然暴露，应以同地同试剂重复调查为首要依据。"
            ),
        },
        "js6_vax_excluded_sensitivity": {
            "tau_ab_years": round(tau_js6vax, 6),
            "gamma_res": round(float(js6vax_fit["beta"][3]), 6),
            "gamma_res_p_crve": round(float(js6vax_fit["p_crve"][3]), 6),
        },
        "high_titer_ge80_synthesis": ge80_meta,
        "stage1_gof_summary": stage1_gof_summary,
        "serial_surveys_primary_evidence": serial_meta,
        "hangzhou_postdose_reference": {
            "n_groups": int(len(hz_iv)),
            "n_total_in_4groups": hz_n_tot,
            "n_longest_two_groups": hz_n_longest2,
            "slope_logiu_per_yr": round(hz_slope, 6),
            "slope_se": round(hz_slope_se, 6),
            "slope_ci95_wald": [round(hz_ci95_wald[0], 6), round(hz_ci95_wald[1], 6)],
            "slope_ci95_t_df2": [round(hz_ci95_t[0], 6), round(hz_ci95_t[1], 6)],
            "p_wald": round(hz_p_wald, 6),
            "interpretation_note": "4个末剂间隔组共870人（最长两组仅24人），方向与衰减相容但95%区间跨零，仅作有限外部参照而非独立校验",
        },
        "s3_model_curve_shape_comparison": {
            "pearson_r_ages_1_14": round(r_s3_shape, 6),
            "interpretation_note": (
                "两条预设随年龄衰减模型曲线（第4章潜变量<5 IU/mL曲线与第5章S3出生队列保护缺口曲线）在1～14岁14个年龄点上的形态对照，"
                "不作独立外部临床保护校验，亦不将14个模型点相关P值作为独立统计检验"
            ),
        },
    }
    return summary_meta, pd.DataFrame(param_rows), pd.DataFrame(curve_rows), loo_df, ge80_comp_df, serial_df


# ---------------------------------------------------------------------------
# 5. Cross-National 30-Cohort (20-Country) Deduplicated Threshold Elasticity &
#    Shaanxi Sensitivity Scenario & Clean PT-IgG Age-Stratum Regression
# ---------------------------------------------------------------------------
def run_multicutoff_elasticity_and_calibration() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """
    Item 9: Deduplicate Beijing 2019 (n=735, merging PMC8779665 <5=485/735, >=40=15/735 with
            PMID:35746480/PMC9227865 >=40=15/735, >=100=1/735 into one 5/40/100 batch) ->
            20 countries (18 EU + China + Morocco; 0 Australia), 30 sampling batches, n = 21,780
            (EU18: 18 batches, n = 10,302; China: 11 batches, n = 11,387; Morocco: 1 batch, n = 91).
            Parallel uniform cutoff-lowering spans (100->50 AND 100->40 IU/mL) distinguishing
            cohort medians (IQR), pooled-curve ratios, direct vs interpolated endpoints, and > vs >=.
    Item 8: Shaanxi nominal observation (53/4307 = 1.23%) vs Serion 2008 historical reference stress
            scenario (3.93%) clearly labeled as sensitivity contrast.
    Item 10: Clean PT-IgG age-stratified cutoff regression (486 rows, 41 studies + within-study
             centered slope across 22 multi-cutoff studies), retiring confounded 739-row 23.9% claim.
    """
    cn_country = {
        "Austria (AT)": ("奥地利", "Austria"),
        "Belgium (BE)": ("比利时", "Belgium"),
        "Denmark (DK)": ("丹麦", "Denmark"),
        "Finland (FI)": ("芬兰", "Finland"),
        "France (FR)": ("法国", "France"),
        "Greece (GR)": ("希腊", "Greece"),
        "Hungary (HU)": ("匈牙利", "Hungary"),
        "Ireland (IE)": ("爱尔兰", "Ireland"),
        "Latvia (LV)": ("拉脱维亚", "Latvia"),
        "Lithuania (LT)": ("立陶宛", "Lithuania"),
        "Netherlands (NL)": ("荷兰", "Netherlands"),
        "Norway (NO)": ("挪威", "Norway"),
        "Portugal (PT)": ("葡萄牙", "Portugal"),
        "Romania (RO)": ("罗马尼亚", "Romania"),
        "Slovak Republic (SK)": ("斯洛伐克", "Slovak Republic"),
        "Slovenia (SI)": ("斯洛文尼亚", "Slovenia"),
        "Sweden (SE)": ("瑞典", "Sweden"),
        "United Kingdom (UK)": ("英国", "United Kingdom"),
        "Beijing, China": ("中国北京海淀", "China"),
        "Casablanca, Morocco": ("摩洛哥卡萨布兰卡", "Morocco"),
    }

    cohort_rows: List[Dict[str, object]] = []
    th_df = pd.read_csv(TABLES / "ch1_denovo_thresholds.csv")
    for idx, r in th_df.iterrows():
        loc = str(r["location"])
        per = str(r["period"])
        n = int(r["tested"])
        c_low = float(r["lower_cutoff_ge_IU_mL"])
        ge_low = int(r["ge_lower"])
        ge_100 = int(r["ge_100"])
        pmid_raw = str(r["pmid_or_doi"])

        lbl_cn, country_en = cn_country[loc]
        is_eu18 = pmid_raw == "34001895"
        reg_group = "欧洲18国统一多重检测（40～59岁）" if is_eu18 else (
            "中国多界值成人队列" if country_en == "China" else "其他国际多界值队列"
        )

        # Merge duplicate Beijing 2019 hospital 20-39y adults (n=735) from PMC8779665 + PMID:35746480
        if loc == "Beijing, China" and per == "2019":
            assert n == 735 and ge_low == 15 and ge_100 == 1
            b_vec = [485, 735 - 485 - 15, 15 - 1, 1]  # <5: 485, 5-40: 235, 40-100: 14, >=100: 1
            cut_vec = [5.0, 40.0, 100.0]
            cstr = "5/40/100"
            lbl_cn = f"{lbl_cn}（2019，两篇报道合并去重）"
            src_ref = "PMID:35746480/PMC9227865 + PMID:35062745/PMC8779665"
            op_str = "<5;>=40/>40;>=100"
            direct_cuts = "5,40,100"
        else:
            b_vec = [n - ge_low, ge_low - ge_100, ge_100]
            cut_vec = [c_low, 100.0]
            cstr = f"{int(c_low)}/100"
            if country_en == "China":
                lbl_cn = f"{lbl_cn}（{per}）"
                src_ref = "PMID:35746480/PMC9227865"
                op_str = ">=40/>40;>=100"
            elif is_eu18:
                src_ref = "PMID:34001895/PMC8128873"
                op_str = ">=50;>=100"
            else:
                src_ref = pmid_raw
                op_str = ">=40;>=100"
            direct_cuts = f"{int(c_low)},100"

        jfit = fit_joint_study_censored_lognormal([b_vec], [cut_vec])
        obs_ge40 = ge_low / n * 100.0 if c_low == 40.0 else np.nan
        obs_ge50 = ge_low / n * 100.0 if c_low == 50.0 else np.nan
        obs_ge100 = ge_100 / n * 100.0
        cohort_rows.append({
            "cohort_id": f"TH_{idx+1:02d}",
            "country_en": country_en,
            "region_group": reg_group,
            "cohort_label_cn": lbl_cn,
            "source_ref": src_ref,
            "period": per,
            "age_scope": str(r["age_years"]),
            "N": n,
            "cutoffs_str": cstr,
            "direct_obs_cutoffs_iu": direct_cuts,
            "endpoint_operator": op_str,
            "mu_hat": float(jfit["mus_hat"][0]),
            "se_mu": float(jfit["se_mus"][0]),
            "sigma_hat": float(jfit["sigma_hat"]),
            "se_sigma": float(jfit["se_sigma"]),
            "g2_deviance": round(float(jfit["g2_deviance"]), 4),
            "df_gof": int(jfit["df_gof"]),
            "obs_ge_low_pct": ge_low / n * 100.0,
            "obs_ge40_pct": obs_ge40,
            "obs_ge50_pct": obs_ge50,
            "obs_ge80_pct": np.nan,
            "obs_ge100_pct": obs_ge100,
            "is_direct_50_100": bool(c_low == 50.0),
            "is_direct_40_100": bool(c_low == 40.0),
        })

    # Append 8 non-duplicate Chinese multi-cutoff adult/childbearing cohorts (NO duplicate CN_SY2018_AD!)
    zj = pd.read_csv(TABLES / "ch4_zhejiang_serology_2020.csv")
    zj_ad = zj[zj["age_group_raw"].isin(["15–19", "20–29", "30–39", "40–59"])]
    n_zj = int(zj_ad["tested"].sum())
    lt5_zj, ge20_zj, ge80_zj, ge100_zj = (
        int(zj_ad["anti_pt_lt5_n"].sum()), int(zj_ad["anti_pt_ge20_n"].sum()),
        int(zj_ad["anti_pt_ge80_n"].sum()), int(zj_ad["anti_pt_ge100_n"].sum()),
    )

    hz = pd.read_csv(TABLES / "ch4_huzhou_serology_2024.csv")
    hz_ad = hz[hz["age_group"].isin(["20-29Y", "30-39Y", "40-49Y", "≥50Y"])]
    n_hz = int(hz_ad["sample_n"].sum())
    lt5_hz, ge40_hz, ge100_hz = (
        int(hz_ad["anti_pt_lt5_n"].sum()), int(hz_ad["anti_pt_ge40_n"].sum()), int(hz_ad["anti_pt_ge100_n"].sum())
    )

    sx = pd.read_csv(TABLES / "ch4_shaanxi_serology_2017.csv")
    sx_tot = sx[sx["age_group_raw"] == "Total"].iloc[0]
    n_sx = int(sx_tot["tested"])
    bins_sx = [int(sx_tot["anti_pt_lt40_n"]), int(sx_tot["anti_pt_40_100_n"]), int(sx_tot["anti_pt_ge100_n"])]
    assert bins_sx[2] == 53 and n_sx == 4307

    cq = pd.read_csv(TABLES / "ch4_chongqing_serology_2015_fulltext.csv")
    cq_ad = cq[cq["age_group_raw"].isin(["15–19", "≥20"])]
    b1_cq = int(cq_ad.loc[cq_ad["antibody_category"] == "negative", "positive"].sum())
    b2_cq = int(cq_ad.loc[cq_ad["antibody_category"] == "intermediate", "positive"].sum())
    b3_cq = int(cq_ad.loc[cq_ad["antibody_category"] == "recent_infection", "positive"].sum())
    n_cq = b1_cq + b2_cq + b3_cq

    jsa = pd.read_csv(TABLES / "ch4_jiangsu_adult_serology_2018_2021.csv")
    n_jsa = int(jsa["sample_n"].sum())
    ge40_jsa, ge100_jsa = int(jsa["anti_pt_ge40_n"].sum()), int(jsa["anti_pt_ge100_n"].sum())

    zz = pd.read_csv(TABLES / "ch4_zhengzhou_serology_2011.csv")
    zz_ad = zz[zz["age_group_raw"].isin(["21–30", "31–40", "41–60", "≥61"])]
    b1_zz = int(zz_ad.loc[zz_ad["antibody_category"] == "0_to_30", "positive"].sum())
    b2_zz = int(zz_ad.loc[zz_ad["antibody_category"] == "30_to_80", "positive"].sum())
    b3_zz = int(zz_ad.loc[zz_ad["antibody_category"] == "ge80", "positive"].sum())
    n_zz = b1_zz + b2_zz + b3_zz

    gd = pd.read_csv(TABLES / "ch4_guangdong_serology_2010.csv")
    gd_ad = gd[gd["age_group"].isin(["20-30y", "31-40y", "41-50y", "gt51y"])]
    b1_gd = int(gd_ad.loc[gd_ad["published_band_label"] == "<30 IU/mL", "numerator"].sum())
    ge30_gd = int(gd_ad.loc[gd_ad["published_band_label"] == "published >=30 IU/mL column", "numerator"].sum())
    b3_gd = int(gd_ad.loc[gd_ad["published_band_label"] == ">=100 IU/mL", "numerator"].sum())
    b2_gd = ge30_gd - b3_gd
    n_gd = b1_gd + b2_gd + b3_gd
    assert n_gd == int(gd_ad.drop_duplicates("age_group")["sample_n"].sum())

    cn_extra = [
        ("CN_ZJ2020_AD", "中国浙江11市（2020，15～59岁）", "S87/PMC9581792", "2020", "15–59", n_zj,
         "5/20/80/100", "5,20,80,100", "<5;>=20;>=80;>=100",
         [lt5_zj, n_zj - lt5_zj - ge20_zj, ge20_zj - ge80_zj, ge80_zj - ge100_zj, ge100_zj], [5.0, 20.0, 80.0, 100.0],
         np.nan, np.nan, ge80_zj / n_zj * 100.0, ge100_zj / n_zj * 100.0, False),
        ("CN_HZ2023_AD", "中国浙江湖州（2023，≥20岁）", "S72/ch4_huzhou_serology_2024", "2023", "≥20", n_hz,
         "5/40/100", "5,40,100", "<5;>=40;>=100",
         [lt5_hz, n_hz - lt5_hz - ge40_hz, ge40_hz - ge100_hz, ge100_hz], [5.0, 40.0, 100.0],
         ge40_hz / n_hz * 100.0, ge40_hz / n_hz * 100.0, np.nan, ge100_hz / n_hz * 100.0, True),
        ("CN_SX2017_AD", "中国陕西30点（2017，18～59岁）", "S86/ch4_shaanxi_serology_2017", "2017", "18–59", n_sx,
         "40/100", "40,100", "<40;>=40;>=100",
         bins_sx, [40.0, 100.0],
         (bins_sx[1] + bins_sx[2]) / n_sx * 100.0, (bins_sx[1] + bins_sx[2]) / n_sx * 100.0, np.nan, bins_sx[2] / n_sx * 100.0, True),
        ("CN_CQ2015_AD", "中国重庆6区县（2015，≥15岁）", "S88/ch4_chongqing_serology_2015", "2015", "≥15", n_cq,
         "40/100", "40,100", "<40;>=40;>100",
         [b1_cq, b2_cq, b3_cq], [40.0, 100.0],
         (b2_cq + b3_cq) / n_cq * 100.0, (b2_cq + b3_cq) / n_cq * 100.0, np.nan, b3_cq / n_cq * 100.0, True),
        ("CN_JSA2020_AD", "中国江苏两市（2018—2021，≥15岁）", "S50/PMID:36530663", "2018–2021", "≥15", n_jsa,
         "40/100", "40,100", "<40;>=40;>=100",
         [n_jsa - ge40_jsa, ge40_jsa - ge100_jsa, ge100_jsa], [40.0, 100.0],
         ge40_jsa / n_jsa * 100.0, ge40_jsa / n_jsa * 100.0, np.nan, ge100_jsa / n_jsa * 100.0, True),
        ("CN_ZZ2011_AD", "中国河南郑州（2011，≥21岁）", "S89/ch4_zhengzhou_serology_2011", "2011", "≥21", n_zz,
         "30/80", "30,80", "0-30;30-80;>=80",
         [b1_zz, b2_zz, b3_zz], [30.0, 80.0],
         (b2_zz + b3_zz) / n_zz * 100.0, np.nan, b3_zz / n_zz * 100.0, np.nan, False),
        ("CN_GD2010_AD", "中国广东全省（2010，≥20岁）", "S65/ch4_guangdong_serology_2010", "2010", "≥20", n_gd,
         "30/100", "30,100", "<30;>=30;>=100",
         [b1_gd, b2_gd, b3_gd], [30.0, 100.0],
         (b2_gd + b3_gd) / n_gd * 100.0, np.nan, np.nan, b3_gd / n_gd * 100.0, False),
        ("CN_SHP2024", "中国上海孕晚期（2024）", "sinomed:2026426223", "2024", "孕晚期", 556,
         "5/40/100", "5,40,100", "<5;>40;>100",
         [139, 388, 26, 3], [5.0, 40.0, 100.0],
         29 / 556 * 100.0, 29 / 556 * 100.0, np.nan, 3 / 556 * 100.0, True),
    ]

    for cid, clbl, sref, per, ascope, n_v, cstr, dcuts, op_str, b_vec, cut_vec, obs_lo, obs_40, obs_80, obs_100, dir40 in cn_extra:
        jfit = fit_joint_study_censored_lognormal([b_vec], [cut_vec])
        cohort_rows.append({
            "cohort_id": cid,
            "country_en": "China",
            "region_group": "中国多界值成人队列",
            "cohort_label_cn": clbl,
            "source_ref": sref,
            "period": per,
            "age_scope": ascope,
            "N": n_v,
            "cutoffs_str": cstr,
            "direct_obs_cutoffs_iu": dcuts,
            "endpoint_operator": op_str,
            "mu_hat": float(jfit["mus_hat"][0]),
            "se_mu": float(jfit["se_mus"][0]),
            "sigma_hat": float(jfit["sigma_hat"]),
            "se_sigma": float(jfit["se_sigma"]),
            "g2_deviance": round(float(jfit["g2_deviance"]), 4),
            "df_gof": int(jfit["df_gof"]),
            "obs_ge_low_pct": obs_lo,
            "obs_ge40_pct": obs_40,
            "obs_ge50_pct": np.nan,
            "obs_ge80_pct": obs_80,
            "obs_ge100_pct": obs_100,
            "is_direct_50_100": False,
            "is_direct_40_100": dir40,
        })

    cohorts_df = pd.DataFrame(cohort_rows)
    assert len(cohorts_df) == 30, f"Expected 30 deduplicated cohorts, got {len(cohorts_df)}"
    assert int(cohorts_df["N"].sum()) == 21780, f"Expected N=21780, got {int(cohorts_df['N'].sum())}"
    countries_20 = sorted(cohorts_df["country_en"].unique().tolist())
    assert len(countries_20) == 20 and "Australia" not in countries_20, countries_20

    for c_eval in [20, 30, 40, 50, 80, 100]:
        cohorts_df[f"pred_ge{c_eval}_pct"] = (
            1.0 - stats.norm.cdf((math.log(float(c_eval)) - cohorts_df["mu_hat"]) / cohorts_df["sigma_hat"])
        ) * 100.0
    cohorts_df["inflation_50_vs_100"] = cohorts_df["pred_ge50_pct"] / np.maximum(cohorts_df["pred_ge100_pct"], 1e-6)
    cohorts_df["inflation_40_vs_100"] = cohorts_df["pred_ge40_pct"] / np.maximum(cohorts_df["pred_ge100_pct"], 1e-6)
    cohorts_df["inflation_20_vs_100"] = cohorts_df["pred_ge20_pct"] / np.maximum(cohorts_df["pred_ge100_pct"], 1e-6)
    cohorts_df["obs_inflation_50_vs_100"] = np.where(
        cohorts_df["is_direct_50_100"],
        cohorts_df["obs_ge50_pct"] / np.maximum(cohorts_df["obs_ge100_pct"], 1e-9),
        np.nan,
    )
    cohorts_df["obs_inflation_40_vs_100"] = np.where(
        cohorts_df["is_direct_40_100"],
        cohorts_df["obs_ge40_pct"] / np.maximum(cohorts_df["obs_ge100_pct"], 1e-9),
        np.nan,
    )
    cohorts_df["inflation_50_vs_100_basis"] = np.where(
        cohorts_df["is_direct_50_100"], "direct_observed_endpoints_fitted", "model_interpolated_endpoint"
    )
    cohorts_df["inflation_40_vs_100_basis"] = np.where(
        cohorts_df["is_direct_40_100"], "direct_observed_endpoints_fitted", "model_interpolated_endpoint"
    )
    z70 = (math.log(70.0) - cohorts_df["mu_hat"]) / cohorts_df["sigma_hat"]
    cohorts_df["cutoff_elasticity_c70"] = stats.norm.pdf(z70) / (
        cohorts_df["sigma_hat"] * np.maximum(1.0 - stats.norm.cdf(z70), 1e-9)
    )

    eu_sub = cohorts_df[cohorts_df["region_group"] == "欧洲18国统一多重检测（40～59岁）"]
    cn_sub = cohorts_df[cohorts_df["region_group"] == "中国多界值成人队列"]
    assert len(eu_sub) == 18 and int(eu_sub["N"].sum()) == 10302
    assert len(cn_sub) == 11 and int(cn_sub["N"].sum()) == 11387

    def reml_pool_1d(vals: np.ndarray, ses: np.ndarray) -> Tuple[float, float, float]:
        res = fit_two_level_reml_crve(vals, ses ** 2, np.ones((len(vals), 1)), np.arange(len(vals)))
        return float(res["beta"][0]), float(res["se_model"][0]), float(res["tau_hat"])

    mu_eu, se_eu, tau_eu = reml_pool_1d(eu_sub["mu_hat"].to_numpy(), eu_sub["se_mu"].to_numpy())
    sig_eu, _, _ = reml_pool_1d(eu_sub["sigma_hat"].to_numpy(), eu_sub["se_sigma"].to_numpy())

    mu_cn, se_cn, tau_cn = reml_pool_1d(cn_sub["mu_hat"].to_numpy(), cn_sub["se_mu"].to_numpy())
    sig_cn, _, _ = reml_pool_1d(cn_sub["sigma_hat"].to_numpy(), cn_sub["se_sigma"].to_numpy())

    # Pooled curve point predictions at 100, 50, 40, 20 IU/mL
    def _pred_p(mu_v: float, sg_v: float, c_iu: float) -> float:
        return float((1.0 - stats.norm.cdf((math.log(c_iu) - mu_v) / sg_v)) * 100.0)

    eu_p100, eu_p50, eu_p40, eu_p20 = (_pred_p(mu_eu, sig_eu, c) for c in (100.0, 50.0, 40.0, 20.0))
    cn_p100, cn_p50, cn_p40, cn_p20 = (_pred_p(mu_cn, sig_cn, c) for c in (100.0, 50.0, 40.0, 20.0))

    # Item 8: Shaanxi nominal observation vs historical Serion 2008 reference stress scenario
    ecdc_th = pd.read_csv(TABLES / "ch4_ecdc_measurement_thresholds.csv")
    ser_row = ecdc_th[ecdc_th["scenario"] == "historical_Serion_2008"].iloc[0]
    jfit_sx_nom = fit_joint_study_censored_lognormal([bins_sx], [[40.0, 100.0]])
    jfit_sx_cal = fit_joint_study_censored_lognormal(
        [bins_sx], [[float(ser_row["source_threshold_40"]), float(ser_row["source_threshold_100"])]]
    )

    c_grid = np.linspace(15.0, 125.0, 111)
    elast_rows: List[Dict[str, object]] = []
    for arch_id, arch_cn, role_str, mu_a, se_a, sig_a in [
        ("EU18_Pooled_40_59y", "欧洲18国40～59岁潜变量合并曲线（n=10 302）", "pooled_multicutoff_eu18", mu_eu, se_eu, sig_eu),
        ("China_11Cohort_Adult", "中国11项成人队列潜变量合并曲线（n=11 387）", "pooled_multicutoff_china11_dedup", mu_cn, se_cn, sig_cn),
        ("Shaanxi_Nominal", "陕西成人名义观测标定曲线（53/4307=1.23%，40/100 IU/mL）", "nominal_observation",
         float(jfit_sx_nom["mus_hat"][0]), float(jfit_sx_nom["se_mus"][0]), float(jfit_sx_nom["sigma_hat"])),
        ("Shaanxi_Serion_Calibrated", "陕西成人Serion 2008历史参考换算敏感性情景（非2017批次实测校准）",
         "historical_serion_2008_sensitivity_scenario",
         float(jfit_sx_cal["mus_hat"][0]), float(jfit_sx_cal["se_mus"][0]), float(jfit_sx_cal["sigma_hat"])),
    ]:
        for c_val in c_grid:
            lc = math.log(float(c_val))
            p_mid = (1.0 - stats.norm.cdf((lc - mu_a) / sig_a)) * 100.0
            p_lo = (1.0 - stats.norm.cdf((lc - (mu_a - Z_975 * se_a)) / sig_a)) * 100.0
            p_hi = (1.0 - stats.norm.cdf((lc - (mu_a + Z_975 * se_a)) / sig_a)) * 100.0
            elast_rows.append({
                "curve_id": arch_id,
                "curve_label_cn": arch_cn,
                "scenario_role": role_str,
                "cutoff_iu_ml": float(c_val),
                "pos_pred_pct": round(float(p_mid), 5),
                "pos_ci_lo_pct": round(float(p_lo), 5),
                "pos_ci_hi_pct": round(float(p_hi), 5),
            })

    # Item 10: Clean deduplicated explicit WHO IU/mL PT-IgG age-stratified cutoff regression
    # (399 rows, 35 studies; 21 multi-cutoff studies) after full-text workbook verification.
    wb = pd.read_csv(TABLES / "ch4_user_serology_observations.csv")
    wb = wb[~wb["study_id"].isin(["PM-22", "CNKI-107", "CNKI-86", "CNKI-71"])].copy()
    wb_iu = wb[wb["criterion_raw"].astype(str).str.contains(r"(?<![A-Za-z-])IU/m", case=False, na=False, regex=True)].copy()
    wb_iu["cutoff_num"] = wb_iu["criterion_raw"].astype(str).str.extract(r"([0-9]+(?:\.[0-9]+)?)")[0].astype(float)
    wb_iu["rate_num"] = pd.to_numeric(wb_iu["positive_rate_raw"], errors="coerce")
    wb_iu["n_num"] = pd.to_numeric(wb_iu["sample_size_raw"], errors="coerce")
    wb_pt_age = wb_iu[
        (wb_iu["target_raw"] == "PT-IgG")
        & (wb_iu["group_raw"] == "Age")
        & wb_iu["cutoff_num"].notna() & wb_iu["rate_num"].notna()
        & (wb_iu["rate_num"] > 0.0) & (wb_iu["rate_num"] < 1.0)
        & wb_iu["n_num"].notna() & (wb_iu["n_num"] >= 30)
    ].copy()
    assert len(wb_pt_age) == 399 and wb_pt_age["study_id"].nunique() == 35, (len(wb_pt_age), wb_pt_age["study_id"].nunique())

    z_wb = stats.norm.ppf(1.0 - wb_pt_age["rate_num"].to_numpy())
    p_wb = wb_pt_age["rate_num"].to_numpy()
    v_wb = (p_wb * (1.0 - p_wb) / wb_pt_age["n_num"].to_numpy()) / np.maximum(stats.norm.pdf(z_wb) ** 2, 1e-8)
    lnc_wb = np.log(wb_pt_age["cutoff_num"].to_numpy())
    X_wb = np.column_stack([np.ones(len(wb_pt_age)), lnc_wb])
    wb_reml = fit_two_level_reml_crve(z_wb, v_wb, X_wb, wb_pt_age["study_id"].to_numpy())
    inv_sig_wb = float(wb_reml["beta"][1])

    # Within-study centered cutoff effect across the 22 multi-cutoff PT-IgG studies (unconfounded by between-study differences)
    wb_pt_age["lnc"] = lnc_wb
    wb_pt_age["lnc_within"] = wb_pt_age["lnc"] - wb_pt_age.groupby("study_id")["lnc"].transform("mean")
    wb_pt_age["lnc_between"] = wb_pt_age.groupby("study_id")["lnc"].transform("mean")
    X_wb_decomp = np.column_stack([np.ones(len(wb_pt_age)), wb_pt_age["lnc_within"].to_numpy(), wb_pt_age["lnc_between"].to_numpy()])
    wb_decomp = fit_two_level_reml_crve(z_wb, v_wb, X_wb_decomp, wb_pt_age["study_id"].to_numpy())

    n_cuts_per_st = wb_pt_age.groupby("study_id")["cutoff_num"].nunique()
    multi_st_ids = n_cuts_per_st[n_cuts_per_st >= 2].index
    wb_multi = wb_pt_age[wb_pt_age["study_id"].isin(multi_st_ids)].copy()
    z_wm = stats.norm.ppf(1.0 - wb_multi["rate_num"].to_numpy())
    p_wm = wb_multi["rate_num"].to_numpy()
    v_wm = (p_wm * (1.0 - p_wm) / wb_multi["n_num"].to_numpy()) / np.maximum(stats.norm.pdf(z_wm) ** 2, 1e-8)
    X_wm = np.column_stack([np.ones(len(wb_multi)), wb_multi["lnc_within"].to_numpy()])
    wb_multi_reml = fit_two_level_reml_crve(z_wm, v_wm, X_wm, wb_multi["study_id"].to_numpy())

    def _med_iqr(sr: pd.Series) -> Tuple[float, List[float]]:
        s = sr.dropna()
        return round(float(s.median()), 4), [round(float(s.quantile(0.25)), 4), round(float(s.quantile(0.75)), 4)]

    eu_med50, eu_iqr50 = _med_iqr(eu_sub["inflation_50_vs_100"])
    eu_med40, eu_iqr40 = _med_iqr(eu_sub["inflation_40_vs_100"])
    eu_med20, eu_iqr20 = _med_iqr(eu_sub["inflation_20_vs_100"])
    eu_obs_med50, eu_obs_iqr50 = _med_iqr(eu_sub["obs_inflation_50_vs_100"])

    cn_med50, cn_iqr50 = _med_iqr(cn_sub["inflation_50_vs_100"])
    cn_med40, cn_iqr40 = _med_iqr(cn_sub["inflation_40_vs_100"])
    cn_med20, cn_iqr20 = _med_iqr(cn_sub["inflation_20_vs_100"])
    cn_obs_med40, cn_obs_iqr40 = _med_iqr(cn_sub["obs_inflation_40_vs_100"])

    elast_meta = {
        "n_multicutoff_countries_total": len(countries_20),
        "country_list_20": countries_20,
        "contains_australia": False,
        "n_multicutoff_cohorts_total": int(len(cohorts_df)),
        "n_subjects_multicutoff_total": int(cohorts_df["N"].sum()),
        "n_eu18_cohorts": int(len(eu_sub)),
        "n_eu18_subjects": int(eu_sub["N"].sum()),
        "n_chinese_adult_cohorts": int(len(cn_sub)),
        "n_chinese_adult_subjects": int(cn_sub["N"].sum()),
        "n_morocco_cohorts": 1,
        "n_morocco_subjects": 91,
        "dedup_note": (
            "合并同一医院2019年20～39岁体检样本（n=735，PMC8779665 [<5: 485, >=40: 15] 与 PMID:35746480/PMC9227865 "
            "[>=40: 15, >=100: 1]）为单个5/40/100 IU/mL采样批次，删除重复项CN_SY2018_AD；共20国（欧洲18国+中国+摩洛哥，不含澳大利亚）30批21,780人"
        ),
        "eu18_mu_pooled": round(mu_eu, 6),
        "eu18_se_mu": round(se_eu, 6),
        "eu18_tau_mu": round(tau_eu, 6),
        "eu18_sigma_pooled": round(sig_eu, 6),
        "eu18_pred_ge100_pct": round(eu_p100, 4),
        "eu18_pred_ge50_pct": round(eu_p50, 4),
        "eu18_pred_ge40_pct": round(eu_p40, 4),
        "eu18_pred_ge20_pct": round(eu_p20, 4),
        "eu18_uniform_spans": {
            "100_to_50": {
                "endpoint_status": "direct_observed_50_and_100 (n=18 cohorts, >=50/>=100)",
                "cohort_median_fitted": eu_med50,
                "cohort_iqr_fitted": eu_iqr50,
                "cohort_median_direct_obs": eu_obs_med50,
                "cohort_iqr_direct_obs": eu_obs_iqr50,
                "pooled_curve_ratio": round(eu_p50 / eu_p100, 4),
            },
            "100_to_40": {
                "endpoint_status": "model_interpolated_40_from_50_100 (n=0 direct at 40)",
                "cohort_median_fitted": eu_med40,
                "cohort_iqr_fitted": eu_iqr40,
                "pooled_curve_ratio": round(eu_p40 / eu_p100, 4),
            },
            "100_to_20": {
                "endpoint_status": "model_extrapolated_20",
                "cohort_median_fitted": eu_med20,
                "cohort_iqr_fitted": eu_iqr20,
                "pooled_curve_ratio": round(eu_p20 / eu_p100, 4),
            },
        },
        "cn_adult_mu_pooled": round(mu_cn, 6),
        "cn_adult_se_mu": round(se_cn, 6),
        "cn_adult_tau_mu": round(tau_cn, 6),
        "cn_adult_sigma_pooled": round(sig_cn, 6),
        "cn_pred_ge100_pct": round(cn_p100, 4),
        "cn_pred_ge50_pct": round(cn_p50, 4),
        "cn_pred_ge40_pct": round(cn_p40, 4),
        "cn_pred_ge20_pct": round(cn_p20, 4),
        "cn_uniform_spans": {
            "100_to_50": {
                "endpoint_status": "model_interpolated_50 (n=0 direct at 50; 11 Chinese batches)",
                "cohort_median_fitted": cn_med50,
                "cohort_iqr_fitted": cn_iqr50,
                "pooled_curve_ratio": round(cn_p50 / cn_p100, 4),
            },
            "100_to_40": {
                "endpoint_status": "8/11 direct observed at 40 & 100 (note CQ2015 >100, SHP2024 >40/>100); 3/11 interpolated",
                "cohort_median_fitted": cn_med40,
                "cohort_iqr_fitted": cn_iqr40,
                "cohort_median_direct_obs_n8": cn_obs_med40,
                "cohort_iqr_direct_obs_n8": cn_obs_iqr40,
                "pooled_curve_ratio": round(cn_p40 / cn_p100, 4),
            },
            "100_to_20": {
                "endpoint_status": "1/11 direct at 20 (ZJ2020); 10/11 extrapolated",
                "cohort_median_fitted": cn_med20,
                "cohort_iqr_fitted": cn_iqr20,
                "pooled_curve_ratio": round(cn_p20 / cn_p100, 4),
            },
        },
        "eu_vs_cn_comparability_caveat": (
            "即使统一降阈跨度（100→50与100→40 IU/mL），欧洲18国为40～59岁统一多重检测，中国11批含青少年、体检成人及孕妇"
            "且跨多种ELISA平台，且部分队列存在>与≥端点差异，不能据此归因为纯粹地域效应"
        ),
        "shaanxi_sensitivity_contrast": {
            "obs_ge100_n": 53,
            "obs_N": 4307,
            "obs_ge100_pct": round(53.0 / 4307.0 * 100.0, 4),
            "mu_nominal": round(float(jfit_sx_nom["mus_hat"][0]), 6),
            "sigma_nominal": round(float(jfit_sx_nom["sigma_hat"]), 6),
            "pred_ge100_nominal_pct": round(_pred_p(float(jfit_sx_nom["mus_hat"][0]), float(jfit_sx_nom["sigma_hat"]), 100.0), 4),
            "mu_serion2008_sensitivity": round(float(jfit_sx_cal["mus_hat"][0]), 6),
            "sigma_serion2008_sensitivity": round(float(jfit_sx_cal["sigma_hat"]), 6),
            "pred_ge100_serion2008_sensitivity_pct": round(_pred_p(float(jfit_sx_cal["mus_hat"][0]), float(jfit_sx_cal["sigma_hat"]), 100.0), 4),
            "interpretation_boundary": (
                "陕西原始观测始终为53/4307（1.23%）；3.93%系套用德国2008年Serion参考血清历史回归（Riffelmann 2010: y=0.30x+28.4）"
                "所得敏感性情景换算值，缺乏2017年陕西试剂批次实测桥接，不宣称已消除跨平台偏倚"
            ),
        },
        "pt_igg_age_cutoff_regression": {
            "filter_criteria": "dedup AND target_raw == 'PT-IgG' AND group_raw == 'Age' AND strict WHO IU/mL AND N >= 30 AND 0 < rate < 1",
            "n_rows": int(len(wb_pt_age)),
            "n_studies": int(wb_pt_age["study_id"].nunique()),
            "n_multicutoff_studies": int(len(multi_st_ids)),
            "n_multicutoff_rows": int(len(wb_multi)),
            "overall_probit_slope_lnc": round(inv_sig_wb, 6),
            "overall_probit_slope_se_crve": round(float(wb_reml["se_crve"][1]), 6),
            "overall_probit_slope_p_crve": float(wb_reml["p_crve"][1]),
            "within_study_slope_lnc_all41": round(float(wb_decomp["beta"][1]), 6),
            "within_study_slope_se_crve_all41": round(float(wb_decomp["se_crve"][1]), 6),
            "within_study_slope_p_crve_all41": float(wb_decomp["p_crve"][1]),
            "between_study_slope_lnc_all41": round(float(wb_decomp["beta"][2]), 6),
            "within_study_slope_lnc_multi22": round(float(wb_multi_reml["beta"][1]), 6),
            "within_study_slope_se_crve_multi22": round(float(wb_multi_reml["se_crve"][1]), 6),
            "within_study_slope_p_crve_multi22": float(wb_multi_reml["p_crve"][1]),
            "within_study_implied_sigma_multi22": round(1.0 / float(wb_multi_reml["beta"][1]), 4),
            "superseded_by_module_4c_note": (
                "原739行回归混杂靶标缺失/All/复合IgA与全龄重复行，已弃用“界值单因子解释23.9%方差”宣称；"
                "多因素异质性方差分解已由Module 4C 57项独立中国分龄队列（58项去重调查、616年龄层）三水平REML/ML与Shapley分解正式取代，"
                "此处仅保留全文核验后的严格WHO IU/mL抗PT-IgG分龄子集（399行、35项去重研究）及21项多界值研究内斜率作方向性印证"
            ),
        },
    }
    return cohorts_df, pd.DataFrame(elast_rows), elast_meta


def main() -> None:
    mu_boost, sigma_boost = calibrate_ecdc_boosted_component()
    strata_df, gof_df, stage1_gof_summary = build_chinese_lifespan_strata(mu_boost, sigma_boost, js6_rule="full_sample")
    strata_vax_df, _, _ = build_chinese_lifespan_strata(mu_boost, sigma_boost, js6_rule="vax_excluded_ge3y")

    lifespan_meta, param_df, curve_df, loo_df, ge80_comp_df, serial_df = run_lifespan_and_mixture_synthesis(
        strata_df, strata_vax_df, stage1_gof_summary, mu_boost, sigma_boost,
    )
    cohorts_df, elast_df, elast_meta = run_multicutoff_elasticity_and_calibration()

    # Export canonical outputs
    strata_df.to_csv(OUT_DIR / "ch4_m1_chinese_lifespan_strata.csv", index=False)
    gof_df.to_csv(OUT_DIR / "ch4_m1_stage1_gof.csv", index=False)
    param_df.to_csv(OUT_DIR / "ch4_m1_hierarchical_parameters.csv", index=False)
    loo_df.to_csv(OUT_DIR / "ch4_m1_loo_sensitivity.csv", index=False)
    curve_df.to_csv(OUT_DIR / "ch4_m1_lifespan_predicted_curves.csv", index=False)
    ge80_comp_df.to_csv(OUT_DIR / "ch4_m1_high_titer_ge80_comparison.csv", index=False)
    serial_df.to_csv(OUT_DIR / "ch4_m1_serial_surveys_summary.csv", index=False)
    cohorts_df.to_csv(OUT_DIR / "ch4_m1_multicutoff_30cohorts.csv", index=False)
    elast_df.to_csv(OUT_DIR / "ch4_m1_threshold_elasticity_curves.csv", index=False)

    # Remove stale pre-deduplication 31-cohort CSV so Wave 1B cannot accidentally read duplicate data
    stale_31 = OUT_DIR / "ch4_m1_multicutoff_31cohorts.csv"
    if stale_31.exists():
        stale_31.unlink()

    full_meta = {"lifespan_model": lifespan_meta, "elasticity_calibration": elast_meta}
    with (OUT_DIR / "ch4_m1_summary_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(full_meta, f, ensure_ascii=False, indent=2)

    print("PASS Module 1 (Refactored Wave 1A) completed!")
    print("\n--- Hierarchical Parameters ---")
    print(param_df[["param_code", "beta_main", "se_crve_main", "p_crve_main", "beta_exact_sens", "p_crve_exact_sens", "beta_drop_zj2020", "p_crve_drop_zj2020"]].to_string(index=False))
    print("\n--- Full LOO Sensitivity (Free tau_ab) ---")
    print(loo_df[["scenario_id", "G_clusters", "tau_ab_years", "tau_ab_at_upper_bound", "gamma_res", "gamma_res_se_crve", "gamma_res_p_crve"]].to_string(index=False))
    print("\n--- Serial Surveys Summary ---")
    print(serial_df[["location", "age_years", "first_period", "first_pct", "second_period", "second_pct", "difference_pp", "fisher_exact_p", "direction_cn"]].to_string(index=False))


if __name__ == "__main__":
    main()
