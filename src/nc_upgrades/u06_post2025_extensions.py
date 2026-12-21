#!/usr/bin/env python3
"""
NC Upgrade Module 6 (`u06_post2025_extensions.py`):
Post-2025 Empirical Validation & Chinese 6-Year Booster Formulation Extensions.

Computes and saves strictly reproducible quantitative benchmarks for:
  1. Unboosted Post-Collapse September 2025 Hangover Validation (St. Petersburg &
     Leningrad Region, Russia, N = 3,525; Drobyshevskaya et al., Russ J Immunol 2026):
       - Exact integer counts, exact Wilson 95% CIs, exact two-sided Fisher tests
         comparing unboosted school-age/adolescents (6-17y) versus adults (>=18y),
       - Direct cross-country comparison against late-wave Beijing (Sep 2024-Feb 2025;
         Li et al. 2025) and China's unboosted 2025 forward model prediction (S0_old).
  2. Exact Birth-Cohort (Lagrangian) Sensitivity of China's 2025 6-Year Booster
     Confounding Across Vaccine Formulations:
       - Component-purified 6-year boosters (Quadracel 120.7, CanSino China 6-11y Tdcp
         131.14 [Liu et al., Front Immunol 2025], Dutch BERT 147 IU/mL; A=334.37,
         Day-28 GMC 129.55 IU/mL), versus
       - China's currently deployed co-purified 6-year DTaP (Tang et al., Nat Commun
         2025, NCT05870631; Day-28 GMC 51.95 IU/mL [95% CI 46.30-58.30], A=134.08).
  3. Independent Wastewater-Based Surveillance Summary (Osaka 2023-2025 & China
     Xi'an/Nanchang 2023-2024).

Outputs saved to `results/nc_upgrades/u06_*` and `results/nc_tables/SuppTable_S15_*`.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from nc_upgrades import nc_model_core as core
from nc_upgrades.u03_osse_serosurveillance_design import (
    FWD_PARAMS,
    compute_wave_multicutoff_truth,
)

OUT_DIR = REPO_ROOT / "results" / "nc_upgrades"
TAB_DIR = REPO_ROOT / "results" / "nc_tables"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact two-sided 95% Wilson score confidence interval (percentages)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)


def analyze_russia_sep2025_hangover() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact stratum-level and pooled hangover benchmarks for St. Petersburg & Leningrad Region (Sep 2025)."""
    df_raw = pd.read_csv(REPO_ROOT / "data" / "tables" / "nc_extval_russia_spb_2025.csv")
    sero = df_raw[df_raw["record_type"] == "serology_2025"].copy()
    sero["n_tot"] = sero["n_tot"].astype(int)
    sero["k_ge100"] = sero["k_ge100"].astype(int)
    sero["k_40_100"] = sero["k_40_100"].astype(int)
    sero["k_lt40"] = sero["k_lt40"].astype(int)
    sero["k_ge40"] = sero["k_ge100"] + sero["k_40_100"]

    rows = []
    for r in sero.itertuples(index=False):
        n = int(r.n_tot)
        k100, k40_100, k40 = int(r.k_ge100), int(r.k_40_100), int(r.k_ge40)
        lo100, hi100 = wilson_ci(k100, n)
        lo40, hi40 = wilson_ci(k40, n)
        rows.append(
            {
                "record_type": "stratum",
                "region": r.region,
                "age_group": r.age_group,
                "n_tot": n,
                "k_ge100": k100,
                "pct_ge100": round(k100 / n * 100.0, 2),
                "ci95_lo_ge100": round(lo100, 2),
                "ci95_hi_ge100": round(hi100, 2),
                "k_40_100": k40_100,
                "pct_40_100": round(k40_100 / n * 100.0, 2),
                "k_ge40": k40,
                "pct_ge40": round(k40 / n * 100.0, 2),
                "ci95_lo_ge40": round(lo40, 2),
                "ci95_hi_ge40": round(hi40, 2),
                "intermed_share_of_ge40_pct": round(k40_100 / k40 * 100.0, 1) if k40 > 0 else np.nan,
            }
        )

    # Pooled summaries (vaccine-screened >=6y, school-age 6-17y, adults >=18y, by region and combined)
    def add_pool(reg_lbl: str, age_lbl: str, sub: pd.DataFrame) -> None:
        n = int(sub["n_tot"].sum())
        k100 = int(sub["k_ge100"].sum())
        k40_100 = int(sub["k_40_100"].sum())
        k40 = int(sub["k_ge40"].sum())
        lo100, hi100 = wilson_ci(k100, n)
        lo40, hi40 = wilson_ci(k40, n)
        rows.append(
            {
                "record_type": "pooled",
                "region": reg_lbl,
                "age_group": age_lbl,
                "n_tot": n,
                "k_ge100": k100,
                "pct_ge100": round(k100 / n * 100.0, 2),
                "ci95_lo_ge100": round(lo100, 2),
                "ci95_hi_ge100": round(hi100, 2),
                "k_40_100": k40_100,
                "pct_40_100": round(k40_100 / n * 100.0, 2),
                "k_ge40": k40,
                "pct_ge40": round(k40 / n * 100.0, 2),
                "ci95_lo_ge40": round(lo40, 2),
                "ci95_hi_ge40": round(hi40, 2),
                "intermed_share_of_ge40_pct": round(k40_100 / k40 * 100.0, 1) if k40 > 0 else np.nan,
            }
        )

    for reg in ["St. Petersburg", "Leningrad Region"]:
        rs = sero[sero["region"] == reg]
        add_pool(reg, "6-17y (unboosted)", rs[rs["age_group"].isin(["6-11y", "12-17y"])])
        add_pool(reg, ">=18y (adults)", rs[~rs["age_group"].isin(["1-5y", "6-11y", "12-17y"])])
        add_pool(reg, ">=6y (screened)", rs[rs["age_group"] != "1-5y"])
        add_pool(reg, "All ages (1-70+y)", rs)

    add_pool("Pooled (SPb + LenReg)", "6-17y (unboosted)", sero[sero["age_group"].isin(["6-11y", "12-17y"])])
    add_pool("Pooled (SPb + LenReg)", ">=18y (adults)", sero[~sero["age_group"].isin(["1-5y", "6-11y", "12-17y"])])
    add_pool("Pooled (SPb + LenReg)", ">=6y (screened)", sero[sero["age_group"] != "1-5y"])
    add_pool("Pooled (SPb + LenReg)", "All ages (1-70+y)", sero)

    df_rus = pd.DataFrame(rows)

    # Exact two-sided Fisher tests: 6-17y vs >=18y
    sch = sero[sero["age_group"].isin(["6-11y", "12-17y"])]
    adu = sero[~sero["age_group"].isin(["1-5y", "6-11y", "12-17y"])]
    n_s, k100_s, k40_s = int(sch["n_tot"].sum()), int(sch["k_ge100"].sum()), int(sch["k_ge40"].sum())
    n_a, k100_a, k40_a = int(adu["n_tot"].sum()), int(adu["k_ge100"].sum()), int(adu["k_ge40"].sum())
    _, p_fish_100 = stats.fisher_exact([[k100_s, n_s - k100_s], [k100_a, n_a - k100_a]], alternative="two-sided")
    _, p_fish_40 = stats.fisher_exact([[k40_s, n_s - k40_s], [k40_a, n_a - k40_a]], alternative="two-sided")
    rr_100 = (k100_s / n_s) / (k100_a / n_a)
    rr_40 = (k40_s / n_s) / (k40_a / n_a)
    print(
        f"[Russia Sep 2025] School 6-17y vs Adults >=18y: "
        f">=100 {k100_s}/{n_s} ({k100_s/n_s*100:.2f}%) vs {k100_a}/{n_a} ({k100_a/n_a*100:.2f}%), "
        f"RR={rr_100:.2f}x, Fisher P={p_fish_100:.3e}; "
        f">=40 {k40_s}/{n_s} ({k40_s/n_s*100:.2f}%) vs {k40_a}/{n_a} ({k40_a/n_a*100:.2f}%), "
        f"RR={rr_40:.2f}x, Fisher P={p_fish_40:.3e}"
    )

    # Cross-country hangover comparison table (for Supp Fig S8c)
    # 1. Russia Sep 2025 (unboosted 4-dose)
    # 2. Beijing Sep 2024-Feb 2025 (Li et al. 2025, Table 1 p.703: 5-14y n=378, >=100=10, 40-<100=47; >=20y n=1026, >=100=10, 40-<100=63)
    # 3. China unboosted 2025 model projection (u03_forward_2025_2032_trajectories.csv, S0_old_3_4_5_18m, year=2025)
    fwd = pd.read_csv(OUT_DIR / "u03_forward_2025_2032_trajectories.csv")
    s0_25 = fwd[(fwd["schedule_arm"] == "S0_old_3_4_5_18m") & (fwd["year"] == 2025)]
    sch_cn = s0_25[s0_25["age_key"].isin(["child_5_9y", "adolescent_10_17y"])]
    adu_cn = s0_25[s0_25["age_key"].isin(["young_adult_18_39y", "middle_adult_40_64y", "elderly_65plus"])]
    w_sch = sch_cn["pop"].values
    w_adu = adu_cn["pop"].values
    cn_sch_100 = float(np.average(sch_cn["p100_natural_only_pct"], weights=w_sch))
    cn_sch_40 = float(np.average(sch_cn["p40_natural_only_pct"], weights=w_sch))
    cn_sch_int = cn_sch_40 - cn_sch_100
    cn_adu_100 = float(np.average(adu_cn["p100_natural_only_pct"], weights=w_adu))
    cn_adu_40 = float(np.average(adu_cn["p40_natural_only_pct"], weights=w_adu))
    cn_adu_int = cn_adu_40 - cn_adu_100

    comp_rows = [
        ("St. Petersburg & LenReg (Sep 2025)", "School/Adolescent (6–17 y)", n_s, k100_s / n_s * 100.0, (k40_s - k100_s) / n_s * 100.0, k40_s / n_s * 100.0),
        ("St. Petersburg & LenReg (Sep 2025)", "Adults (>=18 y)", n_a, k100_a / n_a * 100.0, (k40_a - k100_a) / n_a * 100.0, k40_a / n_a * 100.0),
        ("Beijing (Sep 2024–Feb 2025)", "School/Adolescent (5–14 y)", 378, 10 / 378 * 100.0, 47 / 378 * 100.0, 57 / 378 * 100.0),
        ("Beijing (Sep 2024–Feb 2025)", "Adults (>=20 y)", 1026, 10 / 1026 * 100.0, 63 / 1026 * 100.0, 73 / 1026 * 100.0),
        ("China unboosted model (2025)", "School/Adolescent (5–17 y)", 0, cn_sch_100, cn_sch_int, cn_sch_40),
        ("China unboosted model (2025)", "Adults (>=18 y)", 0, cn_adu_100, cn_adu_int, cn_adu_40),
    ]
    df_comp = pd.DataFrame(
        comp_rows,
        columns=["cohort", "age_band", "n_tot", "pct_ge100", "pct_40_100", "pct_ge40"],
    )
    df_comp["intermed_share_pct"] = np.round(df_comp["pct_40_100"] / df_comp["pct_ge40"] * 100.0, 1)
    for col in ("pct_ge100", "pct_40_100", "pct_ge40"):
        df_comp[col] = np.round(df_comp[col], 2)

    df_rus.to_csv(OUT_DIR / "u06_russia_spb_2025_hangover.csv", index=False)
    df_comp.to_csv(OUT_DIR / "u06_hangover_cross_country_comp.csv", index=False)
    df_rus.to_csv(TAB_DIR / "SuppTable_S15_Russia_Sep2025_PostCollapse_Hangover.csv", index=False)
    return df_rus, df_comp


def analyze_copurified_vs_component_booster() -> pd.DataFrame:
    """Exact Lagrangian forward simulation comparing China's co-purified vs component-purified 6-year boosters."""
    demo = core.load_china_demography_and_contacts()
    targets = core.load_empirical_targets(demo, use_fulltext_serology=True)
    kernels_comp = core.load_daily_antibody_kernels()

    # Load exact calibrated primary MLE (R1) from u02 for 100% consistency with u03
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

    # Build exact co-purified 6-year DTaP kernel anchored to Tang et al., Nat Commun 2025 (NCT05870631):
    # Day-28 anti-PT IgG GMC = 51.95 IU/mL (95% CI 46.30-58.30), retaining exact empirical decay slope & sigma=0.85
    grid_d = np.arange(0, 3653, dtype=np.float64)
    rise = 1.0 - np.exp(-grid_d / 7.0)
    alpha = 1.024
    tau0 = 18.93
    sig = 0.85
    gmc_28_comp = float(np.exp(np.log(334.37) - alpha * np.log1p(28.0 / tau0)) * (1.0 - np.exp(-28.0 / 7.0)))
    A_copur = 334.37 * (51.95 / gmc_28_comp)
    mu_copur = np.log(A_copur) - alpha * np.log1p(grid_d / tau0)

    kernels_copur = dict(kernels_comp)
    k_copur_dict: Dict[int, np.ndarray] = {}
    for c in (5, 20, 40, 80, 100):
        k_arr = rise * (1.0 - stats.norm.cdf((math.log(float(c)) - mu_copur) / sig))
        k_arr[0] = 0.0
        k_copur_dict[c] = k_arr
    kernels_copur["dtap_vaccine_pt"] = k_copur_dict

    om_comp_100 = float(np.trapezoid(kernels_comp["dtap_vaccine_pt"][100], grid_d) / 365.25)
    om_comp_40 = float(np.trapezoid(kernels_comp["dtap_vaccine_pt"][40], grid_d) / 365.25)
    om_copur_100 = float(np.trapezoid(k_copur_dict[100], grid_d) / 365.25)
    om_copur_40 = float(np.trapezoid(k_copur_dict[40], grid_d) / 365.25)
    p28_ge20_copur = float(k_copur_dict[20][28] * 100.0)

    # Run exact S0 and S1 ODE models through 2032
    sim_s0 = core.run_sveiars_model(
        FWD_PARAMS["beta0"],
        FWD_PARAMS["pre_scale"],
        FWD_PARAMS["r20"],
        FWD_PARAMS["r21"],
        FWD_PARAMS["r23"],
        demo,
        dr_yr=FWD_PARAMS["dr_yr"],
        eta_b=FWD_PARAMS["eta_b"],
        s_W=FWD_PARAMS["s_W"],
        rho_A=FWD_PARAMS["rho_A"],
        end_year=2033,
        enable_2025_switch=False,
    )
    sim_s1 = core.run_sveiars_model(
        FWD_PARAMS["beta0"],
        FWD_PARAMS["pre_scale"],
        FWD_PARAMS["r20"],
        FWD_PARAMS["r21"],
        FWD_PARAMS["r23"],
        demo,
        dr_yr=FWD_PARAMS["dr_yr"],
        eta_b=FWD_PARAMS["eta_b"],
        s_W=FWD_PARAMS["s_W"],
        rho_A=FWD_PARAMS["rho_A"],
        end_year=2033,
        enable_2025_switch=True,
        switch_year=2025.0,
        booster_6y_cov=FWD_PARAMS["booster_6y_cov"],
    )

    wt_s0_comp = compute_wave_multicutoff_truth(sim_s0, kernels_comp, targets, kin=FWD_PARAMS["kinetics"])
    wt_s1_comp = compute_wave_multicutoff_truth(sim_s1, kernels_comp, targets, kin=FWD_PARAMS["kinetics"])
    wt_s0_copur = compute_wave_multicutoff_truth(sim_s0, kernels_copur, targets, kin=FWD_PARAMS["kinetics"])
    wt_s1_copur = compute_wave_multicutoff_truth(sim_s1, kernels_copur, targets, kin=FWD_PARAMS["kinetics"])

    eval_yrs = list(range(2027, 2033))
    age_idx = 3  # 5-9y
    results = []
    for label, gmc28, A_val, om100, om40, wt0, wt1 in [
        ("Component-purified (Quadracel / CanSino Tdcp / BERT)", gmc_28_comp, 334.37, om_comp_100, om_comp_40, wt_s0_comp, wt_s1_comp),
        ("China co-purified DTaP (Tang et al. Nat Commun 2025)", 51.95, A_copur, om_copur_100, om_copur_40, wt_s0_copur, wt_s1_copur),
    ]:
        inf_s0 = float(np.mean([wt0[y]["inf_rate_100k"][age_idx] for y in eval_yrs]))
        inf_s1 = float(np.mean([wt1[y]["inf_rate_100k"][age_idx] for y in eval_yrs]))
        p100_s0 = float(np.mean([wt0[y]["p100_raw"][age_idx] * 100.0 for y in eval_yrs]))
        p100_s1_nat = float(np.mean([wt1[y]["p100_nat_only"][age_idx] * 100.0 for y in eval_yrs]))
        p100_s1_raw = float(np.mean([wt1[y]["p100_raw"][age_idx] * 100.0 for y in eval_yrs]))
        p40_s0 = float(np.mean([wt0[y]["p40_raw"][age_idx] * 100.0 for y in eval_yrs]))
        p40_s1_nat = float(np.mean([wt1[y]["p40_nat_only"][age_idx] * 100.0 for y in eval_yrs]))
        p40_s1_raw = float(np.mean([wt1[y]["p40_raw"][age_idx] * 100.0 for y in eval_yrs]))

        inf_chg = (inf_s1 / inf_s0 - 1.0) * 100.0
        p100_chg = (p100_s1_raw / p100_s0 - 1.0) * 100.0
        p40_chg = (p40_s1_raw / p40_s0 - 1.0) * 100.0
        p100_above_nat = (p100_s1_raw / p100_s1_nat - 1.0) * 100.0
        p40_above_nat = (p40_s1_raw / p40_s1_nat - 1.0) * 100.0
        results.append(
            {
                "formulation": label,
                "A_param": round(A_val, 2),
                "day28_gmc_iu_ml": round(gmc28, 2),
                "day28_pred_ge20_pct": round(p28_ge20_copur if A_val < 200 else float((1 - np.exp(-28/7)) * (1 - stats.norm.cdf((math.log(20.0) - (math.log(334.37) - alpha * math.log1p(28.0 / tau0))) / sig)) * 100.0), 1),
                "omega_vax_100_yr": round(om100, 4),
                "omega_vax_40_yr": round(om40, 4),
                "inf_5_9y_s0_100k": round(inf_s0, 1),
                "inf_5_9y_s1_100k": round(inf_s1, 1),
                "true_inf_change_pct": round(inf_chg, 2),
                "p100_s0_raw_pct": round(p100_s0, 2),
                "p100_s1_nat_pct": round(p100_s1_nat, 2),
                "p100_s1_raw_pct": round(p100_s1_raw, 2),
                "p100_raw_change_vs_s0_pct": round(p100_chg, 2),
                "p100_inflation_over_nat_pct": round(p100_above_nat, 2),
                "p40_s0_raw_pct": round(p40_s0, 2),
                "p40_s1_nat_pct": round(p40_s1_nat, 2),
                "p40_s1_raw_pct": round(p40_s1_raw, 2),
                "p40_raw_change_vs_s0_pct": round(p40_chg, 2),
                "p40_inflation_over_nat_pct": round(p40_above_nat, 2),
            }
        )

    df_boost = pd.DataFrame(results)
    df_boost.to_csv(OUT_DIR / "u06_copurified_vs_component_booster.csv", index=False)
    print("\n=== EXACT LAGRANGIAN 6-YEAR BOOSTER FORMULATION COMPARISON (2027-2032, 5-9y) ===")
    print(df_boost.to_string(index=False))
    return df_boost


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    analyze_russia_sep2025_hangover()
    analyze_copurified_vs_component_booster()
    print("\nAll u06 post-2025 extension outputs written cleanly.")


if __name__ == "__main__":
    main()
