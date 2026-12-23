#!/usr/bin/env python3
"""
Chapter 4 Substantive Expansion Analysis (Modules 4A–4D).

Produces fully reproducible, audit-verified statistical analyses, hypothesis tests,
multilevel meta-regression variance decompositions, WAIFW infant source attribution,
and national conditional four-tier burden reconstructions strictly from repository
verified aggregate datasets.

Modules:
  4A. Global adult (20+ y) GBD 2021 burden, SDI inequality tests (Kruskal-Wallis,
      Spearman, ordinal log-linear regression with HC3 SEs) and pandemic influenza-proxy
      model-downgrade asymmetry decomposition across 203/181 territories (S13).
  4B. China multicenter clinical pathogen testing (>76k hospital swabs + 67k digital
      platform tests; Wilson 95% CIs, Pearson chi-square, Cochran-Armitage trends, PRs)
      and five-province 14,874-case full-spectrum 7-outcome clinical severity cliff &
      Severity Escalation Ratios (SER).
  4C. Nested three-level (study + within-study stratum + sampling error) REML & ML
      Probit/Logit meta-regression of 65 Chinese quantitative serosurveys (898 raw rows;
      643 age-stratified IU/mL strata across 60 studies; 739 total IU/mL strata across
      63 studies) with CR1 cluster-robust SEs, exact ML LRTs, and order-invariant
      Shapley/LMG variance decomposition across cutoff, age, period, and antigen target.
  4D. National 1.42-billion four-tier annual conditional burden reconstruction (10,000
      correlated MC draws from Module 2's exact 4-parameter Hessian covariance + UN WPP
      2024 single-age population) and Prem China 8x8 contact-matrix WAIFW infant
      infection source attribution across asymptomatic infectiousness rho_A in [0.15, 0.50].
"""
from __future__ import annotations

import itertools
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".bp_serology_root").is_file())
TABLES_DIR = ROOT / "data/tables"
OUT_DIR = ROOT / "results/expansion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Allow importing Module 2's exact calibrated kernel/input helpers without modifying Module 2
sys.path.insert(0, str(ROOT / "src/core"))
import ch4_m2_catalytic_pyramid_model as m2_mod  # noqa: E402

Z_975 = float(stats.norm.ppf(0.975))


# ---------------------------------------------------------------------------
# Shared Exact Statistical Utilities
# ---------------------------------------------------------------------------
def wilson_ci(k: float, n: float, z: float = Z_975) -> Tuple[float, float, float]:
    """Exact Wilson score proportion and 95% CI (returned as proportions in [0, 1])."""
    if n <= 0:
        return np.nan, np.nan, np.nan
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    return p, max(0.0, center - half), min(1.0, center + half)


def prevalence_ratio_ci(
    k1: float, n1: float, k0: float, n0: float, z: float = Z_975
) -> Tuple[float, float, float, bool]:
    """
    Log-scale prevalence ratio PR = (k1/n1) / (k0/n0) with Wald 95% CI.
    Applies Haldane-Anscombe +0.5 continuity adjustment only if any cell is zero.
    """
    adj = (k1 == 0) or (k0 == 0) or (k1 == n1) or (k0 == n0)
    a1 = k1 + (0.5 if adj else 0.0)
    b1 = (n1 - k1) + (0.5 if adj else 0.0)
    a0 = k0 + (0.5 if adj else 0.0)
    b0 = (n0 - k0) + (0.5 if adj else 0.0)
    p1 = a1 / (a1 + b1)
    p0 = a0 / (a0 + b0)
    pr = p1 / p0
    se_ln = math.sqrt((1.0 / a1) - (1.0 / (a1 + b1)) + (1.0 / a0) - (1.0 / (a0 + b0)))
    return pr, math.exp(math.log(pr) - z * se_ln), math.exp(math.log(pr) + z * se_ln), adj


def cochran_armitage_trend(
    pos: np.ndarray, tot: np.ndarray, scores: np.ndarray | None = None
) -> Tuple[float, float]:
    """Exact two-sided Cochran-Armitage trend test for binomial proportions across ordered groups."""
    pos = np.asarray(pos, dtype=np.float64)
    tot = np.asarray(tot, dtype=np.float64)
    if scores is None:
        scores = np.arange(len(pos), dtype=np.float64)
    else:
        scores = np.asarray(scores, dtype=np.float64)
    N = float(np.sum(tot))
    R = float(np.sum(pos))
    p_bar = R / N
    if p_bar <= 0.0 or p_bar >= 1.0:
        return 0.0, 1.0
    t_bar = float(np.sum(tot * scores) / N)
    num = float(np.sum(pos * (scores - t_bar)))
    var = p_bar * (1.0 - p_bar) * float(np.sum(tot * ((scores - t_bar) ** 2)))
    if var <= 0.0:
        return 0.0, 1.0
    z_stat = num / math.sqrt(var)
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
    return z_stat, p_val


def ols_hc3(X: np.ndarray, y: np.ndarray) -> Dict[str, np.ndarray]:
    """OLS with HC3 heteroskedasticity-consistent standard errors."""
    n, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    scale = (resid / np.maximum(1.0 - h, 1e-8)) ** 2
    meat = X.T @ (scale[:, None] * X)
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-14))
    t_val = beta / se
    p_val = 2.0 * (1.0 - stats.t.cdf(np.abs(t_val), df=max(n - p, 1)))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"beta": beta, "se": se, "t": t_val, "p": p_val, "r2": r2, "n": n}


# ---------------------------------------------------------------------------
# MODULE 4A: Global Adult GBD 2021 Burden, SDI Inequality & Pandemic Bias
# ---------------------------------------------------------------------------
def parse_s13_md_table(path: Path) -> pd.DataFrame:
    """Parse S13 markdown summary tables (table_s2_incidence_trend.md / table_s3_dalys_trend.md)."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("|")]
    headers = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        rows.append(dict(zip(headers, cells)))
    return pd.DataFrame(rows)


def parse_val_ui(cell: str) -> Tuple[float, float, float]:
    """Parse '17.44<br>(13.36~22.20)' into (val, lo, hi)."""
    s = cell.replace(",", "").replace("<br>", " ").strip()
    m = re.match(r"([0-9.]+)\s*\(\s*([0-9.]+)\s*~\s*([0-9.]+)\s*\)", s)
    if not m:
        raise ValueError(f"Cannot parse val/UI: {cell!r}")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def run_module_4a_adult_gbd_sdi() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("MODULE 4A: Global Adult GBD 2021 Burden, SDI Inequality & Pandemic Bias")
    print("=" * 72)
    s13_out = ROOT / "data/external_s13/outcome"
    s13_app = s13_out / "appendix"
    ch3_res = ROOT / "data/tables"

    # 1. Parse stratified incidence & DALYs tables (Global, Sex, 8 Age groups, 5 SDI, 6 WB Regions)
    md_inc = parse_s13_md_table(s13_app / "table_s2_incidence_trend.md")
    md_daly = parse_s13_md_table(s13_app / "table_s3_dalys_trend.md")

    # Joinpoint APC CSVs for exact 2009-2019 APC and 1990-2021 AAPC
    t_glob = pd.read_csv(s13_app / "table_s1_global_trend.csv")
    t_sex = pd.read_csv(s13_app / "table_s2_sex_group.csv")
    t_age = pd.read_csv(s13_app / "table_s4_age_group.csv")
    t_reg = pd.read_csv(s13_app / "table_s6_region_group.csv")

    def lookup_jp(df: pd.DataFrame, group_col: str | None, group_val: str | None,
                  label_col: str, var_val: str, measure_val: str, year_str: str) -> Dict[str, object]:
        sub = df[(df[label_col] == var_val) & (df["Measure"] == measure_val) & (df["Year"] == year_str)]
        if group_col is not None and group_val is not None:
            sub = sub[sub[group_col] == group_val]
        assert len(sub) == 1, f"Expected 1 row for {group_val} {var_val} {measure_val} {year_str}, got {len(sub)}"
        r = sub.iloc[0]
        return {
            "aapc": float(r["aapc"]),
            "lo": float(r["aapc_c_i_low"]),
            "hi": float(r["aapc_c_i_high"]),
            "p": float(r["p_value"]),
            "sig": str(r["p_value_label"]) if pd.notna(r["p_value_label"]) else "",
        }

    # 2. Load 203-territory national dataset (strictly excluding 'Taiwan (Province of China)')
    inc_203 = pd.read_excel(s13_out / "fig_2_national_trend.xlsx", sheet_name="Incidence rate")
    daly_203 = pd.read_excel(s13_out / "fig_2_national_trend.xlsx", sheet_name="DALYs rate")
    inc_203 = inc_203[inc_203["location_name"] != "Taiwan (Province of China)"].copy()
    daly_203 = daly_203[daly_203["location_name"] != "Taiwan (Province of China)"].copy()
    assert len(inc_203) == 203 and len(daly_203) == 203

    nat_aapc = pd.read_csv(s13_out / "national_aapc.csv")
    nat_aapc = nat_aapc[nat_aapc["location_name"] != "Taiwan (Province of China)"].copy()
    # Extract national Incidence Rate AAPCs for 1990~2019, 2009~2019, 2019~2021, 1990~2021
    na_rate = nat_aapc[(nat_aapc["Label"] == "Incidence") & (nat_aapc["Measure"] == "Rate")].copy()
    na_piv = na_rate.pivot(index="location_name", columns="Year", values="aapc").reset_index()

    # Load 181-territory SDI-mapped forecast ratio dataset (exact match to FIG-0614)
    fc_181 = pd.read_csv(ch3_res / "ch4_s13_forecast_ratio_cn_source.csv")
    assert len(fc_181) == 181

    # Also get China forecast ratio from fig_4_forecast_trend.xlsx
    f4_inc = pd.read_excel(s13_out / "fig_4_forecast_trend.xlsx", sheet_name="Incidence")
    china_f4 = f4_inc[f4_inc["location_name"] == "China"].iloc[0]
    china_fc_ratio = float(china_f4["Forecasted"]) / float(china_f4["Observed"])

    # Merge 181-country analytical panel
    sdi_order = ["Low SDI", "Low-middle SDI", "Middle SDI", "High-middle SDI", "High SDI"]
    sdi_rank_map = {k: i + 1 for i, k in enumerate(sdi_order)}
    panel = (
        fc_181[["location_name", "group", "Observed", "Forecasted", "ratio"]]
        .rename(columns={"group": "sdi_quintile", "ratio": "forecast_ratio_2020_2021"})
        .merge(inc_203[["location_name", "val", "lower", "upper"]].rename(
            columns={"val": "inc_2021", "lower": "inc_2021_lo", "upper": "inc_2021_hi"}), on="location_name", how="inner")
        .merge(daly_203[["location_name", "val", "lower", "upper"]].rename(
            columns={"val": "daly_2021", "lower": "daly_2021_lo", "upper": "daly_2021_hi"}), on="location_name", how="inner")
        .merge(na_piv[["location_name", "1990~2019", "2009~2019", "2019~2021", "1990~2021"]].rename(
            columns={
                "1990~2019": "aapc_1990_2019",
                "2009~2019": "apc_2009_2019",
                "2019~2021": "apc_2019_2021",
                "1990~2021": "aapc_1990_2021",
            }), on="location_name", how="inner")
    )
    assert len(panel) == 181
    panel["sdi_rank"] = panel["sdi_quintile"].map(sdi_rank_map).astype(int)
    panel.to_csv(OUT_DIR / "ch4_ext0_national_sdi_panel.csv", index=False)

    # 3. Nonparametric Kruskal-Wallis & Spearman & Ordinal Log-Linear HC3 tests across 181 countries
    sdi_tests: Dict[str, object] = {}
    metrics_to_test = [
        ("inc_2021", True),
        ("daly_2021", True),
        ("aapc_1990_2019", False),
        ("apc_2009_2019", False),
        ("apc_2019_2021", False),
        ("forecast_ratio_2020_2021", True),
    ]
    for col, use_log in metrics_to_test:
        groups = [panel.loc[panel["sdi_quintile"] == q, col].to_numpy(dtype=np.float64) for q in sdi_order]
        kw_h, kw_p = stats.kruskal(*groups)
        rho, sp_p = stats.spearmanr(panel["sdi_rank"], panel[col])
        x = panel["sdi_rank"].to_numpy(dtype=np.float64)
        X_mat = np.column_stack([np.ones(len(x)), x])
        y_vec = np.log(np.maximum(panel[col].to_numpy(dtype=np.float64), 1e-9)) if use_log else panel[col].to_numpy(dtype=np.float64)
        reg = ols_hc3(X_mat, y_vec)
        slope = float(reg["beta"][1])
        se_sl = float(reg["se"][1])
        p_sl = float(reg["p"][1])
        by_q = {}
        for q in sdi_order:
            arr = panel.loc[panel["sdi_quintile"] == q, col].to_numpy(dtype=np.float64)
            by_q[q] = {
                "n": int(len(arr)),
                "median": round(float(np.median(arr)), 4),
                "q25": round(float(np.percentile(arr, 25)), 4),
                "q75": round(float(np.percentile(arr, 75)), 4),
            }
        entry = {
            "kruskal_H": round(float(kw_h), 4),
            "kruskal_p": float(kw_p),
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(sp_p),
            "ols_log_scale": use_log,
            "slope_per_sdi_tier": round(slope, 4),
            "se_hc3": round(se_sl, 4),
            "p_hc3": float(p_sl),
            "r2": round(float(reg["r2"]), 4),
            "by_quintile": by_q,
        }
        if use_log:
            entry["mult_per_sdi_tier"] = round(math.exp(slope), 4)
            entry["pct_change_per_sdi_tier"] = round((math.exp(slope) - 1.0) * 100.0, 2)
        sdi_tests[col] = entry

    # Additional mechanism test: Mann-Whitney High-to-Low-middle vs Low SDI for 2020-2021 forecast ratio
    low_fc = panel.loc[panel["sdi_quintile"] == "Low SDI", "forecast_ratio_2020_2021"].to_numpy()
    nonlow_fc = panel.loc[panel["sdi_quintile"] != "Low SDI", "forecast_ratio_2020_2021"].to_numpy()
    mw_u, mw_p = stats.mannwhitneyu(nonlow_fc, low_fc, alternative="two-sided")
    # Multivariable OLS on log(forecast_ratio) ~ sdi_rank + aapc_1990_2019
    X_fc_mv = np.column_stack([np.ones(len(panel)), panel["sdi_rank"].to_numpy(), panel["aapc_1990_2019"].to_numpy()])
    reg_fc_mv = ols_hc3(X_fc_mv, np.log(panel["forecast_ratio_2020_2021"].to_numpy()))

    # 4. Aggregate SDI Inequality Decomposition (Low SDI vs High SDI in 1990, 2019, 2021 from S13 official totals)
    md_inc_idx = md_inc.set_index("Group")
    md_daly_idx = md_daly.set_index("Group")
    agg_ineq: Dict[str, object] = {}
    for metric_name, tbl, col1990, col2019, col2021 in [
        ("incidence_rate", md_inc_idx, "1990<br>Incidence rate (per 100,000)", "2019<br>Incidence rate (per 100,000)", "2021<br>Incidence rate (per 100,000)"),
        ("dalys_rate", md_daly_idx, "1990<br>DALYs rate (per 100,000)", "2019<br>DALYs rate (per 100,000)", "2021<br>DALYs rate (per 100,000)"),
    ]:
        lo90, _, _ = parse_val_ui(tbl.loc["Low", col1990])
        hi90, _, _ = parse_val_ui(tbl.loc["High", col1990])
        lo19, _, _ = parse_val_ui(tbl.loc["Low", col2019])
        hi19, _, _ = parse_val_ui(tbl.loc["High", col2019])
        lo21, _, _ = parse_val_ui(tbl.loc["Low", col2021])
        hi21, _, _ = parse_val_ui(tbl.loc["High", col2021])
        ratio90 = lo90 / hi90
        ratio19 = lo19 / hi19
        ratio21 = lo21 / hi21
        # Pandemic asymmetric compression factor: (Low_2021/Low_2019) / (High_2021/High_2019)
        low_retain = lo21 / lo19
        high_retain = hi21 / hi19
        asym_factor = low_retain / high_retain
        agg_ineq[metric_name] = {
            "low_1990": lo90, "high_1990": hi90, "diff_1990": round(lo90 - hi90, 2), "ratio_1990": round(ratio90, 2),
            "low_2019": lo19, "high_2019": hi19, "diff_2019": round(lo19 - hi19, 2), "ratio_2019": round(ratio19, 2),
            "low_2021": lo21, "high_2021": hi21, "diff_2021": round(lo21 - hi21, 2), "ratio_2021": round(ratio21, 2),
            "low_2021_vs_2019_retain": round(low_retain, 4),
            "high_2021_vs_2019_retain": round(high_retain, 4),
            "pandemic_asymmetry_multiplier": round(asym_factor, 2),
            "check_ratio19_times_asym": round(ratio19 * asym_factor, 2),
        }

    # Also summarize 203-territory positive AAPC (1990-2019) and 2009-2019 APC counts
    n_pos_1990_2019 = int((na_piv["1990~2019"] > 0).sum())
    n_pos_2009_2019 = int((na_piv["2009~2019"] > 0).sum())
    na_2009_sig = na_rate[(na_rate["Year"] == "2009~2019") & (na_rate["aapc"] > 0) & (na_rate["statistically_significant_0_no_1_yes"] == 1)]
    na_1990_sig = na_rate[(na_rate["Year"] == "1990~2019") & (na_rate["aapc"] > 0) & (na_rate["statistically_significant_0_no_1_yes"] == 1)]

    # Global 2020-2021 forecasted vs observed total (row age_name == 'Total')
    f4_tot = pd.read_excel(s13_out / "fig_4_forecast_trend.xlsx", sheet_name="Total")
    f4_inc_tot = f4_tot[(f4_tot["measure_name"] == "Incidence") & (f4_tot["age_name"] == "Total")].iloc[0]
    glob_fc_cases = float(f4_inc_tot["forecasted"])
    glob_obs_cases = float(f4_inc_tot["observed"])

    # 5. Build publication Table 4-2 CSV (ch4_ext0_adult_gbd_sdi_inequality_cn.csv)
    group_specs = [
        ("全球总体", "全球成人（≥20岁）", "Global", None, None, None),
        ("性别", "男性", "Male", t_sex, "index", "Male"),
        ("性别", "女性", "Female", t_sex, "index", "Female"),
        ("年龄组", "20～24岁", "20-24 years", t_age, "age_name", "20-24 years"),
        ("年龄组", "25～29岁", "25-29 years", t_age, "age_name", "25-29 years"),
        ("年龄组", "30～34岁", "30-34 years", t_age, "age_name", "30-34 years"),
        ("年龄组", "35～39岁", "35-39 years", t_age, "age_name", "35-39 years"),
        ("年龄组", "40～44岁", "40-44 years", t_age, "age_name", "40-44 years"),
        ("年龄组", "45～49岁", "45-49 years", t_age, "age_name", "45-49 years"),
        ("年龄组", "50～54岁", "50-54 years", t_age, "age_name", "50-54 years"),
        ("年龄组", "≥55岁", "55+ years", t_age, "age_name", "55+ years"),
        ("世界银行区域", "东亚与太平洋", "East Asia & Pacific", t_reg, "location_name", "East Asia & Pacific - WB"),
        ("世界银行区域", "欧洲与中亚", "Europe & Central Asia", t_reg, "location_name", "Europe & Central Asia - WB"),
        ("世界银行区域", "拉丁美洲与加勒比", "Latin America & Caribbean", t_reg, "location_name", "Latin America & Caribbean - WB"),
        ("世界银行区域", "中东与北非", "Middle East & North Africa", t_reg, "location_name", "Middle East & North Africa - WB"),
        ("世界银行区域", "南亚", "South Asia", t_reg, "location_name", "South Asia - WB"),
        ("世界银行区域", "撒哈拉以南非洲", "Sub-Saharan Africa", t_reg, "location_name", "Sub-Saharan Africa - WB"),
        ("SDI五分位", "高SDI", "High", t_reg, "location_name", "High SDI"),
        ("SDI五分位", "中高SDI", "High-middle", t_reg, "location_name", "High-middle SDI"),
        ("SDI五分位", "中SDI", "Middle", t_reg, "location_name", "Middle SDI"),
        ("SDI五分位", "中低SDI", "Low-middle", t_reg, "location_name", "Low-middle SDI"),
        ("SDI五分位", "低SDI", "Low", t_reg, "location_name", "Low SDI"),
    ]

    tab42_rows = []
    for cat, lbl_cn, md_key, jp_df, g_col, g_val in group_specs:
        i90, i90_lo, i90_hi = parse_val_ui(md_inc_idx.loc[md_key, "1990<br>Incidence rate (per 100,000)"])
        i19, i19_lo, i19_hi = parse_val_ui(md_inc_idx.loc[md_key, "2019<br>Incidence rate (per 100,000)"])
        i21, i21_lo, i21_hi = parse_val_ui(md_inc_idx.loc[md_key, "2021<br>Incidence rate (per 100,000)"])
        d21, d21_lo, d21_hi = parse_val_ui(md_daly_idx.loc[md_key, "2021<br>DALYs rate (per 100,000)"])

        if jp_df is None:
            jp_9019 = lookup_jp(t_glob, None, None, "var", "Incidence", "Rate", "1990~2019")
            jp_0919 = lookup_jp(t_glob, None, None, "var", "Incidence", "Rate", "2009~2019")
            jp_1921 = lookup_jp(t_glob, None, None, "var", "Incidence", "Rate", "2019~2021")
            jp_9021 = lookup_jp(t_glob, None, None, "var", "Incidence", "Rate", "1990~2021")
        else:
            jp_9019 = lookup_jp(jp_df, g_col, g_val, "Label", "Incidence", "Rate", "1990~2019")
            jp_0919 = lookup_jp(jp_df, g_col, g_val, "Label", "Incidence", "Rate", "2009~2019")
            jp_1921 = lookup_jp(jp_df, g_col, g_val, "Label", "Incidence", "Rate", "2019~2021")
            jp_9021 = lookup_jp(jp_df, g_col, g_val, "Label", "Incidence", "Rate", "1990~2021")

        fc_str = "—"
        if cat == "SDI五分位":
            q_info = sdi_tests["forecast_ratio_2020_2021"]["by_quintile"][g_val]
            fc_str = f"{q_info['median']:.2f}（{q_info['q25']:.2f}～{q_info['q75']:.2f}）"
        elif cat == "全球总体":
            fc_med = float(np.median(panel["forecast_ratio_2020_2021"]))
            fc_q25 = float(np.percentile(panel["forecast_ratio_2020_2021"], 25))
            fc_q75 = float(np.percentile(panel["forecast_ratio_2020_2021"], 75))
            fc_str = f"{fc_med:.2f}（{fc_q25:.2f}～{fc_q75:.2f}）"

        tab42_rows.append({
            "分层维度": cat,
            "分层组别": lbl_cn,
            "1990年发病率（例/10万人）": f"{i90:.2f}（{i90_lo:.2f}～{i90_hi:.2f}）",
            "2019年发病率（例/10万人）": f"{i19:.2f}（{i19_lo:.2f}～{i19_hi:.2f}）",
            "2021年发病率（例/10万人）": f"{i21:.2f}（{i21_lo:.2f}～{i21_hi:.2f}）",
            "2021年DALYs率（/10万人）": f"{d21:.2f}（{d21_lo:.2f}～{d21_hi:.2f}）",
            "1990—2019年AAPC（%）": f"{jp_9019['aapc']:+.2f}（{jp_9019['lo']:+.2f}～{jp_9019['hi']:+.2f}）{jp_9019['sig']}",
            "2009—2019年APC（%）": f"{jp_0919['aapc']:+.2f}（{jp_0919['lo']:+.2f}～{jp_0919['hi']:+.2f}）{jp_0919['sig']}",
            "2019—2021年APC（%）": f"{jp_1921['aapc']:+.2f}（{jp_1921['lo']:+.2f}～{jp_1921['hi']:+.2f}）{jp_1921['sig']}",
            "1990—2021年AAPC（%）": f"{jp_9021['aapc']:+.2f}（{jp_9021['lo']:+.2f}～{jp_9021['hi']:+.2f}）{jp_9021['sig']}",
            "2020—2021预测/估计比中位数（IQR）": fc_str,
        })

    tab42_df = pd.DataFrame(tab42_rows)
    tab42_df.to_csv(OUT_DIR / "ch4_ext0_adult_gbd_sdi_inequality_cn.csv", index=False)
    tab42_df.to_csv(TABLES_DIR / "ch4_ext0_adult_gbd_sdi_inequality_cn.csv", index=False)

    res_4a = {
        "n_territories_total": 203,
        "n_territories_sdi_mapped": 181,
        "china_2021_inc": round(float(inc_203.loc[inc_203["location_name"] == "China", "val"].iloc[0]), 4),
        "china_2021_daly": round(float(daly_203.loc[daly_203["location_name"] == "China", "val"].iloc[0]), 4),
        "china_2020_2021_forecast_ratio": round(china_fc_ratio, 4),
        "global_2020_2021_forecasted_cases_sum": round(glob_fc_cases, 1),
        "global_2020_2021_observed_cases_sum": round(glob_obs_cases, 1),
        "global_2020_2021_case_ratio": round(glob_fc_cases / glob_obs_cases, 2),
        "n_territories_aapc_1990_2019_gt0": n_pos_1990_2019,
        "n_territories_aapc_1990_2019_sig_gt0": int(len(na_1990_sig)),
        "n_territories_apc_2009_2019_gt0": n_pos_2009_2019,
        "n_territories_apc_2009_2019_sig_gt0": int(len(na_2009_sig)),
        "aggregate_sdi_inequality": agg_ineq,
        "national_181_sdi_tests": sdi_tests,
        "nonlow_vs_low_sdi_forecast_ratio_mw": {
            "nonlow_median": round(float(np.median(nonlow_fc)), 2),
            "nonlow_iqr": [round(float(np.percentile(nonlow_fc, 25)), 2), round(float(np.percentile(nonlow_fc, 75)), 2)],
            "low_median": round(float(np.median(low_fc)), 2),
            "low_iqr": [round(float(np.percentile(low_fc, 25)), 2), round(float(np.percentile(low_fc, 75)), 2)],
            "mann_whitney_U": round(float(mw_u), 1),
            "mann_whitney_p": float(mw_p),
        },
        "multivariable_log_forecast_ratio_hc3": {
            "beta_sdi_rank": round(float(reg_fc_mv["beta"][1]), 4),
            "se_sdi_rank": round(float(reg_fc_mv["se"][1]), 4),
            "p_sdi_rank": float(reg_fc_mv["p"][1]),
            "mult_per_sdi_tier": round(math.exp(float(reg_fc_mv["beta"][1])), 4),
            "beta_aapc_1990_2019": round(float(reg_fc_mv["beta"][2]), 4),
            "se_aapc_1990_2019": round(float(reg_fc_mv["se"][2]), 4),
            "p_aapc_1990_2019": float(reg_fc_mv["p"][2]),
            "r2": round(float(reg_fc_mv["r2"]), 4),
        },
    }
    with (OUT_DIR / "ch4_ext0_sdi_inequality_tests.json").open("w", encoding="utf-8") as f:
        json.dump(res_4a, f, ensure_ascii=False, indent=2)

    print(f"  203 territories; 181 SDI-mapped; 2009-2019 APC>0 sig: {len(na_2009_sig)}/203")
    print(f"  Low/High SDI Incidence Ratio: 1990={agg_ineq['incidence_rate']['ratio_1990']}x -> 2019={agg_ineq['incidence_rate']['ratio_2019']}x -> 2021={agg_ineq['incidence_rate']['ratio_2021']}x (pandemic asymmetry={agg_ineq['incidence_rate']['pandemic_asymmetry_multiplier']}x)")
    print(f"  Low/High SDI DALYs Ratio:     1990={agg_ineq['dalys_rate']['ratio_1990']}x -> 2019={agg_ineq['dalys_rate']['ratio_2019']}x -> 2021={agg_ineq['dalys_rate']['ratio_2021']}x (pandemic asymmetry={agg_ineq['dalys_rate']['pandemic_asymmetry_multiplier']}x)")
    for k, v in sdi_tests.items():
        print(f"  SDI test [{k}]: KW H={v['kruskal_H']:.2f} (p={v['kruskal_p']:.3e}), Spearman rho={v['spearman_rho']:+.3f} (p={v['spearman_p']:.3e}), slope={v['slope_per_sdi_tier']:+.3f} (p={v['p_hc3']:.3e})")
    return res_4a


# ---------------------------------------------------------------------------
# MODULE 4B: Multicenter Clinical Pathogen Testing & 14,874-Case Severity Cliff
# ---------------------------------------------------------------------------
def run_module_4b_clinical_testing_severity() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("MODULE 4B: Multicenter Clinical Pathogen Testing & 14,874-Case Severity")
    print("=" * 72)

    hu = pd.read_csv(ROOT / "data/serology/raw_provenance/shared_web/hu2024_bordetella_detection/aggregate/ch4_hu2024_bordetella_detection.csv")
    hb = pd.read_csv(ROOT / "data/serology/raw_provenance/ch03_web/hubei_pertussis_pcr_age_2023_2025/aggregate/ch4_hubei_pertussis_pcr_age_2023_2025.csv")
    cd = pd.read_csv(ROOT / "data/serology/raw_provenance/ch03_web/chengdu_pertussis_pcr_age_season_2024_2025/aggregate/ch4_chengdu_pertussis_pcr_age_season_2024_2025.csv")
    jn = pd.read_csv(ROOT / "data/serology/raw_provenance/ch03_web/jinan_pertussis_pcr_annual_2022_2024/aggregate/ch4_jinan_pertussis_pcr_annual_2022_2024.csv")
    zj = pd.read_csv(ROOT / "data/serology/raw_provenance/ch03_web/zhejiang_arti_pertussis_pcr_age_2023_2024/aggregate/ch4_zhejiang_arti_pertussis_pcr_age_2023_2024.csv")
    dg = pd.read_csv(ROOT / "data/serology/raw_provenance/shared_web/china_digital_pertussis_table1_full/aggregate/ch6_china_digital_pertussis_table1_full.csv")
    cai = pd.read_csv(ROOT / "data/serology/raw_provenance/shared_web/cai2025_multicentre_table1_full/aggregate/ch6_cai2025_multicentre_table1_full.csv")

    # 1. Assemble tidy age-stratified & temporal testing data with Wilson 95% CIs
    test_rows: List[Dict[str, object]] = []
    # (a) Zhejiang 3 hospitals ARTI (2023.01-2024.05, N=8,560)
    zj_age_map = {"0-4y": ("0～4岁", 2.0), "5-10y": ("5～10岁", 7.5), "11-18y": ("11～18岁", 14.5), "19-40y": ("19～40岁", 29.5), ">40y": (">40岁", 50.0)}
    zj_age = zj[zj["age_group"] != "total_all_ages"].copy()
    for _, r in zj_age.iterrows():
        lbl, amid = zj_age_map[r["age_group"]]
        p, lo, hi = wilson_ci(r["positive_pcr"], r["tested"])
        test_rows.append({
            "cohort_id": "ZJ_ARTI", "cohort_cn": "浙江三院ARTI患者（2023.01—2024.05）",
            "period": "2023—2024", "assay": "实时PCR", "denom_type": "急性呼吸道感染受检患者",
            "stratum_type": "age", "stratum_raw": r["age_group"], "stratum_cn": lbl, "age_mid": amid,
            "positive": int(r["positive_pcr"]), "tested": int(r["tested"]),
            "pos_pct": round(p * 100, 2), "ci_lo_pct": round(lo * 100, 2), "ci_hi_pct": round(hi * 100, 2),
        })
    # (b) Chengdu Children's Hospital (2024.05-2025.04, N=19,084)
    cd_age_map = {
        "infant": ("婴儿（<1岁）", 0.5), "toddler": ("幼儿（1～2岁）", 1.8),
        "preschooler": ("学龄前（3～5岁）", 4.5), "school_aged_child": ("学龄儿童（6～12岁）", 8.5),
        "adolescent": ("青少年（≥13岁）", 14.5),
    }
    cd_age = cd[cd["stratum_type"] == "age_group"].copy()
    for _, r in cd_age.iterrows():
        lbl, amid = cd_age_map[r["stratum"]]
        p, lo, hi = wilson_ci(r["positive_pcr"], r["tested"])
        test_rows.append({
            "cohort_id": "CD_PED", "cohort_cn": "成都儿童医院（2024.05—2025.04）",
            "period": "2024—2025", "assay": "实时PCR", "denom_type": "儿科呼吸道受检标本",
            "stratum_type": "age", "stratum_raw": r["stratum"], "stratum_cn": lbl, "age_mid": amid,
            "positive": int(r["positive_pcr"]), "tested": int(r["tested"]),
            "pos_pct": round(p * 100, 2), "ci_lo_pct": round(lo * 100, 2), "ci_hi_pct": round(hi * 100, 2),
        })
    # (c) Hubei 3 tertiary hospitals (2023.10-2025.02, N=20,727)
    hb_age_map = {"0-5m": ("0～5月龄", 0.25), "6-12m": ("6～12月龄", 0.75), "1-4y": ("1～4岁", 2.8), "5-9y": ("5～9岁", 7.2), "10-14y": ("10～14岁", 12.0)}
    hb_age = hb[hb["age_group"] != "total_0-14y"].copy()
    for _, r in hb_age.iterrows():
        lbl, amid = hb_age_map[r["age_group"]]
        p, lo, hi = wilson_ci(r["positive_pcr"], r["tested"])
        test_rows.append({
            "cohort_id": "HB_3HOSP", "cohort_cn": "湖北三院疑似儿童（2023.10—2025.02）",
            "period": "2023—2025", "assay": "实时PCR", "denom_type": "疑似百日咳受检儿童",
            "stratum_type": "age", "stratum_raw": r["age_group"], "stratum_cn": lbl, "age_mid": amid,
            "positive": int(r["positive_pcr"]), "tested": int(r["tested"]),
            "pos_pct": round(p * 100, 2), "ci_lo_pct": round(lo * 100, 2), "ci_hi_pct": round(hi * 100, 2),
        })
    # (d) Beijing Children's Hospital (2018.01-2024.03, N=7,732)
    hu_age_map = {
        "<3 months": ("<3月龄", 0.13), "3-<6 months": ("3～5月龄", 0.38), "6-<12 months": ("6～11月龄", 0.75),
        "1-<3 years": ("1～2岁", 1.8), "3-<6 years": ("3～5岁", 4.5), "6-<16 years": ("6～15岁", 9.5),
    }
    hu_age = hu[hu["metric"] == "pcr_detection_by_age"].copy()
    for _, r in hu_age.iterrows():
        lbl, amid = hu_age_map[r["age_group"]]
        p, lo, hi = wilson_ci(r["numerator"], r["denominator"])
        test_rows.append({
            "cohort_id": "BJ_BCH", "cohort_cn": "北京儿童医院累计（2018—2024Q1）",
            "period": "2018—2024Q1", "assay": "实时PCR", "denom_type": "百日咳样疾病患儿拭子",
            "stratum_type": "age", "stratum_raw": r["age_group"], "stratum_cn": lbl, "age_mid": amid,
            "positive": int(r["numerator"]), "tested": int(r["denominator"]),
            "pos_pct": round(p * 100, 2), "ci_lo_pct": round(lo * 100, 2), "ci_hi_pct": round(hi * 100, 2),
        })

    test_plot_df = pd.DataFrame(test_rows)
    test_plot_df.to_csv(OUT_DIR / "ch4_ext1_pcr_positivity_plotdata.csv", index=False)

    # 2. Hypothesis tests across centers: chi-square, Cochran-Armitage trend, school-age vs toddler PRs
    def chi2_from_pos_tot(pos_arr: np.ndarray, tot_arr: np.ndarray) -> Tuple[float, int, float]:
        neg_arr = tot_arr - pos_arr
        chi2, p_val, dof, _ = stats.chi2_contingency(np.vstack([pos_arr, neg_arr]))
        return float(chi2), int(dof), float(p_val)

    testing_tests: Dict[str, object] = {}
    # Hubei
    hb_chi2, hb_dof, hb_p = chi2_from_pos_tot(hb_age["positive_pcr"].to_numpy(), hb_age["tested"].to_numpy())
    hb_ca_z, hb_ca_p = cochran_armitage_trend(hb_age["positive_pcr"].to_numpy(), hb_age["tested"].to_numpy())
    hb_idx = hb_age.set_index("age_group")
    hb_pr, hb_pr_lo, hb_pr_hi, _ = prevalence_ratio_ci(
        hb_idx.loc["5-9y", "positive_pcr"], hb_idx.loc["5-9y", "tested"],
        hb_idx.loc["1-4y", "positive_pcr"], hb_idx.loc["1-4y", "tested"],
    )
    testing_tests["hubei"] = {
        "tested": int(hb.loc[hb["age_group"] == "total_0-14y", "tested"].iloc[0]),
        "positive": int(hb.loc[hb["age_group"] == "total_0-14y", "positive_pcr"].iloc[0]),
        "overall_pos_pct": round(float(hb.loc[hb["age_group"] == "total_0-14y", "positivity"].iloc[0]) * 100, 2),
        "chi2": round(hb_chi2, 2), "dof": hb_dof, "chi2_p": hb_p,
        "ca_trend_z": round(hb_ca_z, 2), "ca_trend_p": hb_ca_p,
        "pr_5_9y_vs_1_4y": [round(hb_pr, 2), round(hb_pr_lo, 2), round(hb_pr_hi, 2)],
    }

    # Chengdu age + season
    cd_chi2, cd_dof, cd_p = chi2_from_pos_tot(cd_age["positive_pcr"].to_numpy(), cd_age["tested"].to_numpy())
    cd_ca_z, cd_ca_p = cochran_armitage_trend(cd_age["positive_pcr"].to_numpy(), cd_age["tested"].to_numpy())
    cd_idx = cd_age.set_index("stratum")
    cd_pr_tod, cd_pr_tod_lo, cd_pr_tod_hi, _ = prevalence_ratio_ci(
        cd_idx.loc["school_aged_child", "positive_pcr"], cd_idx.loc["school_aged_child", "tested"],
        cd_idx.loc["toddler", "positive_pcr"], cd_idx.loc["toddler", "tested"],
    )
    cd_pr_pre, cd_pr_pre_lo, cd_pr_pre_hi, _ = prevalence_ratio_ci(
        cd_idx.loc["school_aged_child", "positive_pcr"], cd_idx.loc["school_aged_child", "tested"],
        cd_idx.loc["preschooler", "positive_pcr"], cd_idx.loc["preschooler", "tested"],
    )
    cd_sea = cd[cd["stratum_type"] == "season"].set_index("stratum")
    cd_sea_chi2, cd_sea_dof, cd_sea_p = chi2_from_pos_tot(cd_sea["positive_pcr"].to_numpy(), cd_sea["tested"].to_numpy())
    cd_pr_sum_win, cd_pr_sw_lo, cd_pr_sw_hi, _ = prevalence_ratio_ci(
        cd_sea.loc["summer", "positive_pcr"], cd_sea.loc["summer", "tested"],
        cd_sea.loc["winter", "positive_pcr"], cd_sea.loc["winter", "tested"],
    )
    testing_tests["chengdu"] = {
        "tested": int(cd_age["tested"].sum()),
        "positive": int(cd_age["positive_pcr"].sum()),
        "overall_pos_pct": round(cd_age["positive_pcr"].sum() / cd_age["tested"].sum() * 100, 2),
        "age_chi2": round(cd_chi2, 2), "age_dof": cd_dof, "age_chi2_p": cd_p,
        "ca_trend_z": round(cd_ca_z, 2), "ca_trend_p": cd_ca_p,
        "pr_school_vs_toddler": [round(cd_pr_tod, 2), round(cd_pr_tod_lo, 2), round(cd_pr_tod_hi, 2)],
        "pr_school_vs_preschool": [round(cd_pr_pre, 2), round(cd_pr_pre_lo, 2), round(cd_pr_pre_hi, 2)],
        "season_chi2": round(cd_sea_chi2, 2), "season_dof": cd_sea_dof, "season_p": cd_sea_p,
        "summer_pos_pct": round(cd_sea.loc["summer", "positivity"] * 100, 2),
        "winter_pos_pct": round(cd_sea.loc["winter", "positivity"] * 100, 2),
        "pr_summer_vs_winter": [round(cd_pr_sum_win, 2), round(cd_pr_sw_lo, 2), round(cd_pr_sw_hi, 2)],
    }

    # Zhejiang ARTI
    zj_chi2, zj_dof, zj_p = chi2_from_pos_tot(zj_age["positive_pcr"].to_numpy(), zj_age["tested"].to_numpy())
    zj_idx = zj_age.set_index("age_group")
    zj_pr_5_10, zj_pr_lo, zj_pr_hi, _ = prevalence_ratio_ci(
        zj_idx.loc["5-10y", "positive_pcr"], zj_idx.loc["5-10y", "tested"],
        zj_idx.loc["0-4y", "positive_pcr"], zj_idx.loc["0-4y", "tested"],
    )
    zj_ped = zj_age[zj_age["age_group"].isin(["0-4y", "5-10y", "11-18y"])]
    zj_ped_ca_z, zj_ped_ca_p = cochran_armitage_trend(zj_ped["positive_pcr"].to_numpy(), zj_ped["tested"].to_numpy())
    testing_tests["zhejiang"] = {
        "tested": int(zj.loc[zj["age_group"] == "total_all_ages", "tested"].iloc[0]),
        "positive": int(zj.loc[zj["age_group"] == "total_all_ages", "positive_pcr"].iloc[0]),
        "overall_pos_pct": round(float(zj.loc[zj["age_group"] == "total_all_ages", "positivity"].iloc[0]) * 100, 2),
        "age_chi2": round(zj_chi2, 2), "age_dof": zj_dof, "age_chi2_p": zj_p,
        "pediatric_ca_trend_z": round(zj_ped_ca_z, 2), "pediatric_ca_trend_p": zj_ped_ca_p,
        "pr_5_10y_vs_0_4y": [round(zj_pr_5_10, 2), round(zj_pr_lo, 2), round(zj_pr_hi, 2)],
        "adult_19_40_pct": round(float(zj_idx.loc["19-40y", "positivity"]) * 100, 2),
        "adult_gt40_pct": round(float(zj_idx.loc[">40y", "positivity"]) * 100, 2),
    }

    # Beijing Children's Hospital (2018-2024Q1)
    hu_yr = hu[hu["metric"] == "pcr_detection_by_period"].copy()
    hu_yr_chi2, hu_yr_dof, hu_yr_p = chi2_from_pos_tot(hu_yr["numerator"].to_numpy(), hu_yr["denominator"].to_numpy())
    hu_age_chi2, hu_age_dof, hu_age_p = chi2_from_pos_tot(hu_age["numerator"].to_numpy(), hu_age["denominator"].to_numpy())
    hu_age_ca_z, hu_age_ca_p = cochran_armitage_trend(hu_age["numerator"].to_numpy(), hu_age["denominator"].to_numpy())
    hu_comp = hu[hu["metric"] == "pcr_positive_age_composition"].copy()
    pr_bj_shift, pr_bj_lo, pr_bj_hi, _ = prevalence_ratio_ci(
        hu_comp.iloc[1]["numerator"], hu_comp.iloc[1]["denominator"],
        hu_comp.iloc[0]["numerator"], hu_comp.iloc[0]["denominator"],
    )
    testing_tests["beijing_bch"] = {
        "tested": int(hu_yr["denominator"].sum()),
        "positive": int(hu_yr["numerator"].sum()),
        "overall_pos_pct": round(hu_yr["numerator"].sum() / hu_yr["denominator"].sum() * 100, 2),
        "period_chi2": round(hu_yr_chi2, 2), "period_dof": hu_yr_dof, "period_p": hu_yr_p,
        "age_chi2": round(hu_age_chi2, 2), "age_dof": hu_age_dof, "age_p": hu_age_p,
        "age_ca_trend_z": round(hu_age_ca_z, 2), "age_ca_trend_p": hu_age_ca_p,
        "pos_2021_trough_pct": round(float(hu_yr.loc[hu_yr["period_start"] == "2021-01-01", "estimate"].iloc[0]) * 100, 2),
        "pos_2024q1_pct": round(float(hu_yr.loc[hu_yr["period_start"] == "2024-01-01", "estimate"].iloc[0]) * 100, 2),
        "share_6_16y_2018_pct": round(float(hu_comp.iloc[0]["estimate"]) * 100, 2),
        "share_6_16y_2024q1_pct": round(float(hu_comp.iloc[1]["estimate"]) * 100, 2),
        "pr_6_16y_share_2024_vs_2018": [round(pr_bj_shift, 2), round(pr_bj_lo, 2), round(pr_bj_hi, 2)],
    }

    # Jinan T-NGS 2022-2024
    jn_yr = jn[jn["year"] != "2022-2024_total"].copy().set_index("year")
    jn_chi2, jn_dof, jn_p = chi2_from_pos_tot(jn_yr["positive_pcr"].to_numpy(), jn_yr["tested"].to_numpy())
    jn_pr_24_23, jn_pr_lo, jn_pr_hi, _ = prevalence_ratio_ci(
        jn_yr.loc["2024", "positive_pcr"], jn_yr.loc["2024", "tested"],
        jn_yr.loc["2023", "positive_pcr"], jn_yr.loc["2023", "tested"],
    )
    testing_tests["jinan_tngs"] = {
        "tested": int(jn.loc[jn["year"] == "2022-2024_total", "tested"].iloc[0]),
        "positive": int(jn.loc[jn["year"] == "2022-2024_total", "positive_pcr"].iloc[0]),
        "overall_pos_pct": round(float(jn.loc[jn["year"] == "2022-2024_total", "positivity"].iloc[0]) * 100, 2),
        "pos_2022_pct": round(float(jn_yr.loc["2022", "positivity"]) * 100, 2),
        "pos_2023_pct": round(float(jn_yr.loc["2023", "positivity"]) * 100, 2),
        "pos_2024_pct": round(float(jn_yr.loc["2024", "positivity"]) * 100, 2),
        "year_chi2": round(jn_chi2, 2), "year_dof": jn_dof, "year_p": jn_p,
        "pr_2024_vs_2023": [round(jn_pr_24_23, 2), round(jn_pr_lo, 2), round(jn_pr_hi, 2)],
    }

    # Four-city digital symptom-platform surveillance
    dg_pos = dg[dg["metric"] == "is481_rt_pcr_positivity"].set_index("city")
    dg_cities = dg_pos.loc[["Beijing", "Guangzhou_and_Shenzhen", "Shanghai"]]
    dg_chi2, dg_dof, dg_p = chi2_from_pos_tot(dg_cities["numerator"].to_numpy(), dg_cities["denominator"].to_numpy())
    dg_all_age = dg[(dg["city"] == "All") & (dg["metric"] == "age_composition_among_positive_cases")].set_index("stratum")
    adult_pos_n = int(dg_all_age.loc["18-59y", "numerator"] + dg_all_age.loc["ge60y", "numerator"])
    adult_pos_tot = int(dg_all_age.loc["18-59y", "denominator"])
    p_dg_all, lo_dg_all, hi_dg_all = wilson_ci(dg_pos.loc["All", "numerator"], dg_pos.loc["All", "denominator"])
    p_dg_ad, lo_dg_ad, hi_dg_ad = wilson_ci(adult_pos_n, adult_pos_tot)
    testing_tests["digital_platform"] = {
        "tested": int(dg_pos.loc["All", "denominator"]),
        "positive": int(dg_pos.loc["All", "numerator"]),
        "overall_pos_pct": round(p_dg_all * 100, 2),
        "overall_pos_ci": [round(lo_dg_all * 100, 2), round(hi_dg_all * 100, 2)],
        "shanghai_pos_pct": round(dg_pos.loc["Shanghai", "numerator"] / dg_pos.loc["Shanghai", "denominator"] * 100, 2),
        "gz_sz_pos_pct": round(dg_pos.loc["Guangzhou_and_Shenzhen", "numerator"] / dg_pos.loc["Guangzhou_and_Shenzhen", "denominator"] * 100, 2),
        "beijing_pos_pct": round(dg_pos.loc["Beijing", "numerator"] / dg_pos.loc["Beijing", "denominator"] * 100, 2),
        "city_chi2": round(dg_chi2, 2), "city_dof": dg_dof, "city_p": dg_p,
        "positive_6_17y_pct": round(dg_all_age.loc["6-17y", "numerator"] / adult_pos_tot * 100, 2),
        "positive_ge18y_n": adult_pos_n,
        "positive_ge18y_pct": round(p_dg_ad * 100, 2),
        "positive_ge18y_ci": [round(lo_dg_ad * 100, 2), round(hi_dg_ad * 100, 2)],
    }

    hospital_tests_total = (
        testing_tests["beijing_bch"]["tested"] + testing_tests["hubei"]["tested"]
        + testing_tests["chengdu"]["tested"] + testing_tests["jinan_tngs"]["tested"]
        + testing_tests["zhejiang"]["tested"]
    )
    hospital_pos_total = (
        testing_tests["beijing_bch"]["positive"] + testing_tests["hubei"]["positive"]
        + testing_tests["chengdu"]["positive"] + testing_tests["jinan_tngs"]["positive"]
        + testing_tests["zhejiang"]["positive"]
    )

    # 3. Five-Province 14,874 PCR-Confirmed Cases: Full-Spectrum 7-Outcome Severity Cliff
    cai_ages = ["0-2m", "3-6m", "7-11m", "1-2y", "3-5y", "6-10y", "11-17y"]
    cai_age_cn = {
        "0-2m": "0～2月龄", "3-6m": "3～6月龄", "7-11m": "7～11月龄",
        "1-2y": "1～2岁", "3-5y": "3～5岁", "6-10y": "6～10岁", "11-17y": "11～17岁",
        "total_lt12m": "<1岁合计", "total_0_17y": "0～17岁合计",
    }
    outcomes = [
        ("hospitalization", "住院"),
        ("complications", "并发症"),
        ("pneumonia", "肺炎"),
        ("icu_admission", "ICU收治"),
        ("pulmonary_hypertension", "肺动脉高压"),
        ("encephalopathy", "百日咳脑病"),
        ("seizures", "惊厥"),
    ]
    cai_piv = cai.pivot(index="age_group", columns="metric", values="numerator")
    cai_den = cai[cai["metric"] == "hospitalization"].set_index("age_group")["denominator"]
    assert int(cai_piv.loc[cai_ages, "case_count"].sum()) == 14874
    assert int(cai_piv.loc[cai_ages, "hospitalization"].sum()) == 828

    sev_plot_rows = []
    for ag in cai_ages:
        n_case = int(cai_piv.loc[ag, "case_count"])
        p_share, lo_s, hi_s = wilson_ci(n_case, 14874)
        sev_plot_rows.append({
            "age_group": ag, "age_label_cn": cai_age_cn[ag], "age_order": cai_ages.index(ag) + 1,
            "outcome_key": "case_share", "outcome_cn": "确诊病例构成比",
            "events": n_case, "denom": 14874,
            "rate_pct": round(p_share * 100, 3), "ci_lo_pct": round(lo_s * 100, 3), "ci_hi_pct": round(hi_s * 100, 3),
        })
        for ok, ocn in outcomes:
            ev = int(cai_piv.loc[ag, ok])
            p_ev, lo_ev, hi_ev = wilson_ci(ev, n_case)
            sev_plot_rows.append({
                "age_group": ag, "age_label_cn": cai_age_cn[ag], "age_order": cai_ages.index(ag) + 1,
                "outcome_key": ok, "outcome_cn": ocn,
                "events": ev, "denom": n_case,
                "rate_pct": round(p_ev * 100, 3), "ci_lo_pct": round(lo_ev * 100, 3), "ci_hi_pct": round(hi_ev * 100, 3),
            })
    sev_plot_df = pd.DataFrame(sev_plot_rows)
    sev_plot_df.to_csv(OUT_DIR / "ch4_ext1_severity_spectrum_plotdata.csv", index=False)

    # Severity trend tests, PRs (0-2m vs 6-10y, 0-2m vs 3-11m, 0-2m vs >=1y), and Burden Enrichment
    sev_stats: Dict[str, object] = {}
    n_0_2m = int(cai_piv.loc["0-2m", "case_count"])
    n_3_11m = int(cai_piv.loc["3-6m", "case_count"] + cai_piv.loc["7-11m", "case_count"])
    n_6_10y = int(cai_piv.loc["6-10y", "case_count"])
    n_ge1y = int(cai_piv.loc[["1-2y", "3-5y", "6-10y", "11-17y"], "case_count"].sum())
    share_0_2m_cases = n_0_2m / 14874.0

    for ok, ocn in outcomes:
        ev_vec = cai_piv.loc[cai_ages, ok].to_numpy(dtype=np.float64)
        den_vec = cai_piv.loc[cai_ages, "case_count"].to_numpy(dtype=np.float64)
        ca_z, ca_p = cochran_armitage_trend(ev_vec, den_vec)
        ev_0_2m = int(cai_piv.loc["0-2m", ok])
        ev_3_11m = int(cai_piv.loc["3-6m", ok] + cai_piv.loc["7-11m", ok])
        ev_6_10y = int(cai_piv.loc["6-10y", ok])
        ev_ge1y = int(cai_piv.loc[["1-2y", "3-5y", "6-10y", "11-17y"], ok].sum())
        ev_tot = int(cai_piv.loc["total_0_17y", ok])

        pr_6_10, lo_6_10, hi_6_10, adj_6_10 = prevalence_ratio_ci(ev_0_2m, n_0_2m, ev_6_10y, n_6_10y)
        pr_3_11, lo_3_11, hi_3_11, adj_3_11 = prevalence_ratio_ci(ev_0_2m, n_0_2m, ev_3_11m, n_3_11m)
        pr_ge1, lo_ge1, hi_ge1, adj_ge1 = prevalence_ratio_ci(ev_0_2m, n_0_2m, ev_ge1y, n_ge1y)
        _, fisher_p_6_10 = stats.fisher_exact([[ev_0_2m, n_0_2m - ev_0_2m], [ev_6_10y, n_6_10y - ev_6_10y]])

        share_0_2m_ev = ev_0_2m / ev_tot if ev_tot > 0 else np.nan
        enrichment = share_0_2m_ev / share_0_2m_cases if ev_tot > 0 else np.nan
        p0, lo0, hi0 = wilson_ci(ev_0_2m, n_0_2m)
        p6, lo6, hi6 = wilson_ci(ev_6_10y, n_6_10y)

        sev_stats[ok] = {
            "label_cn": ocn,
            "total_events": ev_tot,
            "total_pct": round(ev_tot / 14874.0 * 100, 3),
            "events_0_2m": ev_0_2m,
            "rate_0_2m_pct": round(p0 * 100, 2),
            "ci_0_2m_pct": [round(lo0 * 100, 2), round(hi0 * 100, 2)],
            "events_6_10y": ev_6_10y,
            "rate_6_10y_pct": round(p6 * 100, 2),
            "share_in_0_2m_pct": round(share_0_2m_ev * 100, 2),
            "enrichment_0_2m_factor": round(enrichment, 2),
            "ca_trend_z": round(ca_z, 2),
            "ca_trend_p": ca_p,
            "pr_0_2m_vs_6_10y": [round(pr_6_10, 2), round(lo_6_10, 2), round(hi_6_10, 2)],
            "pr_0_2m_vs_6_10y_haldane_adj": adj_6_10,
            "fisher_p_0_2m_vs_6_10y": float(fisher_p_6_10),
            "pr_0_2m_vs_3_11m": [round(pr_3_11, 2), round(lo_3_11, 2), round(hi_3_11, 2)],
            "pr_0_2m_vs_3_11m_haldane_adj": adj_3_11,
            "pr_0_2m_vs_ge1y": [round(pr_ge1, 2), round(lo_ge1, 2), round(hi_ge1, 2)],
            "pr_0_2m_vs_ge1y_haldane_adj": adj_ge1,
        }

    # Stepwise Severity Escalation Ratios (SER): conditional ICU | Hosp, Comp | Hosp, PH+Enceph | Hosp
    ser_by_age = {}
    icu_given_hosp_ev = cai_piv.loc[cai_ages, "icu_admission"].to_numpy(dtype=np.float64)
    hosp_vec = cai_piv.loc[cai_ages, "hospitalization"].to_numpy(dtype=np.float64)
    ca_icu_hosp_z, ca_icu_hosp_p = cochran_armitage_trend(icu_given_hosp_ev, hosp_vec)
    for ag in cai_ages + ["total_lt12m", "total_0_17y"]:
        h_n = int(cai_piv.loc[ag, "hospitalization"])
        c_n = int(cai_piv.loc[ag, "complications"])
        pn_n = int(cai_piv.loc[ag, "pneumonia"])
        icu_n = int(cai_piv.loc[ag, "icu_admission"])
        ph_n = int(cai_piv.loc[ag, "pulmonary_hypertension"])
        enc_n = int(cai_piv.loc[ag, "encephalopathy"])
        p_ih, lo_ih, hi_ih = wilson_ci(icu_n, h_n)
        ser_by_age[ag] = {
            "hosp_n": h_n,
            "icu_given_hosp_pct": round(p_ih * 100, 2),
            "icu_given_hosp_ci": [round(lo_ih * 100, 2), round(hi_ih * 100, 2)],
            "comp_given_hosp_pct": round(c_n / h_n * 100, 2) if h_n > 0 else 0.0,
            "pneum_given_hosp_pct": round(pn_n / h_n * 100, 2) if h_n > 0 else 0.0,
            "ph_given_hosp_pct": round(ph_n / h_n * 100, 2) if h_n > 0 else 0.0,
            "enc_given_hosp_pct": round(enc_n / h_n * 100, 2) if h_n > 0 else 0.0,
        }

    # 4. Build publication Table 4-4 CSV (ch4_ext1_multicenter_testing_severity_cn.csv)
    tab44_rows = []
    # Section A: Six multicenter pathogen testing cohorts
    cohort_summary_specs = [
        ("临床检测分母", "北京儿童医院（2018—2024Q1，PCR）", testing_tests["beijing_bch"]["tested"], testing_tests["beijing_bch"]["positive"],
         "3～5月龄峰29.78%（346/1162）；6～16岁阳性占比由2018年1.96%升至2024Q1的40.82%（PR=20.82）"),
        ("临床检测分母", "济南儿童医院（2022—2024，T-NGS）", testing_tests["jinan_tngs"]["tested"], testing_tests["jinan_tngs"]["positive"],
         f"2023年低谷3.26%（450/13797）跃升至2024年32.24%（1113/3452；PR={testing_tests['jinan_tngs']['pr_2024_vs_2023'][0]:.2f}，χ²={testing_tests['jinan_tngs']['year_chi2']:.1f}）"),
        ("临床检测分母", "浙江三院ARTI患者（2023.01—2024.05，PCR）", testing_tests["zhejiang"]["tested"], testing_tests["zhejiang"]["positive"],
         "5～10岁峰33.06%（1270/3841）对比0～4岁13.24%（PR=2.50）；19～40岁14.66%、>40岁16.34%"),
        ("临床检测分母", "湖北三院疑似儿童（2023.10—2025.02，PCR）", testing_tests["hubei"]["tested"], testing_tests["hubei"]["positive"],
         "5～9岁峰18.98%（1468/7735）对比1～4岁5.33%（PR=3.56）；0～5月龄15.38%（趋势P<0.001）"),
        ("临床检测分母", "成都儿童医院（2024.05—2025.04，PCR）", testing_tests["chengdu"]["tested"], testing_tests["chengdu"]["positive"],
         "学龄儿童峰33.39%（2215/6633）对比幼儿9.79%（PR=3.41）；夏季25.62%显著高于冬季5.87%"),
        ("症状平台分母", "四城数字症状平台（2024.05—2025.08，IS481 PCR）", testing_tests["digital_platform"]["tested"], testing_tests["digital_platform"]["positive"],
         "上海7.82%>广深2.60%>北京2.08%（P<0.001）；阳性者中6～17岁52.41%、≥18岁成人达26.64%"),
    ]
    for sec, name, n_den, n_num, note_txt in cohort_summary_specs:
        p, lo, hi = wilson_ci(n_num, n_den)
        tab44_rows.append({
            "模块": sec,
            "队列或年龄组": name,
            "分母（例/次）": n_den,
            "核心事件数/阳性数": n_num,
            "检出率或住院率（%，95% CI）": f"{p*100:.2f}（{lo*100:.2f}～{hi*100:.2f}）",
            "并发症/肺炎（%）": "—",
            "ICU收治（例，%）": "—",
            "肺动脉高压/脑病/惊厥（例）": "—",
            "关键梯度与检验摘要": note_txt,
        })
    # Section B: Five-province 14,874 PCR-confirmed pediatric severity spectrum
    for ag in cai_ages + ["total_0_17y"]:
        n_c = int(cai_piv.loc[ag, "case_count"])
        h_n = int(cai_piv.loc[ag, "hospitalization"])
        c_n = int(cai_piv.loc[ag, "complications"])
        pn_n = int(cai_piv.loc[ag, "pneumonia"])
        icu_n = int(cai_piv.loc[ag, "icu_admission"])
        ph_n = int(cai_piv.loc[ag, "pulmonary_hypertension"])
        enc_n = int(cai_piv.loc[ag, "encephalopathy"])
        sz_n = int(cai_piv.loc[ag, "seizures"])
        ph_val, ph_lo, ph_hi = wilson_ci(h_n, n_c)
        icu_p = icu_n / n_c * 100
        ih_p = ser_by_age[ag]["icu_given_hosp_pct"]
        if ag == "0-2m":
            summary_txt = f"仅占病例2.86%，却占住院27.4%、ICU 68.1%、肺动脉高压88.9%；ICU|住院={ih_p:.1f}%"
        elif ag == "6-10y":
            summary_txt = f"占全部确诊病例52.32%（峰值），住院率仅为0～2月龄的1/28.8（PR=28.80）；ICU=0"
        elif ag == "total_0_17y":
            summary_txt = "全部7项重症结局均呈显著随龄递减趋势（Cochran–Armitage检验均P<0.001）"
        else:
            summary_txt = f"占确诊病例{n_c/14874*100:.2f}%；条件ICU|住院={ih_p:.1f}%"
        tab44_rows.append({
            "模块": "五地14874例重症谱",
            "队列或年龄组": cai_age_cn[ag],
            "分母（例/次）": n_c,
            "核心事件数/阳性数": h_n,
            "检出率或住院率（%，95% CI）": f"{ph_val*100:.2f}（{ph_lo*100:.2f}～{ph_hi*100:.2f}）",
            "并发症/肺炎（%）": f"{c_n/n_c*100:.2f} / {pn_n/n_c*100:.2f}",
            "ICU收治（例，%）": f"{icu_n}（{icu_p:.2f}%）",
            "肺动脉高压/脑病/惊厥（例）": f"{ph_n} / {enc_n} / {sz_n}",
            "关键梯度与检验摘要": summary_txt,
        })

    tab44_df = pd.DataFrame(tab44_rows)
    tab44_df.to_csv(OUT_DIR / "ch4_ext1_multicenter_testing_severity_cn.csv", index=False)
    tab44_df.to_csv(TABLES_DIR / "ch4_ext1_multicenter_testing_severity_cn.csv", index=False)

    res_4b = {
        "hospital_5cohorts_total_tested": int(hospital_tests_total),
        "hospital_5cohorts_total_positive": int(hospital_pos_total),
        "all_6cohorts_incl_platform_tested": int(hospital_tests_total + testing_tests["digital_platform"]["tested"]),
        "all_6cohorts_incl_platform_positive": int(hospital_pos_total + testing_tests["digital_platform"]["positive"]),
        "testing_cohorts": testing_tests,
        "five_province_14874_severity": sev_stats,
        "five_province_ser_by_age": ser_by_age,
        "ca_trend_icu_given_hosp": {"z": round(ca_icu_hosp_z, 2), "p": ca_icu_hosp_p},
    }
    with (OUT_DIR / "ch4_ext1_clinical_tests.json").open("w", encoding="utf-8") as f:
        json.dump(res_4b, f, ensure_ascii=False, indent=2)

    print(f"  5 hospital cohorts tested={hospital_tests_total:,} (pos={hospital_pos_total:,}); + digital platform={hospital_tests_total + testing_tests['digital_platform']['tested']:,}")
    print(f"  0-2m vs 6-10y PRs: Hosp={sev_stats['hospitalization']['pr_0_2m_vs_6_10y']}, Comp={sev_stats['complications']['pr_0_2m_vs_6_10y']}, Pneum={sev_stats['pneumonia']['pr_0_2m_vs_6_10y']}")
    print(f"  0-2m vs >=1y ICU PR={sev_stats['icu_admission']['pr_0_2m_vs_ge1y']}, ICU|Hosp 0-2m={ser_by_age['0-2m']['icu_given_hosp_pct']}% vs 3-6m={ser_by_age['3-6m']['icu_given_hosp_pct']}% vs 6-10y=0% (CA z={ca_icu_hosp_z:.2f}, p={ca_icu_hosp_p:.3e})")
    return res_4b


# ---------------------------------------------------------------------------
# MODULE 4C: 65 Chinese Quantitative Serosurveys Three-Level REML/ML Meta-Regression
# ---------------------------------------------------------------------------
def fit_three_level_mixed_meta(
    y: np.ndarray,
    v: np.ndarray,
    X: np.ndarray,
    cluster_ids: np.ndarray,
) -> Dict[str, object]:
    """
    Exact three-level nested mixed-effects meta-regression:
        y_{sg} = x_{sg}^T beta + u_s + w_{sg} + eps_{sg}
        u_s ~ N(0, tau2_study), w_{sg} ~ N(0, sigma2_within), eps_{sg} ~ N(0, v_{sg})
    Uses exact Sherman-Morrison/Woodbury block inversion for both REML (unbiased variance
    components) and ML (exact nested Likelihood Ratio Tests), plus CR1 cluster-robust
    variance estimator (CRVE) with G - p degrees of freedom.
    """
    unique_c = list(dict.fromkeys(cluster_ids))
    clusters = [(cid, y[cluster_ids == cid], v[cluster_ids == cid], X[cluster_ids == cid, :]) for cid in unique_c]
    G = len(clusters)
    N, p = X.shape

    def eval_ll(tau2_s: float, sig2_w: float, mode: str = "reml") -> Tuple[float, np.ndarray, np.ndarray]:
        t2 = max(0.0, float(tau2_s))
        s2 = max(0.0, float(sig2_w))
        XtWX = np.zeros((p, p), dtype=np.float64)
        XtWy = np.zeros(p, dtype=np.float64)
        logdet_V = 0.0
        ytVy = 0.0
        for _, yc, vc, Xc in clusters:
            d = vc + s2
            inv_d = 1.0 / d
            sd = float(np.sum(inv_d))
            den = 1.0 + t2 * sd
            logdet_V += float(np.sum(np.log(d))) + math.log(den)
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
        q_quad = max(0.0, ytVy - float(beta @ XtWy))
        if mode == "reml":
            ll = -0.5 * ((N - p) * math.log(2.0 * math.pi) + logdet_V + logdet_XtWX + q_quad)
        else:
            ll = -0.5 * (N * math.log(2.0 * math.pi) + logdet_V + q_quad)
        return -ll, beta, np.linalg.inv(XtWX)

    # Optimize REML over (tau2_study, sigma2_within) with multi-start L-BFGS-B
    best_reml = (1e18, 0.1, 0.1)
    for init in [(0.3, 0.15), (0.1, 0.05), (0.8, 0.3), (0.01, 0.01)]:
        opt = optimize.minimize(
            lambda par: eval_ll(par[0], par[1], "reml")[0],
            x0=np.array(init, dtype=np.float64),
            bounds=[(0.0, 10.0), (0.0, 10.0)],
            method="L-BFGS-B",
            options={"ftol": 1e-13, "gtol": 1e-9},
        )
        if opt.fun < best_reml[0]:
            best_reml = (float(opt.fun), float(opt.x[0]), float(opt.x[1]))
    _, tau2_reml, sig2_reml = best_reml
    neg_reml_ll, beta_hat, cov_model = eval_ll(tau2_reml, sig2_reml, "reml")

    # Optimize ML for exact Likelihood Ratio Tests (LRT)
    best_ml = (1e18, tau2_reml, sig2_reml)
    for init in [(tau2_reml, sig2_reml), (0.2, 0.1), (0.6, 0.25)]:
        opt_m = optimize.minimize(
            lambda par: eval_ll(par[0], par[1], "ml")[0],
            x0=np.array(init, dtype=np.float64),
            bounds=[(0.0, 10.0), (0.0, 10.0)],
            method="L-BFGS-B",
            options={"ftol": 1e-13, "gtol": 1e-9},
        )
        if opt_m.fun < best_ml[0]:
            best_ml = (float(opt_m.fun), float(opt_m.x[0]), float(opt_m.x[1]))
    ml_ll = -best_ml[0]

    # Nakagawa & Schielzeth (2013) marginal R^2_m & conditional R^2_c using REML parameters
    yhat = X @ beta_hat
    var_fixed = float(np.var(yhat, ddof=1)) if N > 1 else 0.0
    v_typ = float((N - 1) * np.sum(1.0 / v) / ((np.sum(1.0 / v) ** 2) - np.sum(1.0 / (v ** 2))))
    denom_ns = var_fixed + tau2_reml + sig2_reml + v_typ
    r2_marginal = var_fixed / denom_ns if denom_ns > 0 else 0.0
    r2_conditional = (var_fixed + tau2_reml + sig2_reml) / denom_ns if denom_ns > 0 else 0.0

    # CR1 cluster-robust variance estimator (CRVE)
    meat = np.zeros((p, p), dtype=np.float64)
    for _, yc, vc, Xc in clusters:
        rc = yc - Xc @ beta_hat
        d = vc + sig2_reml
        inv_d = 1.0 / d
        sd = float(np.sum(inv_d))
        den = 1.0 + tau2_reml * sd
        s_dr = float(np.sum(inv_d * rc))
        Vinv_r = inv_d * rc - (tau2_reml / den) * inv_d * s_dr
        sc = Xc.T @ Vinv_r
        meat += np.outer(sc, sc)
    cr1_scale = (G / max(G - 1, 1)) * ((N - 1) / max(N - p, 1))
    cov_crve = cr1_scale * (cov_model @ meat @ cov_model)
    se_model = np.sqrt(np.maximum(np.diag(cov_model), 1e-14))
    se_crve = np.sqrt(np.maximum(np.diag(cov_crve), 1e-14))
    df_crve = max(G - p, 1)
    t_crve = beta_hat / se_crve
    p_crve = 2.0 * (1.0 - stats.t.cdf(np.abs(t_crve), df=df_crve))

    return {
        "N": N, "G": G, "p": p, "df_crve": df_crve,
        "reml_ll": -neg_reml_ll, "ml_ll": ml_ll,
        "tau2_study": tau2_reml, "sigma2_within": sig2_reml,
        "tau2_total": tau2_reml + sig2_reml,
        "v_typ": v_typ,
        "i2_total_pct": (tau2_reml + sig2_reml) / (tau2_reml + sig2_reml + v_typ) * 100.0,
        "i2_study_pct": tau2_reml / (tau2_reml + sig2_reml + v_typ) * 100.0,
        "i2_within_pct": sig2_reml / (tau2_reml + sig2_reml + v_typ) * 100.0,
        "r2_marginal_pct": r2_marginal * 100.0,
        "r2_conditional_pct": r2_conditional * 100.0,
        "beta": beta_hat, "se_model": se_model, "se_crve": se_crve,
        "t_crve": t_crve, "p_crve": p_crve,
    }


def run_module_4c_china65_heterogeneity() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("MODULE 4C: 65 Chinese Quantitative Serosurveys Nested Meta-Regression")
    print("=" * 72)

    wb = pd.read_csv(TABLES_DIR / "ch4_user_serology_observations.csv")
    n_raw_rows_orig = int(len(wb))
    n_raw_studies_orig = int(wb["study_id"].nunique())

    # Deduplication & full-text verification audit (2026-12-23):
    # 1) Verified 0 rows of Beijing 2019 n=735 (PMC8779665 / PMC9227865) in this 65-study table.
    # 2) Removed 4 confirmed CN/EN twin or overlapping-sample duplicates:
    #    - PM-22 (Yao 2018 EN, Chongqing 2015 n=944) -> keep CNKI-58
    #    - CNKI-107 (Tianjin 2010 n=608, 30 IU/mL) -> identical 2010 block of PM-26 (2010-2012) -> keep PM-26
    #    - CNKI-86 (Beijing 2012 n=2147, missing age n) -> twin of PM-27 (Li 2015 EN) -> keep PM-27
    #    - CNKI-71 (Binhai/Tianjin, k_100 & Table 2 counts overlap CNKI-113 Tianjin 2009) -> keep CNKI-113
    # 3) Clustered PM-26 (Tianjin 2010-2012 FHA+PT All >=30 IU/mL) & WF-36 (same n=1,825 Tianjin
    #    2010-2012 cohort tested by anti-PT IgG >=40 & >=100 IU/mL) into shared cohort cluster
    #    TIANJIN-2010-2012 so CRVE reflects independent cohorts without discarding dual-assay evidence.
    twin_drop_ids = ["PM-22", "CNKI-107", "CNKI-86", "CNKI-71"]
    shared_cohort_map = {"PM-26": "TIANJIN-2010-2012", "WF-36": "TIANJIN-2010-2012"}
    has_bj735 = bool(
        wb.astype(str).apply(lambda c: c.str.contains("8779665|9227865|35211398|35784591", na=False)).any().any()
    )
    wb_dedup = wb[~wb["study_id"].isin(twin_drop_ids)].copy()

    # 3) Append 2 newly verified 2024 resurgence integer-count PT-IgG age-stratified studies not yet in wb:
    #    - HN2024 (Liu et al., Chin J Prev Med 2026;60(6):908-915, Table 1; Henan 16 cities, 2024, n=9,233, PT-IgG >=20 IU/mL)
    #    - WJ2024 (Yuan et al., 2026 / S64 ch4_wujin_pertussis_2024.csv Table 2; Changzhou Wujin, 2024, n=521, PT-IgG >=20 & >=80 IU/mL)
    extra_rows: List[Dict[str, object]] = []
    henan_2024_table1 = [
        (0.0, 3.0, 1440, 368),
        (3.0, 5.0, 1446, 209),
        (5.0, 10.0, 1342, 275),
        (10.0, 20.0, 1595, 286),
        (20.0, 40.0, 1274, 201),
        (40.0, 60.0, 1415, 256),
        (60.0, 79.0, 721, 123),
    ]
    for a0, a1, n_s, k_s in henan_2024_table1:
        extra_rows.append({
            "study_id": "SUP-HN2024",
            "title": "2024年河南省人群百日咳血清流行病学研究",
            "location": "河南省16省辖市",
            "criterion_raw": "20 IU/mL",
            "target_raw": "PT-IgG",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "group_raw": "Age",
            "age_start_raw": a0,
            "age_end_raw": a1,
            "sample_size_raw": n_s,
            "positive_rate_raw": k_s / n_s,
        })
    wj_df = pd.read_csv(TABLES_DIR / "ch4_wujin_pertussis_2024.csv")
    wj_age_bounds = {
        "lt1.5y": (0.0, 1.5), "1.5-3y": (1.5, 3.0), "4-5y": (4.0, 5.0),
        "6-9y": (6.0, 9.0), "10-14y": (10.0, 14.0), "15-19y": (15.0, 19.0),
        "20-29y": (20.0, 29.0), "30-39y": (30.0, 39.0), "ge40y": (40.0, 79.0),
    }
    for _, wr in wj_df[wj_df["record_type"] == "serology_age_stratum"].iterrows():
        ag = str(wr["age_group"])
        if ag not in wj_age_bounds:
            continue
        a0, a1 = wj_age_bounds[ag]
        n_s = float(wr["denominator"])
        k_s = float(wr["numerator"])
        cut_str = "20 IU/mL" if wr["measure"] == "anti_pt_IgG_positive" else "80 IU/mL"
        extra_rows.append({
            "study_id": "SUP-WJ2024",
            "title": "Pertussis epidemiology and seroprevalence in Wujin District, Changzhou, China, 2024",
            "location": "江苏省常州市武进区",
            "criterion_raw": cut_str,
            "target_raw": "PT-IgG",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "group_raw": "Age",
            "age_start_raw": a0,
            "age_end_raw": a1,
            "sample_size_raw": n_s,
            "positive_rate_raw": k_s / n_s,
        })
    wb_dedup = pd.concat([wb_dedup, pd.DataFrame(extra_rows)], ignore_index=True)

    wb_dedup["cutoff_num"] = wb_dedup["criterion_raw"].astype(str).str.extract(r"([0-9]+(?:\.[0-9]+)?)")[0].astype(float)
    # Include quantitative concentration assays calibrated in IU/mL or U/mL; explicitly exclude
    # incompatible FDA-U/mL (CNKI-61, PM-23) and dilution-titer scales (1:20, CNKI-29).
    crit_str = wb_dedup["criterion_raw"].astype(str)
    wb_dedup["is_iu"] = (
        crit_str.str.contains(r"(?<![A-Za-z-])(?:IU|U)/m", case=False, na=False, regex=True)
        & ~crit_str.str.contains("FDA", case=False, na=False)
    )
    wb_dedup["rate_num"] = pd.to_numeric(wb_dedup["positive_rate_raw"], errors="coerce")
    wb_dedup["n_num"] = pd.to_numeric(wb_dedup["sample_size_raw"], errors="coerce")
    wb_dedup["age_s"] = pd.to_numeric(wb_dedup["age_start_raw"], errors="coerce")
    wb_dedup["age_e"] = pd.to_numeric(wb_dedup["age_end_raw"], errors="coerce")
    wb_dedup["age_mid"] = np.where(
        wb_dedup["age_s"].notna() & wb_dedup["age_e"].notna(), 0.5 * (wb_dedup["age_s"] + wb_dedup["age_e"]),
        np.where(wb_dedup["age_s"].notna(), wb_dedup["age_s"], wb_dedup["age_e"]),
    )
    ys = wb_dedup["start_date"].astype(str).str.extract(r"(19\d{2}|20\d{2})")[0].astype(float)
    ye = wb_dedup["end_date"].astype(str).str.extract(r"(19\d{2}|20\d{2})")[0].astype(float)
    wb_dedup["yr_mid"] = np.where(ys.notna() & ye.notna(), 0.5 * (ys + ye), np.where(ys.notna(), ys, ye))

    # Clean deduplicated quantitative (IU/mL or U/mL) records
    clean_all = wb_dedup[
        wb_dedup["is_iu"] & wb_dedup["cutoff_num"].notna() & wb_dedup["rate_num"].notna()
        & (wb_dedup["rate_num"] > 0.0) & (wb_dedup["rate_num"] < 1.0)
        & wb_dedup["n_num"].notna() & (wb_dedup["n_num"] >= 30.0)
    ].copy()

    # Primary multivariable dataset: deduplicated age-stratified quantitative strata (group_raw == 'Age')
    df = clean_all[clean_all["group_raw"] == "Age"].copy().reset_index(drop=True)
    df["study_cluster"] = df["study_id"].replace(shared_cohort_map)
    n_age_studies = int(df["study_id"].nunique())
    n_age_clusters = int(df["study_cluster"].nunique())
    n_age_rows = int(len(df))
    print(
        f"  Deduplication audit: raw {n_raw_studies_orig} studies ({n_raw_rows_orig} rows) -> "
        f"dropped 4 twins/overlaps {twin_drop_ids} (Beijing 2019 n=735 present: {has_bj735}) -> "
        f"{clean_all['study_id'].nunique()} valid IU/mL-or-U/mL studies ({len(clean_all)} rows); "
        f"age-stratified main set: {n_age_studies} surveys / {n_age_clusters} independent cohorts ({n_age_rows} strata)."
    )

    df["ln_c"] = np.log(df["cutoff_num"])
    df["age_band"] = pd.cut(
        df["age_mid"], bins=[-0.1, 1.0, 3.0, 5.0, 10.0, 20.0, 120.0],
        labels=["<1岁", "1～2岁", "3～4岁", "5～9岁", "10～19岁", "≥20岁"], right=False,
    ).astype(str)
    df["period"] = pd.cut(
        df["yr_mid"], bins=[2000, 2014.99, 2019.99, 2022.99, 2026],
        labels=["2005—2014年", "2015—2019年", "2020—2022年", "2023—2025年"],
    ).astype(str)
    # Antigen target / assay reporting class (exact from target_raw; map SUP-1 mixed-antigen cleanly)
    is_mixed_tgt = (df["target_raw"] == "All") | df["target_raw"].astype(str).str.contains("mixed-antigen", case=False, na=False)
    df["target_grp"] = np.where(
        df["target_raw"] == "PT-IgG", "PT-IgG明确标定",
        np.where(is_mixed_tgt, "全菌/混合抗原", "未标明靶标或复合口径"),
    )

    # Probit (primary: y = Phi^-1(p), so higher y = higher seropositivity; beta_{ln c} = -1/sigma)
    p_vec = df["rate_num"].to_numpy(dtype=np.float64)
    n_vec = df["n_num"].to_numpy(dtype=np.float64)
    y_probit = stats.norm.ppf(p_vec)
    v_probit = (p_vec * (1.0 - p_vec) / n_vec) / np.maximum(stats.norm.pdf(y_probit) ** 2, 1e-8)

    # Logit (sensitivity: y = ln(p/(1-p)), v = 1/(n*p*(1-p)))
    y_logit = np.log(p_vec / (1.0 - p_vec))
    v_logit = 1.0 / np.maximum(n_vec * p_vec * (1.0 - p_vec), 1e-8)

    clusters = df["study_cluster"].to_numpy()

    # Construct design matrix blocks (Ref: age >=20y, period 2005-2014, target PT-IgG)
    def build_blocks(sub_df: pd.DataFrame) -> Dict[str, Tuple[List[str], np.ndarray]]:
        b_cut = (["对数界值 ln(c)"], sub_df["ln_c"].to_numpy(dtype=np.float64)[:, None])
        age_levels = ["<1岁", "1～2岁", "3～4岁", "5～9岁", "10～19岁"]
        b_age = (
            [f"年龄：{lv} vs ≥20岁" for lv in age_levels],
            np.column_stack([(sub_df["age_band"] == lv).astype(np.float64).to_numpy() for lv in age_levels]),
        )
        per_levels = ["2015—2019年", "2020—2022年", "2023—2025年"]
        b_per = (
            [f"时期：{lv} vs 2005—2014年" for lv in per_levels],
            np.column_stack([(sub_df["period"] == lv).astype(np.float64).to_numpy() for lv in per_levels]),
        )
        tgt_levels = ["全菌/混合抗原", "未标明靶标或复合口径"]
        b_tgt = (
            [f"靶标/试剂口径：{lv} vs PT-IgG" for lv in tgt_levels],
            np.column_stack([(sub_df["target_grp"] == lv).astype(np.float64).to_numpy() for lv in tgt_levels]),
        )
        return {"cutoff": b_cut, "age": b_age, "period": b_per, "target": b_tgt}

    blocks = build_blocks(df)
    block_order = ["cutoff", "age", "period", "target"]
    block_cn = {
        "cutoff": "判定界值 ln(c)",
        "age": "年龄分层（6层）",
        "period": "采样流行时期（4期）",
        "target": "抗原靶标/试剂口径（3类）",
    }

    def assemble_X(keys: Tuple[str, ...]) -> Tuple[List[str], np.ndarray]:
        names = ["截距（参照：≥20岁、2005—2014、PT-IgG）"]
        cols = [np.ones((len(df), 1), dtype=np.float64)]
        for k in keys:
            kn, km = blocks[k]
            names.extend(kn)
            cols.append(km)
        return names, np.hstack(cols)

    # Fit all 2^4 = 16 subsets for exact Shapley/LMG decomposition, marginal R^2, and drop-one LRTs
    subset_fits_probit: Dict[Tuple[str, ...], Dict[str, object]] = {}
    subset_fits_logit: Dict[Tuple[str, ...], Dict[str, object]] = {}
    for r in range(len(block_order) + 1):
        for comb in itertools.combinations(block_order, r):
            _, Xc = assemble_X(comb)
            subset_fits_probit[comb] = fit_three_level_mixed_meta(y_probit, v_probit, Xc, clusters)
            if r in (0, 1, len(block_order) - 1, len(block_order)):
                subset_fits_logit[comb] = fit_three_level_mixed_meta(y_logit, v_logit, Xc, clusters)

    null_p = subset_fits_probit[()]
    full_key = tuple(block_order)
    full_p = subset_fits_probit[full_key]
    null_l = subset_fits_logit[()]
    full_l = subset_fits_logit[full_key]

    def calc_r2_hetero(fit: Dict[str, object], null_fit: Dict[str, object]) -> Tuple[float, float, float]:
        r2_tot = max(0.0, (null_fit["tau2_total"] - fit["tau2_total"]) / null_fit["tau2_total"]) * 100.0
        r2_btw = max(0.0, (null_fit["tau2_study"] - fit["tau2_study"]) / null_fit["tau2_study"]) * 100.0
        r2_wth = max(0.0, (null_fit["sigma2_within"] - fit["sigma2_within"]) / null_fit["sigma2_within"]) * 100.0
        return r2_tot, r2_btw, r2_wth

    # Shapley / LMG exact order-invariant decomposition across all 4! = 24 permutations
    shapley_r2_total = {k: 0.0 for k in block_order}
    shapley_r2_btw = {k: 0.0 for k in block_order}
    shapley_r2_wth = {k: 0.0 for k in block_order}
    shapley_r2_marg = {k: 0.0 for k in block_order}
    perms = list(itertools.permutations(block_order))
    for perm in perms:
        cur: Tuple[str, ...] = ()
        cur_tot, cur_btw, cur_wth = 0.0, 0.0, 0.0
        cur_m = 0.0
        for k in perm:
            nxt = tuple(x for x in block_order if x in cur or x == k)
            nxt_tot, nxt_btw, nxt_wth = calc_r2_hetero(subset_fits_probit[nxt], null_p)
            nxt_m = subset_fits_probit[nxt]["r2_marginal_pct"]
            shapley_r2_total[k] += (nxt_tot - cur_tot) / len(perms)
            shapley_r2_btw[k] += (nxt_btw - cur_btw) / len(perms)
            shapley_r2_wth[k] += (nxt_wth - cur_wth) / len(perms)
            shapley_r2_marg[k] += (nxt_m - cur_m) / len(perms)
            cur, cur_tot, cur_btw, cur_wth, cur_m = nxt, nxt_tot, nxt_btw, nxt_wth, nxt_m

    full_r2_tot, full_r2_btw, full_r2_wth = calc_r2_hetero(full_p, null_p)
    full_r2_tot_l, full_r2_btw_l, full_r2_wth_l = calc_r2_hetero(full_l, null_l)

    decomp_rows = []
    for k in block_order:
        uni = subset_fits_probit[(k,)]
        u_tot, u_btw, u_wth = calc_r2_hetero(uni, null_p)
        u_lrt = max(0.0, 2.0 * (uni["ml_ll"] - null_p["ml_ll"]))
        df_k = blocks[k][1].shape[1]
        u_lrt_p = float(1.0 - stats.chi2.cdf(u_lrt, df=df_k))

        drop_key = tuple(x for x in block_order if x != k)
        drop_fit = subset_fits_probit[drop_key]
        p_lrt = max(0.0, 2.0 * (full_p["ml_ll"] - drop_fit["ml_ll"]))
        p_lrt_p = float(1.0 - stats.chi2.cdf(p_lrt, df=df_k))

        # Logit drop-one LRT check
        drop_fit_l = subset_fits_logit[drop_key]
        p_lrt_l = max(0.0, 2.0 * (full_l["ml_ll"] - drop_fit_l["ml_ll"]))
        p_lrt_p_l = float(1.0 - stats.chi2.cdf(p_lrt_l, df=df_k))

        decomp_rows.append({
            "factor_key": k,
            "因素模块": block_cn[k],
            "自由度": df_k,
            "单因素总异质性R2(%)": round(u_tot, 2),
            "单因素研究间R2(%)": round(u_btw, 2),
            "单因素研究内R2(%)": round(u_wth, 2),
            "单因素边际R2_m(%)": round(uni["r2_marginal_pct"], 2),
            "单因素LRT_chi2": round(u_lrt, 2),
            "单因素LRT_P": u_lrt_p,
            "多因素Shapley总异质性贡献(%)": round(shapley_r2_total[k], 2),
            "多因素Shapley研究间贡献(%)": round(shapley_r2_btw[k], 2),
            "多因素Shapley研究内贡献(%)": round(shapley_r2_wth[k], 2),
            "多因素Shapley边际R2_m贡献(%)": round(shapley_r2_marg[k], 2),
            "占联合可解释边际方差份额(%)": round(shapley_r2_marg[k] / max(full_p["r2_marginal_pct"], 1e-9) * 100.0, 1),
            "多因素剔除LRT_chi2": round(p_lrt, 2),
            "多因素剔除LRT_P": p_lrt_p,
            "Logit敏感性剔除LRT_chi2": round(p_lrt_l, 2),
            "Logit敏感性剔除LRT_P": p_lrt_p_l,
        })

    full_lrt = max(0.0, 2.0 * (full_p["ml_ll"] - null_p["ml_ll"]))
    full_df = sum(blocks[k][1].shape[1] for k in block_order)
    full_lrt_p = float(1.0 - stats.chi2.cdf(full_lrt, df=full_df))
    decomp_rows.append({
        "factor_key": "FULL_MODEL",
        "因素模块": f"四因素联合全模型（{n_age_clusters}项独立队列/{n_age_studies}项去重研究{n_age_rows}年龄层）",
        "自由度": full_df,
        "单因素总异质性R2(%)": round(full_r2_tot, 2),
        "单因素研究间R2(%)": round(full_r2_btw, 2),
        "单因素研究内R2(%)": round(full_r2_wth, 2),
        "单因素边际R2_m(%)": round(full_p["r2_marginal_pct"], 2),
        "单因素LRT_chi2": round(full_lrt, 2),
        "单因素LRT_P": full_lrt_p,
        "多因素Shapley总异质性贡献(%)": round(sum(shapley_r2_total.values()), 2),
        "多因素Shapley研究间贡献(%)": round(sum(shapley_r2_btw.values()), 2),
        "多因素Shapley研究内贡献(%)": round(sum(shapley_r2_wth.values()), 2),
        "多因素Shapley边际R2_m贡献(%)": round(sum(shapley_r2_marg.values()), 2),
        "占联合可解释边际方差份额(%)": 100.0,
        "多因素剔除LRT_chi2": round(full_lrt, 2),
        "多因素剔除LRT_P": full_lrt_p,
        "Logit敏感性剔除LRT_chi2": round(max(0.0, 2.0 * (full_l["ml_ll"] - null_l["ml_ll"])), 2),
        "Logit敏感性剔除LRT_P": float(1.0 - stats.chi2.cdf(max(0.0, 2.0 * (full_l["ml_ll"] - null_l["ml_ll"])), df=full_df)),
    })
    decomp_df = pd.DataFrame(decomp_rows)
    decomp_df.to_csv(OUT_DIR / "ch4_ext2_china65_variance_decomp_cn.csv", index=False)

    # Full model CRVE coefficients table (Probit + Logit)
    full_names, X_full = assemble_X(full_key)
    t_crit = float(stats.t.ppf(0.975, df=full_p["df_crve"]))
    coef_rows = []
    for j, nm in enumerate(full_names):
        bp, sep_m, sep_c, pp_c = float(full_p["beta"][j]), float(full_p["se_model"][j]), float(full_p["se_crve"][j]), float(full_p["p_crve"][j])
        bl, sel_c, pl_c = float(full_l["beta"][j]), float(full_l["se_crve"][j]), float(full_l["p_crve"][j])
        coef_rows.append({
            "parameter": nm,
            "probit_beta": round(bp, 4),
            "probit_se_model": round(sep_m, 4),
            "probit_se_crve": round(sep_c, 4),
            "probit_ci95_lo_crve": round(bp - t_crit * sep_c, 4),
            "probit_ci95_hi_crve": round(bp + t_crit * sep_c, 4),
            "probit_p_crve": float(f"{pp_c:.4e}") if pp_c < 1e-4 else round(pp_c, 6),
            "logit_beta": round(bl, 4),
            "logit_se_crve": round(sel_c, 4),
            "logit_or": round(math.exp(bl), 3) if j > 0 else np.nan,
            "logit_p_crve": float(f"{pl_c:.4e}") if pl_c < 1e-4 else round(pl_c, 6),
        })
    coef_df = pd.DataFrame(coef_rows)
    coef_df.to_csv(OUT_DIR / "ch4_ext2_china65_meta_coefs.csv", index=False)

    # Sensitivity 1: strictly PT-IgG explicit deduplicated age-stratified subset
    df_pt = df[df["target_raw"] == "PT-IgG"].copy().reset_index(drop=True)
    p_pt = df_pt["rate_num"].to_numpy()
    y_pt = stats.norm.ppf(p_pt)
    v_pt = (p_pt * (1.0 - p_pt) / df_pt["n_num"].to_numpy()) / np.maximum(stats.norm.pdf(y_pt) ** 2, 1e-8)
    b_pt = build_blocks(df_pt)
    X_pt_null = np.ones((len(df_pt), 1))
    X_pt_full = np.hstack([X_pt_null, b_pt["cutoff"][1], b_pt["age"][1], b_pt["period"][1]])
    pt_null = fit_three_level_mixed_meta(y_pt, v_pt, X_pt_null, df_pt["study_id"].to_numpy())
    pt_full = fit_three_level_mixed_meta(y_pt, v_pt, X_pt_full, df_pt["study_id"].to_numpy())
    pt_r2_tot, pt_r2_btw, pt_r2_wth = calc_r2_hetero(pt_full, pt_null)

    # Sensitivity 2: Pure within-study multi-cutoff slope (ONLY studies with >=2 cutoffs on same blood samples!)
    multi_cut_sids = df_pt.groupby("study_id")["cutoff_num"].nunique()
    multi_cut_sids = multi_cut_sids[multi_cut_sids >= 2].index.tolist()
    df_mc = df_pt[df_pt["study_id"].isin(multi_cut_sids)].copy().reset_index(drop=True)
    p_mc = df_mc["rate_num"].to_numpy()
    y_mc = stats.norm.ppf(p_mc)
    v_mc = (p_mc * (1.0 - p_mc) / df_mc["n_num"].to_numpy()) / np.maximum(stats.norm.pdf(y_mc) ** 2, 1e-8)
    # Within-study centered ln(c) & age controls isolating pure same-sample cutoff effect
    b_mc = build_blocks(df_mc)
    ln_c_within = df_mc["ln_c"] - df_mc.groupby("study_id")["ln_c"].transform("mean")
    X_mc = np.hstack([np.ones((len(df_mc), 1)), ln_c_within.to_numpy()[:, None], b_mc["age"][1]])
    mc_fit = fit_three_level_mixed_meta(y_mc, v_mc, X_mc, df_mc["study_id"].to_numpy())

    # Save tidy plot data for Figure 4-10 (empirical strata + predicted curves by age band at reference period/target)
    df["pos_pct"] = df["rate_num"] * 100.0
    df[["study_id", "study_cluster", "cutoff_num", "age_mid", "age_band", "period", "target_grp", "n_num", "pos_pct", "yr_mid"]].to_csv(
        OUT_DIR / "ch4_ext2_china65_plotdata.csv", index=False
    )

    # Predicted smooth cutoff curves by age band from the 3-level REML model (at 2015-2019 & PT-IgG reference)
    c_grid = np.geomspace(16.0, 100.0, 60)
    pred_rows = []
    age_cats = ["<1岁", "1～2岁", "3～4岁", "5～9岁", "10～19岁", "≥20岁"]
    b_hat = full_p["beta"]
    age_idx_map = {"<1岁": 2, "1～2岁": 3, "3～4岁": 4, "5～9岁": 5, "10～19岁": 6}
    for ag in age_cats:
        ag_eff = float(b_hat[age_idx_map[ag]]) if ag in age_idx_map else 0.0
        per_eff = float(b_hat[7])
        for c_v in c_grid:
            yp = float(b_hat[0]) + float(b_hat[1]) * math.log(float(c_v)) + ag_eff + per_eff
            pred_rows.append({
                "age_band": ag, "cutoff_iu_ml": round(float(c_v), 3),
                "pred_pos_pct": round(float(stats.norm.cdf(yp) * 100.0), 4),
            })
    pd.DataFrame(pred_rows).to_csv(OUT_DIR / "ch4_ext2_china65_pred_curves.csv", index=False)

    res_4c = {
        "n_raw_rows_original": n_raw_rows_orig,
        "n_raw_studies_original": n_raw_studies_orig,
        "beijing_2019_n735_present": has_bj735,
        "twin_studies_removed": twin_drop_ids,
        "shared_cohort_clusters": {"TIANJIN-2010-2012": ["PM-26", "WF-36"]},
        "n_dedup_raw_studies": int(wb_dedup["study_id"].nunique()),
        "n_valid_iu_all_rows": int(len(clean_all)),
        "n_valid_iu_all_studies": int(clean_all["study_id"].nunique()),
        "n_age_iu_rows": n_age_rows,
        "n_age_iu_studies": n_age_studies,
        "n_age_iu_clusters": n_age_clusters,
        "full_model_df_crve": int(full_p["df_crve"]),
        "null_model_probit": {
            "tau2_study": round(null_p["tau2_study"], 4),
            "sigma2_within": round(null_p["sigma2_within"], 4),
            "tau2_total": round(null_p["tau2_total"], 4),
            "i2_total_pct": round(null_p["i2_total_pct"], 2),
            "i2_study_pct": round(null_p["i2_study_pct"], 2),
            "i2_within_pct": round(null_p["i2_within_pct"], 2),
        },
        "full_model_probit": {
            "tau2_study": round(full_p["tau2_study"], 4),
            "sigma2_within": round(full_p["sigma2_within"], 4),
            "tau2_total": round(full_p["tau2_total"], 4),
            "r2_total_hetero_pct": round(full_r2_tot, 2),
            "r2_between_study_pct": round(full_r2_btw, 2),
            "r2_within_study_pct": round(full_r2_wth, 2),
            "r2_marginal_ns_pct": round(full_p["r2_marginal_pct"], 2),
            "r2_conditional_ns_pct": round(full_p["r2_conditional_pct"], 2),
            "full_lrt_chi2": round(full_lrt, 2),
            "full_lrt_df": full_df,
            "full_lrt_p": full_lrt_p,
        },
        "full_model_logit_sensitivity": {
            "r2_total_hetero_pct": round(full_r2_tot_l, 2),
            "r2_between_study_pct": round(full_r2_btw_l, 2),
            "r2_within_study_pct": round(full_r2_wth_l, 2),
            "r2_marginal_ns_pct": round(full_l["r2_marginal_pct"], 2),
        },
        "pt_igg_only_sensitivity": {
            "n_rows": int(len(df_pt)),
            "n_studies": int(df_pt["study_id"].nunique()),
            "probit_beta_lnc": round(float(pt_full["beta"][1]), 4),
            "probit_se_crve_lnc": round(float(pt_full["se_crve"][1]), 4),
            "r2_total_hetero_pct": round(pt_r2_tot, 2),
            "r2_between_study_pct": round(pt_r2_btw, 2),
            "r2_within_study_pct": round(pt_r2_wth, 2),
            "r2_marginal_ns_pct": round(pt_full["r2_marginal_pct"], 2),
        },
        "within_study_multicutoff_pt_sensitivity": {
            "n_studies_ge2_cutoffs": int(len(multi_cut_sids)),
            "n_rows": int(len(df_mc)),
            "within_study_probit_beta_lnc": round(float(mc_fit["beta"][1]), 4),
            "within_study_se_crve_lnc": round(float(mc_fit["se_crve"][1]), 4),
            "within_study_p_crve": round(float(mc_fit["p_crve"][1]), 6),
        },
        "shapley_r2_total_pct": {k: round(v, 2) for k, v in shapley_r2_total.items()},
        "shapley_r2_between_pct": {k: round(v, 2) for k, v in shapley_r2_btw.items()},
        "shapley_r2_within_pct": {k: round(v, 2) for k, v in shapley_r2_wth.items()},
        "shapley_r2_marginal_pct": {k: round(v, 2) for k, v in shapley_r2_marg.items()},
    }
    with (OUT_DIR / "ch4_ext2_china65_summary.json").open("w", encoding="utf-8") as f:
        json.dump(res_4c, f, ensure_ascii=False, indent=2)

    print(f"  Null model ({n_age_studies} dedup studies, {n_age_rows} age strata): I^2_total={null_p['i2_total_pct']:.2f}% (study={null_p['i2_study_pct']:.1f}%, within={null_p['i2_within_pct']:.1f}%)")
    print(f"  Full 4-block Probit model: R^2_total={full_r2_tot:.2f}% (between={full_r2_btw:.2f}%, within={full_r2_wth:.2f}%), R^2_marginal={full_p['r2_marginal_pct']:.2f}%, LRT={full_lrt:.2f} (df={full_df}, p={full_lrt_p:.3e})")
    print(f"  PT-IgG only ({len(df_pt)} rows, {df_pt['study_id'].nunique()} studies): R^2_total={pt_r2_tot:.2f}%, beta_lnc={pt_full['beta'][1]:.4f} (SE={pt_full['se_crve'][1]:.4f})")
    print(f"  Pure within-study >=2-cutoff PT-IgG ({len(multi_cut_sids)} studies, {len(df_mc)} rows): beta_within_lnc={mc_fit['beta'][1]:.4f} (CRVE SE={mc_fit['se_crve'][1]:.4f}, p={mc_fit['p_crve'][1]:.3e})")
    print("  Shapley/LMG R^2_total shares (%):", {k: round(v, 2) for k, v in shapley_r2_total.items()})
    print("  Shapley/LMG R^2_marginal shares (%):", {k: round(v, 2) for k, v in shapley_r2_marg.items()})
    print(decomp_df[["因素模块", "单因素总异质性R2(%)", "单因素研究间R2(%)", "单因素研究内R2(%)", "多因素Shapley总异质性贡献(%)", "多因素剔除LRT_chi2", "多因素剔除LRT_P"]].to_string(index=False))
    print("\n  Key Probit CRVE Coefficients:")
    print(coef_df[["parameter", "probit_beta", "probit_se_crve", "probit_p_crve", "logit_or", "logit_p_crve"]].to_string(index=False))
    return res_4c


# ---------------------------------------------------------------------------
# MODULE 4D: National 1.42B Four-Tier Burden & WAIFW Infant Source Attribution
# ---------------------------------------------------------------------------
def get_wpp2024_8group_pop(year: int) -> np.ndarray:
    """Aggregate UN WPP 2024 China single-age population (in persons) into exact 8 pyramid groups."""
    wpp = pd.read_csv(ROOT / "data/demography_contact/china_single_age_source.csv")
    sub = wpp[wpp["Time"] == year].copy()
    sub["age"] = pd.to_numeric(sub["AgeGrpStart"], errors="coerce")
    # PopTotal is in thousands -> multiply by 1,000 for exact persons
    p0 = float(sub.loc[sub["age"] == 0, "PopTotal"].sum()) * 1000.0
    return np.array([
        p0 * (3.0 / 12.0),                                               # 0-2m (uniform birth split)
        p0 * (9.0 / 12.0),                                               # 3-11m
        float(sub.loc[(sub["age"] >= 1) & (sub["age"] <= 4), "PopTotal"].sum()) * 1000.0,
        float(sub.loc[(sub["age"] >= 5) & (sub["age"] <= 9), "PopTotal"].sum()) * 1000.0,
        float(sub.loc[(sub["age"] >= 10) & (sub["age"] <= 17), "PopTotal"].sum()) * 1000.0,
        float(sub.loc[(sub["age"] >= 18) & (sub["age"] <= 39), "PopTotal"].sum()) * 1000.0,
        float(sub.loc[(sub["age"] >= 40) & (sub["age"] <= 64), "PopTotal"].sum()) * 1000.0,
        float(sub.loc[sub["age"] >= 65, "PopTotal"].sum()) * 1000.0,
    ], dtype=np.float64)


def run_module_4d_national_burden_waifw() -> Dict[str, object]:
    print("\n" + "=" * 72)
    print("MODULE 4D: National Four-Tier Conditional Burden & WAIFW (Dual Kinetics)")
    print("=" * 72)

    # 1. Load rebuilt Module 2 outputs & direct catalytic engine (ZERO legacy serion-only or synthetic infant split!)
    pyr_reg = pd.read_csv(ROOT / "results/fusion/ch4_m2_surveillance_pyramid_8groups.csv")
    kernels = m2_mod.compute_ecdc_persistence_kernels()
    inputs = m2_mod.build_contact_and_surveillance_inputs()
    S_imm = inputs["S_imm"]
    cexp = inputs["contact_exposure"]
    C_mat = inputs["C_mat"]  # C_mat[a, b] = daily contacts of age group a with age group b
    yw_sym = inputs["yiwu_sym_per100k"]
    yw_pop = inputs["yiwu_pop_8"]
    yw_cases = inputs["yiwu_cases_8"]
    hosp_base_rate = inputs["hosp_rates_8"]  # Dai 2025 Table 2 direct (270.61 vs 194.79) + conserved Table 3!
    hosp_cases = inputs["hosp_cases_8"]
    hosp_eff_pop = inputs["hosp_eff_pop_8"]
    notif_base_rate = inputs["notif_base_8"]

    # Refit all 4 scenario combinations directly via rebuilt M2 engine
    fit_nom = m2_mod.fit_sero_catalytic_core(kernels, inputs, kinetics_scenario="nominal_ecdc", strict_age_matched_only=False)
    fit_ser = m2_mod.fit_sero_catalytic_core(kernels, inputs, kinetics_scenario="serion_2008_scaled", strict_age_matched_only=False)
    fit_nom_st = m2_mod.fit_sero_catalytic_core(kernels, inputs, kinetics_scenario="nominal_ecdc", strict_age_matched_only=True)
    fit_ser_st = m2_mod.fit_sero_catalytic_core(kernels, inputs, kinetics_scenario="serion_2008_scaled", strict_age_matched_only=True)

    # Verify exact numerical identity with registered Module 2 CSV
    assert float(np.max(np.abs(fit_nom["inf_base_per100k"] - pyr_reg["inf_base_per100k"].to_numpy()))) < 0.05
    assert float(np.max(np.abs(fit_ser["inf_base_per100k"] - pyr_reg["serion_inf_base_per100k"].to_numpy()))) < 0.05
    assert float(np.max(np.abs(hosp_base_rate - pyr_reg["hosp_active_per100k"].to_numpy()))) < 0.05

    # 2. UN WPP 2024 China Population (Primary: 2024 = 14.2091亿; Sensitivity: 2021 = 14.2678亿)
    pop_2024 = get_wpp2024_8group_pop(2024)
    pop_2021 = get_wpp2024_8group_pop(2021)
    tot_pop = float(np.sum(pop_2024))
    W = 1e4  # persons -> 万例
    ag_labels = pyr_reg["age_label_cn"].tolist()

    # 3. 10,000 Correlated Monte Carlo Draws for Symptomatic (Dai 2024) & Hospitalization (Dai 2025) Tiers
    N_MC = 10000
    rng = np.random.default_rng(20261201)

    # Exact Gamma count draws for Yiwu symptomatic rates & Dai 2025 hospitalization rates (avoiding circular s_post prior)
    yw_rate_mc = np.zeros((N_MC, 8), dtype=np.float64)
    hosp_rate_mc = np.zeros((N_MC, 8), dtype=np.float64)
    for i in range(8):
        yw_rate_mc[:, i] = rng.gamma(shape=max(yw_cases[i], 0.5), scale=1.0, size=N_MC) / yw_pop[i] * 1e5
        hosp_rate_mc[:, i] = rng.gamma(shape=max(hosp_cases[i], 0.5), scale=1.0, size=N_MC) / hosp_eff_pop[i] * 1e5

    sym_b_mc = (yw_rate_mc / 1e5) * pop_2024[None, :]
    hosp_b_mc = (hosp_rate_mc / 1e5) * pop_2024[None, :]

    sym_b_pt = (yw_sym / 1e5) * pop_2024 / W
    hosp_b_pt = (hosp_base_rate / 1e5) * pop_2024 / W
    notif_b_pt = (notif_base_rate / 1e5) * pop_2024 / W
    tot_sym_b = float(np.sum(sym_b_pt))
    tot_hosp_b = float(np.sum(hosp_b_pt))
    tot_notif_b = float(np.sum(notif_b_pt))

    macro_groups = [
        ("未满1岁婴儿（0～11月龄）", [0, 1]),
        ("学龄及青少年（5～17岁）", [3, 4]),
        ("成年人合计（≥18岁）", [5, 6, 7]),
        ("全国全年龄合计", list(range(8))),
    ]

    # Helper: run full 10,000 MC infection + resurgence projection for any kinetics fit
    def project_kinetics_scenario(fit_obj: Dict[str, object], seed_offset: int) -> Dict[str, object]:
        r_loc = np.random.default_rng(20261201 + seed_offset)
        th_draws = r_loc.multivariate_normal(fit_obj["theta_hat"], fit_obj["cov_quasi"], size=N_MC)
        # Propagate persistence-window Omega(c) log-normal CV=20% structural uncertainty into FOI
        om_mult_draws = np.exp(r_loc.normal(0.0, 0.20, size=N_MC))
        inf_b_mc = np.zeros((N_MC, 8), dtype=np.float64)
        inf_r_mc = np.zeros((N_MC, 8), dtype=np.float64)
        mres_draws = np.exp(th_draws[:, 3])
        for d in range(N_MC):
            lb, lr = m2_mod.unpack_lambda_4p(th_draws[d], S_imm, cexp)
            # Small-lambda catalytic scaling: lambda ~ 1/Omega -> multiply by 1/om_mult
            inv_om = 1.0 / om_mult_draws[d]
            inf_b_mc[d] = (1.0 - np.exp(-lb * inv_om)) * pop_2024
            inf_r_mc[d] = (1.0 - np.exp(-lr * inv_om)) * pop_2024

        inf_b_rate = fit_obj["inf_base_per100k"]
        inf_r_rate = fit_obj["inf_res_per100k"]
        m_res_pt = math.exp(float(fit_obj["theta_hat"][3]))
        inf_b_pt = (inf_b_rate / 1e5) * pop_2024 / W
        inf_r_pt = (inf_r_rate / 1e5) * pop_2024 / W
        sym_r_pt = sym_b_pt * m_res_pt
        hosp_r_pt = hosp_b_pt * m_res_pt
        hosp_r_mc = hosp_b_mc * mres_draws[:, None]

        tot_ib = float(np.sum(inf_b_pt))
        tot_ir = float(np.sum(inf_r_pt))
        tot_ib_2021 = float(np.sum((inf_b_rate / 1e5) * pop_2021 / W))

        m_dict: Dict[str, object] = {}
        for m_lbl, idxs in macro_groups:
            p_m = float(np.sum(pop_2024[idxs]))
            ib_m = float(np.sum(inf_b_pt[idxs]))
            ir_m = float(np.sum(inf_r_pt[idxs]))
            sb_m = float(np.sum(sym_b_pt[idxs]))
            sr_m = float(np.sum(sym_r_pt[idxs]))
            hb_m = float(np.sum(hosp_b_pt[idxs]))
            hr_m = float(np.sum(hosp_r_pt[idxs]))
            nb_m = float(np.sum(notif_b_pt[idxs]))
            ib_dr = np.sum(inf_b_mc[:, idxs], axis=1)
            ir_dr = np.sum(inf_r_mc[:, idxs], axis=1)
            sb_dr = np.sum(sym_b_mc[:, idxs], axis=1)
            hb_dr = np.sum(hosp_b_mc[:, idxs], axis=1)
            hr_dr = np.sum(hosp_r_mc[:, idxs], axis=1)
            m_dict[m_lbl] = {
                "pop_wan": round(p_m / W, 1),
                "pop_pct": round(p_m / tot_pop * 100.0, 2),
                "inf_base_wan": round(ib_m, 1),
                "inf_base_ui95": [round(float(np.percentile(ib_dr / W, 2.5)), 1), round(float(np.percentile(ib_dr / W, 97.5)), 1)],
                "inf_base_share_pct": round(ib_m / tot_ib * 100.0, 2),
                "inf_resurg_wan": round(ir_m, 1),
                "inf_resurg_ui95": [round(float(np.percentile(ir_dr / W, 2.5)), 1), round(float(np.percentile(ir_dr / W, 97.5)), 1)],
                "sym_base_wan": round(sb_m, 2),
                "sym_base_ui95": [round(float(np.percentile(sb_dr / W, 2.5)), 2), round(float(np.percentile(sb_dr / W, 97.5)), 2)],
                "sym_base_share_pct": round(sb_m / tot_sym_b * 100.0, 2),
                "sym_resurg_wan": round(sr_m, 2),
                "hosp_base_wan": round(hb_m, 2),
                "hosp_base_ui95": [round(float(np.percentile(hb_dr / W, 2.5)), 2), round(float(np.percentile(hb_dr / W, 97.5)), 2)],
                "hosp_base_share_pct": round(hb_m / tot_hosp_b * 100.0, 2),
                "hosp_enrichment_vs_pop": round((hb_m / tot_hosp_b) / (p_m / tot_pop), 1),
                "hosp_resurg_wan": round(hr_m, 2),
                "hosp_resurg_ui95": [round(float(np.percentile(hr_dr / W, 2.5)), 2), round(float(np.percentile(hr_dr / W, 97.5)), 2)],
                "notif_base_wan": round(nb_m, 3),
                "notif_base_share_pct": round(nb_m / tot_notif_b * 100.0, 2),
            }
        return {
            "fit": fit_obj,
            "inf_b_pt": inf_b_pt,
            "inf_r_pt": inf_r_pt,
            "inf_b_mc": inf_b_mc,
            "inf_r_mc": inf_r_mc,
            "tot_inf_b": tot_ib,
            "tot_inf_r": tot_ir,
            "tot_inf_b_2021": tot_ib_2021,
            "macro": m_dict,
            "m_res_pt": m_res_pt,
        }

    proj_nom = project_kinetics_scenario(fit_nom, seed_offset=10)
    proj_ser = project_kinetics_scenario(fit_ser, seed_offset=20)
    proj_nom_st = project_kinetics_scenario(fit_nom_st, seed_offset=30)
    proj_ser_st = project_kinetics_scenario(fit_ser_st, seed_offset=40)

    sym_b_tot_2021 = float(np.sum((yw_sym / 1e5) * pop_2021 / W))
    hosp_b_tot_2021 = float(np.sum((hosp_base_rate / 1e5) * pop_2021 / W))

    def fmt_ci_wan(pt: float, draws_persons: np.ndarray, dec: int = 1) -> str:
        lo = float(np.percentile(draws_persons / W, 2.5))
        hi = float(np.percentile(draws_persons / W, 97.5))
        return f"{pt:.{dec}f}（{lo:.{dec}f}～{hi:.{dec}f}）"

    # Build publication Table 4-7 CSV (ch4_ext3_national_four_tier_burden_cn.csv)
    # Primary = transparent nominal_ecdc; side-by-side column for Serion 2008 sensitivity!
    tab47_rows = []
    for i in range(8):
        tab47_rows.append({
            "年龄组": ag_labels[i],
            "2024年人口（万人，占比%）": f"{pop_2024[i]/W:.1f}（{pop_2024[i]/tot_pop*100:.2f}%）",
            "常态总感染·名义核（万例，95% UI）": fmt_ci_wan(proj_nom["inf_b_pt"][i], proj_nom["inf_b_mc"][:, i], 1),
            "常态总感染占比（%）": round(proj_nom["inf_b_pt"][i] / proj_nom["tot_inf_b"] * 100.0, 2),
            "常态总感染·Serion敏感性（万例，95% UI）": fmt_ci_wan(proj_ser["inf_b_pt"][i], proj_ser["inf_b_mc"][:, i], 1),
            "2024复燃总感染·名义核（万例，95% UI）": fmt_ci_wan(proj_nom["inf_r_pt"][i], proj_nom["inf_r_mc"][:, i], 1),
            "常态症状发病（万例，95% UI）": fmt_ci_wan(sym_b_pt[i], sym_b_mc[:, i], 2),
            "常态症状占比（%）": round(sym_b_pt[i] / tot_sym_b * 100.0, 2),
            "常态确诊住院（万例，95% UI）": fmt_ci_wan(hosp_b_pt[i], hosp_b_mc[:, i], 2),
            "常态住院占比（%）": round(hosp_b_pt[i] / tot_hosp_b * 100.0, 2),
            "常规被动报告（万例）": round(notif_b_pt[i], 3),
            "被动报告占比（%）": round(notif_b_pt[i] / tot_notif_b * 100.0, 2),
        })

    for m_lbl, idxs in macro_groups:
        p_m = float(np.sum(pop_2024[idxs]))
        ib_nom_m = float(np.sum(proj_nom["inf_b_pt"][idxs]))
        ir_nom_m = float(np.sum(proj_nom["inf_r_pt"][idxs]))
        ib_ser_m = float(np.sum(proj_ser["inf_b_pt"][idxs]))
        sb_m = float(np.sum(sym_b_pt[idxs]))
        hb_m = float(np.sum(hosp_b_pt[idxs]))
        nb_m = float(np.sum(notif_b_pt[idxs]))
        tab47_rows.append({
            "年龄组": m_lbl,
            "2024年人口（万人，占比%）": f"{p_m/W:.1f}（{p_m/tot_pop*100:.2f}%）",
            "常态总感染·名义核（万例，95% UI）": fmt_ci_wan(ib_nom_m, np.sum(proj_nom["inf_b_mc"][:, idxs], axis=1), 1),
            "常态总感染占比（%）": round(ib_nom_m / proj_nom["tot_inf_b"] * 100.0, 2),
            "常态总感染·Serion敏感性（万例，95% UI）": fmt_ci_wan(ib_ser_m, np.sum(proj_ser["inf_b_mc"][:, idxs], axis=1), 1),
            "2024复燃总感染·名义核（万例，95% UI）": fmt_ci_wan(ir_nom_m, np.sum(proj_nom["inf_r_mc"][:, idxs], axis=1), 1),
            "常态症状发病（万例，95% UI）": fmt_ci_wan(sb_m, np.sum(sym_b_mc[:, idxs], axis=1), 2),
            "常态症状占比（%）": round(sb_m / tot_sym_b * 100.0, 2),
            "常态确诊住院（万例，95% UI）": fmt_ci_wan(hb_m, np.sum(hosp_b_mc[:, idxs], axis=1), 2),
            "常态住院占比（%）": round(hb_m / tot_hosp_b * 100.0, 2),
            "常规被动报告（万例）": round(nb_m, 3),
            "被动报告占比（%）": round(nb_m / tot_notif_b * 100.0, 2),
        })

    tab47_df = pd.DataFrame(tab47_rows)
    tab47_df.to_csv(OUT_DIR / "ch4_ext3_national_four_tier_burden_cn.csv", index=False)
    tab47_df.to_csv(TABLES_DIR / "ch4_ext3_national_four_tier_burden_cn.csv", index=False)

    # Compact dual-kinetics × strict-age-matched comparison CSV
    dual_comp_rows = []
    for s_key, s_cn, prj in [
        ("nominal_ecdc_all_mixture", "名义ECDC核（全量26层混合，主情景）", proj_nom),
        ("serion_2008_all_mixture", "Serion 2008历史换算核（全量26层，敏感性）", proj_ser),
        ("nominal_ecdc_strict_age", "名义ECDC核（严格分龄13层，敏感性）", proj_nom_st),
        ("serion_2008_strict_age", "Serion 2008核（严格分龄13层，敏感性）", proj_ser_st),
    ]:
        t_all = prj["macro"]["全国全年龄合计"]
        t_ad = prj["macro"]["成年人合计（≥18岁）"]
        t_sc = prj["macro"]["学龄及青少年（5～17岁）"]
        t_in = prj["macro"]["未满1岁婴儿（0～11月龄）"]
        dual_comp_rows.append({
            "scenario_id": s_key,
            "scenario_cn": s_cn,
            "inf_base_total_wan": t_all["inf_base_wan"],
            "inf_base_ui95_lo_wan": t_all["inf_base_ui95"][0],
            "inf_base_ui95_hi_wan": t_all["inf_base_ui95"][1],
            "inf_resurg_total_wan": t_all["inf_resurg_wan"],
            "inf_resurg_ui95_lo_wan": t_all["inf_resurg_ui95"][0],
            "inf_resurg_ui95_hi_wan": t_all["inf_resurg_ui95"][1],
            "adult_ge18_inf_share_pct": t_ad["inf_base_share_pct"],
            "school_5_17_inf_share_pct": t_sc["inf_base_share_pct"],
            "infant_lt1_inf_share_pct": t_in["inf_base_share_pct"],
            "sym_base_total_wan": t_all["sym_base_wan"],
            "hosp_base_total_wan": t_all["hosp_base_wan"],
            "infant_lt1_hosp_share_pct": t_in["hosp_base_share_pct"],
            "infant_lt1_hosp_enrichment": t_in["hosp_enrichment_vs_pop"],
            "infant_0_2m_hosp_share_pct": round(hosp_b_pt[0] / tot_hosp_b * 100.0, 2),
            "infant_0_2m_hosp_enrichment": round((hosp_b_pt[0] / tot_hosp_b) / (pop_2024[0] / tot_pop), 1),
        })
    pd.DataFrame(dual_comp_rows).to_csv(OUT_DIR / "ch4_ext3_dual_kinetics_burden_comparison_cn.csv", index=False)

    # 4. WAIFW Infant Infection Source Attribution under BOTH nominal_ecdc & serion_2008_scaled
    # Note: Prem 8x8 matrix has identical contact row for 0-2m and 3-11m (C[0, :] == C[1, :]),
    # so 0-2m and <1y share identical WAIFW source attribution shares.
    c_inf = C_mat[0, :].copy()
    assert np.allclose(C_mat[0, :], C_mat[1, :])

    kappa_grid = [0.00, 0.10, 0.15, 0.25, 0.35, 0.50]
    waifw_rows: List[Dict[str, object]] = []
    waifw_summary: Dict[str, object] = {}

    for kin_key, prj in [("nominal_ecdc", proj_nom), ("serion_2008_scaled", proj_ser)]:
        inf_b_p = prj["fit"]["inf_base_per100k"] / 1e5
        inf_r_p = prj["fit"]["inf_res_per100k"] / 1e5
        # Cross-source conditional symptomatic fraction s_b = clip(I_sym_yiwu / I_inf, 0, 0.99)
        s_cond_pt = np.clip((yw_sym / 1e5) / np.maximum(inf_b_p, 1e-8), 1e-5, 0.99)
        inf_b_rate_mc = prj["inf_b_mc"] / pop_2024[None, :]
        s_cond_mc = np.clip((yw_rate_mc / 1e5) / np.maximum(inf_b_rate_mc, 1e-8), 1e-5, 0.99)

        kin_dict: Dict[str, object] = {"s_cond_pt_pct": [round(float(x * 100.0), 2) for x in s_cond_pt]}
        for era_key, inf_p_vec in [("baseline", inf_b_p), ("resurgence", inf_r_p)]:
            era_dict: Dict[str, object] = {}
            for kappa_a in kappa_grid:
                eff_b = inf_p_vec * (s_cond_pt + kappa_a * (1.0 - s_cond_pt))
                haz_b = c_inf * eff_b
                tot_haz = float(np.sum(haz_b))
                shares = haz_b / tot_haz * 100.0
                haz_sym = c_inf * inf_p_vec * s_cond_pt
                haz_asym = c_inf * inf_p_vec * kappa_a * (1.0 - s_cond_pt)
                sym_total_share = float(np.sum(haz_sym) / tot_haz * 100.0)
                asym_total_share = float(np.sum(haz_asym) / tot_haz * 100.0)

                if era_key == "baseline":
                    eff_mc = inf_b_rate_mc * (s_cond_mc + kappa_a * (1.0 - s_cond_mc))
                    haz_mc = c_inf[None, :] * eff_mc
                    sh_mc = haz_mc / np.sum(haz_mc, axis=1, keepdims=True) * 100.0
                    sh_lo = np.percentile(sh_mc, 2.5, axis=0)
                    sh_hi = np.percentile(sh_mc, 97.5, axis=0)
                    grp_mc = {
                        "infants_0_11m": np.sum(sh_mc[:, [0, 1]], axis=1),
                        "toddlers_1_4y": sh_mc[:, 2],
                        "school_5_17y": np.sum(sh_mc[:, [3, 4]], axis=1),
                        "school_5_9y": sh_mc[:, 3],
                        "adol_10_17y": sh_mc[:, 4],
                        "young_adult_18_39y": sh_mc[:, 5],
                        "older_adult_ge40y": np.sum(sh_mc[:, [6, 7]], axis=1),
                        "all_adults_ge18y": np.sum(sh_mc[:, [5, 6, 7]], axis=1),
                    }
                else:
                    sh_lo = np.full(8, np.nan)
                    sh_hi = np.full(8, np.nan)
                    grp_mc = {}

                for j in range(8):
                    waifw_rows.append({
                        "kinetics_scenario": kin_key,
                        "era": era_key,
                        "kappa_asym": kappa_a,
                        "source_order": j + 1,
                        "source_age_cn": ag_labels[j],
                        "daily_contacts_with_infant": round(float(c_inf[j]), 3),
                        "share_total_pct": round(float(shares[j]), 2),
                        "share_ci_lo_pct": round(float(sh_lo[j]), 2) if era_key == "baseline" else np.nan,
                        "share_ci_hi_pct": round(float(sh_hi[j]), 2) if era_key == "baseline" else np.nan,
                        "share_via_sym_pct": round(float(haz_sym[j] / tot_haz * 100.0), 2),
                        "share_via_asym_pct": round(float(haz_asym[j] / tot_haz * 100.0), 2),
                    })

                k_lbl = f"kappa_{kappa_a:.2f}"
                era_dict[k_lbl] = {
                    "sym_total_share_pct": round(sym_total_share, 2),
                    "asym_total_share_pct": round(asym_total_share, 2),
                    "by_group_pct": {
                        "infants_0_11m": round(float(np.sum(shares[[0, 1]])), 2),
                        "toddlers_1_4y": round(float(shares[2]), 2),
                        "school_5_9y": round(float(shares[3]), 2),
                        "adol_10_17y": round(float(shares[4]), 2),
                        "school_5_17y": round(float(np.sum(shares[[3, 4]])), 2),
                        "young_adult_18_39y": round(float(shares[5]), 2),
                        "middle_adult_40_64y": round(float(shares[6]), 2),
                        "elderly_65plus": round(float(shares[7]), 2),
                        "older_adult_ge40y": round(float(np.sum(shares[[6, 7]])), 2),
                        "all_adults_ge18y": round(float(np.sum(shares[[5, 6, 7]])), 2),
                    },
                }
                if era_key == "baseline":
                    era_dict[k_lbl]["by_group_ci95_pct"] = {
                        gk: [round(float(np.percentile(gv, 2.5)), 2), round(float(np.percentile(gv, 97.5)), 2)]
                        for gk, gv in grp_mc.items()
                    }
            kin_dict[era_key] = era_dict
        waifw_summary[kin_key] = kin_dict

    waifw_df = pd.DataFrame(waifw_rows)
    waifw_df.to_csv(OUT_DIR / "ch4_ext3_infant_waifw_attribution_cn.csv", index=False)

    # 5. Build tidy composition dataset + dynamic right-hand labels for Figure 4-15
    plot_bands = [
        ("0～2月龄", [0]),
        ("3～11月龄", [1]),
        ("1～4岁", [2]),
        ("5～9岁", [3]),
        ("10～17岁", [4]),
        ("18～39岁", [5]),
        ("≥40岁", [6, 7]),
    ]
    # Use kappa = 0.25 (midpoint of [0.10, 0.50] requested grid) under nominal_ecdc primary for Figure 4-15 WAIFW bar
    waifw_nom_025 = (
        waifw_df[(waifw_df["kinetics_scenario"] == "nominal_ecdc") & (waifw_df["era"] == "baseline") & (waifw_df["kappa_asym"] == 0.25)]
        .sort_values("source_order")["share_total_pct"]
        .to_numpy()
    )
    waifw_ser_025_ad = waifw_summary["serion_2008_scaled"]["baseline"]["kappa_0.25"]["by_group_pct"]["all_adults_ge18y"]
    waifw_nom_025_ad = waifw_summary["nominal_ecdc"]["baseline"]["kappa_0.25"]["by_group_pct"]["all_adults_ge18y"]
    waifw_nom_025_asym = waifw_summary["nominal_ecdc"]["baseline"]["kappa_0.25"]["asym_total_share_pct"]
    waifw_ser_025_asym = waifw_summary["serion_2008_scaled"]["baseline"]["kappa_0.25"]["asym_total_share_pct"]

    inf_nom_m = proj_nom["macro"]["未满1岁婴儿（0～11月龄）"]
    sch_nom_m = proj_nom["macro"]["学龄及青少年（5～17岁）"]
    ad_nom_m = proj_nom["macro"]["成年人合计（≥18岁）"]
    ad_ser_m = proj_ser["macro"]["成年人合计（≥18岁）"]

    # Use 3-region East-Central-West post-stratified national hospitalization (5.59万/年) for 4_hosp bar
    ps_hosp_path = ROOT / "results/multicenter_burden/ch4_mc_poststrat_national_hosp_8groups.csv"
    if ps_hosp_path.exists():
        ps_df = pd.read_csv(ps_hosp_path)
        hosp_plot_vec = ps_df["hosp_poststrat_10k"].to_numpy(dtype=np.float64)
        tot_hosp_plot = float(hosp_plot_vec.sum())
        hosp_inf_sh = float((hosp_plot_vec[0] + hosp_plot_vec[1]) / tot_hosp_plot * 100.0)
        hosp_inf_enr = hosp_inf_sh / inf_nom_m["pop_pct"]
        hosp_bar_lbl = f"第三级：三区域后分层住院\n（东中西部权重，{tot_hosp_plot:.2f}万例/年）"
        hosp_right_lbl = f"<1岁{hosp_inf_sh:.1f}%（富集{hosp_inf_enr:.0f}倍）"
    else:
        hosp_plot_vec = hosp_b_pt
        tot_hosp_plot = tot_hosp_b
        hosp_bar_lbl = f"第三级：人口校正住院\n（Dai 2025表2/3，{tot_hosp_b:.2f}万例/年）"
        hosp_right_lbl = f"<1岁{inf_nom_m['hosp_base_share_pct']:.1f}%（富集{inf_nom_m['hosp_enrichment_vs_pop']:.0f}倍）"

    w_nom_y1_17 = (
        waifw_summary["nominal_ecdc"]["baseline"]["kappa_0.25"]["by_group_pct"]["toddlers_1_4y"]
        + waifw_summary["nominal_ecdc"]["baseline"]["kappa_0.25"]["by_group_pct"]["school_5_17y"]
    )
    w_ser_y1_17 = (
        waifw_summary["serion_2008_scaled"]["baseline"]["kappa_0.25"]["by_group_pct"]["toddlers_1_4y"]
        + waifw_summary["serion_2008_scaled"]["baseline"]["kappa_0.25"]["by_group_pct"]["school_5_17y"]
    )

    tier_specs = [
        (
            "1_pop",
            f"全国人口基线结构\n（UN WPP 2024，{tot_pop/1e8:.2f}亿）",
            pop_2024 / tot_pop * 100.0,
            f"≥18岁{ad_nom_m['pop_pct']:.1f}% · <1岁{inf_nom_m['pop_pct']:.1f}%",
            "#535661",
        ),
        (
            "2_inf",
            f"第一级：催化总感染（ECDC名义曲线）\n（常态{proj_nom['tot_inf_b']:.0f}万；Serion 2008 {proj_ser['tot_inf_b']:.0f}万）",
            proj_nom["inf_b_pt"] / proj_nom["tot_inf_b"] * 100.0,
            f"≥18岁{ad_nom_m['inf_base_share_pct']:.1f}%\n（Serion 2008：{ad_ser_m['inf_base_share_pct']:.1f}%）",
            "#2D7495",
        ),
        (
            "3_sym",
            f"第二级：社区症状发病\n（Dai 2024锚定，{tot_sym_b:.1f}万例/年）",
            sym_b_pt / tot_sym_b * 100.0,
            f"5～17岁{sch_nom_m['sym_base_share_pct']:.1f}%（{sch_nom_m['sym_base_wan']:.1f}万）",
            "#3E7A74",
        ),
        (
            "4_hosp",
            hosp_bar_lbl,
            hosp_plot_vec / tot_hosp_plot * 100.0,
            hosp_right_lbl,
            "#8C2D19",
        ),
        (
            "5_notif",
            f"第四级：常规被动报告\n（2015—19基线，{tot_notif_b:.2f}万例/年）",
            notif_b_pt / tot_notif_b * 100.0,
            f"<1岁{inf_nom_m['notif_base_share_pct']:.1f}% · 成人{ad_nom_m['notif_base_share_pct']:.1f}%",
            "#8C2D19",
        ),
        (
            "6_waifw",
            "婴儿感染来源贡献估计（κ=0.25）\n（ECDC名义曲线；含Serion 2008对比）",
            waifw_nom_025,
            f"1～17岁{w_nom_y1_17:.1f}% · 成人{waifw_nom_025_ad:.1f}%\nSerion 2008：{w_ser_y1_17:.1f}% vs {waifw_ser_025_ad:.1f}%",
            "#24313A",
        ),
    ]

    plot415_rows = []
    for t_ord, (t_id, t_lbl, vec8, r_note, r_col) in enumerate(tier_specs, start=1):
        for b_ord, (b_cn, idxs) in enumerate(plot_bands, start=1):
            plot415_rows.append({
                "tier_order": t_ord,
                "tier_id": t_id,
                "tier_label_cn": t_lbl,
                "right_note_cn": r_note,
                "right_note_col": r_col,
                "age_order": b_ord,
                "age_band_cn": b_cn,
                "share_pct": round(float(np.sum(vec8[idxs])), 2),
            })
    pd.DataFrame(plot415_rows).to_csv(OUT_DIR / "ch4_ext3_burden_share_plotdata.csv", index=False)

    res_4d = {
        "primary_kinetics_scenario": "nominal_ecdc",
        "parallel_sensitivity_scenario": "serion_2008_scaled",
        "wpp_2024_total_pop_wan": round(tot_pop / W, 1),
        "wpp_2021_total_pop_wan": round(float(np.sum(pop_2021)) / W, 1),
        "wpp_2021_sensitivity_totals_wan": {
            "inf_base_nominal_ecdc": round(proj_nom["tot_inf_b_2021"], 1),
            "inf_base_serion_2008": round(proj_ser["tot_inf_b_2021"], 1),
            "sym_base": round(sym_b_tot_2021, 2),
            "hosp_base": round(hosp_b_tot_2021, 2),
        },
        "infant_0_2m_hosp_detail": {
            "pop_wan": round(pop_2024[0] / W, 1),
            "pop_pct": round(pop_2024[0] / tot_pop * 100.0, 2),
            "hosp_base_wan": round(hosp_b_pt[0], 2),
            "hosp_base_share_pct": round(hosp_b_pt[0] / tot_hosp_b * 100.0, 2),
            "hosp_enrichment_vs_pop": round((hosp_b_pt[0] / tot_hosp_b) / (pop_2024[0] / tot_pop), 1),
            "dai2025_rate_0_2m_per100k": round(float(hosp_base_rate[0]), 2),
            "dai2025_rate_3_11m_per100k": round(float(hosp_base_rate[1]), 2),
        },
        "macro_burden_by_scenario": {
            "nominal_ecdc_all_mixture": proj_nom["macro"],
            "serion_2008_all_mixture": proj_ser["macro"],
            "nominal_ecdc_strict_age_matched": proj_nom_st["macro"],
            "serion_2008_strict_age_matched": proj_ser_st["macro"],
        },
        "waifw_infant_attribution": waifw_summary,
    }
    with (OUT_DIR / "ch4_ext3_summary.json").open("w", encoding="utf-8") as f:
        json.dump(res_4d, f, ensure_ascii=False, indent=2)

    print(f"  National 2024 WPP ({tot_pop/1e8:.4f}亿) Conditional Scenario Annual Burden:")
    for s_lbl, prj in [
        ("Nominal ECDC (Primary, n=26)", proj_nom),
        ("Serion 2008 (Sens, n=26)", proj_ser),
        ("Nominal ECDC (Strict n=13)", proj_nom_st),
        ("Serion 2008 (Strict n=13)", proj_ser_st),
    ]:
        tm = prj["macro"]["全国全年龄合计"]
        am = prj["macro"]["成年人合计（≥18岁）"]
        sm = prj["macro"]["学龄及青少年（5～17岁）"]
        print(
            f"    {s_lbl:30s}: Inf_base={tm['inf_base_wan']:6.1f}万 {tm['inf_base_ui95']} "
            f"(>=18y {am['inf_base_share_pct']:.1f}%, 5-17y {sm['inf_base_share_pct']:.1f}%) | "
            f"Inf_resurg={tm['inf_resurg_wan']:6.1f}万 {tm['inf_resurg_ui95']}"
        )
    tm0 = proj_nom["macro"]["全国全年龄合计"]
    im0 = proj_nom["macro"]["未满1岁婴儿（0～11月龄）"]
    sm0 = proj_nom["macro"]["学龄及青少年（5～17岁）"]
    am0 = proj_nom["macro"]["成年人合计（≥18岁）"]
    print(f"    Symptomatic (Dai 2024, base):  {tm0['sym_base_wan']:.2f}万 {tm0['sym_base_ui95']} | 5-17y={sm0['sym_base_share_pct']:.1f}%, 1-4y={sym_b_pt[2]/tot_sym_b*100:.1f}%, >=18y={am0['sym_base_share_pct']:.1f}%")
    print(f"    Hospitalized (Dai 2025, base): {tm0['hosp_base_wan']:.2f}万 {tm0['hosp_base_ui95']} | <1y={im0['hosp_base_share_pct']:.1f}% (x{im0['hosp_enrichment_vs_pop']:.1f}; 0-2m={hosp_b_pt[0]/tot_hosp_b*100:.1f}%, x{(hosp_b_pt[0]/tot_hosp_b)/(pop_2024[0]/tot_pop):.1f}), 5-17y={sm0['hosp_base_share_pct']:.1f}%")
    print(f"    Notified (NNDRS base):         {tm0['notif_base_wan']:.3f}万 | <1y={im0['notif_base_share_pct']:.1f}%, >=18y={am0['notif_base_share_pct']:.1f}%")
    print("  Infant WAIFW Source Attribution (Baseline, Dual Kinetics):")
    for kin_key in ["nominal_ecdc", "serion_2008_scaled"]:
        print(f"    [{kin_key}]")
        for k_lbl in ["kappa_0.00", "kappa_0.10", "kappa_0.15", "kappa_0.25", "kappa_0.35", "kappa_0.50"]:
            d = waifw_summary[kin_key]["baseline"][k_lbl]
            g = d["by_group_pct"]
            ci_ad = d["by_group_ci95_pct"]["all_adults_ge18y"]
            print(
                f"      {k_lbl}: >=18y={g['all_adults_ge18y']:5.1f}% {ci_ad} "
                f"(18-39y={g['young_adult_18_39y']:4.1f}%, >=40y={g['older_adult_ge40y']:4.1f}%), "
                f"5-17y={g['school_5_17y']:4.1f}%, 1-4y={g['toddlers_1_4y']:4.1f}% | asym={d['asym_total_share_pct']:4.1f}%"
            )
    return res_4d


def main() -> None:
    only_4d = "--only-4d" in sys.argv[1:]
    master_path = OUT_DIR / "ch4_expansion_master_summary.json"
    cached_master: Dict[str, object] = {}
    if master_path.is_file():
        cached_master = json.loads(master_path.read_text(encoding="utf-8"))

    if only_4d:
        r4a = cached_master.get("module_4a", {})
        r4b = cached_master.get("module_4b", {})
        r4c = cached_master.get("module_4c", {})
    else:
        s13_app = ROOT / "data/external_s13/outcome/appendix"
        if (s13_app / "table_s2_incidence_trend.md").is_file():
            r4a = run_module_4a_adult_gbd_sdi()
        elif "module_4a" in cached_master:
            print("  [NOTE] S13 upstream files absent; retaining cached module_4a results.")
            r4a = cached_master["module_4a"]
        else:
            print("  [NOTE] GBD 2021 adult SDI (module_4a, published in P10) skipped in standalone BP_serology.")
            r4a = {"status": "skipped_standalone_bp_serology"}
        r4b = run_module_4b_clinical_testing_severity()
        r4c = run_module_4c_china65_heterogeneity()

    r4d = run_module_4d_national_burden_waifw()

    master = {"module_4a": r4a, "module_4b": r4b, "module_4c": r4c, "module_4d": r4d}
    with master_path.open("w", encoding="utf-8") as f:
        json.dump(master, f, ensure_ascii=False, indent=2)
    print("\nPASS All requested Chapter 4 Expansion Modules completed successfully!")


if __name__ == "__main__":
    main()
