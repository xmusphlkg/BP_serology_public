#!/usr/bin/env python3
"""Prepare deterministic extended panel plotting tables from audited primary archives.

Reads strictly from read-only repository inputs and model outputs without modifying
any existing u01–u05 CSV or JSON file, writing clean tidy plotting tables to
`results/nc_upgrades/fig_ext_*.csv` for Main Figures 1–6, Supplementary Figures 2 and 4–7,
and `Source_Data.xlsx`.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from core.ch4_expansion_analysis import fit_three_level_mixed_meta  # noqa: E402
from nc_upgrades import nc_model_core as core  # noqa: E402
from nc_upgrades import u01_simulation_recovery as u01  # noqa: E402

OUT_DIR = ROOT / "results" / "nc_upgrades"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def mn_prevalence_ratio_ci(
    k1: int, n1: int, k0: int, n0: int, alpha: float = 0.05
) -> Tuple[float, float, float]:
    """Miettinen–Nurminen (1985) finite-sample score 95% CI for p1 / p0 (independent binomial)."""
    if n1 <= 0 or n0 <= 0 or k0 <= 0 or k1 <= 0:
        return (float("nan"), float("nan"), float("nan"))
    pr = (k1 / n1) / (k0 / n0)
    z2 = float(stats.chi2.ppf(1.0 - alpha, df=1))
    n_tot = float(n1 + n0)
    corr = (n_tot - 1.0) / n_tot

    def score_fn(theta: float) -> float:
        a = theta * n_tot
        b = -(theta * (k0 + n1) + k1 + n0)
        c = float(k1 + k0)
        disc = max(b * b - 4.0 * a * c, 0.0)
        p0 = (-b - math.sqrt(disc)) / (2.0 * a)
        p1 = theta * p0
        p0 = min(max(p0, 1e-12), 1.0 - 1e-12)
        p1 = min(max(p1, 1e-12), 1.0 - 1e-12)
        v1 = ((k1 - n1 * p1) ** 2) / (n1 * p1 * (1.0 - p1))
        v0 = ((k0 - n0 * p0) ** 2) / (n0 * p0 * (1.0 - p0))
        return corr * (v1 + v0) - z2

    lo = float(optimize.brentq(score_fn, 1e-6, pr))
    hi = float(optimize.brentq(score_fn, pr, 1e4))
    return (pr, lo, hi)


# 1. China 34-province serosurvey & WHO calibration map coverage (Fig 1a)
PROV_NAME_TO_AREA: Dict[str, Tuple[str, str]] = {
    "Anhui": ("CN-AH", "Anhui"),
    "Beijing": ("CN-BJ", "Beijing"),
    "Chongqing": ("CN-CQ", "Chongqing"),
    "Fujian": ("CN-FJ", "Fujian"),
    "Guangdong": ("CN-GD", "Guangdong"),
    "Gansu": ("CN-GS", "Gansu"),
    "Guangxi": ("CN-GX", "Guangxi"),
    "Guizhou": ("CN-GZ", "Guizhou"),
    "Henan": ("CN-HA", "Henan"),
    "Hubei": ("CN-HB", "Hubei"),
    "Hebei": ("CN-HE", "Hebei"),
    "Hainan": ("CN-HI", "Hainan"),
    "Hong Kong": ("CN-HK", "Hong Kong"),
    "Heilongjiang": ("CN-HL", "Heilongjiang"),
    "Hunan": ("CN-HN", "Hunan"),
    "Jilin": ("CN-JL", "Jilin"),
    "Jiangsu": ("CN-JS", "Jiangsu"),
    "Jiangxi": ("CN-JX", "Jiangxi"),
    "Liaoning": ("CN-LN", "Liaoning"),
    "Macau": ("CN-MO", "Macau"),
    "Inner Mongolia": ("CN-NM", "Inner Mongolia"),
    "Ningxia": ("CN-NX", "Ningxia"),
    "Qinghai": ("CN-QH", "Qinghai"),
    "Sichuan": ("CN-SC", "Sichuan"),
    "Shandong": ("CN-SD", "Shandong"),
    "Shanghai": ("CN-SH", "Shanghai"),
    "Shaanxi": ("CN-SN", "Shaanxi"),
    "Shanxi": ("CN-SX", "Shanxi"),
    "Tianjin": ("CN-TJ", "Tianjin"),
    "Taiwan": ("CN-TW", "Taiwan"),
    "Xinjiang": ("CN-XJ", "Xinjiang"),
    "Tibet": ("CN-XZ", "Tibet"),
    "Yunnan": ("CN-YN", "Yunnan"),
    "Zhejiang": ("CN-ZJ", "Zhejiang"),
}

CN_LOC_KEYWORDS: List[Tuple[str, str]] = [
    ("北京", "Beijing"),
    ("天津", "Tianjin"),
    ("上海", "Shanghai"),
    ("重庆", "Chongqing"),
    ("河北|石家庄|保定|高碑店|辛集|唐山|邯郸", "Hebei"),
    ("山西|长治|太原", "Shanxi"),
    ("内蒙古|乌海|兴安|呼和浩特", "Inner Mongolia"),
    ("辽宁|沈阳|大连", "Liaoning"),
    ("吉林|白山|长春", "Jilin"),
    ("黑龙江|哈尔滨", "Heilongjiang"),
    ("江苏|南京|常州|武进|连云港|江阴|苏州|无锡|徐州|盐城", "Jiangsu"),
    ("浙江|杭州|宁波|温州|嘉兴|湖州|绍兴|金华|义乌|衢州|台州|宁海|嵊泗", "Zhejiang"),
    ("安徽|合肥", "Anhui"),
    ("福建|福州|厦门|泉州|三明", "Fujian"),
    ("江西|南昌", "Jiangxi"),
    ("山东|济南|青岛|烟台|潍坊|济宁|临沂|费县|青州|寿光", "Shandong"),
    ("河南|郑州|许昌|安阳|商丘|周口|驻马店|永城", "Henan"),
    ("湖北|武汉|宜昌|襄阳|襄州|随州|麻城", "Hubei"),
    ("湖南|长沙", "Hunan"),
    ("广东|广州|深圳|珠海|汕头|佛山|韶关|肇庆|东莞", "Guangdong"),
    ("广西|南宁|百色", "Guangxi"),
    ("海南|海口", "Hainan"),
    ("四川|成都|绵阳|德阳|遂宁|广安|华蓥|宣汉|通江", "Sichuan"),
    ("贵州|贵阳|六盘水|盘州|威宁|织金", "Guizhou"),
    ("云南|昆明|西双版纳", "Yunnan"),
    ("西藏|拉萨", "Tibet"),
    ("陕西|西安|铜川|宝鸡", "Shaanxi"),
    ("甘肃|兰州|武威|定西", "Gansu"),
    ("青海|西宁|海西|海晏|互助|贵德|循化|共和|兴海|同德|刚察|天峻", "Qinghai"),
    ("宁夏|银川", "Ningxia"),
    ("新疆|乌鲁木齐|克拉玛依|喀什|塔城", "Xinjiang"),
    ("台湾", "Taiwan"),
    ("香港", "Hong Kong"),
    ("澳门", "Macau"),
]


def infer_cn_province(loc_text: str) -> str:
    txt = str(loc_text or "")
    for pat, prov_en in CN_LOC_KEYWORDS:
        if re.search(pat, txt):
            return prov_en
    return "Multi-province"


def build_china_prov_sero_coverage() -> pd.DataFrame:
    t1 = pd.read_csv(ROOT / "results/nc_tables/Table1_Chinese_FullText_Serology_Calibration_Cohorts.csv")
    who_by_prov = (
        t1.groupby("province", as_index=False)
        .agg(
            who_studies=("study_id", "nunique"),
            who_strata=("exact_strata_count", "sum"),
            who_n_tested=("n_tested_exact", "sum"),
            who_k_pos=("k_pos_exact", "sum"),
            has_serial_8yr=("is_same_lab_serial_cohort", "any"),
        )
    )

    # Map all 60 quantitative Chinese serosurveys in Fig 1b
    p65 = pd.read_csv(ROOT / "results/expansion/ch4_ext2_china65_plotdata.csv")
    wb = pd.read_excel(ROOT / "data/serology/workbooks/data.xlsx")
    sid_to_loc: Dict[str, str] = {}
    if "study_id" in wb.columns and "location" in wb.columns:
        for r in wb[["study_id", "location"]].dropna().itertuples(index=False):
            sid_to_loc.setdefault(str(r[0]), str(r[1]))
    sid_to_loc["SUP-WJ2024"] = "江苏省常州市武进区"

    p65_sids = p65.groupby("study_id", as_index=False).agg(
        quant_strata=("pos_pct", "count"),
        quant_n=("n_num", "sum"),
    )
    p65_sids["province"] = [infer_cn_province(sid_to_loc.get(str(s), str(s))) for s in p65_sids["study_id"]]
    quant_by_prov = (
        p65_sids[p65_sids["province"] != "Multi-province"]
        .groupby("province", as_index=False)
        .agg(quant_studies=("study_id", "nunique"), quant_strata=("quant_strata", "sum"))
    )

    # Also include pre-2015 / abstract-tier Chinese serosurveys from ch1_denovo_china.csv
    c1 = pd.read_csv(ROOT / "data/tables/ch1_denovo_china.csv")
    c1["province"] = [infer_cn_province(x) for x in c1["region"]]
    c1_provs = set(c1.loc[c1["province"] != "Multi-province", "province"].unique())

    # Compute main-map label centroids from china_standard_panel_outlines.csv.gz
    with gzip.open(ROOT / "data/maps/china_standard_map/china_standard_panel_outlines.csv.gz", "rt") as fh:
        outlines = pd.read_csv(fh)
    main_pts = outlines[outlines["part"] == "main"]
    ring_sizes = main_pts.groupby(["area", "ring"], as_index=False).size()
    top_rings = ring_sizes.sort_values("size", ascending=False).drop_duplicates("area")
    centroids = (
        main_pts.merge(top_rings[["area", "ring"]], on=["area", "ring"])
        .groupby("area", as_index=False)
        .agg(cx=("x", "mean"), cy=("y", "mean"))
    )

    rows = []
    for prov_en, (area_code, _) in sorted(PROV_NAME_TO_AREA.items(), key=lambda z: z[1][0]):
        w_sub = who_by_prov[who_by_prov["province"] == prov_en]
        q_sub = quant_by_prov[quant_by_prov["province"] == prov_en]
        w_st = int(w_sub["who_studies"].iloc[0]) if len(w_sub) else 0
        w_str = int(w_sub["who_strata"].iloc[0]) if len(w_sub) else 0
        w_n = int(w_sub["who_n_tested"].iloc[0]) if len(w_sub) else 0
        w_k = int(w_sub["who_k_pos"].iloc[0]) if len(w_sub) else 0
        has_ser = bool(w_sub["has_serial_8yr"].iloc[0]) if len(w_sub) else False
        q_st = int(q_sub["quant_studies"].iloc[0]) if len(q_sub) else 0
        q_str = int(q_sub["quant_strata"].iloc[0]) if len(q_sub) else 0
        in_c1 = prov_en in c1_provs

        if has_ser:
            tier = "WHO 06/140 + 8-yr serial (Shandong)"
        elif w_st > 0:
            tier = "WHO 06/140 pure anti-PT IgG calibration"
        elif q_st > 0 or in_c1:
            tier = "Non-WHO / mixed-antigen survey only"
        else:
            tier = "No published serosurvey"

        c_row = centroids[centroids["area"] == area_code]
        cx = float(c_row["cx"].iloc[0]) if len(c_row) else np.nan
        cy = float(c_row["cy"].iloc[0]) if len(c_row) else np.nan
        rows.append(
            {
                "area": area_code,
                "province": prov_en,
                "coverage_tier": tier,
                "who_studies": w_st,
                "who_strata": w_str,
                "who_n_tested": w_n,
                "who_k_pos": w_k,
                "quant60_studies": q_st,
                "quant60_strata": q_str,
                "centroid_x": round(cx, 5),
                "centroid_y": round(cy, 5),
            }
        )
    df_out = pd.DataFrame(rows)
    assert int(df_out["who_studies"].sum()) == 22
    assert int(df_out["who_strata"].sum()) == 150
    assert int(df_out["who_n_tested"].sum()) == 54407
    df_out.to_csv(OUT_DIR / "fig_ext_china_prov_sero_coverage.csv", index=False)
    return df_out


# 2. European 18-country individual Ttx-IgG vs anti-PT IgG co-elevation (N = 10,302; Fig 1e)
def build_eu18_ttx_pt_coelevation() -> pd.DataFrame:
    eu_path = ROOT / "data/external_open/berbers2021_eu/EU_Pertussis_seroprevalence-main/Data/data_EUPert_IgG.xlsx"
    xl = pd.ExcelFile(eu_path)
    frames = []
    for s in xl.sheet_names:
        d = xl.parse(s)
        pt_col = [c for c in d.columns if "PT" in str(c)][0]
        tt_col = [c for c in d.columns if "Tet" in str(c)][0]
        sub = pd.DataFrame(
            {
                "country_sheet": s,
                "pt_iu_ml": pd.to_numeric(d[pt_col], errors="coerce"),
                "tt_iu_ml": pd.to_numeric(d[tt_col], errors="coerce"),
            }
        ).dropna()
        frames.append(sub)
    eu = pd.concat(frames, ignore_index=True)
    assert len(eu) == 10302, f"Expected 10302 EU sera, got {len(eu)}"

    q25, q50, q75, q90, q95 = [float(eu["tt_iu_ml"].quantile(q)) for q in (0.25, 0.50, 0.75, 0.90, 0.95)]
    tiers = [
        ("Q1 (0–25%)", f"Ttx-IgG < {q25:.2f}", eu["tt_iu_ml"] < q25, 0.0, q25),
        ("Q2 (25–50%)", f"{q25:.2f}–{q50:.2f}", (eu["tt_iu_ml"] >= q25) & (eu["tt_iu_ml"] < q50), q25, q50),
        ("Q3 (50–75%)", f"{q50:.2f}–{q75:.2f}", (eu["tt_iu_ml"] >= q50) & (eu["tt_iu_ml"] < q75), q50, q75),
        ("75–90%", f"{q75:.2f}–{q90:.2f}", (eu["tt_iu_ml"] >= q75) & (eu["tt_iu_ml"] < q90), q75, q90),
        ("90–95%", f"{q90:.2f}–{q95:.2f}", (eu["tt_iu_ml"] >= q90) & (eu["tt_iu_ml"] < q95), q90, q95),
        ("Top 5% (≥95%)", f"≥{q95:.2f} (Tdap)", eu["tt_iu_ml"] >= q95, q95, float(eu["tt_iu_ml"].max())),
        ("Reference (<95%)", f"<{q95:.2f} IU/mL", eu["tt_iu_ml"] < q95, 0.0, q95),
    ]
    ref_sub = eu[eu["tt_iu_ml"] < q95]
    ref_n = int(len(ref_sub))
    ref_k100 = int((ref_sub["pt_iu_ml"] >= 100.0).sum())
    ref_p100 = float(ref_k100 / ref_n * 100.0)

    out_rows = []
    for idx, (tier_id, tier_lbl, mask, lo_v, hi_v) in enumerate(tiers, start=1):
        sub = eu[mask]
        n = int(len(sub))
        k100 = int((sub["pt_iu_ml"] >= 100.0).sum())
        k50 = int((sub["pt_iu_ml"] >= 50.0).sum())
        lo100, hi100 = wilson_ci_pct(k100, n)
        lo50, hi50 = wilson_ci_pct(k50, n)
        p100 = k100 / n * 100.0
        p50 = k50 / n * 100.0
        pr_val = p100 / ref_p100
        # Independent-sample Miettinen–Nurminen score 95% CI only for disjoint Top 5% vs <95%
        if tier_id == "Top 5% (≥95%)":
            pr_val, pr_lo, pr_hi = mn_prevalence_ratio_ci(k100, n, ref_k100, ref_n)
            pr_lo_out: float | None = round(pr_lo, 3)
            pr_hi_out: float | None = round(pr_hi, 3)
        else:
            pr_lo_out = None
            pr_hi_out = None
        out_rows.append(
            {
                "tier_order": idx,
                "is_gradient_bin": tier_id != "Reference (<95%)",
                "ttx_tier": tier_id,
                "ttx_range_label": tier_lbl,
                "ttx_min_iu_ml": round(lo_v, 4),
                "ttx_max_iu_ml": round(hi_v, 4),
                "ttx_median_iu_ml": round(float(sub["tt_iu_ml"].median()), 4),
                "n_sera": n,
                "k_pt_ge100": k100,
                "pt_ge100_pct": round(p100, 3),
                "pt_ge100_ci95_lo": round(lo100, 3),
                "pt_ge100_ci95_hi": round(hi100, 3),
                "k_pt_ge50": k50,
                "pt_ge50_pct": round(p50, 3),
                "pt_ge50_ci95_lo": round(lo50, 3),
                "pt_ge50_ci95_hi": round(hi50, 3),
                "pt_gmc_iu_ml": round(float(np.exp(np.log(np.maximum(sub["pt_iu_ml"], 0.425)).mean())), 3),
                "rr_ge100_vs_below95": round(pr_val, 3),
                "pr_ge100_vs_below95": round(pr_val, 3),
                "pr_ge100_ci95_lo": pr_lo_out,
                "pr_ge100_ci95_hi": pr_hi_out,
            }
        )
    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(OUT_DIR / "fig_ext_eu18_ttx_pt_coelevation.csv", index=False)
    return df_out


# 3. Dutch PIENTER-Corona community vs clinical anti-PT IgA thresholds & ROC (Fig 6c)
def build_gaasbeek_pt_iga_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    sd_path = ROOT / "references/primary_archives/020_gaasbeek2026antibody_source_data.xlsx"
    xl = pd.ExcelFile(sd_path)
    sf2 = xl.parse("Supplemental Figure 2")
    sf3 = xl.parse("Supplemental Figure 3")
    f6 = xl.parse("Figure 6")
    sf5 = xl.parse("Supplemental Figure 5")

    # Clinical convalescent cases (Sample == 2, n = 66)
    clin = sf2[sf2["Sample"] == 2]["PTX_IgA"].dropna()
    # Mild community infections at acute/0–5 m seroconversion draw across the 36 tracked seroconverters in SF3
    piv_g = sf3.pivot(index="Samplecode", columns="Sampling_round", values="PTX_IgG")[
        ["November 2023", "April 2024", "October 2024"]
    ]
    piv_a = sf3.pivot(index="Samplecode", columns="Sampling_round", values="PTX_IgA")[
        ["November 2023", "April 2024", "October 2024"]
    ]
    # Seroconversion round is April 2024 if April PTX_IgG >= October PTX_IgG (Wave 3->4, n = 28 with 26 having Oct follow-up), else October 2024 (Wave 4->5)
    is_apr_sc = piv_g["April 2024"] >= piv_g["October 2024"].fillna(-1.0)
    comm_0_5 = pd.Series(
        np.where(is_apr_sc, piv_a["April 2024"], piv_a["October 2024"]),
        index=piv_a.index,
    ).dropna()
    comm_6_11 = piv_a.loc[is_apr_sc, "October 2024"].dropna()
    uninf_ctrl = f6.dropna(subset=["Infected", "PTX_IgA"])
    uninf_ctrl = uninf_ctrl[uninf_ctrl["Infected"] == "No"]["PTX_IgA"]

    k_c05_16 = int((comm_0_5 >= 1.6).sum())
    n_c05 = int(len(comm_0_5))
    k_c05_12 = int((comm_0_5 >= 12.0).sum())
    k_c611_16 = int((comm_6_11 >= 1.6).sum())
    n_c611 = int(len(comm_6_11))
    k_c611_12 = int((comm_6_11 >= 12.0).sum())
    k_clin_16 = int((clin >= 1.6).sum())
    k_clin_12 = int((clin >= 12.0).sum())
    n_clin = int(len(clin))
    tn_16 = int((uninf_ctrl < 1.6).sum())
    tn_12 = int((uninf_ctrl < 12.0).sum())
    n_ctrl = int(len(uninf_ctrl))
    assert (k_c05_16, n_c05) == (27, 36)
    assert (k_c05_12, n_c05) == (3, 36)
    assert (k_c611_16, n_c611) == (12, 26)
    assert (k_clin_12, n_clin) == (45, 66)
    assert (tn_16, n_ctrl) == (45, 54)

    bench_specs = [
        ("Community 0–5 m (mild)", "Community ≥1.6 IU/mL", 1.6, k_c05_16, n_c05),
        ("Community 0–5 m (mild)", "Hospital ≥12 IU/mL", 12.0, k_c05_12, n_c05),
        ("Community 6–11 m (mild)", "Community ≥1.6 IU/mL", 1.6, k_c611_16, n_c611),
        ("Community 6–11 m (mild)", "Hospital ≥12 IU/mL", 12.0, k_c611_12, n_c611),
        ("Clinical convalescent", "Community ≥1.6 IU/mL", 1.6, k_clin_16, n_clin),
        ("Clinical convalescent", "Hospital ≥12 IU/mL", 12.0, k_clin_12, n_clin),
        ("Uninfected specificity", "Community ≥1.6 IU/mL", 1.6, tn_16, n_ctrl),
        ("Uninfected specificity", "Hospital ≥12 IU/mL", 12.0, tn_12, n_ctrl),
    ]
    rows = []
    for grp, cut_lbl, cut_val, k, n in bench_specs:
        lo, hi = wilson_ci_pct(k, n)
        rows.append(
            {
                "cohort_group": grp,
                "cutoff_label": cut_lbl,
                "cutoff_iu_ml": cut_val,
                "k_positive_or_tn": k,
                "n_total": n,
                "metric_pct": round(k / n * 100.0, 2),
                "ci95_lo_pct": round(lo, 2),
                "ci95_hi_pct": round(hi, 2),
            }
        )
    df_bench = pd.DataFrame(rows)
    df_bench.to_csv(OUT_DIR / "fig_ext_gaasbeek_pt_iga_thresholds.csv", index=False)

    # Exact empirical anti-PT IgA ROC curves: Clinical convalescent (n = 66) vs Mild community 0–5 m (n = 36)
    # evaluated against the identical uninfected control cohort (n = 54) from Figure 6 Source Data
    thresholds = np.sort(
        np.unique(
            np.concatenate(
                [
                    np.array([0.0, 1.6, 12.0, 1e6]),
                    clin.to_numpy(dtype=float),
                    comm_0_5.to_numpy(dtype=float),
                    uninf_ctrl.to_numpy(dtype=float),
                ]
            )
        )
    )[::-1]
    roc_rows = []
    for bm_lbl, pos_arr in [
        ("Clinical convalescent (n = 66)", clin.to_numpy(dtype=float)),
        ("Mild community 0–5 m (n = 36)", comm_0_5.to_numpy(dtype=float)),
    ]:
        ctrl_arr = uninf_ctrl.to_numpy(dtype=float)
        for thr in thresholds:
            sens = float((pos_arr >= thr).mean())
            spec = float((ctrl_arr < thr).mean())
            roc_rows.append(
                {
                    "biomarker": bm_lbl,
                    "threshold": round(float(thr), 5),
                    "sensitivity": round(sens, 5),
                    "specificity": round(spec, 5),
                    "fpr_pct": round((1.0 - spec) * 100.0, 3),
                    "sens_pct": round(sens * 100.0, 3),
                }
            )
    df_roc = pd.DataFrame(roc_rows)
    df_roc.to_csv(OUT_DIR / "fig_ext_gaasbeek_pt_iga_roc.csv", index=False)
    return df_bench, df_roc


# 4. Daily Antibody Exceedance Kernels & Human Booster GMC Calibration (Supp. Fig. 3)
def build_antibody_kernels_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    k = core.load_daily_antibody_kernels()
    # Sample on a dense lag grid (daily 0..90, weekly 91..730, biweekly 731..3650)
    lag_days = np.unique(
        np.concatenate(
            [
                np.arange(0, 91, 2),
                np.arange(95, 366, 5),
                np.arange(375, 1096, 15),
                np.arange(1120, 3653, 30),
                np.array([3652]),
            ]
        )
    )
    rows = []
    for fam_key, fam_lbl in [
        ("serion_2008", "WHO NIBSC 06/140 community (Serion)"),
        ("nominal_ecdc", "Unscaled clinical longitudinal (ECDC)"),
        ("dtap_vaccine_pt", "6-year DTaP booster (empirical vaccine pulse)"),
    ]:
        kd = k[fam_key]
        omegas = k["omega_yr"][fam_key]
        for cut in (5, 40, 80, 100):
            arr = kd[cut]
            om = omegas[cut]
            for d in lag_days:
                rows.append(
                    {
                        "kernel_key": fam_key,
                        "kernel_label": fam_lbl,
                        "cutoff_iu_ml": cut,
                        "mean_dwell_yr": round(om, 4),
                        "lag_days": int(d),
                        "lag_years": round(float(d) / 365.25, 5),
                        "exceedance_prob_pct": round(float(arr[int(d)]) * 100.0, 4),
                    }
                )
    # Co-purified Chinese 6-year DTaP booster kernel anchored to Tang et al., Nat Commun 2025 (Day-28 GMC 51.95 IU/mL)
    grid_full = np.arange(0, 3653, dtype=np.float64)
    rise_full = 1.0 - np.exp(-grid_full / 7.0)
    gmc_28_comp = float(np.exp(np.log(334.37) - 1.024 * np.log1p(28.0 / 18.93)) * (1.0 - np.exp(-28.0 / 7.0)))
    A_copur = 334.37 * (51.95 / gmc_28_comp)
    mu_copur_full = np.log(A_copur) - 1.024 * np.log1p(grid_full / 18.93)
    for cut in (5, 40, 80, 100):
        arr = rise_full * (1.0 - stats.norm.cdf((math.log(float(cut)) - mu_copur_full) / 0.85))
        arr[0] = 0.0
        om = float(np.trapezoid(arr, grid_full) / 365.25)
        for d in lag_days:
            rows.append(
                {
                    "kernel_key": "dtap_copurified_pt",
                    "kernel_label": "6-year China co-purified DTaP (Tang 2025)",
                    "cutoff_iu_ml": cut,
                    "mean_dwell_yr": round(om, 4),
                    "lag_days": int(d),
                    "lag_years": round(float(d) / 365.25, 5),
                    "exceedance_prob_pct": round(float(arr[int(d)]) * 100.0, 4),
                }
            )
    df_k = pd.DataFrame(rows)
    df_k.to_csv(OUT_DIR / "fig_ext_antibody_kernels_daily.csv", index=False)

    # Continuous booster GMC trajectory & empirical human calibration cohorts (Eq. S7)
    d_gmc = np.unique(np.concatenate([np.arange(1, 90, 2), np.arange(90, 1826, 15)]))
    rise_v = 1.0 - np.exp(-d_gmc / 7.0)
    mu_vax = np.log(334.37) - 1.024 * np.log1p(d_gmc / 18.93)
    sig_vax = 0.85
    gmc_pred = np.exp(mu_vax) * rise_v
    q25_pred = np.exp(mu_vax - 0.6745 * sig_vax) * rise_v
    q75_pred = np.exp(mu_vax + 0.6745 * sig_vax) * rise_v

    mu_cop = np.log(A_copur) - 1.024 * np.log1p(d_gmc / 18.93)
    gmc_cop = np.exp(mu_cop) * rise_v
    q25_cop = np.exp(mu_cop - 0.6745 * sig_vax) * rise_v
    q75_cop = np.exp(mu_cop + 0.6745 * sig_vax) * rise_v

    curve_df = pd.DataFrame(
        {
            "record_type": "model_curve",
            "cohort_label": "Empirical component-purified booster kernel (Eq. S7)",
            "lag_days": d_gmc.astype(int),
            "lag_years": np.round(d_gmc / 365.25, 4),
            "gmc_iu_ml": np.round(gmc_pred, 3),
            "iqr_lo_iu_ml": np.round(q25_pred, 3),
            "iqr_hi_iu_ml": np.round(q75_pred, 3),
        }
    )
    curve_cop_df = pd.DataFrame(
        {
            "record_type": "model_curve_copurified",
            "cohort_label": "China co-purified 6-y DTaP kernel (Tang 2025)",
            "lag_days": d_gmc.astype(int),
            "lag_years": np.round(d_gmc / 365.25, 4),
            "gmc_iu_ml": np.round(gmc_cop, 3),
            "iqr_lo_iu_ml": np.round(q25_cop, 3),
            "iqr_hi_iu_ml": np.round(q75_cop, 3),
        }
    )
    emp_pts = pd.DataFrame(
        [
            ("empirical_benchmark", "BERT trial 7–10 y booster (Versteegen 2021, 1 m)", 30, 30 / 365.25, 147.0, 118.0, 183.0),
            ("empirical_benchmark", "CanSino China 6–11 y Tdcp (Liu 2025, 1 m)", 30, 30 / 365.25, 131.14, 103.5, 166.2),
            ("empirical_benchmark", "Quadracel 4–6 y booster licensure (1 m)", 30, 30 / 365.25, 120.7, 108.5, 134.3),
            ("empirical_benchmark", "Zhejiang China 6 y co-purified DTaP (Tang 2025, 28 d)", 28, 28 / 365.25, 51.95, 46.3, 58.3),
            ("empirical_benchmark", "BERT trial 7–10 y booster (Versteegen 2021, 1 y)", 365, 1.0, 21.0, 16.2, 27.2),
            ("empirical_benchmark", "Beijing post-DTaP4 Euroimmun (<1 y, Li 2025)", 180, 180 / 365.25, 27.9, 22.1, 35.2),
            ("empirical_benchmark", "Beijing post-DTaP4 Euroimmun (1 y, Li 2025)", 365, 1.0, 13.9, 11.2, 17.3),
            ("empirical_benchmark", "Beijing post-DTaP4 Euroimmun (2 y, Li 2025)", 730, 2.0, 8.8, 7.1, 10.9),
            ("empirical_benchmark", "Swedish preschool booster follow-up (Hallander 2009, 3 y)", 1095, 3.0, 6.2, 4.8, 8.1),
        ],
        columns=["record_type", "cohort_label", "lag_days", "lag_years", "gmc_iu_ml", "iqr_lo_iu_ml", "iqr_hi_iu_ml"],
    )
    df_gmc = pd.concat([curve_df, curve_cop_df, emp_pts], ignore_index=True)
    df_gmc.to_csv(OUT_DIR / "fig_ext_booster_gmc_calibration.csv", index=False)
    return df_k, df_gmc


# 5. Exact 128-Cell (16 yr x 8 age) Statutory Notification Fit & Residuals across M0–M4 (Supp. Fig. 5)
def build_mrbp_128cell_age_matrix() -> pd.DataFrame:
    demo = core.load_china_demography_and_contacts()
    targets = core.load_empirical_targets(demo, use_fulltext_serology=True)
    mrbp_df = pd.read_csv(OUT_DIR / "u02_mrbp_surge_sensitivity.csv")
    lm = pd.read_csv(OUT_DIR / "u02_landmark_5d_generative_mle.csv")
    pre_s_init = float(lm["pre_scale"].iloc[0])
    r20_init = float(lm["r20"].iloc[0])

    dummy_sim = core.run_sveiars_model(0.08, pre_s_init, r20_init, 0.25, 0.65, demo, dr_yr=80.0, eta_b=0.95, dt_days=1.0)
    mo_slices = core.compute_month_slices(dummy_sim["cal_yr"], targets)

    all_rows = []
    years = list(range(2010, 2026))
    for r in mrbp_df.itertuples(index=False):
        b0 = float(r.beta0)
        r21 = float(r.r21)
        r23 = float(r.r23)
        dur_m = float(r.mrbp_dur_mult)
        trn_m = float(r.mrbp_trans_mult)
        allow_pcr = bool(r.allow_school_pcr_shift)
        dr = float(r.dr_yr)
        eta = float(r.eta)

        # Polish (pre_s, r20) with (beta0, r21, r23) fixed at exact saved MLE values
        def obj_2d(z: np.ndarray) -> float:
            ps = 0.55 + 0.85 / (1.0 + math.exp(-float(z[0])))
            r20_v = 0.10 + 0.78 / (1.0 + math.exp(-float(z[1])))
            s = core.run_sveiars_model(
                b0, ps, r20_v, r21, r23, demo, dr_yr=dr, eta_b=eta, mrbp_dur_mult=dur_m, mrbp_trans_mult=trn_m, dt_days=1.0
            )
            sym_d = (s["sym_rate"] * s["pop"]).sum(axis=1)
            nbf = core.fit_nb2_monotone_rho_mle(sym_d, mo_slices, targets["mo_cases"], targets["mo_cal"], fixed_kappa=None)
            af = core.fit_age_structured_reporting_mle(s, targets, allow_school_pcr_shift=allow_pcr, precomputed_nb_agg=nbf)
            return -float(nbf["ll_nb2"] + af["ll_age_nb2"])

        z0 = np.array([0.35, -0.10], dtype=np.float64)
        opt = optimize.minimize(obj_2d, z0, method="Nelder-Mead", options={"maxiter": 45, "xatol": 1e-3, "fatol": 1e-2})
        ps_hat = 0.55 + 0.85 / (1.0 + math.exp(-float(opt.x[0])))
        r20_hat = 0.10 + 0.78 / (1.0 + math.exp(-float(opt.x[1])))

        sim = core.run_sveiars_model(
            b0, ps_hat, r20_hat, r21, r23, demo, dr_yr=dr, eta_b=eta, mrbp_dur_mult=dur_m, mrbp_trans_mult=trn_m, dt_days=1.0
        )
        sym_d = (sim["sym_rate"] * sim["pop"]).sum(axis=1)
        nbf = core.fit_nb2_monotone_rho_mle(sym_d, mo_slices, targets["mo_cases"], targets["mo_cal"], fixed_kappa=None)
        af = core.fit_age_structured_reporting_mle(sim, targets, allow_school_pcr_shift=allow_pcr, precomputed_nb_agg=nbf)

        obs_mat = af["obs_year_age"]
        pred_mat = af["pred_year_age"]
        kappa_age = float(af.get("kappa_age", 6.0))
        for yi, yr in enumerate(years):
            obs_yr_tot = max(float(obs_mat[yi].sum()), 1.0)
            pred_yr_tot = max(float(pred_mat[yi].sum()), 1.0)
            for ai, a_lbl in enumerate(core.AGE_LABELS_EN):
                o_val = float(obs_mat[yi, ai])
                p_val = max(float(pred_mat[yi, ai]), 1e-3)
                sd_nb = math.sqrt(p_val + (p_val * p_val) / max(kappa_age, 0.5))
                pearson_r = (o_val - p_val) / max(sd_nb, 1.0)
                log2_ratio = math.log2((o_val + 1.0) / (p_val + 1.0))
                all_rows.append(
                    {
                        "regime_id": str(r.regime_id),
                        "allow_school_pcr_shift": allow_pcr,
                        "year": yr,
                        "age_idx": ai,
                        "age_key": core.AGE_KEYS[ai],
                        "age_label": a_lbl,
                        "obs_cases": round(o_val, 1),
                        "pred_cases": round(p_val, 2),
                        "obs_share_pct": round(o_val / obs_yr_tot * 100.0, 3),
                        "pred_share_pct": round(p_val / pred_yr_tot * 100.0, 3),
                        "share_diff_pp": round((p_val / pred_yr_tot - o_val / obs_yr_tot) * 100.0, 3),
                        "pearson_residual": round(pearson_r, 3),
                        "log2_obs_over_pred": round(log2_ratio, 3),
                    }
                )
    df_mat = pd.DataFrame(all_rows)
    df_mat.to_csv(OUT_DIR / "fig_ext_mrbp_128cell_age_matrix.csv", index=False)
    return df_mat


# 6. Dutch PIENTER-3 / PiCo empirical contact diaries (N = 62,490 participants; Supp. Fig. 6)
def build_nl_pico_contacts_summary() -> pd.DataFrame:
    c_dir = ROOT / "data/external_open/netherlands_contacts"
    sday = pd.read_csv(c_dir / "PienterCorona_NL_sday.csv")
    cont = pd.read_csv(c_dir / "PienterCorona_NL_contact_common.csv")

    cont["is_hh"] = cont["hh_member"].astype(str).str.upper().isin(["TRUE", "T", "1", "Y", "YES"])
    per_part = (
        cont.groupby("part_id", as_index=False)
        .agg(
            n_total=("cnt_id", "count"),
            n_hh=("is_hh", "sum"),
        )
    )
    per_part["n_non_hh"] = per_part["n_total"] - per_part["n_hh"]
    merged = sday.merge(per_part, on="part_id", how="left")
    for col in ("n_total", "n_hh", "n_non_hh"):
        merged[col] = merged[col].fillna(0.0)

    merged["survey_dt"] = pd.to_datetime(merged["survey_date"], errors="coerce")
    by_round = (
        merged.groupby("round", as_index=False)
        .agg(
            n_participants=("part_id", "count"),
            total_contacts=("n_total", "sum"),
            median_date=("survey_dt", "median"),
            year_mean=("year", "mean"),
            mean_total=("n_total", "mean"),
            mean_hh=("n_hh", "mean"),
            se_hh=("n_hh", lambda s: float(s.std(ddof=1) / max(math.sqrt(len(s)), 1.0))),
            mean_non_hh=("n_non_hh", "mean"),
            se_non_hh=("n_non_hh", lambda s: float(s.std(ddof=1) / max(math.sqrt(len(s)), 1.0))),
        )
        .sort_values("median_date")
        .reset_index(drop=True)
    )
    # Baseline round (2016-2017 PIENTER-3 is round 0 / earliest date)
    base_non_hh = float(by_round["mean_non_hh"].iloc[0])
    by_round["cal_yr"] = (
        by_round["median_date"].dt.year
        + (by_round["median_date"].dt.dayofyear - 0.5) / 365.25
    )
    by_round["rel_non_hh_pct"] = (by_round["mean_non_hh"] / base_non_hh) * 100.0
    by_round["reduction_non_hh_pct"] = (by_round["mean_non_hh"] / base_non_hh - 1.0) * 100.0
    by_round["ci95_lo_hh"] = np.maximum(0.0, by_round["mean_hh"] - 1.96 * by_round["se_hh"])
    by_round["ci95_hi_hh"] = by_round["mean_hh"] + 1.96 * by_round["se_hh"]
    by_round["ci95_lo_non_hh"] = np.maximum(0.0, by_round["mean_non_hh"] - 1.96 * by_round["se_non_hh"])
    by_round["ci95_hi_non_hh"] = by_round["mean_non_hh"] + 1.96 * by_round["se_non_hh"]
    by_round["median_date"] = by_round["median_date"].dt.strftime("%Y-%m-%d")
    assert int(by_round["n_participants"].sum()) == 62490
    assert int(by_round["total_contacts"].sum()) == 939227
    by_round.to_csv(OUT_DIR / "fig_ext_nl_pico_contacts_by_round.csv", index=False)
    return by_round


# 7. International Cohort Replication Table (Vancouver, South Korea, Norway; Fig 5e)
def build_intl_cohorts_replication_table() -> pd.DataFrame:
    rows = [
        # Vancouver 3-wave longitudinal adult cohort (Reicherz et al. 2024 Vaccine 42:126004)
        ("Vancouver, Canada (Reicherz 2024)", "xsec_gmc_iu_ml", "2021", 65, 6.4, 4.9, 8.2, "IU/mL"),
        ("Vancouver, Canada (Reicherz 2024)", "xsec_gmc_iu_ml", "2022", 65, 4.8, 3.8, 5.9, "IU/mL"),
        ("Vancouver, Canada (Reicherz 2024)", "xsec_gmc_iu_ml", "2023", 65, 6.5, 4.9, 8.5, "IU/mL"),
        ("Vancouver, Canada (Reicherz 2024)", "paired_seroconv_100py", "2021–22", 65, 4.6, 1.5, 10.7, "/100 py"),
        ("Vancouver, Canada (Reicherz 2024)", "paired_seroconv_100py", "2022–23", 65, 14.9, 7.6, 25.8, "/100 py"),
        # South Korea nationwide dual-platform & age waning (Suh et al. 2026 JKMS 42:e46)
        ("South Korea (Suh 2026)", "kit_overall_pos_pct", "In-house ELISA", 1252, 19.6, 17.5, 21.9, "%"),
        ("South Korea (Suh 2026)", "kit_overall_pos_pct", "WHO Euroimmun", 1021, 7.6, 6.2, 9.4, "%"),
        ("South Korea (Suh 2026)", "euroimmun_age_pos_pct", "1–5 y", 142, 19.0, 13.4, 26.2, "%"),
        ("South Korea (Suh 2026)", "euroimmun_age_pos_pct", "6–10 y", 155, 5.8, 3.1, 10.7, "%"),
        ("South Korea (Suh 2026)", "euroimmun_age_pos_pct", "11–20 y", 168, 0.0, 0.0, 2.2, "%"),
        ("South Korea (Suh 2026)", "euroimmun_age_pos_pct", "≥21 y", 556, 7.7, 5.8, 10.2, "%"),
        # Norway maternal-infant cohort (Greve-Isdahl et al. 2025 Eurosurveillance 30:2500450)
        ("Norway (Greve-Isdahl 2025)", "undetectable_lt5_pct", "Infants (<3 m)", 215, 71.6, 65.3, 77.2, "% <5 IU/mL"),
        ("Norway (Greve-Isdahl 2025)", "undetectable_lt5_pct", "Pregnant women", 366, 47.5, 42.5, 52.7, "% <5 IU/mL"),
    ]
    df_intl = pd.DataFrame(
        rows,
        columns=["cohort", "metric_type", "stratum", "n_tested", "value", "ci95_lo", "ci95_hi", "unit"],
    )
    df_intl.to_csv(OUT_DIR / "fig_ext_vancouver_korea_cohorts.csv", index=False)
    return df_intl


# 8. Supplementary Fig. 2: Global serosurvey map, assay standardization evolution,
#    JBI quality appraisal of the 22 WHO calibration cohorts & small-sample diagnostics
GLOBAL_NAME_TO_ISO3: Dict[str, str] = {
    "China": "CHN",
    "Iran": "IRN",
    "Spain": "ESP",
    "Turkey": "TUR",
    "Italy": "ITA",
    "Japan": "JPN",
    "Brazil": "BRA",
    "Germany": "DEU",
    "Thailand": "THA",
    "Mexico": "MEX",
    "Netherlands": "NLD",
    "United States": "USA",
    "Austria": "AUT",
    "Belgium": "BEL",
    "Australia": "AUS",
    "India": "IND",
    "Sweden": "SWE",
    "Norway": "NOR",
    "Singapore": "SGP",
    "Czech Republic": "CZE",
    "Greece": "GRC",
    "Tunisia": "TUN",
    "South Korea": "KOR",
    "Denmark": "DNK",
    "Saudi Arabia": "SAU",
    "Laos": "LAO",
    "Cameroon": "CMR",
    "Slovenia": "SVN",
    "England and Wales": "GBR",
    "England": "GBR",
    "United Kingdom": "GBR",
    "Israel": "ISR",
    "France": "FRA",
    "Canada": "CAN",
    "New Zealand": "NZL",
    "Estonia": "EST",
    "Egypt": "EGY",
    "Sri Lanka": "LKA",
    "United Arab Emirates": "ARE",
    "Hungary": "HUN",
    "Luxembourg": "LUX",
    "The Gambia": "GMB",
    "Pakistan": "PAK",
    "Colombia": "COL",
    "Cambodia": "KHM",
    "Madagascar": "MDG",
    "Croatia": "HRV",
    "Equatorial Guinea": "GNQ",
    "Indonesia": "IDN",
    "Kenya": "KEN",
    "Kyrgyzstan": "KGZ",
    "Malawi": "MWI",
    "South Africa": "ZAF",
    "Vietnam": "VNM",
    "Finland": "FIN",
    "Poland": "POL",
    "Russia": "RUS",
    "Senegal": "SEN",
    "Nepal": "NPL",
    "Ireland": "IRL",
    "Latvia": "LVA",
    "Lithuania": "LTU",
    "Portugal": "PRT",
    "Romania": "ROU",
    "Slovak Republic": "SVK",
    "Caribbean Netherlands": "NLD",
    "Argentina": "ARG",
    "Switzerland": "CHE",
    "Bangladesh": "BGD",
    "Taiwan": "CHN",
    "Hong Kong": "CHN",
    "Korea": "KOR",
    "U.S.": "USA",
    "USA": "USA",
    "UK": "GBR",
    "Tasmania": "AUS",
    "Western Cape": "ZAF",
    "Flemish": "BEL",
    "Catalonia": "ESP",
    "Navarra": "ESP",
    "Madrid": "ESP",
    "Dutch": "NLD",
    "Swedish": "SWE",
    "Japanese": "JPN",
    "Polish": "POL",
    "German": "DEU",
    "Italian": "ITA",
    "French": "FRA",
    "Finnish": "FIN",
    "Danish": "DNK",
    "Israeli": "ISR",
    "Turkish": "TUR",
    "Korean": "KOR",
    "Mexican": "MEX",
    "Brazilian": "BRA",
    "Canadian": "CAN",
    "Australian": "AUS",
    "British": "GBR",
    "American": "USA",
    "Czech": "CZE",
    "Greek": "GRC",
    "Iranian": "IRN",
    "Thai": "THA",
    "Nigeria": "NGA",
    "Ethiopia": "ETH",
    "Uganda": "UGA",
    "Morocco": "MAR",
    "Chile": "CHL",
    "Peru": "PER",
    "Cuba": "CUB",
    "Slovakia": "SVK",
    "Bulgaria": "BGR",
    "Serbia": "SRB",
    "Ukraine": "UKR",
    "Belarus": "BLR",
    "Kazakhstan": "KAZ",
    "Malaysia": "MYS",
    "Philippines": "PHL",
    "Oman": "OMN",
    "Qatar": "QAT",
    "Kuwait": "KWT",
    "Jordan": "JOR",
    "Lebanon": "LBN",
    "Iraq": "IRQ",
    "Yemen": "YEM",
    "Ghana": "GHA",
    "Tanzania": "TZA",
    "Zambia": "ZMB",
    "Mozambique": "MOZ",
    "Zimbabwe": "ZWE",
    "Mali": "MLI",
    "Niger": "NER",
    "Costa Rica": "CRI",
    "Uruguay": "URY",
    "Venezuela": "VEN",
    "Ecuador": "ECU",
}

STUDY22_SHORT_LABELS: Dict[str, str] = {
    "Yao2017_CQ": "Yao 2017, Chongqing",
    "Zhang2022_SX": "Zhang 2022, Shaanxi",
    "Zhang2025_SX_Ped": "Zhang 2025, Shaanxi (ped.)",
    "Liang2024_GX": "Liang 2024, Guangxi",
    "Lan2025_XJ6": "Lan 2025, Xinjiang",
    "Chen2022_BJ_Serial": "Chen 2022, Beijing",
    "Chen2022_JSA": "Chen 2022, Jiangsu",
    "He2022_ZJ_COVID": "He 2022, Zhejiang",
    "Wang2025_GD_GZ": "Wang 2025, Guangzhou",
    "Kong2026_GD_ZQ": "Kong 2026, Zhaoqing",
    "Sun2024_JS": "Sun 2024, Jiangsu",
    "Wang2025_XJ_KLMY": "Wang 2025, Karamay",
    "Liu2026_Hunan": "Liu 2026, Hunan",
    "Duan2026_GD_SZ": "Duan 2026, Shenzhen",
    "Liu2024_HZ": "Liu 2024, Huzhou",
    "Zhang2025_SD_Serial": "Zhang 2025, Shandong",
    "Zhang2026_SD6": "Zhang 2026, Shandong",
    "Xu2026_JS6": "Xu 2026, Jiangsu",
    "Yuan2026_WJ": "Yuan 2026, Wujin",
    "Fu2026_Jilin": "Fu 2026, Jilin",
    "Li2025_BJ8": "Li 2025, Beijing",
    "Liu2026_HN": "Liu 2026, Henan",
}

STUDY22_DISPLAY_ORDER: List[str] = list(STUDY22_SHORT_LABELS.keys())

# Primary-full-text-verified JBI Prevalence Critical Appraisal inputs per cohort
# (frame_rating, sampling_rating, age_span_rating, vax_screen_rating, frame_note, sampling_note)
STUDY22_JBI_AUDIT: Dict[str, Tuple[str, str, str, str, str, str]] = {
    "Yao2017_CQ": (
        "Low", "Low", "Low", "Moderate/Unclear",
        "Community healthy residents across 6 Chongqing districts (ages 5–85 y)",
        "Stratified random sampling across 6 districts/counties",
    ),
    "Zhang2022_SX": (
        "Low", "Low", "Moderate/Unclear", "Low",
        "Provincial HBV serosurvey healthy residents across 30 sites (adults 18–59 y only)",
        "Multistage stratified cluster random sampling across 10 cities",
    ),
    "Zhang2025_SX_Ped": (
        "Low", "Low", "Moderate/Unclear", "Low",
        "Provincial HBV serosurvey healthy children across 30 sites (ages 5–14 y only)",
        "Two-stage stratified cluster random sampling across 10 cities",
    ),
    "Liang2024_GX": (
        "Low", "Low", "Low", "Low",
        "Community healthy residents across 14 Guangxi cities (ages 4–89 y)",
        "Multistage stratified random sampling",
    ),
    "Lan2025_XJ6": (
        "Low", "Moderate/Unclear", "Moderate/Unclear", "Moderate/Unclear",
        "Healthy children across 6 Xinjiang prefectures (12 counties; ages 5–6 y screened)",
        "Cross-sectional community recruitment without explicit randomization mechanism",
    ),
    "Chen2022_BJ_Serial": (
        "Moderate/Unclear", "High", "Moderate/Unclear", "Low",
        "Annual health-examination leftover sera at one Beijing hospital (adults 20–39 y only)",
        "Hospital health-examination residual sera (non-probability)",
    ),
    "Chen2022_JSA": (
        "Low", "Moderate/Unclear", "Moderate/Unclear", "Low",
        "Jiangsu annual healthy-population antibody monitoring cohort (ages >=15 y only)",
        "Routine surveillance cohort without explicit randomization mechanism",
    ),
    "He2022_ZJ_COVID": (
        "Low", "Low", "Low", "Moderate/Unclear",
        "Provincial healthy residents across 11 Zhejiang cities (ages 5–59 y)",
        "Age-stratified random selection across 11 cities",
    ),
    "Wang2025_GD_GZ": (
        "Moderate/Unclear", "Low", "Low", "Moderate/Unclear",
        "Healthy checkup attendees recruited via Zengcheng sentinel hospital (ages 5–87 y)",
        "Random annual selection across age groups (N = 167 screened >=5 y)",
    ),
    "Kong2026_GD_ZQ": (
        "Moderate/Unclear", "Low", "Low", "Moderate/Unclear",
        "Healthy physical-checkup attendees at 4 county/district hospitals (ages 4–88 y)",
        "Stratified random sampling across 4 counties/districts",
    ),
    "Sun2024_JS": (
        "Low", "Low", "Low", "Low",
        "Community healthy residents across 6 Jiangsu counties (ages 5–85 y)",
        "Stratified random sampling across 6 counties",
    ),
    "Wang2025_XJ_KLMY": (
        "Low", "High", "Low", "Moderate/Unclear",
        "Permanent healthy residents across 4 Karamay districts (ages 5–87 y)",
        "Explicit convenience sampling across 4 districts",
    ),
    "Liu2026_Hunan": (
        "Low", "Low", "Low", "Moderate/Unclear",
        "Provincial healthy-resident serum bank across 7 Hunan cities (ages 3–88 y)",
        "Multistage random sampling across 7 cities and townships",
    ),
    "Duan2026_GD_SZ": (
        "Low", "Low", "Low", "Moderate/Unclear",
        "Community permanent residents in Shenzhen Futian & Nanshan (ages 4–92 y)",
        "Multistage stratified random community sampling",
    ),
    "Liu2024_HZ": (
        "Low", "Low", "Low", "Moderate/Unclear",
        "Community healthy residents in Huzhou, Zhejiang (ages 5–85 y)",
        "Multistage stratified random community sampling",
    ),
    "Zhang2025_SD_Serial": (
        "Low", "Low", "Low", "Low",
        "Community healthy residents across Shandong 2017–2023 (ages 3–81 y)",
        "Multistage stratified random annual surveillance sampling",
    ),
    "Zhang2026_SD6": (
        "Low", "Low", "Low", "Low",
        "Community permanent residents across 6 Shandong cities in 2024 (ages 3–85 y)",
        "Stratified random sampling across eastern, central, and western regions",
    ),
    "Xu2026_JS6": (
        "Low", "Low", "Low", "Low",
        "Healthy community residents across 6 Jiangsu cities (ages 3–85 y)",
        "Stratified random sampling across 10 age groups",
    ),
    "Yuan2026_WJ": (
        "Low", "Moderate/Unclear", "Low", "Low",
        "Healthy community residents in Wujin District, Changzhou (ages 6–85 y)",
        "Age-stratified cross-sectional recruitment without explicit randomization details",
    ),
    "Fu2026_Jilin": (
        "Low", "Low", "Low", "Moderate/Unclear",
        "Healthy permanent residents across 9 Jilin prefectures/cities (ages 5–69 y)",
        "Multistage stratified cluster random sampling across 9 prefectures",
    ),
    "Li2025_BJ8": (
        "Low", "Low", "Low", "Moderate/Unclear",
        "Community healthy residents across 80 committees in 8 Beijing districts (ages 5–85 y)",
        "Multistage stratified random sampling across 8 districts",
    ),
    "Liu2026_HN": (
        "Low", "Low", "Low", "Low",
        "Permanent healthy residents across 16 Henan cities (31 townships; ages 3–79 y)",
        "Multistage simple random sampling across 16 cities",
    ),
}


def _classify_global_assay(row: pd.Series) -> str:
    txt = " ".join(
        str(row.get(c, "") or "")
        for c in (
            "title",
            "assay_threshold_excerpt",
            "thresholds_in_verified_estimates",
            "pertussis_results_excerpt",
            "abstract",
        )
    ).lower()
    txt_clean = re.sub(
        r"whole[- ]cell\s+(?:pertussis\s+)?(?:vaccin\w*|immun\w*|dtp\w*|wcv)",
        " ",
        txt,
    )
    has_pt = bool(re.search(r"(?:\bpt\b|\bptx\b|pertussis toxin|anti-pt|pt-igg|ptx-igg)", txt_clean))
    has_who_iu = bool(
        re.search(
            r"(?:\biu\s*/?\s*ml\b|\biu\s+ml|nibsc|06/140|who\s+(?:international\s+)?standard|international\s+unit)",
            txt_clean,
        )
    )
    has_mixed_wc = bool(
        re.search(
            r"(?:\bagglutin\w*|\bmicroagglutin\w*|mixed[- ]antigen|pt\s*\+\s*fha|fha\s*\+\s*pt|fha/pt|pt/fha|\blysate\b|\bsonicat\w*|whole[- ]cell\s+(?:elisa|antigen|antibod|igg|assay|bacteri)|bacterial\s+antigen|pa\s+method)",
            txt_clean,
        )
    )
    has_other_ant = bool(
        re.search(r"(?:\bfha\b|filamentous hemagglutinin|\bprn\b|pertactin|\bfim\b|fimbria)", txt_clean)
    )
    if has_pt and has_who_iu and not has_mixed_wc:
        return "Anti-PT IgG (WHO IU/mL)"
    if has_pt and not has_mixed_wc:
        return "Anti-PT IgG (non-IU / unspec.)"
    if has_mixed_wc or (has_other_ant and not has_pt):
        return "Mixed / whole-cell / non-PT"
    return "Unspecified antigen or unit"


def _extract_global_isos(row: pd.Series) -> List[str]:
    isos = set()
    for col in ("location_in_verified_estimates", "geographic_terms_in_title"):
        v = str(row.get(col, "") or "").strip()
        if not v or v.lower() == "nan":
            continue
        for tok in (t.strip() for t in v.split("|")):
            if tok in GLOBAL_NAME_TO_ISO3:
                isos.add(GLOBAL_NAME_TO_ISO3[tok])
    if not isos:
        ab = f"{row.get('title', '') or ''} {row.get('abstract', '') or ''}"
        for nm, iso in GLOBAL_NAME_TO_ISO3.items():
            flags = 0 if len(nm) <= 3 else re.IGNORECASE
            if re.search(r"\b" + re.escape(nm) + r"\b", ab, flags=flags):
                isos.add(iso)
    return sorted(isos)


def build_supp2_global_quality_sensitivity_tables() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # 8a & 8b: 241 global baseline reports geographic coverage & assay standardization evolution
    ge = pd.read_csv(ROOT / "data/serology/denovo_review/global/report_evidence.csv")
    gr = pd.read_csv(ROOT / "data/serology/denovo_review/global/records.csv")
    assert len(ge) == 241, f"Expected 241 global baseline reports, got {len(ge)}"
    gm = ge.merge(gr[["record_id", "abstract"]], on="record_id", how="left")
    gm["assay_class"] = gm.apply(_classify_global_assay, axis=1)
    gm["iso_list"] = gm.apply(_extract_global_isos, axis=1)

    country_counts: Dict[str, int] = {}
    country_who_counts: Dict[str, int] = {}
    for row in gm.itertuples(index=False):
        is_who = row.assay_class == "Anti-PT IgG (WHO IU/mL)"
        for iso in row.iso_list:
            country_counts[iso] = country_counts.get(iso, 0) + 1
            if is_who:
                country_who_counts[iso] = country_who_counts.get(iso, 0) + 1

    map_rows = []
    for iso in sorted(country_counts.keys()):
        n_rep = int(country_counts[iso])
        n_who = int(country_who_counts.get(iso, 0))
        if n_rep >= 11:
            tier = "≥11"
        elif n_rep >= 6:
            tier = "6–10"
        elif n_rep >= 3:
            tier = "3–5"
        else:
            tier = "1–2"
        map_rows.append(
            {
                "CODE": iso,
                "n_global_reports": n_rep,
                "n_who_iu_reports": n_who,
                "report_tier": tier,
                "china_bilingual_quant60": 60 if iso == "CHN" else 0,
                "china_who22_calibration": 22 if iso == "CHN" else 0,
            }
        )
    df_gmap = pd.DataFrame(map_rows).sort_values(["n_global_reports", "CODE"], ascending=[False, True]).reset_index(drop=True)
    df_gmap.to_csv(OUT_DIR / "fig_ext_supp2_global_map.csv", index=False)

    # Deduplicated unique-report World Bank stratum summary for Main Fig 1a (strictly avoids multi-country double-counting)
    hic_isos = {
        "ARE", "AUS", "AUT", "BEL", "CAN", "CZE", "DEU", "DNK", "ESP", "EST",
        "FIN", "FRA", "GBR", "GRC", "HRV", "HUN", "IRL", "ISR", "ITA", "JPN",
        "KOR", "LTU", "LUX", "LVA", "NLD", "NOR", "NZL", "POL", "PRT", "ROU",
        "RUS", "SAU", "SGP", "SVK", "SVN", "SWE", "USA",
    }
    umic_other = {"ARG", "BRA", "COL", "GNQ", "IDN", "IRN", "MEX", "THA", "TUR", "ZAF"}
    ssa_isos = {"CMR", "GMB", "GNQ", "KEN", "MDG", "MWI", "SEN", "TZA", "ZAF"}

    def _dedup_stratum(isos: List[str]) -> str:
        if len(isos) == 0:
            return "Unmapped"
        if len(isos) > 1:
            return "Multi-country"
        c = isos[0]
        if c in hic_isos:
            return "High-income"
        if c == "CHN":
            return "China"
        if c in umic_other:
            return "Other upper-middle"
        return "Low & lower-middle"

    gm["dedup_stratum"] = gm["iso_list"].map(_dedup_stratum)
    gm["is_who"] = gm["assay_class"] == "Anti-PT IgG (WHO IU/mL)"
    dedup_order = [
        ("High-income", "High-income (31)", False),
        ("China", "China (12 WHO prov.)", False),
        ("Other upper-middle", "Other upper-middle (10)", False),
        ("Low & lower-middle", "Low & lower-middle (17)", False),
        ("Multi-country", "Multi-country (24)", False),
    ]
    dedup_rows = []
    for key, label, is_sub in dedup_order:
        sub = gm[gm["dedup_stratum"] == key]
        n_tot = int(len(sub))
        n_who = int(sub["is_who"].sum())
        n_iso = len({iso for lst in sub["iso_list"] for iso in lst})
        dedup_rows.append(
            {
                "stratum_key": key,
                "stratum_label": label,
                "is_subset": is_sub,
                "n_countries": n_iso,
                "n_unique_reports": n_tot,
                "n_who_iu_reports": n_who,
                "n_non_who_reports": n_tot - n_who,
                "who_pct": round(n_who / max(n_tot, 1) * 100.0, 2),
                "share_of_214_mapped_pct": round(n_tot / 214.0 * 100.0, 2),
                "share_of_241_global_pct": round(n_tot / 241.0 * 100.0, 2),
            }
        )
    ssa_sub = gm[gm["iso_list"].map(lambda lst: any(c in ssa_isos for c in lst))]
    dedup_rows.append(
        {
            "stratum_key": "Sub-Saharan Africa",
            "stratum_label": "Sub-Saharan Africa* (9)",
            "is_subset": True,
            "n_countries": len({iso for lst in ssa_sub["iso_list"] for iso in lst if iso in ssa_isos}),
            "n_unique_reports": int(len(ssa_sub)),
            "n_who_iu_reports": int(ssa_sub["is_who"].sum()),
            "n_non_who_reports": int(len(ssa_sub) - ssa_sub["is_who"].sum()),
            "who_pct": round(float(ssa_sub["is_who"].mean()) * 100.0, 2),
            "share_of_214_mapped_pct": round(len(ssa_sub) / 214.0 * 100.0, 2),
            "share_of_241_global_pct": round(len(ssa_sub) / 241.0 * 100.0, 2),
        }
    )
    unm_sub = gm[gm["dedup_stratum"] == "Unmapped"]
    dedup_rows.append(
        {
            "stratum_key": "Unmapped",
            "stratum_label": "Unmapped (no country ISO)",
            "is_subset": True,
            "n_countries": 0,
            "n_unique_reports": int(len(unm_sub)),
            "n_who_iu_reports": int(unm_sub["is_who"].sum()),
            "n_non_who_reports": int(len(unm_sub) - unm_sub["is_who"].sum()),
            "who_pct": round(float(unm_sub["is_who"].mean()) * 100.0, 2),
            "share_of_214_mapped_pct": None,
            "share_of_241_global_pct": round(len(unm_sub) / 241.0 * 100.0, 2),
        }
    )
    df_f1a_dedup = pd.DataFrame(dedup_rows)
    mapped_rows = df_f1a_dedup[~df_f1a_dedup["is_subset"]]
    assert int(mapped_rows["n_unique_reports"].sum()) == 214
    assert int(mapped_rows["n_who_iu_reports"].sum()) == 78
    assert int(mapped_rows["n_unique_reports"].sum()) + int(len(unm_sub)) == 241
    assert int(mapped_rows["n_who_iu_reports"].sum()) + int(unm_sub["is_who"].sum()) == 83
    df_f1a_dedup.to_csv(OUT_DIR / "fig_ext_fig1a_wb_strata_dedup.csv", index=False)

    era_bins = [1980, 2004, 2009, 2014, 2019, 2022, 2027]
    era_labels = ["1981–2004", "2005–2009", "2010–2014", "2015–2019", "2020–2022", "2023–2026"]
    assay_order = [
        "Anti-PT IgG (WHO IU/mL)",
        "Anti-PT IgG (non-IU / unspec.)",
        "Mixed / whole-cell / non-PT",
        "Unspecified antigen or unit",
    ]
    gm["era"] = pd.cut(gm["publication_year"], bins=era_bins, labels=era_labels)
    ct = pd.crosstab(gm["era"], gm["assay_class"]).reindex(index=era_labels, columns=assay_order, fill_value=0)
    era_rows = []
    for era_lbl in era_labels:
        tot = int(ct.loc[era_lbl].sum())
        for a_cls in assay_order:
            cnt = int(ct.loc[era_lbl, a_cls])
            era_rows.append(
                {
                    "era": era_lbl,
                    "assay_class": a_cls,
                    "n_reports": cnt,
                    "era_total": tot,
                    "share_pct": round(cnt / max(tot, 1) * 100.0, 2),
                }
            )
    df_era = pd.DataFrame(era_rows)
    assert int(df_era["n_reports"].sum()) == 241
    df_era.to_csv(OUT_DIR / "fig_ext_supp2_global_assay_era.csv", index=False)

    # 8c: JBI Prevalence Critical Appraisal of all 22 WHO calibration cohorts
    t1 = pd.read_csv(ROOT / "results/nc_tables/Table1_Chinese_FullText_Serology_Calibration_Cohorts.csv")
    t1_map = t1.set_index("study_id")
    assert len(t1) == 22 and set(t1["study_id"]) == set(STUDY22_DISPLAY_ORDER)

    jbi_rows = []
    for order_idx, sid in enumerate(STUDY22_DISPLAY_ORDER, start=1):
        tr = t1_map.loc[sid]
        n_tot = int(tr["n_tested_exact"])
        frame_r, samp_r, age_r, vax_r, frame_note, samp_note = STUDY22_JBI_AUDIT[sid]
        if n_tot >= 500:
            n_r = "Low"
            n_note = f"Screened N = {n_tot:,} (>=500)"
        elif n_tot >= 200:
            n_r = "Moderate/Unclear"
            n_note = f"Modest screened N = {n_tot:,} (200–499)"
        else:
            n_r = "High"
            n_note = f"Small screened N = {n_tot:,} (<200)"
        domains = [
            (1, "Frame", frame_r, frame_note),
            (2, "Sampling", samp_r, samp_note),
            (3, "Sample N", n_r, n_note),
            (4, "Age span", age_r, f"Screened ages {tr['screened_age_span_yr']}"),
            (5, "WHO PT", "Low", f"{tr['who_assay_platform']} (cutoff {int(tr['cutoff_iu_ml'])} IU/mL)"),
            (
                6,
                "Vax screen",
                vax_r,
                "Explicit <=1 y vaccination exclusion or adult booster-free cohort"
                if vax_r == "Low"
                else "Age-based screening (>=3–5 y post-18m DTaP) without individual EPI linkage",
            ),
            (7, "Exact k/n", "Low", f"Primary full-text verified integer counts ({int(tr['exact_strata_count'])} strata) & IRB deduplication"),
        ]
        for d_ord, d_nm, rating, rationale in domains:
            jbi_rows.append(
                {
                    "study_order": order_idx,
                    "study_id": sid,
                    "study_label": STUDY22_SHORT_LABELS[sid],
                    "province": str(tr["province"]),
                    "sampling_period": str(tr["sampling_period"]),
                    "cutoff_iu_ml": int(tr["cutoff_iu_ml"]),
                    "n_tested_exact": n_tot,
                    "domain_order": d_ord,
                    "domain": d_nm,
                    "rating": rating,
                    "rationale": rationale,
                }
            )
    df_jbi = pd.DataFrame(jbi_rows)
    assert len(df_jbi) == 22 * 7
    df_jbi.to_csv(OUT_DIR / "fig_ext_supp2_jbi_quality_22cohorts.csv", index=False)

    # 8d: Small-sample residual diagnostics (replacing invalid proportional funnel plots)
    p65 = pd.read_csv(ROOT / "results/expansion/ch4_ext2_china65_plotdata.csv")
    coefs = pd.read_csv(ROOT / "results/expansion/ch4_ext2_china65_meta_coefs.csv")
    sum65 = json.loads((ROOT / "results/expansion/ch4_ext2_china65_summary.json").read_text(encoding="utf-8"))
    cl_col = "study_cluster" if "study_cluster" in p65.columns else "study_id"
    b = coefs["probit_beta"].to_numpy()
    age_map = {"<1岁": b[2], "1～2岁": b[3], "3～4岁": b[4], "5～9岁": b[5], "10～19岁": b[6], "≥20岁": 0.0}
    per_map = {"2005—2014年": 0.0, "2015—2019年": b[7], "2020—2022年": b[8], "2023—2025年": b[9]}
    tgt_map = {"PT-IgG明确标定": 0.0, "全菌/混合抗原": b[10], "未标明靶标或复合口径": b[11]}
    tgt_en = {
        "PT-IgG明确标定": "Pure anti-PT",
        "全菌/混合抗原": "Mixed / whole-cell",
        "未标明靶标或复合口径": "Unspecified kit",
    }

    p_rate = np.clip(p65["pos_pct"].to_numpy() / 100.0, 0.001, 0.999)
    y_obs = stats.norm.ppf(p_rate)
    y_hat = (
        b[0]
        + b[1] * np.log(p65["cutoff_num"].to_numpy())
        + p65["age_band"].map(age_map).to_numpy()
        + p65["period"].map(per_map).to_numpy()
        + p65["target_grp"].map(tgt_map).to_numpy()
    )
    p_hat = np.clip(stats.norm.cdf(y_hat), 0.001, 0.999)
    p65["resid_probit"] = y_obs - y_hat
    p65["v_probit_hat"] = (p_hat * (1.0 - p_hat) / p65["n_num"].to_numpy()) / np.maximum(
        stats.norm.pdf(y_hat) ** 2, 1e-8
    )
    st60 = p65.groupby(cl_col, as_index=False).agg(
        target_grp=("target_grp", lambda s: str(s.mode().iloc[0])),
        n_tested=("n_num", "sum"),
        n_strata=("n_num", "count"),
        resid_probit=("resid_probit", lambda s: float(np.average(s, weights=p65.loc[s.index, "n_num"]))),
        se_probit=(
            "v_probit_hat",
            lambda s: float(
                np.sqrt(
                    np.sum((p65.loc[s.index, "n_num"].to_numpy() ** 2) * s.to_numpy())
                    / (np.sum(p65.loc[s.index, "n_num"].to_numpy()) ** 2)
                )
            ),
        ),
    ).rename(columns={cl_col: "study_id"})
    tau60 = math.sqrt(float(sum65["full_model_probit"]["tau2_study"]))
    st60["in_re_funnel"] = np.abs(st60["resid_probit"]) <= 1.959963984540054 * np.sqrt(st60["se_probit"] ** 2 + tau60 ** 2)
    in60_n = int(st60["in_re_funnel"].sum())
    in60_pct = 100.0 * in60_n / len(st60)
    r60_p, p60_p = stats.pearsonr(np.log10(st60["n_tested"]), st60["resid_probit"])
    r60_s, p60_s = stats.spearmanr(np.log10(st60["n_tested"]), st60["resid_probit"])
    r60_eg, p60_eg = stats.pearsonr(st60["se_probit"], st60["resid_probit"])
    r60_pt, p60_pt = stats.pearsonr(1.0 / st60["n_tested"], st60["resid_probit"])

    # Pure anti-PT IgG sensitivity three-level probit meta-regression (Supplementary Table 3)
    pt = p65[p65["target_grp"] == "PT-IgG明确标定"].copy().reset_index(drop=True)
    p_rate_pt = np.clip(pt["pos_pct"].to_numpy() / 100.0, 0.001, 0.999)
    y_obs_pt = stats.norm.ppf(p_rate_pt)
    v_obs_pt = (p_rate_pt * (1.0 - p_rate_pt) / pt["n_num"].to_numpy()) / np.maximum(
        stats.norm.pdf(y_obs_pt) ** 2, 1e-8
    )
    x_pt = np.column_stack(
        [
            np.ones(len(pt)),
            np.log(pt["cutoff_num"].to_numpy()),
            (pt["age_band"] == "<1岁").to_numpy(float),
            (pt["age_band"] == "1～2岁").to_numpy(float),
            (pt["age_band"] == "3～4岁").to_numpy(float),
            (pt["age_band"] == "5～9岁").to_numpy(float),
            (pt["age_band"] == "10～19岁").to_numpy(float),
            (pt["period"] == "2015—2019年").to_numpy(float),
            (pt["period"] == "2020—2022年").to_numpy(float),
            (pt["period"] == "2023—2025年").to_numpy(float),
        ]
    )
    fit_pt = fit_three_level_mixed_meta(y_obs_pt, v_obs_pt, x_pt, pt[cl_col].to_numpy())
    y_hat_pt = x_pt @ fit_pt["beta"]
    p_hat_pt = np.clip(stats.norm.cdf(y_hat_pt), 0.001, 0.999)
    pt["resid_probit"] = y_obs_pt - y_hat_pt
    pt["v_probit_hat"] = (p_hat_pt * (1.0 - p_hat_pt) / pt["n_num"].to_numpy()) / np.maximum(
        stats.norm.pdf(y_hat_pt) ** 2, 1e-8
    )
    st41 = pt.groupby(cl_col, as_index=False).agg(
        n_tested=("n_num", "sum"),
        n_strata=("n_num", "count"),
        resid_probit=("resid_probit", lambda s: float(np.average(s, weights=pt.loc[s.index, "n_num"]))),
        se_probit=(
            "v_probit_hat",
            lambda s: float(
                np.sqrt(
                    np.sum((pt.loc[s.index, "n_num"].to_numpy() ** 2) * s.to_numpy())
                    / (np.sum(pt.loc[s.index, "n_num"].to_numpy()) ** 2)
                )
            ),
        ),
    ).rename(columns={cl_col: "study_id"})
    tau41 = math.sqrt(float(fit_pt["tau2_study"]))
    st41["in_re_funnel"] = np.abs(st41["resid_probit"]) <= 1.959963984540054 * np.sqrt(st41["se_probit"] ** 2 + tau41 ** 2)
    in41_n = int(st41["in_re_funnel"].sum())
    in41_pct = 100.0 * in41_n / len(st41)
    r41_p, p41_p = stats.pearsonr(np.log10(st41["n_tested"]), st41["resid_probit"])
    r41_s, p41_s = stats.spearmanr(np.log10(st41["n_tested"]), st41["resid_probit"])
    r41_eg, p41_eg = stats.pearsonr(st41["se_probit"], st41["resid_probit"])
    r41_pt, p41_pt = stats.pearsonr(1.0 / st41["n_tested"], st41["resid_probit"])

    n_all_c = int(len(st60))
    n_pt_c = int(len(st41))
    res_rows = []
    for r in st60.itertuples(index=False):
        res_rows.append(
            {
                "panel_group": f"All Chinese cohorts ({n_all_c})",
                "study_id": str(r.study_id),
                "group_class": tgt_en.get(str(r.target_grp), "Other"),
                "n_tested": int(round(float(r.n_tested))),
                "log10_n": round(math.log10(float(r.n_tested)), 5),
                "n_strata": int(r.n_strata),
                "resid_probit": round(float(r.resid_probit), 5),
                "se_probit": round(float(r.se_probit), 5),
                "tau_resid": round(float(tau60), 5),
                "in_re_funnel": bool(r.in_re_funnel),
                "in_re_funnel_n": in60_n,
                "in_re_funnel_pct": round(in60_pct, 1),
                "pearson_r": round(float(r60_p), 4),
                "pearson_p": round(float(p60_p), 4),
                "spearman_rho": round(float(r60_s), 4),
                "spearman_p": round(float(p60_s), 4),
                "egger_r": round(float(r60_eg), 4),
                "egger_p": round(float(p60_eg), 4),
                "peters_r": round(float(r60_pt), 4),
                "peters_p": round(float(p60_pt), 4),
            }
        )
    for r in st41.itertuples(index=False):
        res_rows.append(
            {
                "panel_group": f"Pure anti-PT IgG ({n_pt_c})",
                "study_id": str(r.study_id),
                "group_class": "Purified anti-PT IgG",
                "n_tested": int(round(float(r.n_tested))),
                "log10_n": round(math.log10(float(r.n_tested)), 5),
                "n_strata": int(r.n_strata),
                "resid_probit": round(float(r.resid_probit), 5),
                "se_probit": round(float(r.se_probit), 5),
                "tau_resid": round(float(tau41), 5),
                "in_re_funnel": bool(r.in_re_funnel),
                "in_re_funnel_n": in41_n,
                "in_re_funnel_pct": round(in41_pct, 1),
                "pearson_r": round(float(r41_p), 4),
                "pearson_p": round(float(p41_p), 4),
                "spearman_rho": round(float(r41_s), 4),
                "spearman_p": round(float(p41_s), 4),
                "egger_r": round(float(r41_eg), 4),
                "egger_p": round(float(p41_eg), 4),
                "peters_r": round(float(r41_pt), 4),
                "peters_p": round(float(p41_pt), 4),
            }
        )
    df_res = pd.DataFrame(res_rows)
    assert len(df_res) == n_all_c + n_pt_c
    df_res.to_csv(OUT_DIR / "fig_ext_supp2_small_sample_residuals.csv", index=False)
    return df_gmap, df_era, df_jbi, df_res


def build_china60_probit_curves_crve() -> pd.DataFrame:
    """Export exact 3-level mixed-effects Probit curves with CR1 cluster-robust 95% CIs (Fig 1b)."""
    p65 = pd.read_csv(ROOT / "results/expansion/ch4_ext2_china65_plotdata.csv")
    p_vec = np.clip(p65["pos_pct"].to_numpy(dtype=np.float64) / 100.0, 1e-6, 1.0 - 1e-6)
    n_vec = p65["n_num"].to_numpy(dtype=np.float64)
    y_probit = stats.norm.ppf(p_vec)
    v_probit = (p_vec * (1.0 - p_vec) / n_vec) / np.maximum(stats.norm.pdf(y_probit) ** 2, 1e-8)

    age_levels = ["<1岁", "1～2岁", "3～4岁", "5～9岁", "10～19岁"]
    per_levels = ["2015—2019年", "2020—2022年", "2023—2025年"]
    tgt_levels = ["全菌/混合抗原", "未标明靶标或复合口径"]

    X_full = np.column_stack(
        [
            np.ones(len(p65), dtype=np.float64),
            np.log(p65["cutoff_num"].to_numpy(dtype=np.float64)),
            *[(p65["age_band"] == lv).to_numpy(dtype=np.float64) for lv in age_levels],
            *[(p65["period"] == lv).to_numpy(dtype=np.float64) for lv in per_levels],
            *[(p65["target_grp"] == lv).to_numpy(dtype=np.float64) for lv in tgt_levels],
        ]
    )
    cluster_ids = (p65["study_cluster"] if "study_cluster" in p65.columns else p65["study_id"]).to_numpy()
    fit = fit_three_level_mixed_meta(y_probit, v_probit, X_full, cluster_ids)

    # Reconstruct exact CR1 cluster-robust covariance matrix cov_crve
    unique_c = list(dict.fromkeys(cluster_ids))
    clusters = [
        (y_probit[cluster_ids == cid], v_probit[cluster_ids == cid], X_full[cluster_ids == cid, :])
        for cid in unique_c
    ]
    G = len(clusters)
    N, p = X_full.shape
    t2 = float(fit["tau2_study"])
    s2 = float(fit["sigma2_within"])
    beta_hat = np.asarray(fit["beta"], dtype=np.float64)

    XtWX = np.zeros((p, p), dtype=np.float64)
    meat = np.zeros((p, p), dtype=np.float64)
    for yc, vc, Xc in clusters:
        d = vc + s2
        inv_d = 1.0 / d
        sd = float(np.sum(inv_d))
        den = 1.0 + t2 * sd
        DX = inv_d[:, None] * Xc
        s_DX = np.sum(DX, axis=0)
        XtWX += Xc.T @ DX - (t2 / den) * np.outer(s_DX, s_DX)

        rc = yc - Xc @ beta_hat
        s_dr = float(np.sum(inv_d * rc))
        vinv_r = inv_d * rc - (t2 / den) * inv_d * s_dr
        sc = Xc.T @ vinv_r
        meat += np.outer(sc, sc)

    cov_model = np.linalg.inv(XtWX)
    cr1_scale = (G / max(G - 1, 1)) * ((N - 1) / max(N - p, 1))
    cov_crve = cr1_scale * (cov_model @ meat @ cov_model)
    se_chk = np.sqrt(np.maximum(np.diag(cov_crve), 1e-14))
    assert float(np.max(np.abs(se_chk - fit["se_crve"]))) < 1e-9

    t_crit = float(stats.t.ppf(0.975, df=int(fit["df_crve"])))
    c_grid = np.geomspace(16.0, 100.0, 60)

    # Exact covariate vectors matching Fig 1b's three reference Probit curves:
    # idx: 0=intercept(>=20y, 2005-2014, PT-IgG), 1=ln(c), 2=<1y, 3=1-2y, 4=3-4y, 5=5-9y, 6=10-19y,
    #      7=2015-2019, 8=2020-2022, 9=2023-2025, 10=Mixed/WC, 11=Unspecified
    curve_specs = [
        ("Mixed (≥20 years)", {7: 1.0, 10: 1.0}),
        ("Anti-PT (1–2 years)", {3: 1.0, 7: 1.0}),
        ("Anti-PT (5–9 years)", {5: 1.0, 7: 1.0}),
    ]
    rows = []
    for curve_lbl, active_idx in curve_specs:
        for c_v in c_grid:
            x_row = np.zeros(p, dtype=np.float64)
            x_row[0] = 1.0
            x_row[1] = math.log(float(c_v))
            for k_idx, val in active_idx.items():
                x_row[k_idx] = val
            mu = float(x_row @ beta_hat)
            se = math.sqrt(max(float(x_row @ cov_crve @ x_row), 1e-14))
            rows.append(
                {
                    "curve_en": curve_lbl,
                    "cutoff_iu_ml": round(float(c_v), 3),
                    "pred_pos_pct": round(float(stats.norm.cdf(mu) * 100.0), 4),
                    "ci95_lo_pct": round(float(stats.norm.cdf(mu - t_crit * se) * 100.0), 4),
                    "ci95_hi_pct": round(float(stats.norm.cdf(mu + t_crit * se) * 100.0), 4),
                }
            )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "fig_ext_china60_probit_curves_crve.csv", index=False)
    return df_out


# 10. Exact 20-Replicate Wave-Ratio Recovery Intervals across E1–E6 (Main Fig. 2f)
def build_u01_wave_ratio_intervals() -> pd.DataFrame:
    with open(OUT_DIR / "u01_summary.json", encoding="utf-8") as fh:
        s_json = json.load(fh)

    demo = core.load_china_demography_and_contacts()
    kernels = core.load_daily_antibody_kernels()
    targets = core.load_empirical_targets(demo)
    tc = u01.TRUE_CONFIG
    sim_true = core.run_sveiars_model(
        tc["beta0"], tc["pre_scale"], tc["r20"], tc["r21"], tc["r23"], demo, dr_yr=tc["dr_yr"], eta_b=tc["eta_b"]
    )
    ann_true = u01.compute_annual_true_rates(sim_true)
    month_slices = core.compute_month_slices(sim_true["cal_yr"], targets)
    sym_tot_d = (sim_true["sym_rate"] * sim_true["pop"]).sum(axis=1)
    sym_mo_true = np.array([sym_tot_d[a:z].sum() for a, z in month_slices], dtype=np.float64)
    rho_mo_true = core.eval_monotone_rho(targets["mo_cal"], tc["rho_coefs"])
    mu_mo_true = sym_mo_true * rho_mo_true
    steady_ppv = u01.compute_steady_state_domenech_ppv(sim_true, kernels, targets)

    # Replay exact 20 synthetic survey draws (seed=20261210) for E1 and E2
    template = u01.build_synthetic_serosurvey_design(sim_true, kernels, targets)
    rng = np.random.default_rng(20261210)
    kin = "serion_2008_scaled"
    b0_lit = 0.0025
    om100 = kernels["omega_yr"][kin][100]
    om100_lt1y = kernels["omega_lt1y_yr"][kin][100]

    e1_yr: Dict[int, List[float]] = {2019: [], 2024: [], 2025: []}
    e2_yr: Dict[int, List[float]] = {2019: [], 2024: [], 2025: []}
    for _ in range(int(s_json["n_replicates"])):
        sero_m, _, _ = u01.sample_synthetic_dataset(rng, template, mu_mo_true)
        for yr in (2019, 2024, 2025):
            w_all = ann_true[yr]["pop"] / ann_true[yr]["pop"].sum()
            v1 = np.zeros(core.N_AGE, dtype=np.float64)
            v2 = np.zeros(core.N_AGE, dtype=np.float64)
            for rec in sero_m:
                if rec["is_primary_c100"] and int(rec["year_int"]) == yr:
                    a = int(rec["age_idx"])
                    p_hat = rec["k_pos"] / rec["n_tot"]
                    ratio = np.clip((1.0 - p_hat) / (1.0 - b0_lit), 1e-6, 1.0)
                    h_spec = max(0.0, -math.log(float(ratio)))
                    v1[a] = (1.0 - math.exp(-h_spec / om100)) * 1e5
                    v2[a] = (1.0 - math.exp(-(steady_ppv[a] * h_spec) / max(om100_lt1y, 1e-6))) * 1e5
            e1_yr[yr].append(float(np.dot(w_all, v1)))
            e2_yr[yr].append(float(np.dot(w_all, v2)))

    rows: List[Dict[str, object]] = []
    for e_key, ed in (
        ("E1_static_serocatalytic", e1_yr),
        ("E2_steady_state_ppv_domenech2025", e2_yr),
    ):
        wr = s_json["wave_ratio_recovery"][e_key]
        r24_19 = np.asarray(ed[2024]) / np.maximum(np.asarray(ed[2019]), 1e-6)
        r25_24 = np.asarray(ed[2025]) / np.maximum(np.asarray(ed[2024]), 1e-6)
        assert abs(round(float(np.mean(ed[2024]) / np.mean(ed[2019])), 3) - wr["est_ratio_2024_vs_2019"]) < 1e-6
        assert abs(round(float(np.mean(ed[2025]) / np.mean(ed[2024])), 3) - wr["est_ratio_2025_vs_2024"]) < 1e-6
        rows.append(
            {
                "estimator_id": e_key,
                "true_ratio_2024_vs_2019": float(wr["true_ratio_2024_vs_2019"]),
                "est_ratio_2024_vs_2019": float(wr["est_ratio_2024_vs_2019"]),
                "q025_2024_vs_2019": round(float(np.percentile(r24_19, 2.5)), 4),
                "q975_2024_vs_2019": round(float(np.percentile(r24_19, 97.5)), 4),
                "true_ratio_2025_vs_2024": float(wr["true_ratio_2025_vs_2024"]),
                "est_ratio_2025_vs_2024": float(wr["est_ratio_2025_vs_2024"]),
                "q025_2025_vs_2024": round(float(np.percentile(r25_24, 2.5)), 4),
                "q975_2025_vs_2024": round(float(np.percentile(r25_24, 97.5)), 4),
            }
        )

    # Evaluate saved 20-replicate parameter fits for E3, E4, E5
    param_df = pd.read_csv(OUT_DIR / "u01_parameter_recovery_replicates.csv")
    for p_key, j_key in (
        ("E3_eulerian_fixed_age", "E3_eulerian_fixed_age_deconv"),
        ("E4_lagrangian_sveiars_sirws", "E4_lagrangian_sveiars_sirws"),
        ("E5_lagrangian_blind_epistemic", "E5_lagrangian_blind_epistemic"),
    ):
        wr = s_json["wave_ratio_recovery"][j_key]
        sub = param_df[param_df["estimator"] == p_key].sort_values("replicate")
        y_vals: Dict[int, List[float]] = {2019: [], 2024: [], 2025: []}
        for r in sub.itertuples(index=False):
            sim_m = core.run_sveiars_model(
                float(r.beta0_est),
                float(r.pre_scale_est),
                float(r.r20_est),
                float(r.r21_est),
                float(r.r23_est),
                demo,
                dr_yr=float(r.assumed_dr_yr),
                eta_b=float(r.assumed_eta_b),
            )
            ann_m = u01.compute_annual_true_rates(sim_m)
            for yr in (2019, 2024, 2025):
                y_vals[yr].append(float(ann_m[yr]["inf_all_100k"]))
        r24_19 = np.asarray(y_vals[2024]) / np.maximum(np.asarray(y_vals[2019]), 1e-6)
        r25_24 = np.asarray(y_vals[2025]) / np.maximum(np.asarray(y_vals[2024]), 1e-6)
        if j_key != "E5_lagrangian_blind_epistemic":
            assert abs(round(float(np.mean(y_vals[2024]) / np.mean(y_vals[2019])), 3) - wr["est_ratio_2024_vs_2019"]) < 1e-6
            assert abs(round(float(np.mean(y_vals[2025]) / np.mean(y_vals[2024])), 3) - wr["est_ratio_2025_vs_2024"]) < 1e-6
        rows.append(
            {
                "estimator_id": j_key,
                "true_ratio_2024_vs_2019": float(wr["true_ratio_2024_vs_2019"]),
                "est_ratio_2024_vs_2019": float(wr["est_ratio_2024_vs_2019"]),
                "q025_2024_vs_2019": round(float(np.percentile(r24_19, 2.5)), 4),
                "q975_2024_vs_2019": round(float(np.percentile(r24_19, 97.5)), 4),
                "true_ratio_2025_vs_2024": float(wr["true_ratio_2025_vs_2024"]),
                "est_ratio_2025_vs_2024": float(wr["est_ratio_2025_vs_2024"]),
                "q025_2025_vs_2024": round(float(np.percentile(r25_24, 2.5)), 4),
                "q975_2025_vs_2024": round(float(np.percentile(r25_24, 97.5)), 4),
            }
        )

    # E6 quantiles are already stored directly in u01_summary.json
    e6_wr = s_json["structural_misspecification_benchmark"]["wave_ratio_recovery"]["E6_lagrangian_structural_misspec"]
    rows.append(
        {
            "estimator_id": "E6_lagrangian_structural_misspec",
            "true_ratio_2024_vs_2019": float(e6_wr["true_ratio_2024_vs_2019"]),
            "est_ratio_2024_vs_2019": float(e6_wr["est_ratio_2024_vs_2019"]),
            "q025_2024_vs_2019": float(e6_wr["est_ratio_2024_vs_2019_q025"]),
            "q975_2024_vs_2019": float(e6_wr["est_ratio_2024_vs_2019_q975"]),
            "true_ratio_2025_vs_2024": float(e6_wr["true_ratio_2025_vs_2024"]),
            "est_ratio_2025_vs_2024": float(e6_wr["est_ratio_2025_vs_2024"]),
            "q025_2025_vs_2024": float(e6_wr["est_ratio_2025_vs_2024_q025"]),
            "q975_2025_vs_2024": float(e6_wr["est_ratio_2025_vs_2024_q975"]),
        }
    )

    df_wr = pd.DataFrame(rows)
    df_wr.to_csv(OUT_DIR / "fig_ext_u01_wave_ratio_intervals.csv", index=False)
    return df_wr


def main() -> None:
    rebuild_all = "--rebuild" in sys.argv
    print("[1/8] Building China 34-province serosurvey & WHO calibration map table...")
    df_cn = build_china_prov_sero_coverage()
    print(f"      WHO provinces={(df_cn['who_studies'] > 0).sum()}, total WHO N={df_cn['who_n_tested'].sum()}")

    print("[2/8] Building EU 18-country individual Ttx-IgG vs PT-IgG co-elevation table (N = 10,302)...")
    df_eu = build_eu18_ttx_pt_coelevation()
    top5 = df_eu[df_eu["ttx_tier"] == "Top 5% (≥95%)"].iloc[0]
    ref = df_eu[df_eu["ttx_tier"] == "Reference (<95%)"].iloc[0]
    print(
        f"      Top 5% PT>=100: {top5['pt_ge100_pct']:.2f}% vs <95%: {ref['pt_ge100_pct']:.2f}% "
        f"(PR={top5['pr_ge100_vs_below95']:.2f}, 95% CI: {top5['pr_ge100_ci95_lo']:.2f}-{top5['pr_ge100_ci95_hi']:.2f})"
    )

    print("[3/8] Building Dutch PIENTER-Corona anti-PT IgA thresholds & continuous ROC tables...")
    df_iga, df_roc = build_gaasbeek_pt_iga_tables()
    print(f"      IgA benchmark rows={len(df_iga)}, ROC points={len(df_roc)}")

    print("[4/8] Building daily antibody exceedance kernels & booster GMC calibration tables...")
    df_k, df_gmc = build_antibody_kernels_tables()
    print(f"      Kernel curve rows={len(df_k)}, Booster GMC rows={len(df_gmc)}")

    mat_p = OUT_DIR / "fig_ext_mrbp_128cell_age_matrix.csv"
    if mat_p.is_file() and not rebuild_all:
        df_mat = pd.read_csv(mat_p)
        print(f"[5/8] Reusing cached 128-cell statutory notification fit matrix ({len(df_mat)} rows; pass --rebuild to recompute)...")
    else:
        print("[5/8] Building 128-cell (16 yr x 8 age) statutory notification fit & residual matrix across M0–M4...")
        df_mat = build_mrbp_128cell_age_matrix()
        print(f"      Age-matrix rows={len(df_mat)} (5 regimes x 128 cells)")

    print("[6/8] Building Dutch PIENTER-3 / PiCo empirical contact diary summary (N = 62,490)...")
    df_pico = build_nl_pico_contacts_summary()
    print(f"      PiCo rounds={len(df_pico)}, baseline non-HH={df_pico['mean_non_hh'].iloc[0]:.2f}")

    print("[7/8] Building international cohort replication table (Vancouver, South Korea, Norway)...")
    df_intl = build_intl_cohorts_replication_table()
    print(f"      International cohort rows={len(df_intl)}")

    print("[8/9] Building Supplementary Fig. 2 global evidence, JBI quality & small-sample diagnostic tables...")
    df_gmap, df_era, df_jbi, df_res = build_supp2_global_quality_sensitivity_tables()
    print(
        f"      Global map countries={len(df_gmap)}, assay-era rows={len(df_era)}, "
        f"JBI cells={len(df_jbi)}, residual points={len(df_res)}"
    )
    print("[9/10] Building China 60-survey Probit curves with exact CRVE 95% confidence bands...")
    df_p1b = build_china60_probit_curves_crve()
    print(f"      Probit CRVE curve rows={len(df_p1b)}")
    print("[10/10] Building exact 20-replicate wave-ratio recovery intervals across E1–E6...")
    df_wr = build_u01_wave_ratio_intervals()
    print(f"      Wave-ratio interval rows={len(df_wr)}")
    print("[Done] All extended panel CSVs written cleanly to results/nc_upgrades/fig_ext_*.csv.")


if __name__ == "__main__":
    main()
