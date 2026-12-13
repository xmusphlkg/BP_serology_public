#!/usr/bin/env python3
"""Prepare deterministic extended panel plotting tables from audited primary archives.

Reads strictly from read-only repository inputs and model outputs without modifying
any existing u01–u05 CSV or JSON file, writing clean tidy plotting tables to
`results/nc_upgrades/fig_ext_*.csv` for Main Figures 1–6, Supplementary Figures 3–6,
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

from nc_upgrades import nc_model_core as core  # noqa: E402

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
            tier = "WHO 06/140 pure PT-IgG calibration"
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
        ("Q1 (0–25%)", "Ttx-IgG < 0.75", eu["tt_iu_ml"] < q25, 0.0, q25),
        ("Q2 (25–50%)", "0.75–1.67", (eu["tt_iu_ml"] >= q25) & (eu["tt_iu_ml"] < q50), q25, q50),
        ("Q3 (50–75%)", "1.67–3.44", (eu["tt_iu_ml"] >= q50) & (eu["tt_iu_ml"] < q75), q50, q75),
        ("75–90%", "3.44–6.22", (eu["tt_iu_ml"] >= q75) & (eu["tt_iu_ml"] < q90), q75, q90),
        ("90–95%", "6.22–8.39", (eu["tt_iu_ml"] >= q90) & (eu["tt_iu_ml"] < q95), q90, q95),
        ("Top 5% (≥95%)", "≥8.39 (Tdap)", eu["tt_iu_ml"] >= q95, q95, float(eu["tt_iu_ml"].max())),
        ("Reference (<95%)", "<8.39 IU/mL", eu["tt_iu_ml"] < q95, 0.0, q95),
    ]
    ref_sub = eu[eu["tt_iu_ml"] < q95]
    ref_p100 = float((ref_sub["pt_iu_ml"] >= 100.0).mean() * 100.0)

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
                "rr_ge100_vs_below95": round(p100 / ref_p100, 3),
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

    curve_df = pd.DataFrame(
        {
            "record_type": "model_curve",
            "cohort_label": "Empirical DTaP booster power-law kernel (Eq. S7)",
            "lag_days": d_gmc.astype(int),
            "lag_years": np.round(d_gmc / 365.25, 4),
            "gmc_iu_ml": np.round(gmc_pred, 3),
            "iqr_lo_iu_ml": np.round(q25_pred, 3),
            "iqr_hi_iu_ml": np.round(q75_pred, 3),
        }
    )
    emp_pts = pd.DataFrame(
        [
            ("empirical_benchmark", "BERT trial 7–10 y booster (Versteegen 2021, 1 m)", 30, 30 / 365.25, 147.0, 118.0, 183.0),
            ("empirical_benchmark", "Quadracel 4–6 y booster licensure (1 m)", 30, 30 / 365.25, 120.7, 108.5, 134.3),
            ("empirical_benchmark", "BERT trial 7–10 y booster (Versteegen 2021, 1 y)", 365, 1.0, 21.0, 16.2, 27.2),
            ("empirical_benchmark", "Beijing post-DTaP4 Euroimmun (<1 y, Li 2025)", 180, 180 / 365.25, 27.9, 22.1, 35.2),
            ("empirical_benchmark", "Beijing post-DTaP4 Euroimmun (1 y, Li 2025)", 365, 1.0, 13.9, 11.2, 17.3),
            ("empirical_benchmark", "Beijing post-DTaP4 Euroimmun (2 y, Li 2025)", 730, 2.0, 8.8, 7.1, 10.9),
            ("empirical_benchmark", "Swedish preschool booster follow-up (Hallander 2009, 3 y)", 1095, 3.0, 6.2, 4.8, 8.1),
        ],
        columns=["record_type", "cohort_label", "lag_days", "lag_years", "gmc_iu_ml", "iqr_lo_iu_ml", "iqr_hi_iu_ml"],
    )
    df_gmc = pd.concat([curve_df, emp_pts], ignore_index=True)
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


def main() -> None:
    rebuild_all = "--rebuild" in sys.argv
    print("[1/7] Building China 34-province serosurvey & WHO calibration map table...")
    df_cn = build_china_prov_sero_coverage()
    print(f"      WHO provinces={(df_cn['who_studies'] > 0).sum()}, total WHO N={df_cn['who_n_tested'].sum()}")

    print("[2/7] Building EU 18-country individual Ttx-IgG vs PT-IgG co-elevation table (N = 10,302)...")
    df_eu = build_eu18_ttx_pt_coelevation()
    top5 = df_eu[df_eu["ttx_tier"] == "Top 5% (≥95%)"].iloc[0]
    ref = df_eu[df_eu["ttx_tier"] == "Reference (<95%)"].iloc[0]
    print(f"      Top 5% PT>=100: {top5['pt_ge100_pct']:.2f}% vs <95%: {ref['pt_ge100_pct']:.2f}% (RR={top5['rr_ge100_vs_below95']:.2f}x)")

    print("[3/7] Building Dutch PIENTER-Corona anti-PT IgA thresholds & continuous ROC tables...")
    df_iga, df_roc = build_gaasbeek_pt_iga_tables()
    print(f"      IgA benchmark rows={len(df_iga)}, ROC points={len(df_roc)}")

    print("[4/7] Building daily antibody exceedance kernels & booster GMC calibration tables...")
    df_k, df_gmc = build_antibody_kernels_tables()
    print(f"      Kernel curve rows={len(df_k)}, Booster GMC rows={len(df_gmc)}")

    mat_p = OUT_DIR / "fig_ext_mrbp_128cell_age_matrix.csv"
    if mat_p.is_file() and not rebuild_all:
        df_mat = pd.read_csv(mat_p)
        print(f"[5/7] Reusing cached 128-cell statutory notification fit matrix ({len(df_mat)} rows; pass --rebuild to recompute)...")
    else:
        print("[5/7] Building 128-cell (16 yr x 8 age) statutory notification fit & residual matrix across M0–M4...")
        df_mat = build_mrbp_128cell_age_matrix()
        print(f"      Age-matrix rows={len(df_mat)} (5 regimes x 128 cells)")

    print("[6/7] Building Dutch PIENTER-3 / PiCo empirical contact diary summary (N = 62,490)...")
    df_pico = build_nl_pico_contacts_summary()
    print(f"      PiCo rounds={len(df_pico)}, baseline non-HH={df_pico['mean_non_hh'].iloc[0]:.2f}")

    print("[7/7] Building international cohort replication table (Vancouver, South Korea, Norway)...")
    df_intl = build_intl_cohorts_replication_table()
    print(f"      International cohort rows={len(df_intl)}")
    print("[Done] All extended panel CSVs written cleanly to results/nc_upgrades/fig_ext_*.csv.")


if __name__ == "__main__":
    main()
