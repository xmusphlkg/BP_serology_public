#!/usr/bin/env python3
"""
Canonical Shared China National Pertussis Surveillance Unification & Audit Pipeline.

Builds ONE audited, repo-wide canonical China national pertussis surveillance dataset
in `data/surveillance/unified/` (plus Chapter 4
backward-compatible slices in `results/multicenter_burden/`)
directly from the raw official surveillance sources:

  Raw Inputs (read-only):
    1. Public Health Science Data Center (PHSDC) 2004–2020 (26 fine age groups):
       `data/tables/ch4_china_age_year_2004_2020.csv`
    2. Public Health Science Data Center (PHSDC) 2021–2024 (26 fine age rows;
       2021 explicitly labeled, 2022–2024 row-order exports):
       `data/tables/ch4_china_age_year_2021_2024.csv`
    3. NNDRS / 大疫情网 2004–2025 (19 explicitly labeled mutually exclusive age groups
       + unknown, 22 complete calendar years):
       `data/surveillance/raw_national/pertussis_age_distribution_national.csv`
    4. NHC / NDCPA Public Monthly Bulletins 2010–2025 (192 months, final-review-date,
       identical to Chapter 2 primary series):
       `data/surveillance/raw_national/ch2_covid_china_monthly_counterfactual.csv`
    5. NNDRS Onset-Date National Monthly Series 2000–2024 (2010–2024 = 180 months):
       `data/surveillance/raw_national/百日咳_2000-2024_月度观测数据.csv`
    6. UN WPP 2024 China Single-Age Population (2010–2025):
       `data/demography_contact/china_single_age_source.csv`

  Statistical Calibers (Strictly Separated):
    - Caliber A (Finalized Annual & Age-Stratified, onset-date):
        * 2004–2024 merged 26-age-group table (single years 0..9 + 5-year 10–85+,
          plus explicit unknown row for 2004=2 cases): EXACT 0 case discrepancy and
          0 death discrepancy across ALL 21 years × 20 NNDRS groups (420 cells)!
        * 2004–2025 complete 19-age-group NNDRS table (including 2025 = 33,364 cases,
          0 deaths with full 19-group age breakdown).
        * Standardized 5-band (<1, 1–4, 5–9, 10–19, ≥20) and 8-group (0–2m, 3–11m,
          1–4, 5–9, 10–17, 18–39, 40–64, ≥65) annual tables (2010–2024) uniformly
          on UN WPP 2024 single-age population denominators.
    - Caliber B (Continuous Monthly Time Series, final-review-date primary):
        * 2010-01 to 2025-12 (192 months) NHC/NDCPA public monthly series paired with
          2010-01 to 2024-12 (180 months) NNDRS onset-date monthly sensitivity series.
"""
from __future__ import annotations

import calendar
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".bp_serology_root").is_file())
SHARED_DIR = ROOT / "data/surveillance/unified"
SHARED_DIR.mkdir(parents=True, exist_ok=True)
TABLES = ROOT / "data/tables"
CH4_MC_DIR = ROOT / "results/multicenter_burden"
CH4_MC_DIR.mkdir(parents=True, exist_ok=True)

PHSDC_2004_2020 = ROOT / "data/surveillance/raw_national/ch4_china_age_year_2004_2020.csv"
PHSDC_2021_2024 = ROOT / "data/surveillance/raw_national/ch4_china_age_year_2021_2024.csv"
NNDRS_AGE_YEAR = ROOT / "data/surveillance/raw_national/pertussis_age_distribution_national.csv"
CH2_PUBLIC_MONTHLY = ROOT / "data/surveillance/raw_national/ch2_covid_china_monthly_counterfactual.csv"
NNDRS_MONTHLY = ROOT / "data/surveillance/raw_national/百日咳_2000-2024_月度观测数据.csv"
WPP_SINGLE_AGE = (
    ROOT / "data/demography_contact/china_single_age_source.csv"
)

# Canonical 26 PHSDC mutually exclusive age groups (rank 1..26):
#   (age_rank, age_group_26, age_group_19_nndrs, age_band_5, age_lower, age_upper_excl, wpp_a0, wpp_a1)
CANONICAL_26: List[Tuple[int, str, str, str, float, Optional[float], int, int]] = [
    (1,  "0-",     "0-1",   "<1岁",    0.0,  1.0,  0,  0),
    (2,  "1-",     "0-1",   "1～4岁",  1.0,  2.0,  1,  1),
    (3,  "2-",     "2-4",   "1～4岁",  2.0,  3.0,  2,  2),
    (4,  "3-",     "2-4",   "1～4岁",  3.0,  4.0,  3,  3),
    (5,  "4-",     "2-4",   "1～4岁",  4.0,  5.0,  4,  4),
    (6,  "5-",     "5-9",   "5～9岁",  5.0,  6.0,  5,  5),
    (7,  "6-",     "5-9",   "5～9岁",  6.0,  7.0,  6,  6),
    (8,  "7-",     "5-9",   "5～9岁",  7.0,  8.0,  7,  7),
    (9,  "8-",     "5-9",   "5～9岁",  8.0,  9.0,  8,  8),
    (10, "9-",     "5-9",   "5～9岁",  9.0, 10.0,  9,  9),
    (11, "10-",    "10-14", "10～19岁", 10.0, 15.0, 10, 14),
    (12, "15-",    "15-19", "10～19岁", 15.0, 20.0, 15, 19),
    (13, "20-",    "20-24", "≥20岁",  20.0, 25.0, 20, 24),
    (14, "25-",    "25-29", "≥20岁",  25.0, 30.0, 25, 29),
    (15, "30-",    "30-34", "≥20岁",  30.0, 35.0, 30, 34),
    (16, "35-",    "35-39", "≥20岁",  35.0, 40.0, 35, 39),
    (17, "40-",    "40-44", "≥20岁",  40.0, 45.0, 40, 44),
    (18, "45-",    "45-49", "≥20岁",  45.0, 50.0, 45, 49),
    (19, "50-",    "50-54", "≥20岁",  50.0, 55.0, 50, 54),
    (20, "55-",    "55-59", "≥20岁",  55.0, 60.0, 55, 59),
    (21, "60-",    "60-64", "≥20岁",  60.0, 65.0, 60, 64),
    (22, "65-",    "65-69", "≥20岁",  65.0, 70.0, 65, 69),
    (23, "70-",    "70-74", "≥20岁",  70.0, 75.0, 70, 74),
    (24, "75-",    "75-79", "≥20岁",  75.0, 80.0, 75, 79),
    (25, "80-",    "80-84", "≥20岁",  80.0, 85.0, 80, 84),
    (26, "85及以上", "85+",  "≥20岁",  85.0, None, 85, 100),
]

BAND_5_ORDER = ["<1岁", "1～4岁", "5～9岁", "10～19岁", "≥20岁"]
SENTINEL_LT3M_SHARE = 426.0 / 1427.0  # Cai et al. 2025 5-center PCR-confirmed <3m / <1y (29.8528%)


def load_wpp_single_age_map() -> Dict[int, np.ndarray]:
    wpp = pd.read_csv(WPP_SINGLE_AGE)
    sub = wpp[wpp["Variant"] == "Medium"].copy()
    sub["age"] = pd.to_numeric(sub["AgeGrpStart"], errors="coerce")
    out: Dict[int, np.ndarray] = {}
    for yr, grp in sub.dropna(subset=["age"]).groupby("Time"):
        arr = np.zeros(101, dtype=np.float64)
        for _, r in grp.iterrows():
            a = int(r["age"])
            if 0 <= a <= 100:
                arr[a] = float(r["PopTotal"]) * 1000.0
        out[int(yr)] = arr
    for yr in range(2010, 2026):
        assert yr in out and out[yr].sum() > 1e9, f"Missing UN WPP 2024 population for {yr}"
    return out


def build_age_year_datasets(
    wpp_map: Dict[int, np.ndarray],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    ay0 = pd.read_csv(PHSDC_2004_2020)
    ay1 = pd.read_csv(PHSDC_2021_2024)
    nndrs = pd.read_csv(NNDRS_AGE_YEAR)

    # Confirm 2021 PHSDC raw labels match CANONICAL_26 exactly
    l21 = ay1[ay1["year"] == 2021].sort_values("age_rank")["age_group_raw"].tolist()
    assert l21 == [c[1] for c in CANONICAL_26], f"PHSDC 2021 labels mismatch: {l21}"

    # Verify cohort implied-population continuity in PHSDC 2021 -> 2022 -> 2023 (ranks 1..10 = single years 0..9)
    cohort_checks = []
    imp_pop: Dict[Tuple[int, int], float] = {}
    for yr in [2021, 2022, 2023]:
        sub = ay1[ay1["year"] == yr].set_index("age_rank")
        for r in range(1, 11):
            c_val = float(sub.loc[r, "reported_cases"])
            rate_val = float(sub.loc[r, "reported_incidence_per_100k"])
            imp_pop[(yr, r)] = c_val / rate_val * 1e5
    for yr_a, yr_b in [(2021, 2022), (2022, 2023)]:
        for r in range(1, 10):
            pa = imp_pop[(yr_a, r)]
            pb = imp_pop[(yr_b, r + 1)]
            rel_diff = abs(pb - pa) / pa
            cohort_checks.append({
                "cohort_transition": f"{yr_a}_rank{r}->{yr_b}_rank{r+1}",
                "pop_t": round(pa, 0),
                "pop_t1": round(pb, 0),
                "rel_diff_pct": round(rel_diff * 100.0, 3),
            })
            if r == 1:
                assert rel_diff < 0.015, f"Infant cohort aging check failed: {yr_a}->{yr_b} r={r} diff={rel_diff}"

    # 1. Build complete 2004–2024 merged 26-age-group table (+ unknown row where > 0, i.e., 2004=2 cases)
    merged_rows = []
    crosswalk_diffs = []
    for yr in range(2004, 2025):
        p101 = wpp_map.get(yr, None)
        nndrs_yr = nndrs[nndrs["year"] == yr].copy()

        if yr <= 2020:
            sub0 = ay0[ay0["year"] == yr].copy()
            sub0["age_key"] = sub0["age_group_raw"].replace({"85岁-": "85及以上", "85-": "85及以上"})
            sub0_idx = sub0.set_index("age_key")
            lbl_status = "phsdc_explicit_label_and_nndrs_verified"
        else:
            sub1 = ay1[ay1["year"] == yr].set_index("age_rank")
            lbl_status = (
                "phsdc_explicit_label_and_nndrs_verified"
                if yr == 2021
                else "phsdc_26row_nndrs_19group_exact_anchored"
            )

        yr_rows = []
        for rank, ag26, ag19, band5, a_lo, a_up, w0, w1 in CANONICAL_26:
            if yr <= 2020:
                cases = int(sub0_idx.loc[ag26, "reported_cases"]) if ag26 in sub0_idx.index else 0
                deaths = int(sub0_idx.loc[ag26, "reported_deaths"]) if ag26 in sub0_idx.index else 0
                phsdc_rate = float(sub0_idx.loc[ag26, "reported_incidence_per_100k"]) if ag26 in sub0_idx.index else 0.0
            else:
                cases = int(sub1.loc[rank, "reported_cases"])
                deaths = int(sub1.loc[rank, "reported_deaths"])
                raw_r = sub1.loc[rank, "reported_incidence_per_100k"]
                phsdc_rate = float(raw_r) if pd.notna(raw_r) else np.nan

            wpp_pop = float(p101[w0 : w1 + 1].sum()) if p101 is not None else np.nan
            rate_wpp = (cases / wpp_pop * 1e5) if pd.notna(wpp_pop) else np.nan
            yr_rows.append({
                "year": yr,
                "age_rank": rank,
                "age_group_26": ag26,
                "age_group_19_nndrs": ag19,
                "age_band_5": band5,
                "age_lower": a_lo,
                "age_upper_exclusive": a_up if a_up is not None else np.nan,
                "is_unknown_age": False,
                "cases": cases,
                "deaths": deaths,
                "wpp_pop": wpp_pop,
                "rate_wpp_per_100k": rate_wpp,
                "phsdc_published_rate_per_100k": phsdc_rate,
                "label_verification_status": lbl_status,
                "data_caliber": "Caliber_A_Finalized_Annual_OnsetDate_PHSDC_NNDRS_Merged",
            })

        # Preserve unknown-age row explicitly when present in PHSDC/NNDRS (only 2004: 2 cases)
        unk_c = int(sub0_idx.loc["不详", "reported_cases"]) if (yr <= 2020 and "不详" in sub0_idx.index) else 0
        unk_d = int(sub0_idx.loc["不详", "reported_deaths"]) if (yr <= 2020 and "不详" in sub0_idx.index) else 0
        if unk_c > 0 or unk_d > 0:
            yr_rows.append({
                "year": yr,
                "age_rank": 27,
                "age_group_26": "不详",
                "age_group_19_nndrs": "unknown",
                "age_band_5": "unknown",
                "age_lower": np.nan,
                "age_upper_exclusive": np.nan,
                "is_unknown_age": True,
                "cases": unk_c,
                "deaths": unk_d,
                "wpp_pop": np.nan,
                "rate_wpp_per_100k": np.nan,
                "phsdc_published_rate_per_100k": np.nan,
                "label_verification_status": lbl_status,
                "data_caliber": "Caliber_A_Finalized_Annual_OnsetDate_PHSDC_NNDRS_Merged",
            })

        yr_df = pd.DataFrame(yr_rows)
        tot_c = int(yr_df["cases"].sum())
        tot_d = int(yr_df["deaths"].sum())
        known_c = int(yr_df.loc[~yr_df["is_unknown_age"], "cases"].sum())
        yr_df["year_total_cases"] = tot_c
        yr_df["year_known_age_cases"] = known_c
        yr_df["year_total_deaths"] = tot_d
        yr_df["share_pct"] = yr_df["cases"] / tot_c * 100.0

        # Exact cell-by-cell identity assertion against NNDRS 20 rows (19 age groups + unknown)
        g_phsdc = yr_df.groupby("age_group_19_nndrs")[["cases", "deaths"]].sum()
        g_nndrs = nndrs_yr.set_index("age_group")[["cases", "deaths"]]
        joined = g_nndrs.join(g_phsdc, how="outer", lsuffix="_nndrs", rsuffix="_phsdc").fillna(0)
        case_diff = int((joined["cases_nndrs"] - joined["cases_phsdc"]).abs().sum())
        death_diff = int((joined["deaths_nndrs"] - joined["deaths_phsdc"]).abs().sum())
        assert case_diff == 0 and death_diff == 0, (
            f"PHSDC vs NNDRS mismatch in {yr}: case_diff={case_diff}, death_diff={death_diff}"
        )
        crosswalk_diffs.append({
            "year": yr,
            "n_groups_checked": int(len(joined)),
            "total_cases": tot_c,
            "known_age_cases": known_c,
            "unknown_age_cases": unk_c,
            "total_deaths": tot_d,
            "abs_case_diff_vs_nndrs": case_diff,
            "abs_death_diff_vs_nndrs": death_diff,
            "label_status": lbl_status,
        })
        merged_rows.append(yr_df)

    merged_26_all = pd.concat(merged_rows, ignore_index=True)

    # 2. Build complete 2004–2025 19-age-group NNDRS table enriched with UN WPP 2024 denominators (2010–2025)
    nndrs_bounds = {
        "0-1": (0, 1), "2-4": (2, 4), "5-9": (5, 9), "10-14": (10, 14), "15-19": (15, 19),
        "20-24": (20, 24), "25-29": (25, 29), "30-34": (30, 34), "35-39": (35, 39),
        "40-44": (40, 44), "45-49": (45, 49), "50-54": (50, 54), "55-59": (55, 59),
        "60-64": (60, 64), "65-69": (65, 69), "70-74": (70, 74), "75-79": (75, 79),
        "80-84": (80, 84), "85+": (85, 100),
    }
    n19_rows = []
    for _, r in nndrs.sort_values(["year", "age_group_order"]).iterrows():
        yr = int(r["year"])
        ag = str(r["age_group"])
        p101 = wpp_map.get(yr, None)
        if ag in nndrs_bounds and p101 is not None:
            w0, w1 = nndrs_bounds[ag]
            wpop = float(p101[w0 : w1 + 1].sum())
            wrate = float(r["cases"]) / wpop * 1e5
        else:
            wpop = np.nan
            wrate = np.nan
        n19_rows.append({
            "year": yr,
            "age_group_order": int(r["age_group_order"]),
            "age_group": ag,
            "age_lower": r["age_lower"],
            "age_upper_inclusive": r["age_upper"],
            "age_upper_exclusive": (float(r["age_upper"]) + 1.0) if pd.notna(r["age_upper"]) else np.nan,
            "cases": int(r["cases"]),
            "deaths": int(r["deaths"]),
            "year_total_cases": int(r["year_total_cases"]),
            "year_total_deaths": int(r["year_total_deaths"]),
            "case_share_pct": float(r["case_share_pct"]),
            "wpp_pop": wpop,
            "rate_wpp_per_100k": wrate,
            "data_caliber": "Caliber_A_Finalized_Annual_OnsetDate_NNDRS_19Group",
        })
    merged_19_all = pd.DataFrame(n19_rows)

    # 3. Aggregate 2010–2024 uniformly to 5 standardized age bands (for Ch4 Module M-A / M4)
    m26_1024 = merged_26_all[(merged_26_all["year"] >= 2010) & (~merged_26_all["is_unknown_age"])].copy()
    rows_5 = []
    for yr in range(2010, 2025):
        sub = m26_1024[m26_1024["year"] == yr]
        tot_c = float(sub["cases"].sum())
        for band in BAND_5_ORDER:
            bsub = sub[sub["age_band_5"] == band]
            bc = int(bsub["cases"].sum())
            bd = int(bsub["deaths"].sum())
            bp = float(bsub["wpp_pop"].sum())
            rows_5.append({
                "year": yr,
                "age_band": band,
                "cases": bc,
                "deaths": bd,
                "share_pct": bc / tot_c * 100.0,
                "wpp_pop": bp,
                "rate_per_100k": bc / bp * 1e5,
            })
    merged_5 = pd.DataFrame(rows_5)

    # 4. Aggregate 2010–2024 uniformly to 8 Chapter 4 pyramid age groups
    rows_8 = []
    for yr in range(2010, 2025):
        p101 = wpp_map[yr]
        sub = m26_1024[m26_1024["year"] == yr].set_index("age_rank")
        tot_c = float(sub["cases"].sum())
        c0 = float(sub.loc[1, "cases"])
        c_1_4 = float(sub.loc[[2, 3, 4, 5], "cases"].sum())
        c_5_9 = float(sub.loc[[6, 7, 8, 9, 10], "cases"].sum())
        c_10_14 = float(sub.loc[11, "cases"])
        c_15_19 = float(sub.loc[12, "cases"])
        c_20_39 = float(sub.loc[[13, 14, 15, 16], "cases"].sum())
        c_40_64 = float(sub.loc[[17, 18, 19, 20, 21], "cases"].sum())
        c_65p = float(sub.loc[[22, 23, 24, 25, 26], "cases"].sum())

        p15_17 = float(p101[15:18].sum())
        p18_19 = float(p101[18:20].sum())
        w_15_17 = p15_17 / (p15_17 + p18_19)
        w_18_19 = 1.0 - w_15_17

        c_0_2m = c0 * SENTINEL_LT3M_SHARE
        c_3_11m = c0 * (1.0 - SENTINEL_LT3M_SHARE)
        c_10_17 = c_10_14 + c_15_19 * w_15_17
        c_18_39 = c_15_19 * w_18_19 + c_20_39

        g8_spec = [
            (1, "infant_0_2m",       "0～2月龄",  c_0_2m,  float(p101[0]) * (3.0 / 12.0)),
            (2, "infant_3_11m",      "3～11月龄", c_3_11m, float(p101[0]) * (9.0 / 12.0)),
            (3, "child_1_4y",        "1～4岁",    c_1_4,   float(p101[1:5].sum())),
            (4, "child_5_9y",        "5～9岁",    c_5_9,   float(p101[5:10].sum())),
            (5, "adolescent_10_17y", "10～17岁",  c_10_17, float(p101[10:18].sum())),
            (6, "young_adult_18_39y","18～39岁",  c_18_39, float(p101[18:40].sum())),
            (7, "middle_adult_40_64y","40～64岁", c_40_64, float(p101[40:65].sum())),
            (8, "elderly_65plus",    "≥65岁",     c_65p,   float(p101[65:].sum())),
        ]
        for ord_i, gkey, glbl, gc, gp in g8_spec:
            rows_8.append({
                "year": yr,
                "order": ord_i,
                "age_key": gkey,
                "age_label_cn": glbl,
                "cases": gc,
                "share_pct": gc / tot_c * 100.0,
                "wpp_pop": gp,
                "rate_per_100k": gc / gp * 1e5,
            })
    merged_8 = pd.DataFrame(rows_8)

    n25 = merged_19_all[merged_19_all["year"] == 2025]
    nndrs_2025_cases = int(n25["cases"].sum())
    nndrs_2025_deaths = int(n25["deaths"].sum())
    assert nndrs_2025_cases == 33364 and nndrs_2025_deaths == 0

    audit_age = {
        "years_merged_26group": [2004, 2024],
        "n_years_26group": 21,
        "years_complete_19group": [2004, 2025],
        "n_years_19group": 22,
        "n_cells_crosswalk_verified_2004_2024": int(sum(x["n_groups_checked"] for x in crosswalk_diffs)),
        "total_abs_case_discrepancy_vs_nndrs_2004_2024": int(sum(x["abs_case_diff_vs_nndrs"] for x in crosswalk_diffs)),
        "total_abs_death_discrepancy_vs_nndrs_2004_2024": int(sum(x["abs_death_diff_vs_nndrs"] for x in crosswalk_diffs)),
        "nndrs_2025_finalized_annual": {"cases": nndrs_2025_cases, "deaths": nndrs_2025_deaths},
        "cohort_aging_checks_sample": cohort_checks[:6],
        "annual_crosswalk_audit": crosswalk_diffs,
    }
    return merged_26_all, merged_19_all, merged_5, merged_8, audit_age


def build_monthly_and_reconciliation(
    wpp_map: Dict[int, np.ndarray],
    merged_19_all: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    pub = pd.read_csv(CH2_PUBLIC_MONTHLY)
    pub = pub[(pub["year"] >= 2010) & (pub["year"] <= 2025)].sort_values(["year", "month"]).reset_index(drop=True)
    assert len(pub) == 192, f"Expected 192 public monthly observations (2010-2025), got {len(pub)}"
    assert pub["cases"].notna().all()

    ndm_raw = pd.read_csv(NNDRS_MONTHLY, encoding="utf-8-sig")
    ndm_nat = ndm_raw[ndm_raw["地区"] == "全国"].copy()
    ndm_nat = ndm_nat.rename(
        columns={
            "年份": "year",
            "月份": "month",
            "报告病例数（例）": "cases_nndrs_monthly",
            "报告死亡数（例）": "deaths_nndrs_monthly",
        }
    )
    ndm_nat["year"] = ndm_nat["year"].astype(int)
    ndm_nat["month"] = ndm_nat["month"].astype(int)
    ndm_nat["cases_nndrs_monthly"] = pd.to_numeric(ndm_nat["cases_nndrs_monthly"], errors="coerce")
    ndm_nat["deaths_nndrs_monthly"] = pd.to_numeric(ndm_nat["deaths_nndrs_monthly"], errors="coerce")
    ndm_2004_2024 = ndm_nat[(ndm_nat["year"] >= 2004) & (ndm_nat["year"] <= 2024)].copy()
    ndm_1024 = (
        ndm_nat[(ndm_nat["year"] >= 2010) & (ndm_nat["year"] <= 2024)][
            ["year", "month", "cases_nndrs_monthly", "deaths_nndrs_monthly"]
        ]
        .sort_values(["year", "month"])
        .reset_index(drop=True)
    )
    assert len(ndm_1024) == 180, f"Expected 180 NNDRS monthly observations (2010-2024), got {len(ndm_1024)}"

    mo = pub[["year", "month", "cases", "src"]].rename(
        columns={"cases": "cases_public_monthly", "src": "public_monthly_source"}
    ).merge(ndm_1024, on=["year", "month"], how="left")
    mo["cases_public_monthly"] = mo["cases_public_monthly"].astype(int)
    mo["days_in_month"] = [calendar.monthrange(int(y), int(m))[1] for y, m in zip(mo["year"], mo["month"])]
    mo["cal_yr"] = mo["year"] + (mo["month"] - 0.5) / 12.0
    mo["wpp_pop_total"] = [float(wpp_map[int(y)].sum()) for y in mo["year"]]
    mo["rate_public_ann_per_100k"] = (
        mo["cases_public_monthly"] / mo["wpp_pop_total"] * (365.25 / mo["days_in_month"]) * 1e5
    )
    mo["rate_nndrs_ann_per_100k"] = (
        mo["cases_nndrs_monthly"] / mo["wpp_pop_total"] * (365.25 / mo["days_in_month"]) * 1e5
    )
    mo["primary_monthly_caliber"] = "Caliber_B_NHC_NDCPA_Public_Monthly_FinalReviewDate"
    mo["sensitivity_monthly_caliber"] = "NNDRS_Dayinet_Monthly_OnsetDate"

    # Full 2004–2025 reconciliation table
    n19_ann = merged_19_all.groupby("year")[["cases", "deaths"]].sum()
    pub_ann = mo.groupby("year")["cases_public_monthly"].sum()
    ndm_ann = ndm_2004_2024.groupby("year")["cases_nndrs_monthly"].sum()

    recon_rows = []
    for yr in range(2004, 2026):
        c_fin = int(n19_ann.loc[yr, "cases"])
        d_fin = int(n19_ann.loc[yr, "deaths"])
        p101 = wpp_map.get(yr, None)
        wpop = float(p101.sum()) if p101 is not None else np.nan
        wrate = round(c_fin / wpop * 1e5, 4) if pd.notna(wpop) else np.nan
        c_pub = int(pub_ann.loc[yr]) if yr in pub_ann.index else np.nan
        c_ndm = float(ndm_ann.loc[yr]) if yr in ndm_ann.index else np.nan
        diff_pub = round((c_pub - c_fin) / c_fin * 100.0, 2) if pd.notna(c_pub) else np.nan
        diff_ndm = round((c_ndm - c_fin) / c_fin * 100.0, 3) if pd.notna(c_ndm) else np.nan
        recon_rows.append({
            "year": yr,
            "wpp_pop_total": wpop,
            "caliber_a_finalized_annual_cases": c_fin,
            "caliber_a_finalized_annual_deaths": d_fin,
            "caliber_a_rate_wpp_per_100k": wrate,
            "caliber_b_public_monthly_sum_cases": c_pub,
            "caliber_b_vs_a_diff_pct": diff_pub,
            "nndrs_onset_monthly_sum_cases": c_ndm,
            "nndrs_monthly_vs_a_diff_pct": diff_ndm,
            "age_granularity_available": "26_groups_single_0_9" if yr <= 2024 else "19_groups_nndrs",
        })
    recon_df = pd.DataFrame(recon_rows)

    sub180 = mo[mo["year"] <= 2024]
    corr_log_180 = float(
        np.corrcoef(
            np.log(np.maximum(sub180["cases_public_monthly"].to_numpy(float), 1.0)),
            np.log(np.maximum(sub180["cases_nndrs_monthly"].to_numpy(float), 1.0)),
        )[0, 1]
    )
    audit_mo = {
        "public_monthly_span": "2010-01 to 2025-12",
        "n_months_public": int(len(mo)),
        "nndrs_monthly_span": "2010-01 to 2024-12",
        "n_months_nndrs": int(len(sub180)),
        "log_corr_public_vs_nndrs_180mo": round(corr_log_180, 5),
        "sum_2024_public_monthly": int(pub_ann.loc[2024]),
        "sum_2024_finalized_annual": int(n19_ann.loc[2024, "cases"]),
        "sum_2025_public_monthly": int(pub_ann.loc[2025]),
        "sum_2025_finalized_annual": int(n19_ann.loc[2025, "cases"]),
    }
    return mo, recon_df, audit_mo


def main() -> None:
    wpp_map = load_wpp_single_age_map()
    merged_26, merged_19, merged_5, merged_8, audit_age = build_age_year_datasets(wpp_map)
    mo_df, recon_df, audit_mo = build_monthly_and_reconciliation(wpp_map, merged_19)

    # 1. Write canonical shared outputs
    f_26 = SHARED_DIR / "china_pertussis_age_year_2004_2024_26groups.csv"
    f_19 = SHARED_DIR / "china_pertussis_age_year_2004_2025_19groups.csv"
    f_5 = SHARED_DIR / "china_pertussis_age_year_2010_2024_5bands.csv"
    f_8 = SHARED_DIR / "china_pertussis_age_year_2010_2024_8groups.csv"
    f_mo = SHARED_DIR / "china_pertussis_monthly_2010_2025_unified.csv"
    f_rec = SHARED_DIR / "china_pertussis_surveillance_reconciliation_2004_2025.csv"
    f_aud = SHARED_DIR / "audit_summary.json"

    merged_26.to_csv(f_26, index=False)
    merged_19.to_csv(f_19, index=False)
    merged_5.to_csv(f_5, index=False)
    merged_8.to_csv(f_8, index=False)
    mo_df.to_csv(f_mo, index=False)
    recon_df.to_csv(f_rec, index=False)

    full_audit = {"age_year_audit": audit_age, "monthly_audit": audit_mo}
    with f_aud.open("w", encoding="utf-8") as fh:
        json.dump(full_audit, fh, ensure_ascii=False, indent=2)

    # Write concise README in shared folder
    readme = SHARED_DIR / "README.md"
    readme.write_text(
        "# 中国百日咳全国监测统一融合数据源（跨章共用）\n\n"
        "本目录保存由 `src/core/build_china_surveillance_unified.py` 统一生成的全国百日咳监测标准数据源，供各分析模块直接读取，避免不同模块重复拼装或混用统计口径。\n\n"
        "## 文件清单\n\n"
        "- `china_pertussis_age_year_2004_2024_26groups.csv`：2004—2024年26个精细互斥年龄组（0～9岁单岁组 + 10～85+岁5岁组；含2004年2例不详）订正年报，系公共卫生科学数据中心（PHSDC）26行报表与大疫情网（NNDRS）19组年报逐单元格交叉锚定合并而成（全部21年×20组=420个单元格病例差与死亡差均为0），2010—2024年统一配用UN WPP 2024单岁人口分母。\n"
        "- `china_pertussis_age_year_2004_2025_19groups.csv`：2004—2025年22个完整年度的大疫情网19个互斥年龄组订正年报（含2025年33364例、死亡0例的完整19组年龄结构）。\n"
        "- `china_pertussis_age_year_2010_2024_5bands.csv` / `china_pertussis_age_year_2010_2024_8groups.csv`：2010—2024年标准化5年龄段与全生命周期8年龄组年度发病率表（统一UN WPP 2024分母）。\n"
        "- `china_pertussis_monthly_2010_2025_unified.csv`：2010年1月—2025年12月（192个月）国家卫健委/国家疾控局公开月报（终审日期口径，与第2章主序列完全一致）并列大疫情网2010—2024年（180个月）发病日期月报敏感性序列（对数相关 r = 0.9948）。\n"
        "- `china_pertussis_surveillance_reconciliation_2004_2025.csv` & `audit_summary.json`：2004—2025年三套口径年度对账审计表。\n",
        encoding="utf-8",
    )

    # 2. Refresh Chapter 4 backward-compatible 2010–2024 slices (do NOT copy unregistered CSVs into data/tables/)
    m26_1024 = merged_26[(merged_26["year"] >= 2010) & (~merged_26["is_unknown_age"])].copy()
    rec_1025 = recon_df[recon_df["year"] >= 2010].copy()
    ch4_exports = [
        (m26_1024, "ch4_china_age_year_2010_2024_merged.csv"),
        (merged_5, "ch4_china_age_year_2010_2024_5bands.csv"),
        (merged_8, "ch4_china_age_year_2010_2024_8groups.csv"),
        (mo_df, "ch4_china_monthly_2010_2025_unified.csv"),
        (rec_1025, "ch4_china_surveillance_reconciliation_audit.csv"),
    ]
    for df_out, fname in ch4_exports:
        df_out.to_csv(CH4_MC_DIR / fname, index=False)
    with (CH4_MC_DIR / "ch4_china_surveillance_merge_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(full_audit, fh, ensure_ascii=False, indent=2)

    print("PASS Canonical Shared China Surveillance Unification complete!")
    print(
        f"  2004-2024 26-group merged rows: {len(merged_26)} | "
        f"Crosswalk verified: {audit_age['n_cells_crosswalk_verified_2004_2024']} cells | "
        f"Case diff = {audit_age['total_abs_case_discrepancy_vs_nndrs_2004_2024']} | "
        f"Death diff = {audit_age['total_abs_death_discrepancy_vs_nndrs_2004_2024']}"
    )
    print(f"  2004-2025 19-group complete rows: {len(merged_19)} (2025 = {audit_age['nndrs_2025_finalized_annual']})")
    print(
        f"  2010-2025 unified monthly rows: {len(mo_df)} | "
        f"180-mo log-corr (public vs NNDRS) = {audit_mo['log_corr_public_vs_nndrs_180mo']}"
    )
    print(f"  Saved to: {SHARED_DIR}")


if __name__ == "__main__":
    main()
