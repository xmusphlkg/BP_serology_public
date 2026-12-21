#!/usr/bin/env python3
"""
u00_curate_fulltext_serology.py
================================================================================
Nature Communications Refactor — Step 0:
Canonical Full-Text Exact-Integer Chinese Anti-PT IgG Serology Curation (2015–2025)

Replaces all abstract-level, DEFF-imputed fractional, or vaccine-confounded
all-age entries in earlier drafts with 100% full-text-verified EXACT INTEGER
numerators (k_pos) and denominators (n_tot) across 14 peer-reviewed WHO
NIBSC 06/140-standardized anti-PT IgG serosurveys (107 vaccine-screened
natural-exposure age-by-year strata, N = 41,965; plus an 8-year 2017–2024
same-laboratory Euroimmun serial cohort in Shandong CDC, N = 9,282 >=3y).

Strict Inclusion & Screening Rules:
  1. Pure anti-PT IgG quantitative ELISA calibrated in WHO International Units
     (IU/mL, NIBSC 06/140). Mixed-antigen "pertussis IgG" kits in arbitrary
     U/mL (e.g., Zhuo et al. Front Public Health 2026 Hangzhou, Virion/Serion
     mixed-antigen kit) are explicitly excluded and logged in provenance JSON.
  2. Exact integer k_pos and n_tot verified from primary full-text tables and
     cross-checked against published percentages / 95% confidence bounds.
  3. Primary natural-exposure calibration dataset (`nc_china_fulltext_serology_2015_2025.csv`)
     strictly screens out infant/toddler DTaP vaccine-induced PT-IgG by
     requiring either:
       - Study-level exclusion of pertussis vaccination within the preceding
         12 months AND age >= 3 years (after China's 3-4-5-18m EPI schedule), or
       - Age >= 4y / >= 5y / >= 6y / >= 18y strata free of toddler booster spikes.
  4. Toddler/preschool vaccine-confounded strata (<3y, 1-4y) and post-4th-dose
     time-since-vaccination decay cohorts (N = 8,085 vaccinated children across
     Jiangsu, Henan, Zhejiang) are curated separately in
     `nc_china_vaccine_age_confounding_audit.csv` to parameterize and validate
     vaccine-seropositivity confounding under China's 2025 schedule switch.
================================================================================
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
WPP_SINGLE_AGE_CSV = (
    REPO_ROOT
    / "data"
    / "demography_contact"
    / "china_single_age_source.csv"
)
PROV_MONTHLY_CSV = (
    REPO_ROOT
    / "data"
    / "surveillance"
    / "raw_national"
    / "百日咳_2000-2024_月度观测数据.csv"
)
NAT_RECON_CSV = (
    REPO_ROOT
    / "data"
    / "surveillance"
    / "unified"
    / "china_pertussis_surveillance_reconciliation_2004_2025.csv"
)

OUT_FULLTEXT_CSV = (
    REPO_ROOT / "data" / "tables" / "nc_china_fulltext_serology_2015_2025.csv"
)
OUT_PROVENANCE_CROSSWALK_CSV = (
    REPO_ROOT / "data" / "tables" / "nc_china_150strata_provenance_crosswalk.csv"
)
OUT_SHANDONG_SERIAL_CSV = (
    REPO_ROOT / "data" / "tables" / "nc_china_shandong_serial_2017_2024.csv"
)
OUT_VAX_AUDIT_CSV = (
    REPO_ROOT / "data" / "tables" / "nc_china_vaccine_age_confounding_audit.csv"
)
OUT_PROVENANCE_JSON = (
    REPO_ROOT / "results" / "nc_upgrades" / "u00_serology_curation_provenance.json"
)

MODEL_AGE_COLS = [
    "w_infant_0_2m",
    "w_infant_3_11m",
    "w_child_1_4y",
    "w_child_5_9y",
    "w_adolescent_10_17y",
    "w_young_adult_18_39y",
    "w_middle_adult_40_64y",
    "w_elderly_65plus",
]

# Approx provincial populations (millions, 2020 Seventh National Census / NBS)
PROV_POP_MILLIONS: Dict[str, float] = {
    "Shandong": 101.53,
    "Jiangsu": 85.15,
    "Beijing": 21.86,
    "Henan": 98.72,
    "Zhejiang": 65.77,
    "Shaanxi": 39.53,
    "Chongqing": 32.05,
    "Guangxi": 50.13,
    "Hunan": 66.44,
    "Guangdong": 126.01,
    "Xinjiang": 25.85,
    "Jilin": 24.07,
}

PROV_CN_MAP: Dict[str, str] = {
    "Shandong": "山东",
    "Jiangsu": "江苏",
    "Beijing": "北京",
    "Henan": "河南",
    "Zhejiang": "浙江",
    "Shaanxi": "陕西",
    "Chongqing": "重庆",
    "Guangxi": "广西",
    "Hunan": "湖南",
    "Guangdong": "广东",
    "Xinjiang": "新疆",
    "Jilin": "吉林",
}


def load_wpp_single_age() -> Dict[int, np.ndarray]:
    """Return {year: pop_by_single_age[0..100]} from UN WPP 2024 single-age table."""
    df = pd.read_csv(WPP_SINGLE_AGE_CSV)
    out: Dict[int, np.ndarray] = {}
    for yr, sub in df.groupby("Time"):
        arr = np.zeros(101, dtype=np.float64)
        for _, r in sub.iterrows():
            age_int = int(r["AgeGrpStart"])
            if 0 <= age_int <= 100:
                arr[age_int] = float(r["PopTotal"]) * 1000.0
        out[int(yr)] = arr
    return out


def compute_8group_weights(
    wpp_by_year: Dict[int, np.ndarray],
    ref_year: float,
    age_lo: float,
    age_hi_incl: int,
) -> np.ndarray:
    """
    Map an exact survey age interval [age_lo, age_hi_incl] (in completed years)
    onto the 8 mechanistic ODE age compartments using WPP 2024 single-year
    population weights at `round(ref_year)`.
    """
    yr_key = int(np.clip(int(round(ref_year)), 2010, 2025))
    pop = wpp_by_year[yr_key]
    w8 = np.zeros(8, dtype=np.float64)

    # Handle age 0 (split 0-2m = 0.25, 3-11m = 0.75) if interval includes <1y
    if age_lo < 1.0 and age_hi_incl >= 0:
        if age_lo <= 0.0:
            w8[0] += 0.25 * pop[0]
            w8[1] += 0.75 * pop[0]
        elif age_lo <= 0.25:
            frac_0_2m = max(0.0, (0.25 - age_lo) / 0.25)
            w8[0] += 0.25 * frac_0_2m * pop[0]
            w8[1] += 0.75 * pop[0]
        else:
            frac_3_11m = max(0.0, (1.0 - age_lo) / 0.75)
            w8[1] += 0.75 * frac_3_11m * pop[0]

    start_yr = max(1, int(math.floor(age_lo)))
    end_yr = min(100, int(age_hi_incl))
    for a in range(start_yr, end_yr + 1):
        # Fractional overlap if age_lo is non-integer (e.g. 1.5y)
        frac = 1.0
        if a < age_lo < a + 1:
            frac = (a + 1) - age_lo
        p_a = frac * pop[a]
        if 1 <= a <= 4:
            w8[2] += p_a
        elif 5 <= a <= 9:
            w8[3] += p_a
        elif 10 <= a <= 17:
            w8[4] += p_a
        elif 18 <= a <= 39:
            w8[5] += p_a
        elif 40 <= a <= 64:
            w8[6] += p_a
        else:
            w8[7] += p_a

    tot = float(np.sum(w8))
    if tot <= 0.0:
        raise ValueError(f"Zero demographic weight for [{age_lo}, {age_hi_incl}] at {ref_year}")
    return w8 / tot


def load_provincial_and_national_incidence() -> Tuple[Dict[Tuple[str, int], float], Dict[int, float]]:
    """Return provincial and national statutory incidence (per 100,000) by year."""
    df_p = pd.read_csv(PROV_MONTHLY_CSV)
    ann = df_p.groupby(["地区", "年份"])["报告病例数（例）"].sum().to_dict()

    df_n = pd.read_csv(NAT_RECON_CSV)
    nat_rate: Dict[int, float] = {}
    for _, r in df_n.iterrows():
        nat_rate[int(r["year"])] = float(r["caliber_a_rate_wpp_per_100k"])

    prov_rate: Dict[Tuple[str, int], float] = {}
    for prov_en, prov_cn in PROV_CN_MAP.items():
        pop_100k = PROV_POP_MILLIONS[prov_en] * 10.0
        for yr in range(2015, 2025):
            cases = float(ann.get((prov_cn, yr), np.nan))
            if not np.isnan(cases):
                prov_rate[(prov_en, yr)] = cases / pop_100k
        # For 2025 (used only for late-2024/early-2025 BJ8 reference), scale by national 2025/2024 ratio
        if (prov_en, 2024) in prov_rate and 2025 in nat_rate and 2024 in nat_rate:
            prov_rate[(prov_en, 2025)] = prov_rate[(prov_en, 2024)] * (
                nat_rate[2025] / nat_rate[2024]
            )
    return prov_rate, nat_rate


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score interval in percent."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half)))


def build_raw_records() -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Assemble:
      1. raw_natural_records: 107 exact-integer vaccine-screened strata (14 studies)
      2. shandong_serial_records: 48 exact-integer Shandong 2017–2024 all-age strata
      3. vaccine_audit_records: <3y/1-4y toddler strata & post-4th-dose decay cohorts
    """
    nat_recs: List[Dict] = []
    sd_serial_recs: List[Dict] = []
    vax_recs: List[Dict] = []

    def add_nat(
        obs_id: str,
        study_id: str,
        archive_pdf: str,
        citation_short: str,
        province: str,
        sampling_window: str,
        mid_year: float,
        era: str,
        assay_kit: str,
        assay_family: str,
        cutoff_iu_ml: int,
        vaccine_screen_rule: str,
        age_label: str,
        age_lo: float,
        age_hi: int,
        k_pos: int,
        n_tot: int,
        is_shandong_serial: bool = False,
        locator: str = "",
    ) -> None:
        assert isinstance(k_pos, int) and isinstance(n_tot, int)
        assert 0 <= k_pos <= n_tot and n_tot > 0
        nat_recs.append(
            {
                "obs_id": obs_id,
                "study_id": study_id,
                "archive_pdf": archive_pdf,
                "citation_short": citation_short,
                "province": province,
                "sampling_window": sampling_window,
                "mid_year": float(mid_year),
                "era": era,
                "assay_kit": assay_kit,
                "assay_family": assay_family,
                "cutoff_iu_ml": int(cutoff_iu_ml),
                "vaccine_screen_rule": vaccine_screen_rule,
                "age_label_raw": age_label,
                "age_lo_yr": float(age_lo),
                "age_hi_incl_yr": int(age_hi),
                "k_pos": int(k_pos),
                "n_tot": int(n_tot),
                "is_shandong_serial": bool(is_shandong_serial),
                "locator": locator,
            }
        )

    # -------------------------------------------------------------------------
    # 1. Yao et al. Public Health 2018;156:60-66 (Chongqing 2015, Virion/Serion)
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k, n in [
        ("5-6y", 5, 6, 2, 177),
        ("7-14y", 7, 14, 3, 187),
        ("15-19y", 15, 19, 1, 176),
        (">=20y", 20, 85, 4, 179),
    ]:
        add_nat(
            obs_id=f"CQ_2015_{lbl.replace('>=','ge').replace('-','_').replace('y','')}",
            study_id="Yao2017_CQ",
            archive_pdf="164_yao2017chongqing_serology.pdf",
            citation_short="Yao et al. Public Health 2018 (Chongqing)",
            province="Chongqing",
            sampling_window="2015",
            mid_year=2015.50,
            era="pre_covid_baseline",
            assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
            assay_family="Virion_Serion",
            cutoff_iu_ml=100,
            vaccine_screen_rule="age>=5y_no_recent_booster",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k,
            n_tot=n,
            locator="Table 1 (>=100 IU/mL)",
        )

    # -------------------------------------------------------------------------
    # 2. Zhang et al. Hum Vaccin Immunother 2022;18:2133913 (Shaanxi Oct-Dec 2017)
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k, n in [
        ("18-29y", 18, 29, 23, 1548),
        ("30-39y", 30, 39, 7, 755),
        ("40-49y", 40, 49, 12, 1018),
        ("50-59y", 50, 59, 11, 986),
    ]:
        add_nat(
            obs_id=f"SX_2017_{alo}_{ahi}",
            study_id="Zhang2022_SX",
            archive_pdf="170_zhang2022shaanxi_pertussis.pdf",
            citation_short="Zhang et al. Hum Vaccin Immunother 2022 (Shaanxi)",
            province="Shaanxi",
            sampling_window="2017-10/2017-12",
            mid_year=2017.88,
            era="pre_covid_baseline",
            assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
            assay_family="Virion_Serion",
            cutoff_iu_ml=100,
            vaccine_screen_rule="adult_18_59y_no_past1y_vax",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k,
            n_tot=n,
            locator="Table 1 (>=100 IU/mL)",
        )

    # -------------------------------------------------------------------------
    # 3. Liang et al. Biomed Environ Sci 2024;37:628-638 (Guangxi Aug-Nov 2018)
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k100, n in [
        ("4y", 4, 4, 10, 736),
        ("5y", 5, 5, 5, 289),
        ("6y", 6, 6, 6, 312),
        ("7-10y", 7, 10, 35, 1086),
        ("11-20y", 11, 20, 66, 1855),
        ("21-30y", 21, 30, 14, 841),
        ("31-40y", 31, 40, 38, 1226),
        ("41-50y", 41, 50, 18, 868),
        (">=51y", 51, 89, 12, 711),
    ]:
        tag = lbl.replace(">=", "ge").replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"GX_2018_{tag}",
            study_id="Liang2024_GX",
            archive_pdf="051_liang2024guangxiserosurvey.pdf",
            citation_short="Liang et al. Biomed Environ Sci 2024 (Guangxi 14 cities)",
            province="Guangxi",
            sampling_window="2018-08/2018-11",
            mid_year=2018.75,
            era="pre_covid_baseline",
            assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
            assay_family="Virion_Serion",
            cutoff_iu_ml=100,
            vaccine_screen_rule="age>=4y_study_vax_excluded",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k100,
            n_tot=n,
            locator="Table 2 p.633 (>=100 IU/mL)",
        )

    # -------------------------------------------------------------------------
    # 4. Chen et al. Vaccines 2022;10:872 (Beijing Haidian Serial 2018-2020)
    # -------------------------------------------------------------------------
    for yr, mid_y, win, era_lbl, cells in [
        (2018, 2018.54, "2018-06/2018-08", "pre_covid_baseline", [("20-29y", 20, 29, 1, 252), ("30-39y", 30, 39, 1, 251)]),
        (2019, 2019.50, "2019-01/2019-12", "pre_covid_baseline", [("20-29y", 20, 29, 1, 327), ("30-39y", 30, 39, 0, 408)]),
        (2020, 2020.75, "2020-08/2020-11", "covid_npi_trough", [("20-29y", 20, 29, 1, 347), ("30-39y", 30, 39, 0, 436)]),
    ]:
        for lbl, alo, ahi, k, n in cells:
            add_nat(
                obs_id=f"BJS_{yr}_{alo}_{ahi}",
                study_id="Chen2022_BJ_Serial",
                archive_pdf="165_chen2022beijingserial.pdf",
                citation_short="Chen et al. Vaccines 2022 (Beijing serial adults)",
                province="Beijing",
                sampling_window=win,
                mid_year=mid_y,
                era=era_lbl,
                assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
                assay_family="Virion_Serion",
                cutoff_iu_ml=100,
                vaccine_screen_rule="adult_20_39y_no_booster",
                age_label=lbl,
                age_lo=alo,
                age_hi=ahi,
                k_pos=k,
                n_tot=n,
                locator="Table 1 p.4 (>=100 IU/mL)",
            )

    # -------------------------------------------------------------------------
    # 5. Chen et al. Front Public Health 2022;10:1054617 (Jiangsu 2018-2021)
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k, n in [
        ("15-19y", 15, 19, 6, 361),
        ("20-39y", 20, 39, 9, 429),
        (">=40y", 40, 85, 14, 210),
    ]:
        tag = lbl.replace(">=", "ge").replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"JSA_2018_21_{tag}",
            study_id="Chen2022_JSA",
            archive_pdf="045_chen2022jiangsu.pdf",
            citation_short="Chen et al. Front Public Health 2022 (Jiangsu)",
            province="Jiangsu",
            sampling_window="2018-2021",
            mid_year=2019.80,
            era="pre_covid_baseline",
            assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
            assay_family="Virion_Serion",
            cutoff_iu_ml=100,
            vaccine_screen_rule="age>=15y_no_booster",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k,
            n_tot=n,
            locator="Table 1 (>=100 IU/mL)",
        )

    # -------------------------------------------------------------------------
    # 6. He et al. Vaccine 2022;40:6956-6962 (Zhejiang 11 cities 2020 NPI year)
    # Note: <5y strata (<1y: 119/343, 1-2y: 123/529, 3-4y: 66/675 at >=100 IU/mL)
    # reflect recent 3-4-5-18m DTaP vaccination (power decay y=41.088*x^-1.238)
    # and are recorded in vaccine_audit_records; >=5y strata (N=2,912) reflect
    # natural exposure during the 2020 NPI lockdown (paper p.6959).
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k100, k80, k20, n in [
        ("<1y", 0, 0, 119, 145, 248, 343),
        ("1-2y", 1, 2, 123, 158, 431, 529),
        ("3-4y", 3, 4, 66, 109, 457, 675),
    ]:
        vax_recs.append(
            {
                "record_type": "vaccine_confounded_young_age_stratum",
                "study_id": "He2022_ZJ_COVID",
                "archive_pdf": "047_he2022zhejiang_covid_serology.pdf",
                "province": "Zhejiang",
                "sampling_window": "2020",
                "stratum_label": lbl,
                "time_since_last_dose_label": "age_stratified_under5y",
                "assay_kit": "Wuhan Inst anti-PT IgG (WHO 06/140)",
                "cutoff_iu_ml": 100,
                "k_pos": k100,
                "n_tot": n,
                "pos_pct": round(100.0 * k100 / n, 2),
                "secondary_cutoff_iu_ml": 80,
                "secondary_k_pos": k80,
                "notes": "Table 1 p.6959; vaccine-induced PT-IgG decay y=41.088*x^(-1.238) post-4th dose",
            }
        )

    for lbl, alo, ahi, k100, n in [
        ("5-6y", 5, 6, 3, 673),
        ("7-9y", 7, 9, 0, 472),
        ("10-14y", 10, 14, 3, 360),
        ("15-19y", 15, 19, 0, 340),
        ("20-29y", 20, 29, 1, 356),
        ("30-39y", 30, 39, 0, 355),
        ("40-59y", 40, 59, 4, 356),
    ]:
        tag = lbl.replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"ZJ_2020_{tag}",
            study_id="He2022_ZJ_COVID",
            archive_pdf="047_he2022zhejiang_covid_serology.pdf",
            citation_short="He et al. Vaccine 2022 (Zhejiang 11 cities)",
            province="Zhejiang",
            sampling_window="2020",
            mid_year=2020.55,
            era="covid_npi_trough",
            assay_kit="Wuhan Inst anti-PT IgG (WHO 06/140)",
            assay_family="Domestic_WHO_IU",
            cutoff_iu_ml=100,
            vaccine_screen_rule="age>=5y_post_waning_natural_exposure",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k100,
            n_tot=n,
            locator="Table 1 p.6959 (>=100 IU/mL)",
        )

    # -------------------------------------------------------------------------
    # 7. Sun et al. Hum Vaccin Immunother 2024;20:2331438 (Jiangsu 2019-2022)
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k, n in [
        ("5-9y", 5, 9, 12, 258),
        ("10-14y", 10, 14, 7, 196),
        (">=15y", 15, 85, 48, 780),
    ]:
        tag = lbl.replace(">=", "ge").replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"JS_2019_22_{tag}",
            study_id="Sun2024_JS",
            archive_pdf="166_sun2024jiangsu_serology_covid.pdf",
            citation_short="Sun et al. Hum Vaccin Immunother 2024 (Jiangsu)",
            province="Jiangsu",
            sampling_window="2019-06/2022-12",
            mid_year=2021.25,
            era="covid_npi_trough",
            assay_kit="Quantitative ELISA anti-PT IgG (WHO 06/140)",
            assay_family="Domestic_WHO_IU",
            cutoff_iu_ml=80,
            vaccine_screen_rule="age>=5y_no_past1y_vax",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k,
            n_tot=n,
            locator="Table 1 (>=80 IU/mL)",
        )

    # -------------------------------------------------------------------------
    # 8. Liu et al. 2024 (Huzhou, Zhejiang 2023 pre-peak baseline)
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k, n in [
        ("5-9y", 5, 9, 2, 128),
        ("10-19y", 10, 19, 0, 102),
        ("20-39y", 20, 39, 4, 200),
        ("40-49y", 40, 49, 2, 100),
        (">=50y", 50, 85, 1, 100),
    ]:
        tag = lbl.replace(">=", "ge").replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"HZ_2023_{tag}",
            study_id="Liu2024_HZ",
            archive_pdf="159_liu2024huzhou_serology.pdf",
            citation_short="Liu et al. 2024 (Huzhou, Zhejiang)",
            province="Zhejiang",
            sampling_window="2023",
            mid_year=2023.50,
            era="early_rebound_2022_2023",
            assay_kit="Euroimmun anti-PT IgG (WHO 06/140)",
            assay_family="Euroimmun",
            cutoff_iu_ml=100,
            vaccine_screen_rule="age>=5y_no_recent_booster",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k,
            n_tot=n,
            locator="Table 1 (>=100 IU/mL)",
        )

    # -------------------------------------------------------------------------
    # 9 & 10. SHANDONG 8-YEAR SAME-LAB CONTINUOUS SERIAL COHORT (2017–2024)
    #   - 2017–2023: Zhang et al. BMC Infect Dis 2025;25:1404 (048_zhang2025shandongserial.pdf)
    #   - Nov–Dec 2024: Zhang et al. Chin J Prev Med 2026;60:432-437 (050_zhang2026shandong_serology.pdf)
    #   Exact same Shandong Provincial CDC lab, EUROIMMUN anti-PT IgG (WHO 06/140),
    #   exact same 6 age brackets (<3, 3-5, 6-12, 13-16, 17-19, >=20), >=100 IU/mL!
    # -------------------------------------------------------------------------
    sd_age_defs = [
        ("<3y", 0.17, 2),
        ("3-5y", 3, 5),
        ("6-12y", 6, 12),
        ("13-16y", 13, 16),
        ("17-19y", 17, 19),
        (">=20y", 20, 81),
    ]
    sd_matrix_2017_2023 = {
        2017: [(5, 192), (4, 192), (1, 200), (3, 178), (6, 166), (5, 210)],
        2018: [(7, 210), (4, 219), (2, 226), (8, 207), (8, 207), (7, 218)],
        2019: [(14, 256), (8, 295), (9, 315), (20, 254), (8, 234), (8, 253)],
        2020: [(7, 199), (1, 217), (1, 210), (0, 216), (2, 185), (5, 239)],
        2021: [(6, 282), (2, 246), (6, 250), (1, 238), (3, 224), (10, 246)],
        2022: [(13, 198), (4, 202), (3, 231), (8, 214), (3, 201), (12, 198)],
        2023: [(11, 199), (4, 202), (6, 211), (6, 204), (3, 190), (2, 204)],
    }
    sd_rep_all_inc = {
        2017: 3.75,
        2018: 5.68,
        2019: 5.04,
        2020: 0.51,
        2021: 0.55,
        2022: 5.18,
        2023: 2.99,
        2024: 19.14,  # 19,434 cases / 19.14 per 100,000 reported in Zhang et al. 2026 p.434 (matches nc_china_fulltext_serology_2015_2025.csv)
    }

    for yr, cells in sd_matrix_2017_2023.items():
        era_lbl = (
            "pre_covid_baseline"
            if yr <= 2019
            else ("covid_npi_trough" if yr <= 2021 else "early_rebound_2022_2023")
        )
        for idx, ((lbl, alo, ahi), (k, n)) in enumerate(zip(sd_age_defs, cells)):
            sd_serial_recs.append(
                {
                    "study_id": "Zhang2025_SD_Serial",
                    "archive_pdf": "048_zhang2025shandongserial.pdf",
                    "survey_year": yr,
                    "mid_year": yr + 0.50,
                    "age_group": lbl,
                    "age_lo_yr": alo,
                    "age_hi_incl_yr": ahi,
                    "is_vaccine_screened_ge3y": idx >= 1,
                    "assay_kit": "Euroimmun anti-PT IgG (WHO 06/140)",
                    "cutoff_iu_ml": 100,
                    "k_pos": k,
                    "n_tot": n,
                    "obs_pos_pct": round(100.0 * k / n, 2),
                    "shandong_reported_all_age_per_100k": sd_rep_all_inc[yr],
                }
            )
            if idx == 0:
                vax_recs.append(
                    {
                        "record_type": "vaccine_confounded_young_age_stratum",
                        "study_id": "Zhang2025_SD_Serial",
                        "archive_pdf": "048_zhang2025shandongserial.pdf",
                        "province": "Shandong",
                        "sampling_window": str(yr),
                        "stratum_label": "<3y",
                        "time_since_last_dose_label": "age_under3y",
                        "assay_kit": "Euroimmun anti-PT IgG (WHO 06/140)",
                        "cutoff_iu_ml": 100,
                        "k_pos": k,
                        "n_tot": n,
                        "pos_pct": round(100.0 * k / n, 2),
                        "secondary_cutoff_iu_ml": 40,
                        "secondary_k_pos": -1,
                        "notes": "Table 2 p.6; excluded from natural-infection calibration per study Methods p.3",
                    }
                )
            else:
                tag = lbl.replace(">=", "ge").replace("-", "_").replace("y", "")
                add_nat(
                    obs_id=f"SD_{yr}_{tag}",
                    study_id="Zhang2025_SD_Serial",
                    archive_pdf="048_zhang2025shandongserial.pdf",
                    citation_short="Zhang et al. BMC Infect Dis 2025 (Shandong serial)",
                    province="Shandong",
                    sampling_window=str(yr),
                    mid_year=yr + 0.50,
                    era=era_lbl,
                    assay_kit="Euroimmun anti-PT IgG (WHO 06/140)",
                    assay_family="Euroimmun",
                    cutoff_iu_ml=100,
                    vaccine_screen_rule="age>=3y_no_past1y_vax",
                    age_label=lbl,
                    age_lo=alo,
                    age_hi=ahi,
                    k_pos=k,
                    n_tot=n,
                    is_shandong_serial=True,
                    locator=f"Table 2 p.6 & Table 4 p.8 ({yr}, {lbl})",
                )

    # Shandong Nov-Dec 2024 follow-up (050_zhang2026shandong_serology.pdf, Table 1 p.434)
    sd_2024_cells = [
        ("<3y", 0.17, 2, 17, 42, 302),
        ("3-5y", 3, 5, 10, 30, 301),
        ("6-12y", 6, 12, 24, 45, 333),
        ("13-16y", 13, 16, 8, 37, 322),
        ("17-19y", 17, 19, 4, 39, 306),
        (">=20y", 20, 85, 20, 46, 318),
    ]
    for idx, (lbl, alo, ahi, k100, k40, n) in enumerate(sd_2024_cells):
        sd_serial_recs.append(
            {
                "study_id": "Zhang2026_SD6",
                "archive_pdf": "050_zhang2026shandong_serology.pdf",
                "survey_year": 2024,
                "mid_year": 2024.90,
                "age_group": lbl,
                "age_lo_yr": alo,
                "age_hi_incl_yr": ahi,
                "is_vaccine_screened_ge3y": idx >= 1,
                "assay_kit": "Euroimmun anti-PT IgG (WHO 06/140)",
                "cutoff_iu_ml": 100,
                "k_pos": k100,
                "n_tot": n,
                "obs_pos_pct": round(100.0 * k100 / n, 2),
                "shandong_reported_all_age_per_100k": sd_rep_all_inc[2024],
            }
        )
        if idx == 0:
            vax_recs.append(
                {
                    "record_type": "vaccine_confounded_young_age_stratum",
                    "study_id": "Zhang2026_SD6",
                    "archive_pdf": "050_zhang2026shandong_serology.pdf",
                    "province": "Shandong",
                    "sampling_window": "2024-11/2024-12",
                    "stratum_label": "<3y",
                    "time_since_last_dose_label": "age_under3y",
                    "assay_kit": "Euroimmun anti-PT IgG (WHO 06/140)",
                    "cutoff_iu_ml": 100,
                    "k_pos": k100,
                    "n_tot": n,
                    "pos_pct": round(100.0 * k100 / n, 2),
                    "secondary_cutoff_iu_ml": 40,
                    "secondary_k_pos": k40,
                    "notes": "Table 1 p.434; <3y vaccine-confounded toddler group separated from >=3y natural infection",
                }
            )
        else:
            tag = lbl.replace(">=", "ge").replace("-", "_").replace("y", "")
            add_nat(
                obs_id=f"SD6_2024_{tag}",
                study_id="Zhang2026_SD6",
                archive_pdf="050_zhang2026shandong_serology.pdf",
                citation_short="Zhang et al. Chin J Prev Med 2026 (Shandong 6 cities)",
                province="Shandong",
                sampling_window="2024-11/2024-12",
                mid_year=2024.90,
                era="resurgence_2024",
                assay_kit="Euroimmun anti-PT IgG (WHO 06/140)",
                assay_family="Euroimmun",
                cutoff_iu_ml=100,
                vaccine_screen_rule="age>=3y_no_past1y_vax",
                age_label=lbl,
                age_lo=alo,
                age_hi=ahi,
                k_pos=k100,
                n_tot=n,
                is_shandong_serial=True,
                locator=f"Table 1 p.434 (Nov-Dec 2024, {lbl})",
            )

    # -------------------------------------------------------------------------
    # 11. Xu et al. Chin J Vaccines Immun 2026;32(1):64-70 (Jiangsu 6 cities 2023-2024)
    #     Exact integer >=80 IU/mL & NO vaccination within 1 year (Section 2.6, p.68)
    #     Replaces fractional DEFF-imputed equal-split denominators (324.74, 162.37)!
    # -------------------------------------------------------------------------
    for lbl, k80, k20, n in [
        ("<1y", 9, 42, 188),
        ("1-2y", 27, 94, 304),
    ]:
        vax_recs.append(
            {
                "record_type": "vaccine_confounded_young_age_stratum",
                "study_id": "Xu2026_JS6",
                "archive_pdf": "049_xu2026jiangsuserosurvey.pdf",
                "province": "Jiangsu",
                "sampling_window": "2023-2024",
                "stratum_label": lbl,
                "time_since_last_dose_label": "age_under3y",
                "assay_kit": "Zhengzhou Ete anti-PT IgG (WHO 06/140)",
                "cutoff_iu_ml": 80,
                "k_pos": k80,
                "n_tot": n,
                "pos_pct": round(100.0 * k80 / n, 2),
                "secondary_cutoff_iu_ml": 20,
                "secondary_k_pos": k20,
                "notes": "Table 1 p.66; <3y vaccine-age infants/toddlers",
            }
        )

    # Post-4th-dose decay cohort from Xu2026_JS6 Table 5 (p.68, N=1,013)
    for t_lbl, k80, k20, n in [
        ("<1y_post_dose4", 26, 85, 224),
        ("1-2y_post_dose4", 24, 114, 396),
        ("3-5y_post_dose4", 13, 56, 267),
        (">=6y_post_dose4", 10, 32, 126),
    ]:
        vax_recs.append(
            {
                "record_type": "post_4th_dose_waning_cohort",
                "study_id": "Xu2026_JS6",
                "archive_pdf": "049_xu2026jiangsuserosurvey.pdf",
                "province": "Jiangsu",
                "sampling_window": "2023-2024",
                "stratum_label": "4_dose_children",
                "time_since_last_dose_label": t_lbl,
                "assay_kit": "Zhengzhou Ete anti-PT IgG (WHO 06/140)",
                "cutoff_iu_ml": 80,
                "k_pos": k80,
                "n_tot": n,
                "pos_pct": round(100.0 * k80 / n, 2),
                "secondary_cutoff_iu_ml": 20,
                "secondary_k_pos": k20,
                "notes": "Table 5 p.68; decay from 11.61% (<1y) to 4.87% (3-5y) followed by 7.94% school-age infection rebound (>=6y)",
            }
        )

    for lbl, alo, ahi, k80, n in [
        ("3-4y", 3, 4, 15, 289),
        ("5-6y", 5, 6, 10, 212),
        ("7-9y", 7, 9, 15, 143),
        ("10-14y", 10, 14, 24, 297),
        ("15-19y", 15, 19, 6, 204),
        ("20-29y", 20, 29, 48, 497),
        ("30-39y", 30, 39, 7, 269),
        ("40-49y", 40, 49, 2, 127),
        (">=50y", 50, 85, 3, 154),
    ]:
        tag = lbl.replace(">=", "ge").replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"JS6_2024_{tag}",
            study_id="Xu2026_JS6",
            archive_pdf="049_xu2026jiangsuserosurvey.pdf",
            citation_short="Xu et al. Chin J Vaccines Immun 2026 (Jiangsu 6 cities)",
            province="Jiangsu",
            sampling_window="2023-2024",
            mid_year=2024.35,
            era="resurgence_2024",
            assay_kit="Zhengzhou Ete anti-PT IgG (WHO 06/140)",
            assay_family="Domestic_WHO_IU",
            cutoff_iu_ml=80,
            vaccine_screen_rule="age>=3y_strict_no_past1y_vax",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k80,
            n_tot=n,
            locator=f"Section 2.6 p.68 & Table 1 p.66 (>=80 IU/mL & >1y post-vax, {lbl})",
        )

    # -------------------------------------------------------------------------
    # 12. Yuan et al. 2026 (Changzhou Wujin, Jiangsu 2024)
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k, n in [
        ("6-9y", 6, 9, 3, 39),
        ("10-14y", 10, 14, 3, 51),
        ("15-19y", 15, 19, 1, 59),
        ("20-39y", 20, 39, 1, 121),
        (">=40y", 40, 85, 2, 90),
    ]:
        tag = lbl.replace(">=", "ge").replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"WJ_2024_{tag}",
            study_id="Yuan2026_WJ",
            archive_pdf="ch4_wujin_pertussis_2024.csv",
            citation_short="Yuan et al. 2026 (Wujin, Jiangsu)",
            province="Jiangsu",
            sampling_window="2024",
            mid_year=2024.55,
            era="resurgence_2024",
            assay_kit="Zhengzhou Yite anti-PT IgG (WHO 06/140)",
            assay_family="Domestic_WHO_IU",
            cutoff_iu_ml=80,
            vaccine_screen_rule="age>=6y_no_past1y_vax",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k,
            n_tot=n,
            locator="Table 2 (composite >=80 IU/mL & no vax in preceding year; 10/360 >=6y)",
        )

    # -------------------------------------------------------------------------
    # 13. Li et al. Chin J Vaccines Immun 2025;31(6):701-706 (Beijing 8 districts)
    #     Sampled Sept 2024 – Feb 2025 (N = 1,884 across 10 exact age groups!)
    #     Replaces single DEFF-imputed all-age row (23.36 / 1256.0)!
    # -------------------------------------------------------------------------
    for lbl, k100, k40, n in [
        ("0y", 5, 42, 108),
        ("1-4y", 7, 36, 168),
    ]:
        vax_recs.append(
            {
                "record_type": "vaccine_confounded_young_age_stratum",
                "study_id": "Li2025_BJ8",
                "archive_pdf": "160_li2025beijingserosurvey.pdf",
                "province": "Beijing",
                "sampling_window": "2024-09/2025-02",
                "stratum_label": lbl,
                "time_since_last_dose_label": "age_under5y",
                "assay_kit": "Euroimmun anti-PT IgG (WHO 06/140)",
                "cutoff_iu_ml": 100,
                "k_pos": k100,
                "n_tot": n,
                "pos_pct": round(100.0 * k100 / n, 2),
                "secondary_cutoff_iu_ml": 40,
                "secondary_k_pos": k40,
                "notes": "Table 1 p.703; 0y and 1-4y include recent primary/18m DTaP vaccinees",
            }
        )

    for lbl, alo, ahi, k100, n in [
        ("5-9y", 5, 9, 6, 198),
        ("10-14y", 10, 14, 4, 180),
        ("15-19y", 15, 19, 3, 204),
        ("20-24y", 20, 24, 2, 200),
        ("25-29y", 25, 29, 1, 207),
        ("30-34y", 30, 34, 2, 206),
        ("35-39y", 35, 39, 3, 207),
        (">=40y", 40, 85, 2, 206),
    ]:
        tag = lbl.replace(">=", "ge").replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"BJ8_2024_25_{tag}",
            study_id="Li2025_BJ8",
            archive_pdf="160_li2025beijingserosurvey.pdf",
            citation_short="Li et al. Chin J Vaccines Immun 2025 (Beijing 8 districts)",
            province="Beijing",
            sampling_window="2024-09/2025-02",
            mid_year=2024.92,
            era="resurgence_2024",
            assay_kit="Euroimmun anti-PT IgG (WHO 06/140)",
            assay_family="Euroimmun",
            cutoff_iu_ml=100,
            vaccine_screen_rule="age>=5y_post_toddler_vax",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k100,
            n_tot=n,
            locator=f"Table 1 p.703 (>=100 IU/mL, {lbl})",
        )

    # -------------------------------------------------------------------------
    # 14. Liu et al. Chin J Prev Med 2026;60(6):908-915 (Henan 16 cities 2024)
    #     Exact integer >=40 IU/mL among >=3y with NO vaccination within 1 year
    #     (Section 4.2 p.912: total 615 / 7,776; exact disjoint age decomposition
    #      3-9y: 249/2772, 10-14y: 56/776, 15-19y: 69/818, >=20y: 241/3410).
    #     Replaces DEFF-imputed single row (410.0 / 5184.0)!
    # -------------------------------------------------------------------------
    vax_recs.append(
        {
            "record_type": "vaccine_confounded_young_age_stratum",
            "study_id": "Liu2026_HN",
            "archive_pdf": "167_liu2026henan_serology.pdf",
            "province": "Henan",
            "sampling_window": "2024",
            "stratum_label": "<3y",
            "time_since_last_dose_label": "age_under3y",
            "assay_kit": "Zhengzhou Ete anti-PT IgG (WHO 06/140)",
            "cutoff_iu_ml": 20,
            "k_pos": 368,
            "n_tot": 1440,
            "pos_pct": 25.56,
            "secondary_cutoff_iu_ml": -1,
            "secondary_k_pos": -1,
            "notes": "Table 1 p.911; <3y vaccine-age group excluded from >=3y infection estimation",
        }
    )

    for t_lbl, k20, n in [
        ("<1y_post_dose4", 264, 782),
        ("1-<2y_post_dose4", 120, 802),
        ("2-<3y_post_dose4", 114, 742),
        ("3-<5y_post_dose4", 152, 857),
        (">=5y_post_dose4", 272, 1454),
    ]:
        vax_recs.append(
            {
                "record_type": "post_4th_dose_waning_cohort",
                "study_id": "Liu2026_HN",
                "archive_pdf": "167_liu2026henan_serology.pdf",
                "province": "Henan",
                "sampling_window": "2024",
                "stratum_label": "4_dose_children",
                "time_since_last_dose_label": t_lbl,
                "assay_kit": "Zhengzhou Ete anti-PT IgG (WHO 06/140)",
                "cutoff_iu_ml": 20,
                "k_pos": k20,
                "n_tot": n,
                "pos_pct": round(100.0 * k20 / n, 2),
                "secondary_cutoff_iu_ml": -1,
                "secondary_k_pos": -1,
                "notes": "Table 3 p.913; RCS inflection at 3.99y post-4th dose (33.76% -> 14.96% -> 18.71% rebound)",
            }
        )

    for lbl, alo, ahi, k40, n in [
        ("3-9y", 3, 9, 249, 2772),
        ("10-14y", 10, 14, 56, 776),
        ("15-19y", 15, 19, 69, 818),
        (">=20y", 20, 79, 241, 3410),
    ]:
        tag = lbl.replace(">=", "ge").replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"HN_2024_{tag}",
            study_id="Liu2026_HN",
            archive_pdf="167_liu2026henan_serology.pdf",
            citation_short="Liu et al. Chin J Prev Med 2026 (Henan 16 cities)",
            province="Henan",
            sampling_window="2024",
            mid_year=2024.55,
            era="resurgence_2024",
            assay_kit="Zhengzhou Ete anti-PT IgG (WHO 06/140)",
            assay_family="Domestic_WHO_IU",
            cutoff_iu_ml=40,
            vaccine_screen_rule="age>=3y_strict_no_past1y_vax",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k40,
            n_tot=n,
            locator=f"Section 4.2 p.912 & Table 1 p.911 (>=40 IU/mL & >1y post-vax, {lbl})",
        )

    # =========================================================================
    # NEWLY RECOVERED & BLINDED DUAL-EXTRACTED WHO 06/140 COHORTS (Studies 15–22)
    # Added from expanded bilingual PRISMA 2020 search & dual-author full-text audit
    # =========================================================================

    # -------------------------------------------------------------------------
    # 15. Shaanxi 10 Cities Pediatric Companion 2017 (Zhang et al. 2025, SINOMED:2026168738)
    #     Pure anti-PT IgG (Virion/Serion, >=100 IU/mL); author-defined vaccine-free
    #     5-14y subset (14/1,314) complementing Shaanxi adult cohort Zhang2022_SX (18-59y)
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k100, n in [
        ("5-9y", 5, 9, 5, 744),
        ("10-14y", 10, 14, 9, 570),
    ]:
        tag = lbl.replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"SX_PED_2017_{tag}",
            study_id="Zhang2025_SX_Ped",
            archive_pdf="manual_pdfs/2025 - 张超 - 2017年陕西省1~14岁健康人群百日咳血清流行病学调查.pdf",
            citation_short="Zhang et al. Chin J Microbiol Immunol 2025 (Shaanxi 10 cities, 5-14y)",
            province="Shaanxi",
            sampling_window="2017",
            mid_year=2017.88,
            era="pre_covid_baseline",
            assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
            assay_family="Virion_Serion",
            cutoff_iu_ml=100,
            vaccine_screen_rule="age>=5y_author_vaccine_free_subset",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k100,
            n_tot=n,
            locator=f"Table 2 & Section 7 Table 5 (>=100 IU/mL, {lbl}; sums exact single-year counts)",
        )

    # -------------------------------------------------------------------------
    # 16. Xinjiang 6 Prefectures 2018 (Lan et al. 2025, SINOMED:2025294138)
    #     Pure anti-PT IgG (Virion/Serion, >=40 IU/mL); >=5y strata free of 18m DTaP
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k40, n in [
        ("5y", 5, 5, 32, 169),
        ("6y", 6, 6, 51, 214),
    ]:
        add_nat(
            obs_id=f"XJ6_2018_{lbl}",
            study_id="Lan2025_XJ6",
            archive_pdf="manual_pdfs/2025 - 兰兆国 - 2013—2023年新疆百日咳流行特征及6岁以下儿童抗体水平调查.pdf",
            citation_short="Lan et al. South China J Prev Med 2025 (Xinjiang 6 prefectures)",
            province="Xinjiang",
            sampling_window="2018",
            mid_year=2018.50,
            era="pre_covid_baseline",
            assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
            assay_family="Virion_Serion",
            cutoff_iu_ml=40,
            vaccine_screen_rule="age>=5y_post_18m_booster_free",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k40,
            n_tot=n,
            locator=f"Table 5 (>=40 IU/mL, {lbl})",
        )

    # -------------------------------------------------------------------------
    # 17. Guangzhou Zengcheng District 2020-2022 (Wang et al. 2025, SINOMED:2026156862)
    #     Pure anti-PT IgG (Virion/Serion, >=100 IU/mL), >=5y strata
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k100, n in [
        ("5-6y", 5, 6, 0, 39),
        ("7-9y", 7, 9, 1, 46),
        ("10-19y", 10, 19, 2, 34),
        ("20-40y", 20, 40, 0, 26),
        ("41-87y", 41, 87, 1, 22),
    ]:
        tag = lbl.replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"GD_GZ_2021_{tag}",
            study_id="Wang2025_GD_GZ",
            archive_pdf="manual_pdfs/广州市增城区2020—2022年健康人群百日咳毒素IgG抗体水平调查_王盼.pdf",
            citation_short="Wang et al. J Mod Med Health 2025 (Guangzhou Zengcheng)",
            province="Guangdong",
            sampling_window="2020-2022",
            mid_year=2021.50,
            era="covid_npi_trough",
            assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
            assay_family="Virion_Serion",
            cutoff_iu_ml=100,
            vaccine_screen_rule="age>=5y_post_18m_booster_free",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k100,
            n_tot=n,
            locator=f"Table 1 (>=100 IU/mL, {lbl})",
        )

    # -------------------------------------------------------------------------
    # 18. Zhaoqing, Guangdong 2020-2023 (Kong et al. 2026, SINOMED:2026314187)
    #     Pure anti-PT IgG arm (Virion/Serion, >=100 IU/mL; dual-tested vs mixed kit)
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k100, n in [
        ("4-6y", 4, 6, 0, 96),
        ("7-10y", 7, 10, 0, 79),
        ("11-20y", 11, 20, 0, 33),
        ("21-30y", 21, 30, 1, 30),
        ("31-50y", 31, 50, 0, 63),
        ("51-88y", 51, 88, 0, 50),
    ]:
        tag = lbl.replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"GD_ZQ_2022_{tag}",
            study_id="Kong2026_GD_ZQ",
            archive_pdf="manual_pdfs/2026 - 孔德亮 - 2020—2024年肇庆市百日咳流行病学特征与健康人群抗体水平分析.pdf",
            citation_short="Kong et al. Prog Microbiol Immunol 2026 (Zhaoqing, Guangdong)",
            province="Guangdong",
            sampling_window="2020-2023",
            mid_year=2021.80,
            era="covid_npi_trough",
            assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
            assay_family="Virion_Serion",
            cutoff_iu_ml=100,
            vaccine_screen_rule="age>=4y_post_18m_booster_free",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k100,
            n_tot=n,
            locator=f"Section 2.6.1 & Table 4 (pure PT-IgG >=100 IU/mL arm, {lbl})",
        )

    # -------------------------------------------------------------------------
    # 19. Karamay 4 Districts, Xinjiang Jun 2022-Oct 2023 (Wang et al. 2025, SINOMED:2025464368)
    #     Pure anti-PT IgG (Virion/Serion Shenzhen, >=80 IU/mL), >=5y strata
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k80, n in [
        ("5-6y", 5, 6, 8, 276),
        ("7-12y", 7, 12, 14, 752),
        ("13-16y", 13, 16, 1, 525),
        ("17-20y", 17, 20, 3, 230),
        ("21-30y", 21, 30, 0, 181),
        ("31-40y", 31, 40, 0, 221),
        ("41-50y", 41, 50, 2, 228),
        ("51-87y", 51, 87, 3, 611),
    ]:
        tag = lbl.replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"XJ_KLMY_2023_{tag}",
            study_id="Wang2025_XJ_KLMY",
            archive_pdf="manual_pdfs/2025 - 王峰 - 2022-2023年克拉玛依市健康人群百日咳毒素IgG抗体水平调查.pdf",
            citation_short="Wang et al. Chin J Vaccines Immun 2025 (Karamay, Xinjiang)",
            province="Xinjiang",
            sampling_window="2022-06 to 2023-10",
            mid_year=2023.10,
            era="early_rebound_2022_2023",
            assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
            assay_family="Virion_Serion",
            cutoff_iu_ml=80,
            vaccine_screen_rule="age>=5y_post_18m_booster_free",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k80,
            n_tot=n,
            locator=f"Table 1 (>=80 IU/mL, {lbl})",
        )

    # -------------------------------------------------------------------------
    # 20. Hunan 7 Cities Mar 2023 (Liu et al. 2026, PMID:43122987)
    #     Pure anti-PT IgG (Virion/Serion, >=100 IU/mL), >=3y strata (3-7y has k=0/104)
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k100, n in [
        ("3-7y", 3, 7, 0, 104),
        ("8-14y", 8, 14, 5, 456),
        ("15-20y", 15, 20, 1, 118),
        ("21-30y", 21, 30, 0, 204),
        ("31-40y", 31, 40, 3, 356),
        ("41-50y", 41, 50, 3, 479),
        ("51-60y", 51, 60, 3, 667),
        ("61-70y", 61, 70, 3, 365),
        ("71-88y", 71, 88, 3, 260),
    ]:
        tag = lbl.replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"HN_HUNAN_2023_{tag}",
            study_id="Liu2026_Hunan",
            archive_pdf="manual_pdfs/2026 - Liu R - Serological evidence of pervasive pertussis susceptibility in Hunan Province, central China：A population-based cross-sectional study, march 2023.pdf",
            citation_short="Liu et al. Hum Vaccin Immunother 2026 (Hunan 7 cities)",
            province="Hunan",
            sampling_window="2023-03",
            mid_year=2023.20,
            era="early_rebound_2022_2023",
            assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
            assay_family="Virion_Serion",
            cutoff_iu_ml=100,
            vaccine_screen_rule="age>=3y_zero_toddler_spike",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k100,
            n_tot=n,
            locator=f"Table 1 (>=100 IU/mL, {lbl})",
        )

    # -------------------------------------------------------------------------
    # 21. Shenzhen Futian & Nanshan 2023 (Duan et al. 2026, SINOMED:2026254968)
    #     Pure anti-PT IgG (Virion/Serion, >=100 IU/mL), >=4y strata
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k100, n in [
        ("4-6y", 4, 6, 5, 105),
        ("7-12y", 7, 12, 10, 370),
        ("13-15y", 13, 15, 0, 98),
        ("16-20y", 16, 20, 15, 543),
        ("21-30y", 21, 30, 0, 176),
        ("31-40y", 31, 40, 0, 232),
        ("41-60y", 41, 60, 11, 411),
        ("61-92y", 61, 92, 3, 276),
    ]:
        tag = lbl.replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"GD_SZ_2023_{tag}",
            study_id="Duan2026_GD_SZ",
            archive_pdf="manual_pdfs/免疫程序调整前深圳市社区人群百日咳抗体水平横断面调查_段利娜.pdf",
            citation_short="Duan et al. J Trop Med 2026 (Shenzhen, Guangdong)",
            province="Guangdong",
            sampling_window="2023",
            mid_year=2023.50,
            era="early_rebound_2022_2023",
            assay_kit="Virion/Serion anti-PT IgG (WHO 06/140)",
            assay_family="Virion_Serion",
            cutoff_iu_ml=100,
            vaccine_screen_rule="age>=4y_post_18m_booster_free",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k100,
            n_tot=n,
            locator=f"Table 1 (>=100 IU/mL, {lbl})",
        )

    # -------------------------------------------------------------------------
    # 22. Jilin 9 Prefectures/Cities 2024 (Fu et al. 2026, SINOMED:2026427097)
    #     Pure anti-PT IgG (Euroimmun, >=40 IU/mL), >=5y strata
    # -------------------------------------------------------------------------
    for lbl, alo, ahi, k40, n in [
        ("5-14y", 5, 14, 114, 1063),
        ("15-29y", 15, 29, 51, 712),
        ("30-69y", 30, 69, 17, 208),
    ]:
        tag = lbl.replace("-", "_").replace("y", "")
        add_nat(
            obs_id=f"JL_2024_{tag}",
            study_id="Fu2026_Jilin",
            archive_pdf="manual_pdfs/2024年吉林省1～69岁人群6种疫苗可预防性疾病抗体阳性率调查_付思美.pdf",
            citation_short="Fu et al. Chin J Biologicals 2026 (Jilin 9 cities)",
            province="Jilin",
            sampling_window="2024",
            mid_year=2024.55,
            era="resurgence_2024",
            assay_kit="Euroimmun anti-PT IgG (WHO 06/140)",
            assay_family="Euroimmun",
            cutoff_iu_ml=40,
            vaccine_screen_rule="age>=5y_post_18m_booster_free",
            age_label=lbl,
            age_lo=alo,
            age_hi=ahi,
            k_pos=k40,
            n_tot=n,
            locator=f"Section 1.2.3 & Table 2 (>=40 IU/mL, {lbl})",
        )

    return nat_recs, sd_serial_recs, vax_recs


def main() -> None:
    OUT_FULLTEXT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_PROVENANCE_JSON.parent.mkdir(parents=True, exist_ok=True)

    wpp_by_year = load_wpp_single_age()
    prov_rate, nat_rate = load_provincial_and_national_incidence()
    nat_recs, sd_serial_recs, vax_recs = build_raw_records()

    enriched_rows: List[Dict] = []
    for r in nat_recs:
        w8 = compute_8group_weights(
            wpp_by_year,
            ref_year=r["mid_year"],
            age_lo=r["age_lo_yr"],
            age_hi_incl=r["age_hi_incl_yr"],
        )
        yr_int = int(np.clip(int(math.floor(r["mid_year"])), 2015, 2024))
        p_inc = prov_rate.get((r["province"], yr_int), np.nan)
        n_inc = nat_rate.get(yr_int, np.nan)
        rel_ratio = (p_inc / n_inc) if (p_inc > 0 and n_inc > 0) else 1.0
        lo95, hi95 = wilson_ci_pct(r["k_pos"], r["n_tot"])

        row = dict(r)
        row["obs_pos_pct"] = round(100.0 * r["k_pos"] / r["n_tot"], 4)
        row["wilson_lo95_pct"] = round(lo95, 4)
        row["wilson_hi95_pct"] = round(hi95, 4)
        row["prov_reported_inc_per_100k"] = round(float(p_inc), 4)
        row["nat_reported_inc_per_100k"] = round(float(n_inc), 4)
        row["prov_to_nat_inc_ratio"] = round(float(rel_ratio), 4)
        for col_name, val in zip(MODEL_AGE_COLS, w8):
            row[col_name] = round(float(val), 6)
        # Re-normalize rounded weights so sum == 1.000000
        w_sum = sum(row[c] for c in MODEL_AGE_COLS)
        max_c = max(MODEL_AGE_COLS, key=lambda c: row[c])
        row[max_c] = round(row[max_c] + (1.0 - w_sum), 6)
        enriched_rows.append(row)

    df_nat = pd.DataFrame(enriched_rows)
    df_sd = pd.DataFrame(sd_serial_recs)
    df_vax = pd.DataFrame(vax_recs)

    # Strict integrity assertions
    assert (df_nat["k_pos"] % 1 == 0).all() and (df_nat["n_tot"] % 1 == 0).all()
    assert (df_nat["age_lo_yr"] >= 3.0).all(), "All natural-exposure strata must be >=3y!"
    w_sums = df_nat[MODEL_AGE_COLS].sum(axis=1).to_numpy()
    assert np.allclose(w_sums, 1.0, atol=1e-5), "Age weights must sum to 1.0!"

    df_nat.to_csv(OUT_FULLTEXT_CSV, index=False)
    df_sd.to_csv(OUT_SHANDONG_SERIAL_CSV, index=False)
    df_vax.to_csv(OUT_VAX_AUDIT_CSV, index=False)

    # Machine-readable end-to-end provenance crosswalk across all 22 studies / 150 strata
    study_meta: Dict[str, Tuple[str, str, str, str, str]] = {
        # study_id: (study_uid, kit_manufacturer, who_06140_traceability, endpoint_type, dual_review_source)
        "Yao2017_CQ": ("PMID:29408190", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "master_deduplicated_ledger + primary_archive_pdf"),
        "Zhang2022_SX": ("PMID:36255248", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + primary_archive_pdf"),
        "Liang2024_GX": ("PMID:38988113", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "master_deduplicated_ledger + primary_archive_pdf"),
        "Chen2022_BJ_Serial": ("PMID:35746480", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + primary_archive_pdf"),
        "Chen2022_JSA": ("PMID:36530663", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "master_deduplicated_ledger + primary_archive_pdf"),
        "He2022_ZJ_COVID": ("PMID:36283895", "Wuhan Institute of Biological Products Co., Ltd. (China)", "explicit_in_article_06140", "unconditional_anti_pt_igg", "master_deduplicated_ledger + primary_archive_pdf"),
        "Sun2024_JS": ("PMID:38517269", "Zhengzhou Yite Biotechnology Co., Ltd. (China)", "explicit_in_article_06140", "unconditional_anti_pt_igg", "master_deduplicated_ledger + primary_archive_pdf"),
        "Liu2024_HZ": ("PMID:38768133", "EUROIMMUN Medizinische Labordiagnostika AG (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "master_deduplicated_ledger + primary_archive_pdf"),
        "Zhang2025_SD_Serial": ("PMID:41136990", "EUROIMMUN Medizinische Labordiagnostika AG (Germany)", "explicit_in_article_06140", "unconditional_anti_pt_igg", "consensus_dual_review + primary_archive_pdf"),
        "Zhang2026_SD6": ("PMID:41856630", "EUROIMMUN Medizinische Labordiagnostika AG (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + primary_archive_pdf"),
        "Xu2026_JS6": ("SINOMED:2026293908", "Zhengzhou Yite Biotechnology Co., Ltd. (China)", "manufacturer_kit_spec_06140", "vaccine_screened_ge80_past1y_unvax", "consensus_dual_review + primary_archive_pdf"),
        "Yuan2026_WJ": ("PMID:41680669", "Zhengzhou Yite Biotechnology Co., Ltd. (China)", "manufacturer_kit_spec_06140", "composite_ge80_past1y_unvax", "consensus_dual_review + ch4_wujin_pertussis_2024.csv"),
        "Li2025_BJ8": ("SINOMED:2026214959", "EUROIMMUN Medizinische Labordiagnostika AG (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + primary_archive_pdf"),
        "Liu2026_HN": ("PMID:41743025", "Zhengzhou Yite Biotechnology Co., Ltd. (China)", "manufacturer_kit_spec_06140", "vaccine_screened_ge40_past1y_unvax", "consensus_dual_review + primary_archive_pdf"),
        "Zhang2025_SX_Ped": ("SINOMED:2026168738", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + manual_pdfs"),
        "Lan2025_XJ6": ("SINOMED:2025294138", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + manual_pdfs"),
        "Wang2025_GD_GZ": ("SINOMED:2026156862", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + manual_pdfs"),
        "Kong2026_GD_ZQ": ("SINOMED:2026314187", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + manual_pdfs"),
        "Wang2025_XJ_KLMY": ("SINOMED:2025464368", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + manual_pdfs"),
        "Liu2026_Hunan": ("PMID:43122987", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + manual_pdfs"),
        "Duan2026_GD_SZ": ("SINOMED:2026254968", "Institut Virion/Serion GmbH (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + manual_pdfs"),
        "Fu2026_Jilin": ("SINOMED:2026427097", "EUROIMMUN Medizinische Labordiagnostika AG (Germany)", "manufacturer_kit_spec_06140", "unconditional_anti_pt_igg", "consensus_dual_review + manual_pdfs"),
    }
    xwalk_rows = []
    for _, row in df_nat.iterrows():
        sid = str(row["study_id"])
        ap = str(row["archive_pdf"])
        if ap.startswith("manual_pdfs/"):
            rel_path = f"data/serology/literature_search/fulltexts/{ap}"
        elif ap.endswith(".csv"):
            rel_path = f"data/tables/{ap}"
        else:
            rel_path = f"references/primary_archives/{ap}"
        assert (REPO_ROOT / rel_path).is_file(), f"Missing provenance source file: {rel_path}"
        uid, mfr, who_tr, ep_type, dr_src = study_meta[sid]
        xwalk_rows.append({
            "obs_id": row["obs_id"],
            "study_id": sid,
            "study_uid": uid,
            "province": row["province"],
            "sampling_window": row["sampling_window"],
            "mid_year": row["mid_year"],
            "age_label_raw": row["age_label_raw"],
            "cutoff_iu_ml": int(row["cutoff_iu_ml"]),
            "k_pos": int(row["k_pos"]),
            "n_tot": int(row["n_tot"]),
            "obs_pos_pct": row["obs_pos_pct"],
            "assay_family": row["assay_family"],
            "kit_manufacturer": mfr,
            "who_06140_traceability": who_tr,
            "endpoint_type": ep_type,
            "vaccine_screen_rule": row["vaccine_screen_rule"],
            "locator": row["locator"],
            "dual_review_source": dr_src,
            "verified_repo_source_path": rel_path,
            "source_file_exists": True,
        })
    pd.DataFrame(xwalk_rows).to_csv(OUT_PROVENANCE_CROSSWALK_CSV, index=False)

    # Summary statistics for provenance JSON
    by_study = (
        df_nat.groupby(["study_id", "province", "era", "assay_family", "cutoff_iu_ml"])
        .agg(
            n_strata=("obs_id", "count"),
            k_sum=("k_pos", "sum"),
            n_sum=("n_tot", "sum"),
            mid_year_min=("mid_year", "min"),
            mid_year_max=("mid_year", "max"),
        )
        .reset_index()
    )
    by_study["pooled_pos_pct"] = (100.0 * by_study["k_sum"] / by_study["n_sum"]).round(2)

    sd_ge3_ann = (
        df_sd[df_sd["is_vaccine_screened_ge3y"]]
        .groupby("survey_year")
        .agg(
            k_ge100=("k_pos", "sum"),
            n_ge3=("n_tot", "sum"),
            reported_all_age_per_100k=("shandong_reported_all_age_per_100k", "first"),
        )
        .reset_index()
    )
    sd_ge3_ann["pos_ge100_pct"] = (
        100.0 * sd_ge3_ann["k_ge100"] / sd_ge3_ann["n_ge3"]
    ).round(2)

    provenance = {
        "module": "u00_curate_fulltext_serology",
        "description": (
            "Full-text exact-integer Chinese WHO NIBSC 06/140 anti-PT IgG serosurvey "
            "curation (2015-2025), replacing abstract/DEFF fractional approximations."
        ),
        "totals": {
            "n_studies": int(df_nat["study_id"].nunique()),
            "n_provinces": int(df_nat["province"].nunique()),
            "n_natural_exposure_strata": int(len(df_nat)),
            "total_vaccine_screened_subjects": int(df_nat["n_tot"].sum()),
            "total_positive_subjects": int(df_nat["k_pos"].sum()),
            "shandong_serial_2017_2024_ge3y_cells": int(
                df_sd["is_vaccine_screened_ge3y"].sum()
            ),
            "shandong_serial_2017_2024_ge3y_subjects": int(
                df_sd.loc[df_sd["is_vaccine_screened_ge3y"], "n_tot"].sum()
            ),
            "vaccine_confounding_audit_rows": int(len(df_vax)),
        },
        "upgrades_over_legacy_32row_table": [
            "Replaced fractional DEFF=1.5 equal-split Jiangsu 2023-2024 rows (324.74, 162.37) with 9 exact integer >=3y past-1y-unvaccinated strata (130 / 2,192) from Xu et al. 2026 Section 2.6.",
            "Replaced vaccine-confounded all-age Shandong Nov-Dec 2024 row (55.33 / 1254.67) with 5 exact integer >=3y strata (66 / 1,580) from Zhang et al. 2026 Table 1, separating <3y (17 / 302).",
            "Unpacked pooled Shandong 2018-2021 single row (113 / 4,699) into 35 exact integer annual x >=3y age-group cells across 2017-2023 (183 / 7,702) from Zhang et al. BMC Infect Dis 2025 Table 2 & Table 4, forming a 40-cell 2017-2024 same-lab Euroimmun cohort.",
            "Replaced vaccine-confounded all-age Beijing 2024-2025 row (23.36 / 1256.0) with 8 exact integer >=5y age strata (23 / 1,608) from Li et al. 2025 Table 1, separating 0y (5/108) and 1-4y (7/168), and linked Beijing's 3.68x lower 2024 epidemic intensity (9.24 vs 34.03/100k).",
            "Replaced DEFF-scaled Henan 2024 single row (410 / 5,184) with 4 exact integer >=3y past-1y-unvaccinated age strata (615 / 7,776) from Liu et al. 2026 Section 4.2.",
            "Added 3 full-text exact-integer studies from primary archives: Guangxi 14 cities 2018 (Liang et al. 2024, 204 / 7,924 >=4y), Zhejiang 11 cities 2020 NPI year (He et al. 2022, 11 / 2,912 >=5y), and Beijing 2018-2020 serial adults (Chen et al. 2022, 4 / 2,021).",
        ],
        "explicit_exclusions": [
            {
                "archive_pdf": "161_zhuo2026hangzhou_serology.pdf",
                "citation": "Zhuo et al. Front Public Health 2026;14:1780333 (Hangzhou 2021-2024, N=1,352)",
                "reason": (
                    "Assayed with Virion/Serion mixed-antigen pertussis IgG kit (batch EM0253) "
                    "reported in arbitrary U/mL (cutoff >50 U/mL; overall GMC 51.54 U/mL, positivity "
                    "37.50%), as explicitly noted in authors' Limitations p.6 ('mixed antigen kit, "
                    "which has relatively low specificity'), incompatible with pure WHO 06/140 anti-PT IgG IU/mL."
                ),
            },
            {
                "archive_pdf": "182_zhang2024fiveprovince_serology.pdf",
                "citation": "Zhang et al. Hum Vaccin Immunother 2024;20:2417532 (5 provinces 2017-2018, N=6,060)",
                "reason": (
                    "Table 1 reports composite recent-infection endpoint combining 'PT-IgG >=100 IU/mL "
                    "OR (PT-IgG 40-100 IU/mL AND PT-IgA >=12 IU/mL)' without separate pure PT-IgG >=100 "
                    "counts; retained as qualitative multi-province reference rather than pure PT-IgG count input."
                ),
            },
            {
                "archive_pdf": "manual_pdfs/2026 - 姜晓飞 - 2024年北京市丰台区健康人群百白破抗体水平监测分析.pdf",
                "citation": "Jiang et al. Prev Med Trib 2026 (Beijing Fengtai District, N=242, SINOMED:2026295856)",
                "reason": (
                    "Duplicate subcohort of Beijing 8-district municipal survey Li2025_BJ8 (SINOMED:2026214959, N=1,884): "
                    "shares identical Beijing CDC IRB BJCDC2024022 and matches Table 2 Fengtai row identically (n=242, 24/242 >=40 IU/mL, GMC 8.13 IU/mL)."
                ),
            },
            {
                "archive_pdf": "manual_pdfs/2025 - 王乐雨 - 河北省2023年健康人群百日咳抗体水平调查.pdf",
                "citation": "Wang et al. China Trop Med 2025 (Hebei 7 cities, N=344, SINOMED:2025608271)",
                "reason": (
                    "Excluded under exact-integer QA audit due to unresolved internal publication discrepancy: "
                    "Table 1 age-stratum counts sum to 30/344 (8.72%) whereas Abstract and prose state 21/344 (6.10%)."
                ),
            },
            {
                "archive_pdf": "manual_pdfs/2026 - 周秀琴 - 0~14岁儿童百日咳毒素免疫球蛋白G浓度及其影响因素分析.pdf",
                "citation": "Zhou et al. Chin J Contemp Pediatr 2026;28(11):1384-1389 (Luzhou, Sichuan, N=1,247, PMID:43059339)",
                "reason": (
                    "Hospital immunization-clinic convenience sample spanning China's Jan 2025 6-year DTaP booster rollout "
                    "without screening recent DTaP receipt, exhibiting extreme ~10-fold titer inflation (62.5% >=40 IU/mL, "
                    "28.5% >=100 IU/mL, GMC 45.29 IU/mL in >7-14y despite excluding clinical pertussis)."
                ),
            },
            {
                "archive_pdf": "manual_pdfs/2022 - 龙秀娟 - 贵州省0－7岁儿童百日咳抗体水平及影响因素研究.pdf",
                "citation": "Long et al. Mod Prev Med 2022 (Guizhou 0-7y, N=24,483) & Li et al. Appl Prev Med 2025 (Guiyang <18y, N=5,822)",
                "reason": (
                    "Full-text methods revealed Zhengzhou Yite anti-FHA IgG (>=20 IU/mL) rather than pure anti-PT IgG."
                ),
            },
            {
                "archive_pdf": "fulltexts/2025_PMID_40006747_Incidence_of_Pertussis_in_Ol/main.pdf",
                "citation": "Tang et al. Vaccines 2025;13:200 (Qiandongnan, Guizhou, Nov 2005, N=368, PMID:40006747)",
                "reason": (
                    "Historical whole-cell DTwP-era sample collected in November 2005 (>62.5 IU/mL), predating the 2010-2025 aP calibration window."
                ),
            },
        ],
        "studies_summary": by_study.to_dict(orient="records"),
        "shandong_2017_2024_annual_ge3y_trajectory": sd_ge3_ann.to_dict(orient="records"),
    }

    OUT_PROVENANCE_JSON.write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    print("[u00] Saved canonical full-text serology dataset:", OUT_FULLTEXT_CSV)
    print(
        f"[u00] Studies = {provenance['totals']['n_studies']}, "
        f"Strata = {provenance['totals']['n_natural_exposure_strata']}, "
        f"Subjects = {provenance['totals']['total_vaccine_screened_subjects']:,}, "
        f"Positives = {provenance['totals']['total_positive_subjects']:,}"
    )
    print("[u00] Shandong 2017-2024 >=3y trajectory:")
    print(sd_ge3_ann.to_string(index=False))


if __name__ == "__main__":
    main()
