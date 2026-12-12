#!/usr/bin/env python3
"""Build reproducible, assertion-checked source CSVs for Chapter 4 Plan-B serology upgrade.

Outputs (all in results/):
  1. ch4_sero_susceptibility_age_cn_source.csv
     - Four Chinese cross-sectional lifespan surveys reporting anti-PT IgG <5 IU/mL:
       Zhejiang 11-city 2020 (TAB-0122, n=4,459, exact counts + Wilson 95% CI),
       Huzhou 2023.09-10 (TAB-0092, n=1,015, exact counts + Wilson 95% CI),
       Jiangsu 6-city 2023-2024 (TAB-0445, n=2,698 total, abstract age percentages),
       Beijing 8-district 2024.09-2025.02 (TAB-0445, n=1,884 total, abstract age percentages).
  2. ch4_sero_jiangsu_visibility_gap_cn_source.csv
     - Jiangsu 2019-2022 (TAB-0082, n=1,394): age-specific anti-PT IgG >=80 IU/mL
       (per 100k equivalent + Wilson 95% CI) vs contemporaneous reported incidence (/100k)
       and published excess-incidence ratio.
  3. ch4_sero_europe18_threshold_cn_source.csv
     - Europe 18 countries aged 40-59y (TAB-0444, Berbers et al. 2021, n=10,302):
       same-sample >=100 vs >=50 IU/mL proportions and percentage-point jumps.
  4. ch4_serology_synthesis_cn.csv
     - Structured reader-facing synthesis table (Table 4-4) spanning global/China reviews,
       lifespan susceptibility & waning, serial contrasts, 2023-2025 resurgence surveys,
       surveillance visibility gradient, and assay/threshold boundaries.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / ".bp_serology_root").is_file())
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)


def wilson_pct(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    assert 0 <= k <= n and n > 0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(p * 100.0, 4), round(max(0.0, center - half) * 100.0, 4), round(min(1.0, center + half) * 100.0, 4)


def read_csv(rel: str) -> list[dict[str, str]]:
    with (ROOT / rel).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


# ---------------------------------------------------------------------------
# 1. Chinese lifespan susceptibility (<5 IU/mL) trajectories across 4 surveys
# ---------------------------------------------------------------------------
def build_susceptibility_age() -> None:
    rows: list[dict[str, object]] = []

    # A. Zhejiang 11 cities 2020 (TAB-0122)
    zj_mid = {
        "<1": 0.5, "1–2": 2.0, "3–4": 4.0, "5–6": 6.0, "7–9": 8.5,
        "10–14": 12.5, "15–19": 17.5, "20–29": 25.0, "30–39": 35.0, "40–59": 50.0,
    }
    zj = [r for r in read_csv("data/tables/ch4_zhejiang_serology_2020.csv") if r["age_group_raw"] != "Total"]
    assert len(zj) == 10
    assert sum(int(r["tested"]) for r in zj) == 4459
    for r in zj:
        ag = r["age_group_raw"]
        k, n = int(r["anti_pt_lt5_n"]), int(r["tested"])
        pct, lo, hi = wilson_pct(k, n)
        rows.append({
            "survey_id": "ZJ2020",
            "survey_label": "浙江11市（2020年，n=4 459，全文精确计数）",
            "period": "2020",
            "data_grade": "exact_counts",
            "age_group": ag,
            "age_mid": zj_mid[ag],
            "lt5_n": k,
            "tested": n,
            "lt5_pct": pct,
            "ci95_low": lo,
            "ci95_high": hi,
            "source_tab": "TAB-0122",
        })

    # B. Huzhou 2023.09-10 (TAB-0092)
    hz_mid = {
        "0-3M": 0.125, "4-23M": 1.15, "3-4Y": 4.0, "5-9Y": 7.5, "10-19Y": 15.0,
        "20-29Y": 25.0, "30-39Y": 35.0, "40-49Y": 45.0, "≥50Y": 55.0,
    }
    hz_label = {
        "0-3M": "0～3月龄", "4-23M": "4～23月龄", "3-4Y": "3～4岁", "5-9Y": "5～9岁",
        "10-19Y": "10～19岁", "20-29Y": "20～29岁", "30-39Y": "30～39岁",
        "40-49Y": "40～49岁", "≥50Y": "≥50岁",
    }
    hz = [r for r in read_csv("data/tables/ch4_huzhou_serology_2024.csv") if r["age_group"] != "Total"]
    assert len(hz) == 9
    assert sum(int(r["sample_n"]) for r in hz) == 1015
    for r in hz:
        ag = r["age_group"]
        k, n = int(r["anti_pt_lt5_n"]), int(r["sample_n"])
        pct, lo, hi = wilson_pct(k, n)
        rows.append({
            "survey_id": "HZ2023",
            "survey_label": "浙江湖州（2023年9—10月，n=1 015，全文精确计数）",
            "period": "2023.09-10",
            "data_grade": "exact_counts",
            "age_group": hz_label[ag],
            "age_mid": hz_mid[ag],
            "lt5_n": k,
            "tested": n,
            "lt5_pct": pct,
            "ci95_low": lo,
            "ci95_high": hi,
            "source_tab": "TAB-0092",
        })

    # C. Jiangsu 6 cities 2023-2024 (TAB-0445, sinomed:2026293908)
    js_mid = {
        "<1岁": 0.5, "1–2岁": 2.0, "3–4岁": 4.0, "5–6岁": 6.0, "7–9岁": 8.5,
        "10–14岁": 12.5, "15–19岁": 17.5, "20–29岁": 25.0, "30–39岁": 35.0, "≥40岁": 48.0,
    }
    denovo = read_csv("data/tables/ch1_denovo_china.csv")
    js = [r for r in denovo if r["record_id"] == "sinomed:2026293908" and r["threshold"] == "<5 IU/mL" and r["age_group"] != "全部"]
    assert len(js) == 10
    for r in js:
        ag = r["age_group"]
        rows.append({
            "survey_id": "JS2023_24",
            "survey_label": "江苏6市（2023—2024年，n=2 698，摘要分龄率）",
            "period": "2023-2024",
            "data_grade": "abstract_rate_only",
            "age_group": ag,
            "age_mid": js_mid[ag],
            "lt5_n": "",
            "tested": "",
            "lt5_pct": float(r["estimate"]),
            "ci95_low": "",
            "ci95_high": "",
            "source_tab": "TAB-0445",
        })

    # D. Beijing 8 districts 2024.09-2025.02 (TAB-0445, sinomed:2026214959)
    bj_mid = {
        "0岁": 0.5, "1–4岁": 3.0, "5–9岁": 7.5, "10–14岁": 12.5, "15–19岁": 17.5,
        "20–24岁": 22.5, "25–29岁": 27.5, "30–34岁": 32.5, "35–39岁": 37.5, "≥40岁": 48.0,
    }
    bj = [r for r in denovo if r["record_id"] == "sinomed:2026214959" and r["threshold"] == "<5 IU/mL" and r["age_group"] != "全部"]
    assert len(bj) == 10
    for r in bj:
        ag = r["age_group"]
        rows.append({
            "survey_id": "BJ2024_25",
            "survey_label": "北京8区（2024年9月—2025年2月，n=1 884，摘要分龄率）",
            "period": "2024.09-2025.02",
            "data_grade": "abstract_rate_only",
            "age_group": ag,
            "age_mid": bj_mid[ag],
            "lt5_n": "",
            "tested": "",
            "lt5_pct": float(r["estimate"]),
            "ci95_low": "",
            "ci95_high": "",
            "source_tab": "TAB-0445",
        })

    assert len(rows) == 39
    fields = [
        "survey_id", "survey_label", "period", "data_grade",
        "age_group", "age_mid", "lt5_n", "tested", "lt5_pct",
        "ci95_low", "ci95_high", "source_tab",
    ]
    write_csv(OUT / "ch4_sero_susceptibility_age_cn_source.csv", fields, rows)
    print(f"PASS  ch4_sero_susceptibility_age_cn_source.csv ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# 2. Jiangsu 2019-2022 serological exposure vs reported incidence (TAB-0082)
# ---------------------------------------------------------------------------
def build_jiangsu_visibility() -> None:
    src = read_csv("data/tables/ch4_jiangsu_serology_ge80_2019_2022.csv")
    assert len(src) == 5
    age_cn = {
        "3-4": "3～4岁", "5-6": "5～6岁", "7-9": "7～9岁",
        "10-14": "10～14岁", "15+": "≥15岁",
    }
    rows: list[dict[str, object]] = []
    for i, r in enumerate(src, 1):
        k, n = int(r["anti_pt_positive_n"]), int(r["sample_n"])
        pct, lo, hi = wilson_pct(k, n)
        rep = float(r["reported_notification_rate_per_100k"])
        excess = int(r["excess_incidence_metric"])
        # Convert % to per 100,000 equivalent (1% = 1,000 per 100,000)
        sero_per100k = round(pct * 1000.0, 1)
        sero_lo_per100k = round(lo * 1000.0, 1)
        sero_hi_per100k = round(hi * 1000.0, 1)
        rows.append({
            "order": i,
            "age_group_raw": r["age_group"],
            "age_group_cn": age_cn[r["age_group"]],
            "sample_n": n,
            "positive_n": k,
            "sero_pct": pct,
            "sero_ci95_low_pct": lo,
            "sero_ci95_high_pct": hi,
            "published_est_pct": float(r["estimated_rate_percent"]),
            "sero_per_100k": sero_per100k,
            "sero_lo_per_100k": sero_lo_per100k,
            "sero_hi_per_100k": sero_hi_per100k,
            "reported_per_100k": rep,
            "published_excess_ratio": excess,
            "visibility_per_10k_sero": round(rep / sero_per100k * 10000.0, 2),
        })
    assert sum(int(r["sample_n"]) for r in rows) == 1394
    assert sum(int(r["positive_n"]) for r in rows) == 73
    fields = list(rows[0].keys())
    write_csv(OUT / "ch4_sero_jiangsu_visibility_gap_cn_source.csv", fields, rows)
    print(f"PASS  ch4_sero_jiangsu_visibility_gap_cn_source.csv ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# 3. Europe 18 countries aged 40-59y threshold sensitivity (TAB-0444)
# ---------------------------------------------------------------------------
def build_europe18_threshold() -> None:
    cn_map = {
        "Austria (AT)": "奥地利",
        "Belgium (BE)": "比利时",
        "Denmark (DK)": "丹麦",
        "Finland (FI)": "芬兰",
        "France (FR)": "法国",
        "Greece (GR)": "希腊",
        "Hungary (HU)": "匈牙利",
        "Ireland (IE)": "爱尔兰",
        "Latvia (LV)": "拉脱维亚",
        "Lithuania (LT)": "立陶宛",
        "Netherlands (NL)": "荷兰",
        "Norway (NO)": "挪威",
        "Portugal (PT)": "葡萄牙",
        "Romania (RO)": "罗马尼亚",
        "Slovak Republic (SK)": "斯洛伐克",
        "Slovenia (SI)": "斯洛文尼亚",
        "Sweden (SE)": "瑞典",
        "United Kingdom (UK)": "英国",
    }
    src = [
        r for r in read_csv("data/tables/ch1_denovo_thresholds.csv")
        if r["pmid_or_doi"] == "34001895"
    ]
    assert len(src) == 18
    rows: list[dict[str, object]] = []
    for r in src:
        loc = r["location"]
        assert loc in cn_map, f"Unmapped country: {loc}"
        is_pop = "Population-based" in r["sample_frame"]
        rows.append({
            "country_en": loc,
            "country_cn": cn_map[loc],
            "period": r["period"],
            "sample_type_cn": "一般人群随机抽样" if is_pop else "实验室/医疗剩余血清",
            "tested": int(r["tested"]),
            "ge50_n": int(r["ge_lower"]),
            "ge100_n": int(r["ge_100"]),
            "mid_50_to_100_n": int(r["lower_to_below_100"]),
            "ge50_pct": float(r["ge_lower_pct"]),
            "ge50_low95": float(r["ge_lower_low95"]),
            "ge50_high95": float(r["ge_lower_high95"]),
            "ge100_pct": float(r["ge_100_pct"]),
            "ge100_low95": float(r["ge_100_low95"]),
            "ge100_high95": float(r["ge_100_high95"]),
            "diff_pp": float(r["difference_pp"]),
            "diff_low95": float(r["difference_low95"]),
            "diff_high95": float(r["difference_high95"]),
        })
    rows.sort(key=lambda x: (x["ge100_pct"], x["ge50_pct"]))
    assert sum(int(r["tested"]) for r in rows) == 10302
    assert sum(int(r["ge50_n"]) for r in rows) == 1336
    assert sum(int(r["ge100_n"]) for r in rows) == 542
    fields = list(rows[0].keys())
    write_csv(OUT / "ch4_sero_europe18_threshold_cn_source.csv", fields, rows)
    print(f"PASS  ch4_sero_europe18_threshold_cn_source.csv ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# 4. New Table 4-4: Comprehensive serology synthesis table
# ---------------------------------------------------------------------------
def build_serology_synthesis_table() -> None:
    rows = [
        # Block 1: Systematic reviews & metadata audit
        {
            "category": "系统综述与检索锚点",
            "study_or_region": "全球Meta分析（Meng等，2026）",
            "period": "2005—2022年",
            "population_and_n": "全年龄人群；阳性56 810人、近期感染72 903人",
            "assay_and_cutoff": "各研究原定义PT-IgG阳性及近期感染",
            "key_quantitative_result": "全球阳性23.3%（95% CI 17.2%～30.1%，I²=99.7%），近期感染3.6%（2.4%～5.0%，I²=98.8%）；西太平洋区15.5%与2.2%，欧洲区22.5%与3.7%",
            "interpretation_boundary": "跨研究试剂与界值极度异质（I²>98%），仅作宏观参照，不可替代同口径分层分析",
        },
        {
            "category": "系统综述与检索锚点",
            "study_or_region": "中国Meta分析（Zhu等，2024）与本研究中文界值审计",
            "period": "2008—2022年（检索至2026年11月）",
            "population_and_n": "中国39篇44点（47 778人）；本研究去重899+20条、结构提取348条；自建中文库65项研究",
            "assay_and_cutoff": "中文库横跨16～100 IU/mL与FDA-U/mL共11种界值",
            "key_quantitative_result": "中国合并阳性率7.06%（5.50%～9.07%，I²=98.8%），华东11.89%高于华北4.23%（P<0.001）；不同试剂（P=0.030）与界值（20 IU/mL 13.64% vs 高界值，P<0.001）差异显著",
            "interpretation_boundary": "界值与试剂碎片化严重，须按原始整数计数与同界值研究开展专项解析",
        },
        # Block 2: Lifespan susceptibility & waning
        {
            "category": "全生命周期易感与衰减",
            "study_or_region": "浙江11市（2020年）",
            "period": "2020年",
            "population_and_n": "一般人群10个年龄组，共4 459人",
            "assay_and_cutoff": "ELISA anti-PT IgG（<5、≥20、≥80、≥100 IU/mL）",
            "key_quantitative_result": "<5 IU/mL由1～2岁1.9%（10/529）与3～4岁4.0%（27/675）陡升至5～6岁40.9%（275/673）、7～9岁52.5%、10～14岁58.9%及20～29岁62.1%；同期≥20 IU/mL由81.4%跌至5～6岁9.8%",
            "interpretation_boundary": "低龄组未按距末次接种时间分层，但5岁后陡降清晰勾勒18月龄末剂后的免疫滑坡",
        },
        {
            "category": "全生命周期易感与衰减",
            "study_or_region": "浙江湖州（2023年9—10月）",
            "period": "2023年9—10月",
            "population_and_n": "一般人群9个年龄组，共1 015人",
            "assay_and_cutoff": "EUROIMMUN ELISA anti-PT IgG（<5、≥40、≥100 IU/mL）",
            "key_quantitative_result": "<5 IU/mL呈典型U型：0～3月龄56.70%（55/97）→4～23月龄8.82%（18/204）→3～4岁26.19%→5～9岁50.78%→10～19岁52.94%→20～29岁67.00%（67/100）；全人群≥100 IU/mL占1.58%（16/1 015）",
            "interpretation_boundary": "单市复燃前夜横断面；同时定位0～3月龄首剂前与5岁以上及育龄期两大易感高峰",
        },
        {
            "category": "全生命周期易感与衰减",
            "study_or_region": "浙江杭州（2021—2024年）",
            "period": "2021—2024年",
            "population_and_n": "健康人群11个年龄组，共1 352人",
            "assay_and_cutoff": "百日咳IgG >50 U/mL（40～50 U/mL归阴性）",
            "key_quantitative_result": "总阳性37.50%（507/1 352）；2岁达峰61.29%后持续降至15～39岁20.16%～22.50%；按免疫史由未接种16.22%（6/37）升至4剂47.34%（169/357）；距末剂<1年、1～2年、2～3年及≥3年依次为47.88%（79/165）、43.17%（294/681）、31.25%（5/16）和25.00%（2/8）",
            "interpretation_boundary": "各年度轮换区县且2年以上间隔样本量较小，年度波动与区县差异不可分离",
        },
        {
            "category": "全生命周期易感与衰减",
            "study_or_region": "北京（2012年）与重庆6区县（2015年）",
            "period": "2012年 / 2015年",
            "population_and_n": "北京常住人口2 147人；重庆排除近1年接种944人",
            "assay_and_cutoff": "北京≥28 IU/mL；重庆Serion <40/40～100/>100 IU/mL",
            "key_quantitative_result": "北京总阳性12.34%（11.02%～13.80%），5～9岁跌至全年龄最低谷5.75%（3.09%～9.65%），10～14岁回升至12.50%；重庆总>100 IU/mL占1.17%（11/944），≥40 IU/mL由1～2岁0%渐升至≥20岁7.26%（13/179）",
            "interpretation_boundary": "历史基线显示旧程序下学龄前低谷与青少年/成人持续隐匿暴露长期存在",
        },
        # Block 3: Serial cross-sectional contrasts
        {
            "category": "同地跨期重复对比",
            "study_or_region": "山东（2018—2023年）、江苏两市（2018—2021年）与北京海淀（2019—2020年）",
            "period": "2018—2023年",
            "population_and_n": "山东≥3岁6 756人；江苏盐城/淮安≥15岁1 000人；海淀20～39岁1 518人",
            "assay_and_cutoff": "统一anti-PT IgG ≥100 IU/mL",
            "key_quantitative_result": "2018—2019→2020—2021年：山东由3.38%降至1.37%（−2.01百分点，标化−2.06），2022—2023年回升至2.48%；同期江苏两市反由0.89%升至5.45%（+4.56百分点）；海淀持续0.14%→0.13%",
            "interpretation_boundary": "未校正调查点整群效应，江苏与海淀缺完整个人接种史；确证疫情期时空变化高度异质",
        },
        # Block 4: 2023-2025 resurgence & visibility gap
        {
            "category": "复燃期暴露与监测可见度",
            "study_or_region": "江苏（2019—2022年）血清暴露与常规报告并列对照",
            "period": "2019年6月—2022年12月",
            "population_and_n": "3岁及以上5个年龄组，共1 394人",
            "assay_and_cutoff": "定量ELISA anti-PT IgG ≥80 IU/mL对比同期报告发病率",
            "key_quantitative_result": "总≥80 IU/mL占5.24%（73/1 394）；3～4岁至7～9岁血清/报告比值1 175～1 728倍，10～14岁跳升至5 492倍（3.6% vs 0.7/10万），≥15岁飙升至25 625倍（6.2% vs 0.2/10万）",
            "interpretation_boundary": "≥80 IU/mL不等同临床确诊发病率，比值用于刻画年龄别监测可见度骤降而非全国漏报常数",
        },
        {
            "category": "复燃期暴露与监测可见度",
            "study_or_region": "江苏6市（2023—2024年）",
            "period": "2023—2024年",
            "population_and_n": "10个年龄组健康人群2 698人（≥3岁近1年未接种2 192人）",
            "assay_and_cutoff": "anti-PT IgG <5、≥20、≥80 IU/mL（近期感染排除近1年接种）",
            "key_quantitative_result": "全人群<5 IU/mL达51.19%（15～19岁最高72.06%）；≥3岁未接种者≥80 IU/mL占5.93%（130/2 192），呈学龄与青年双峰：7～9岁10.49%、10～14岁8.08%、20～29岁9.66%",
            "interpretation_boundary": "依据公开摘要提取，分年龄整数分母未公开，不额外构造分龄置信区间",
        },
        {
            "category": "复燃期暴露与监测可见度",
            "study_or_region": "山东6市（2024年11—12月）与河南16市（2024年）",
            "period": "2024年",
            "population_and_n": "山东6市1 882人；河南16市31乡镇9 233人",
            "assay_and_cutoff": "山东PT-IgG近期感染；河南PT-IgG/FHA-IgG及≥40 IU/mL估算",
            "key_quantitative_result": "山东总体近期感染4.41%（3.48%～5.34%），6～12岁达7.21%（4.43%～9.98%）高于17～19岁1.31%；河南报告发病率23.09/10万，PT-IgG阳性18.61%、PT+FHA联合保护14.52%，≥3岁估算感染率9 705.5/10万（5～10岁均>11 000/10万，≥20岁8 672.8/10万）",
            "interpretation_boundary": "两项均为2026年发表中文公开摘要，年龄层整数分母未公开，河南感染率为血清学换算值",
        },
        {
            "category": "复燃期暴露与监测可见度",
            "study_or_region": "北京8区（2024年9月—2025年2月）与上海孕晚期（2024年4—11月）",
            "period": "2024—2025年",
            "population_and_n": "北京健康人群1 884人；上海孕晚期孕妇556人",
            "assay_and_cutoff": "anti-PT IgG <5、40、100 IU/mL分层",
            "key_quantitative_result": "北京总<5 IU/mL为32.06%（0岁11.11%、5～9岁32.32%、20～24岁最高41.50%），≥100 IU/mL占1.86%；上海孕晚期≤40 IU/mL高达94.8%（527/556），<5 IU/mL占25.0%（139/556），>100 IU/mL仅0.5%（3/556）",
            "interpretation_boundary": "依据公开摘要提取；北京复燃后<5 IU/mL整体低于2020—2023年江浙水平，受自然加强与试剂差异共同影响",
        },
        # Block 5: International thresholds & ECDC calibration boundaries
        {
            "category": "阈值敏感性与模型边界",
            "study_or_region": "欧洲18国成人统一检测（Berbers等，2021）",
            "period": "2015—2018年",
            "population_and_n": "40～59岁成人共10 302人（16国剩余血清+荷/葡2国人群抽样）",
            "assay_and_cutoff": "统一多重免疫检测（anti-PT IgG ≥50 vs ≥100 IU/mL）",
            "key_quantitative_result": "≥100 IU/mL中位数4.98%（芬兰1.80%～挪威9.36%）；同批血样降阈至≥50 IU/mL后跃升至中位数12.75%（7.20%～21.91%），跨国增幅4.81～12.55百分点（中位数7.88）",
            "interpretation_boundary": "证实高覆盖欧美成人普遍存在隐匿暴露，同时揭示同一样本更换界值即可令阳性率翻倍以上",
        },
        {
            "category": "阈值敏感性与模型边界",
            "study_or_region": "陕西（2017年）、郑州（2011年）ECDC检验与全国病例—血清条件接线",
            "period": "2011年 / 2017年",
            "population_and_n": "陕西18～59岁4 307人；郑州成人502人；条件接线84月全国病例+陕西4 307人",
            "assay_and_cutoff": "ECDC抗体响应曲线 + 历史Serion换算（historical_Serion_2008）",
            "key_quantitative_result": "名义阈值下ECDC将陕西高抗体高估逾两倍（期望169.9 vs 实测53，偏差165.27，P=0.0005），历史试剂换算后恢复相容（58.1 vs 53，偏差4.72，P=0.319）；郑州同样失配（15.0 vs 8，P=0.001）；全国条件接线中两套固定参数未知背景权重跨越0.03%至99.9999%",
            "interpretation_boundary": "单次横断面成人血清反推受试剂标定与未知背景分布主导，尚不足以直接外推全国成人漏报倍数",
        },
    ]
    assert len(rows) == 13
    fields = list(rows[0].keys())
    write_csv(OUT / "ch4_serology_synthesis_cn.csv", fields, rows)
    print(f"PASS  ch4_serology_synthesis_cn.csv ({len(rows)} rows)")


if __name__ == "__main__":
    build_susceptibility_age()
    build_jiangsu_visibility()
    build_europe18_threshold()
    build_serology_synthesis_table()
