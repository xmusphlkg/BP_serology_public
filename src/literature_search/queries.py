#!/usr/bin/env python3
"""
queries.py
==========
High-recall bilingual (English & Chinese) literature search query definitions
for global and Chinese population pertussis serosurveys.

Designed to close all recall gaps identified in legacy `search.xlsx` (truncated
at Oct/Nov 2024; 36 China-only PubMed records; missing SinoMed/EuropePMC/OpenAlex)
and the 2026-11-25 `denovo_review` snapshot (missing Chinese terms such as
"人群", "自然人群", "全人群", "学生", "儿童", "产妇", "脐带血", "母传抗体", "百白破",
and English terms such as "pertussis antibodies", "anti-pertussis toxin",
"PT-IgG", "children", "pregnant", "cord blood", "serological testing", plus
Chinese-language works in OpenAlex/Crossref).
"""

from __future__ import annotations

from typing import Dict, List

# ---------------------------------------------------------------------------
# 1. English / International Biomedical Queries (PubMed & Europe PMC)
# ---------------------------------------------------------------------------
EN_DISEASE_TERMS = [
    "pertussis",
    '"whooping cough"',
    '"Bordetella pertussis"',
]

EN_SERO_DIRECT_TERMS = [
    "seroprevalen*",
    "seroepidemiolog*",
    "serosurvey*",
    "serosurveillance",
    '"serological survey"',
    '"serological surveys"',
    '"serologic survey"',
    '"serologic surveys"',
    '"serum survey"',
    '"serological surveillance"',
    '"sero-epidemiological"',
    '"sero-epidemiology"',
    '"sero-prevalence"',
    '"population immunity"',
    '"serological profile"',
    '"serological profiles"',
    "seropositiv*",
]

EN_ANTIBODY_TERMS = [
    '"antibody levels"',
    '"antibody level"',
    '"antibody prevalence"',
    '"antibody titer"',
    '"antibody titers"',
    '"antibody titre"',
    '"antibody titres"',
    '"antibody concentration"',
    '"antibody concentrations"',
    '"antibody decay"',
    '"antibody persistence"',
    '"pertussis antibodies"',
    '"pertussis antibody"',
    '"pertussis toxin antibodies"',
    '"pertussis toxin antibody"',
    '"pertussis toxin IgG"',
    '"anti-PT IgG"',
    '"anti-PT antibodies"',
    '"PT-IgG"',
    '"anti-pertussis toxin"',
    '"IgG antibodies against pertussis"',
    '"maternal antibodies"',
    '"transplacental antibodies"',
    '"serological testing"',
]

EN_POPULATION_TERMS = [
    "population*",
    "communit*",
    "healthy",
    "donor*",
    "schoolchildren",
    "school-aged",
    "serobank*",
    "residual",
    '"cross-sectional"',
    "pregnant",
    '"cord blood"',
    "maternal",
    "children",
    "adolescent*",
    "adult*",
    '"healthcare workers"',
    '"health care workers"',
]

EN_CHINA_GEO_TERMS = [
    "China",
    "Chinese",
    "Beijing",
    "Shanghai",
    "Tianjin",
    "Chongqing",
    "Shandong",
    "Jiangsu",
    "Zhejiang",
    "Guangdong",
    "Henan",
    "Sichuan",
    "Hubei",
    "Hunan",
    "Hebei",
    "Shaanxi",
    "Shanxi",
    "Guangxi",
    "Anhui",
    "Fujian",
    "Jiangxi",
    "Liaoning",
    "Jilin",
    "Heilongjiang",
    "Yunnan",
    "Guizhou",
    "Gansu",
    "Qinghai",
    "Ningxia",
    "Xinjiang",
    "Hainan",
    '"Inner Mongolia"',
    "Shenzhen",
    "Guangzhou",
    "Hangzhou",
]


def _join_field(terms: List[str], pubmed: bool) -> str:
    if pubmed:
        return "(" + " OR ".join(f"{t}[tiab]" for t in terms) + ")"
    return "(" + " OR ".join(f"TITLE_ABS:{t}" for t in terms) + ")"


def build_pubmed_global_query() -> str:
    disease = (
        "("
        + _join_field(EN_DISEASE_TERMS, pubmed=True)
        + ' OR "Whooping Cough"[MeSH] OR "Bordetella pertussis"[MeSH])'
    )
    sero = (
        "("
        + _join_field(EN_SERO_DIRECT_TERMS, pubmed=True)
        + ' OR "Seroepidemiologic Studies"[MeSH])'
    )
    ab_pop = (
        "("
        + _join_field(EN_ANTIBODY_TERMS, pubmed=True)
        + " AND "
        + _join_field(EN_POPULATION_TERMS, pubmed=True)
        + ")"
    )
    return f"{disease} AND ({sero} OR {ab_pop})"


def build_pubmed_china_supplement_query() -> str:
    disease = (
        "("
        + _join_field(EN_DISEASE_TERMS, pubmed=True)
        + ' OR "Whooping Cough"[MeSH] OR "Bordetella pertussis"[MeSH])'
    )
    china = (
        "("
        + " OR ".join(f"{g}[tiab]" for g in EN_CHINA_GEO_TERMS)
        + ' OR "China"[MeSH] OR China[ad])'
    )
    sero_broad = (
        "(sero*[tiab] OR IgG[tiab] OR antibod*[tiab] OR "
        '"Seroepidemiologic Studies"[MeSH])'
    )
    survey_broad = (
        '(survey*[tiab] OR "cross-sectional"[tiab] OR healthy[tiab] OR '
        "communit*[tiab] OR population*[tiab] OR prevalence[tiab] OR "
        'pregnant[tiab] OR "cord blood"[tiab])'
    )
    return f"{disease} AND {china} AND {sero_broad} AND {survey_broad}"


def build_epmc_global_query() -> str:
    disease = _join_field(EN_DISEASE_TERMS, pubmed=False)
    sero = _join_field(EN_SERO_DIRECT_TERMS, pubmed=False)
    ab_pop = (
        "("
        + _join_field(EN_ANTIBODY_TERMS, pubmed=False)
        + " AND "
        + _join_field(EN_POPULATION_TERMS, pubmed=False)
        + ")"
    )
    return f"{disease} AND ({sero} OR {ab_pop})"


def build_epmc_china_supplement_query() -> str:
    disease = _join_field(EN_DISEASE_TERMS, pubmed=False)
    china = _join_field(EN_CHINA_GEO_TERMS[:18], pubmed=False)
    sero_broad = "(TITLE_ABS:seroprevalen* OR TITLE_ABS:seroepidemiolog* OR TITLE_ABS:serosurvey* OR TITLE_ABS:IgG OR TITLE_ABS:antibod*)"
    survey_broad = '(TITLE_ABS:survey* OR TITLE_ABS:"cross-sectional" OR TITLE_ABS:healthy OR TITLE_ABS:community OR TITLE_ABS:population OR TITLE_ABS:pregnant OR TITLE_ABS:"cord blood")'
    return f"{disease} AND {china} AND {sero_broad} AND {survey_broad}"


# ---------------------------------------------------------------------------
# 2. SinoMed (中国生物医学文献服务系统 CBM) Native-Language Queries
# ---------------------------------------------------------------------------
SINOMED_QUERIES: Dict[str, str] = {
    "S01_SERO_DIRECT": (
        "百日咳 AND (血清流行病学 OR 血清调查 OR 血清学调查 OR 血清阳性 OR 血清学监测)"
    ),
    "S02A_HEALTHY_COMMUNITY": (
        "百日咳 AND (健康人群 OR 健康儿童 OR 社区人群 OR 一般人群 OR 普通人群) AND (抗体 OR 免疫水平)"
    ),
    "S02B_NATURAL_WHOLE_POP": (
        "百日咳 AND (自然人群 OR 全人群 OR 常住人口 OR 居民) AND (抗体 OR 免疫水平 OR IgG)"
    ),
    "S03A_AGE_GROUPS": (
        "百日咳 AND (抗体水平 OR 毒素抗体) AND (青少年 OR 学龄 OR 成年人 OR 孕妇 OR 老年人)"
    ),
    "S03B_POP_CHILD_STUDENT": (
        "百日咳 AND (抗体水平 OR 毒素抗体 OR IgG抗体) AND (人群 OR 儿童 OR 学生 OR 成人 OR 大学生)"
    ),
    "S04_MATERNAL_CORD": (
        "百日咳 AND (抗体水平 OR 毒素抗体 OR 母传抗体 OR 胎传抗体) AND (产妇 OR 育龄妇女 OR 新生儿 OR 脐带血 OR 母婴)"
    ),
    "S05_DTP_POPULATION": (
        "百白破 AND (健康人群 OR 自然人群 OR 社区人群 OR 人群) AND (抗体水平 OR 免疫水平)"
    ),
    "S06_SPECIAL_COHORTS": (
        "百日咳 AND (抗体水平 OR 毒素抗体 OR 血清) AND (医务人员 OR 献血 OR 新兵 OR 口岸 OR 体检)"
    ),
}


# ---------------------------------------------------------------------------
# 3. OpenAlex Bilingual API Filters (Global EN + China EN + Native Chinese)
# ---------------------------------------------------------------------------
OPENALEX_QUERIES: Dict[str, Dict[str, str]] = {
    "OA1_EN_SERO_TITLE": {
        "filter": "title.search:pertussis,title.search:seroprevalence|seroepidemiology|serosurvey|serosurveillance|seroepidemiological|seropositivity",
        "description": "English/international works with pertussis and seroepidemiology terms in title",
    },
    "OA2_EN_SERO_ABSTRACT_NONPUBMED": {
        "filter": "title_and_abstract.search:pertussis,title_and_abstract.search:seroprevalence|seroepidemiology|serosurvey|serosurveillance,indexed_in:!pubmed",
        "description": "Non-PubMed OpenAlex works mentioning pertussis and seroprevalence/serosurvey in title or abstract",
    },
    "OA3_EN_CHINA_AB": {
        "filter": "title.search:pertussis,title_and_abstract.search:China|Chinese,title.search:antibody|antibodies|IgG|immunity|serological",
        "description": "English-indexed China pertussis antibody/IgG/immunity surveys",
    },
    "OA4_ZH_TITLE_SERO": {
        "filter": "title.search:百日咳,title.search:血清|抗体水平|免疫水平|人群",
        "description": "Chinese-language works in OpenAlex with 百日咳 and 血清/抗体水平/免疫水平/人群 in title",
    },
    "OA5_ZH_DTP_POP": {
        "filter": "title.search:百白破,title.search:人群|抗体水平|免疫水平",
        "description": "Chinese-language DTP (百白破) population immunity monitoring surveys in OpenAlex",
    },
}


# ---------------------------------------------------------------------------
# 4. Crossref REST API Targeted Queries (Recent Chinese/CMA/BES & International DOIs)
# ---------------------------------------------------------------------------
CROSSREF_QUERIES: Dict[str, Dict[str, str]] = {
    "CR1_ZH_POP_AB": {
        "query_bibliographic": "百日咳 人群 抗体水平 调查",
        "rows": "100",
    },
    "CR2_ZH_SERO": {
        "query_bibliographic": "百日咳 血清流行病学 抗体",
        "rows": "100",
    },
    "CR3_ZH_MATERNAL": {
        "query_bibliographic": "百日咳 孕妇 脐带血 抗体水平",
        "rows": "80",
    },
    "CR4_EN_RECENT_SERO": {
        "query_title": "pertussis seroprevalence seroepidemiology IgG",
        "from_pub_date": "2023-01-01",
        "rows": "100",
    },
}


# ---------------------------------------------------------------------------
# 4b. PubScholar (中国科学院公益学术平台 pubscholar.cn & ChinaXiv) Queries
# ---------------------------------------------------------------------------
PUBSCHOLAR_QUERIES: Dict[str, str] = {
    "PS1_ZH_SERO": "百日咳 血清流行病学",
    "PS2_ZH_HEALTHY_AB": "百日咳 健康人群 抗体水平",
    "PS3_ZH_COMM_AB": "百日咳 社区人群 抗体",
    "PS4_ZH_TOXIN_IGG": "百日咳 人群 毒素抗体",
    "PS5_ZH_MATERNAL": "百日咳 孕妇 抗体",
    "PS6_ZH_CORD": "百日咳 脐带血 抗体",
    "PS7_EN_SERO_CHINA": "pertussis seroprevalence China",
}


# ---------------------------------------------------------------------------
# 5. Standard Copy-Paste Search Strategies for CAPTCHA/Subscription Portals
#    (CNKI, Wanfang, VIP/Weipu, Web of Science, Embase)
# ---------------------------------------------------------------------------
MANUAL_PORTAL_STRATEGIES: List[Dict[str, str]] = [
    {
        "database": "CNKI (中国知网 - 专业检索)",
        "language": "Chinese",
        "scope": "China population serosurveys (1980–present)",
        "query": (
            "(SU='百日咳' OR TI='百日咳' OR TI='百白破') AND "
            "(SU='血清流行病学' OR SU='血清学调查' OR TI='抗体水平' OR TI='免疫水平' OR TI='毒素抗体' OR TI='PT-IgG' OR TI='IgG抗体' OR TI='血清抗体' OR TI='母传抗体' OR TI='胎传抗体') AND "
            "(SU='人群' OR SU='健康人群' OR SU='社区' OR SU='儿童' OR SU='青少年' OR SU='成人' OR SU='孕妇' OR SU='产妇' OR SU='新生儿' OR SU='脐带血' OR TI='调查' OR TI='监测')"
        ),
        "export_instruction": (
            "在知网『专业检索』粘贴检索式 -> 全选记录（每批最多500条）-> 导出与分析 -> 自定义(Excel/XLSX，勾选来源库、题名、作者、单位、文献来源、关键词、摘要、发表时间、年卷期页码、DOI、网址) -> 放入 data/serology/literature_search/manual_exports/ 后重跑脚本即可自动合并去重。"
        ),
    },
    {
        "database": "Wanfang Data (万方数据 - 专业检索)",
        "language": "Chinese",
        "scope": "China population serosurveys (1980–present)",
        "query": (
            '(题名:("百日咳" + "百白破") + 关键词:("百日咳")) * '
            '(题名:("血清流行病学" + "血清" + "抗体水平" + "免疫水平" + "毒素抗体" + "IgG" + "母传抗体" + "胎传抗体") + 关键词:("血清流行病学" + "抗体水平" + "免疫水平")) * '
            '(题名:("人群" + "社区" + "居民" + "儿童" + "青少年" + "成人" + "孕妇" + "产妇" + "新生儿" + "脐带血" + "调查" + "监测") + 关键词:("健康人群" + "人群监测"))'
        ),
        "export_instruction": (
            "万方每次最多导出500条 Excel（您放入 data/serology/workbooks/ 下的 2 份 2026-12-11@WanFangdata.xlsx 共 995 条已被本流水线自动识别并解析；如有后续补充批次，放入 manual_exports/ 即可）。"
        ),
    },
    {
        "database": "VIP / Weipu (维普中文科技期刊数据库 - 检索式检索)",
        "language": "Chinese",
        "scope": "China population serosurveys (1989–present)",
        "query": (
            "(M=(百日咳+百白破)) * (M=(血清流行病学+血清学调查+抗体水平+免疫水平+毒素抗体+PT-IgG+母传抗体)) * "
            "(U=(人群+社区+居民+健康+儿童+孕妇+产妇+新生儿+脐带血+调查+监测))"
        ),
        "export_instruction": (
            "在维普导出 Excel（含题名、作者、机构、刊名、年卷期、页码、关键词、文摘、网址）放入 data/serology/literature_search/manual_exports/。"
        ),
    },
    {
        "database": "PubScholar (中国科学院公益学术平台 https://pubscholar.cn)",
        "language": "Chinese + English",
        "scope": "中科院科技期刊、ChinaXiv预印本、学位论文与开放获取文献 (Global + China)",
        "query": (
            '中文高级检索: 题名/关键词=("百日咳" OR "百白破") AND ("血清流行病学" OR "血清学调查" OR "抗体水平" OR "免疫水平" OR "毒素抗体" OR "PT-IgG" OR "母传抗体") AND ("人群" OR "社区" OR "儿童" OR "孕妇" OR "脐带血" OR "调查" OR "监测") | '
            '英文检索: ("pertussis" OR "Bordetella pertussis") AND ("seroprevalence" OR "seroepidemiology" OR "serosurvey" OR "anti-PT IgG")'
        ),
        "export_instruction": (
            "本脚本自动执行 PubScholar / ChinaXiv 开放检索记录拉取与校验日志；若在网页端使用 Zotero Connector (PubScholar.js) 批量抓取后导出为 pubscholar_*.bib / .ris / .csv / .json 放入 data/serology/literature_search/manual_exports/，脚本亦会自动识别为 PubScholar_Export 并合并去重。"
        ),
    },
    {
        "database": "SinoMed (中国生物医学文献服务系统 CBM)",
        "language": "Chinese",
        "scope": "China biomedical journals (automated by this script via S01–S06)",
        "query": " | ".join(f"[{k}] {v}" for k, v in SINOMED_QUERIES.items()),
        "export_instruction": "本脚本已通过 HTTP 全自动分页拉取全部题录与摘要详情并校验命中总数，无需手工导出。",
    },
    {
        "database": "PubMed (NCBI E-utilities)",
        "language": "English / Multilingual",
        "scope": "Global + China (automated by this script)",
        "query": build_pubmed_global_query(),
        "export_instruction": "本脚本已通过 NCBI E-utilities 自动拉取完整 XML（含 Global 主检索 + China 补充检索）。",
    },
    {
        "database": "Europe PMC REST API",
        "language": "English / Multilingual + Preprints",
        "scope": "Global + China + medRxiv/bioRxiv preprints (automated by this script)",
        "query": build_epmc_global_query(),
        "export_instruction": "本脚本已通过 Europe PMC REST API 游标分页全自动拉取。",
    },
    {
        "database": "OpenAlex + Crossref REST APIs",
        "language": "English + Native Chinese",
        "scope": "Global non-PubMed journals + Chinese DOI-indexed journals (automated by this script)",
        "query": " | ".join(f"[{k}] {v['filter']}" for k, v in OPENALEX_QUERIES.items()),
        "export_instruction": "本脚本已自动调用 OpenAlex（含中文原生检索词）与 Crossref API 补检。",
    },
    {
        "database": "Web of Science Core Collection (TS Advanced Search)",
        "language": "English",
        "scope": "Global + China citation index supplement (optional manual RIS/Tab export)",
        "query": (
            'TS=(("pertussis" OR "whooping cough" OR "Bordetella pertussis") AND '
            '(seroprevalen* OR seroepidemiolog* OR serosurvey* OR serosurveillance OR "serological survey*" OR "serologic survey*" OR '
            '(("antibody level*" OR "antibody prevalence" OR "pertussis antibodies" OR "pertussis toxin IgG" OR "anti-PT IgG" OR "PT-IgG" OR "anti-pertussis toxin") '
            'AND (population* OR communit* OR healthy OR donor* OR schoolchildren OR "cross-sectional" OR pregnant OR "cord blood" OR maternal))))'
        ),
        "export_instruction": "如需补充 WoS 独有会议摘要，可导出 RIS (.ris) 或 CSV 放入 data/serology/literature_search/manual_exports/，脚本自动解析去重。",
    },
    {
        "database": "Embase (Ovid / Embase.com)",
        "language": "English",
        "scope": "Global + China Embase supplement (optional manual RIS/CSV export)",
        "query": (
            "('pertussis'/exp OR 'bordetella pertussis'/exp OR 'pertussis':ti,ab OR 'whooping cough':ti,ab) AND "
            "('seroepidemiology'/exp OR 'seroprevalence'/exp OR seroprevalen*:ti,ab OR seroepidemiolog*:ti,ab OR serosurvey*:ti,ab OR serosurveillance:ti,ab OR "
            "(('antibody level*':ti,ab OR 'pertussis toxin antibody':ti,ab OR 'anti-pt igg':ti,ab OR 'pertussis antibodies':ti,ab) AND "
            "(population*:ti,ab OR communit*:ti,ab OR healthy:ti,ab OR 'cross-sectional':ti,ab OR pregnant:ti,ab OR 'cord blood':ti,ab OR donor*:ti,ab)))"
        ),
        "export_instruction": "如需补充 Embase 导出文件，保存为 .ris 或 .csv 放入 data/serology/literature_search/manual_exports/，脚本自动解析去重。",
    },
]
