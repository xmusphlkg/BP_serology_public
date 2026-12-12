#!/usr/bin/env python3
"""
dedup_and_screen.py
===================
Cross-database deduplication (Union-Find over PMID, PMCID, DOI, SinoMed UI,
and normalized bilingual Chinese/English titles), metadata enrichment,
transparent bilingual PRISMA screening rules, and gap-recovery auditing
against legacy `data/serology/workbooks/search.xlsx` and `denovo_review`.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .fetchers import clean_doi, clean_ws

# ---------------------------------------------------------------------------
# Geographic Dictionaries (China Mainland Provinces/Cities vs HK/TW/MO vs Global)
# ---------------------------------------------------------------------------
CHINA_MAINLAND_LOCATIONS_ZH = [
    "北京", "上海", "天津", "重庆", "山东", "江苏", "浙江", "广东", "河南", "四川",
    "湖北", "湖南", "河北", "陕西", "山西", "广西", "安徽", "福建", "江西", "辽宁",
    "吉林", "黑龙江", "云南", "贵州", "甘肃", "青海", "宁夏", "新疆", "海南", "内蒙古",
    "西藏", "深圳", "广州", "杭州", "南京", "济南", "青岛", "烟台", "潍坊", "济宁",
    "临沂", "聊城", "乐陵", "沂水", "宁波", "温州", "嘉兴", "湖州", "绍兴", "金华",
    "衢州", "舟山", "台州", "义乌", "富阳", "萧山", "苏州", "无锡", "常州", "南通",
    "连云港", "淮安", "盐城", "扬州", "镇江", "泰州", "宿迁", "江阴", "武进", "高淳",
    "徐州", "珠海", "汕头", "佛山", "韶关", "湛江", "肇庆", "江门", "茂名", "惠州",
    "梅州", "东莞", "中山", "南山", "宝安", "增城", "南海", "翁源", "郑州", "开封",
    "洛阳", "平顶山", "安阳", "鹤壁", "新乡", "焦作", "濮阳", "许昌", "漯河", "三门峡",
    "南阳", "商丘", "信阳", "周口", "驻马店", "永城", "成都", "都江堰", "绵阳", "武汉",
    "宜昌", "襄阳", "随州", "长沙", "石家庄", "唐山", "保定", "高碑店", "西安", "宝鸡",
    "咸阳", "汉中", "太原", "大同", "长治", "新绛", "屯留", "潞城", "南宁", "柳州",
    "桂林", "融水", "合肥", "福州", "厦门", "泉州", "三明", "龙岩", "南昌", "沈阳",
    "大连", "长春", "哈尔滨", "昆明", "贵阳", "遵义", "兰州", "定西", "西宁", "海东",
    "海西", "共和县", "循化", "银川", "乌鲁木齐", "伊宁", "克拉玛依", "海口", "包头",
    "包钢", "安庆", "中国",
]

CHINA_MAINLAND_LOCATIONS_EN = [
    "china", "chinese", "beijing", "shanghai", "tianjin", "chongqing", "shandong",
    "jiangsu", "zhejiang", "guangdong", "henan", "sichuan", "hubei", "hunan",
    "hebei", "shaanxi", "shanxi", "guangxi", "anhui", "fujian", "jiangxi",
    "liaoning", "jilin", "heilongjiang", "yunnan", "guizhou", "gansu", "qinghai",
    "ningxia", "xinjiang", "hainan", "inner mongolia", "tibet", "shenzhen",
    "guangzhou", "hangzhou", "nanjing", "jinan", "qingdao", "yantai", "ningbo",
    "huzhou", "yiwu", "quzhou", "suzhou", "wuxi", "changzhou", "yancheng",
    "huaian", "huai'an", "taizhou", "zhuhai", "foshan", "zhaoqing", "dongguan",
    "zhengzhou", "luoyang", "anyang", "xuchang", "zhumadian", "yongcheng",
    "chengdu", "wuhan", "yichang", "suizhou", "shijiazhuang", "gaobeidian",
    "xi'an", "xian", "taiyuan", "nanning", "liuzhou", "hefei", "fuzhou", "xiamen",
    "harbin", "changchun", "shenyang", "kunming", "guiyang", "lanzhou", "xining",
    "yinchuan", "urumqi",
]

HK_TW_MO_TERMS = [
    "香港", "台湾", "澳门", "台北", "高雄", "hong kong", "taiwan", "taipei", "macau", "macao"
]

GLOBAL_COUNTRIES_EN = [
    "United States", "USA", "Canada", "Mexico", "Brazil", "Argentina", "Chile", "Colombia", "Peru",
    "United Kingdom", "England", "Scotland", "Ireland", "Netherlands", "Belgium", "France", "Germany",
    "Italy", "Spain", "Portugal", "Switzerland", "Austria", "Sweden", "Norway", "Denmark", "Finland",
    "Poland", "Czech", "Hungary", "Greece", "Romania", "Estonia", "Latvia", "Lithuania", "Serbia",
    "Croatia", "Slovenia", "Russia", "Ukraine", "Turkey", "Israel", "Iran", "Saudi Arabia", "Qatar",
    "Morocco", "Tunisia", "Egypt", "South Africa", "Kenya", "Nigeria", "Senegal", "Gambia", "Madagascar",
    "Cameroon", "Uganda", "Ethiopia", "Tanzania", "India", "Pakistan", "Bangladesh", "Nepal", "Sri Lanka",
    "Thailand", "Vietnam", "Viet Nam", "Malaysia", "Singapore", "Indonesia", "Philippines", "Cambodia",
    "Laos", "Lao PDR", "Japan", "South Korea", "Korea", "Australia", "New Zealand", "Europe", "European",
]


# ---------------------------------------------------------------------------
# Normalization Helpers
# ---------------------------------------------------------------------------
def has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def normalize_title_key(raw: str) -> str:
    if not raw:
        return ""
    s = unicodedata.normalize("NFKC", raw).strip().casefold()
    # Strip outer brackets on translated titles e.g. "[Seroepidemiology of ...]."
    s = s.strip().rstrip(".。")
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    # Unify numeric range dashes/tildes: 2014—2023 -> 2014-2023, 1～4 -> 1-4
    s = re.sub(r"(?<=\d)\s*[～~—–－\-至]\s*(?=[＜<]?\d)", "-", s)
    # Keep alphanumeric and CJK characters only
    return "".join(ch for ch in s if ch.isalnum())


def extract_author_location_year_key(title: str, authors: str, year: str) -> str:
    """Secondary deduplication key for online-first vs print-issue Chinese title minor edits."""
    if not has_cjk(title) or not authors or not year:
        return ""
    first_au = re.split(r"[;,，；\s\[]", authors.strip())[0].strip()
    if len(first_au) < 2 or not has_cjk(first_au):
        return ""
    locs = [loc for loc in CHINA_MAINLAND_LOCATIONS_ZH[:-1] if loc in title]
    if not locs:
        return ""
    # Extract study sampling year span from title if present
    m_span = re.search(r"(20\d{2})\s*[～~—–－\-]\s*(20\d{2})", title)
    span = f"{m_span.group(1)}_{m_span.group(2)}" if m_span else ""
    if not span:
        return ""
    return f"zh_cohort_pub:{first_au}:{locs[0]}:{span}"


# ---------------------------------------------------------------------------
# Load Verification Benchmarks (`denovo_review` & `nc_china_fulltext_serology`)
# ---------------------------------------------------------------------------
def load_benchmarks(repo_root: Path) -> Dict[str, Any]:
    denovo_dir = repo_root / "data/serology/denovo_review"
    ledger_by_key: Dict[str, Dict[str, str]] = {}
    identity_pairs: List[Tuple[str, str]] = []

    ledger_path = denovo_dir / "screening_ledger.csv"
    if ledger_path.exists():
        with ledger_path.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                rid = r.get("report_id", "")
                for pmid in (r.get("pmid") or "").split(" | "):
                    if pmid.strip():
                        ledger_by_key[f"pmid:{pmid.strip()}"] = r
                for doi in (r.get("doi") or "").split(" | "):
                    d = clean_doi(doi)
                    if d:
                        ledger_by_key[f"doi:{d}"] = r
                for ent in (r.get("entries") or "").split(" | "):
                    if ent.startswith("china/"):
                        ui = ent.split("/", 1)[1]
                        if ui.isdigit():
                            ledger_by_key[f"sinomed:{ui}"] = r
                tk = normalize_title_key(r.get("title", ""))
                if tk:
                    ledger_by_key[f"title:{tk}"] = r
                for ot in (r.get("other_titles") or "").split(" | "):
                    otk = normalize_title_key(ot)
                    if otk:
                        ledger_by_key[f"title:{otk}"] = r

    # Bilingual alias links from china/records.csv (SinoMed Chinese + English title)
    china_recs_path = denovo_dir / "china/records.csv"
    if china_recs_path.exists():
        with china_recs_path.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                t1 = normalize_title_key(r.get("title", ""))
                t2 = normalize_title_key(r.get("english_title", ""))
                if t1 and t2:
                    identity_pairs.append((f"title:{t1}", f"title:{t2}"))

    # 14 NC full-text WHO-standardized calibration cohorts
    nc_pmids_dois_titles: Set[str] = set()
    nc_csv = repo_root / "data/tables/nc_china_fulltext_serology_2015_2025.csv"
    if nc_csv.exists():
        with nc_csv.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                for col in ("pmid", "doi", "source_citation", "study_id"):
                    val = (r.get(col) or "").strip()
                    if val:
                        nc_pmids_dois_titles.add(val.lower())

    return {
        "denovo_by_key": ledger_by_key,
        "bilingual_title_pairs": identity_pairs,
        "nc_tokens": nc_pmids_dois_titles,
    }


# ---------------------------------------------------------------------------
# Cross-Database Union-Find Deduplication
# ---------------------------------------------------------------------------
def deduplicate_records(
    raw_records: List[Dict[str, str]],
    bilingual_pairs: Optional[List[Tuple[str, str]]] = None,
) -> List[List[Dict[str, str]]]:
    n = len(raw_records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Track PMIDs per component to prevent merging two distinct PMIDs
    comp_pmids: Dict[int, Set[str]] = {
        i: ({raw_records[i]["pmid"]} if raw_records[i].get("pmid") else set())
        for i in range(n)
    }

    def union(a: int, b: int, allow_pmid_clash: bool = False) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        pa, pb = comp_pmids[ra], comp_pmids[rb]
        if not allow_pmid_clash and pa and pb and pa != pb:
            return
        parent[rb] = ra
        comp_pmids[ra] = pa | pb

    key_to_indices: Dict[str, List[int]] = defaultdict(list)

    for idx, r in enumerate(raw_records):
        pmid = (r.get("pmid") or "").strip()
        pmcid = (r.get("pmcid") or "").strip().upper()
        doi = clean_doi(r.get("doi") or "")
        sino = (r.get("sinomed_id") or "").strip()

        if pmid:
            key_to_indices[f"pmid:{pmid}"].append(idx)
        if pmcid:
            key_to_indices[f"pmcid:{pmcid}"].append(idx)
        if doi:
            key_to_indices[f"doi:{doi}"].append(idx)
        if sino:
            key_to_indices[f"sinomed:{sino}"].append(idx)

        for tfield in ("title", "alt_title"):
            t_raw = (r.get(tfield) or "").strip()
            tk = normalize_title_key(t_raw)
            if not tk:
                continue
            if has_cjk(t_raw) and len(tk) >= 6:
                key_to_indices[f"title:{tk}"].append(idx)
            elif len(tk) >= 24:
                yr = (r.get("year") or "").strip()
                if yr:
                    key_to_indices[f"en_ty:{yr}:{tk}"].append(idx)
                if len(tk) >= 38:
                    key_to_indices[f"title:{tk}"].append(idx)

        cohort_pub_key = extract_author_location_year_key(
            r.get("title", ""), r.get("authors", ""), r.get("year", "")
        )
        if cohort_pub_key:
            key_to_indices[cohort_pub_key].append(idx)

    # First merge strong identifier keys
    for k, idxs in key_to_indices.items():
        if k.startswith(("pmid:", "pmcid:", "doi:", "sinomed:")) and len(idxs) > 1:
            first = idxs[0]
            for other in idxs[1:]:
                union(first, other, allow_pmid_clash=(k.startswith("pmid:")))

    # Next merge title / bilingual keys (respecting PMID non-clash)
    for k, idxs in key_to_indices.items():
        if not k.startswith(("pmid:", "pmcid:", "doi:", "sinomed:")) and len(idxs) > 1:
            first = idxs[0]
            for other in idxs[1:]:
                union(first, other, allow_pmid_clash=False)

    # Merge explicit bilingual title alias pairs
    if bilingual_pairs:
        for k1, k2 in bilingual_pairs:
            g1 = key_to_indices.get(k1, [])
            g2 = key_to_indices.get(k2, [])
            if g1 and g2:
                union(g1[0], g2[0], allow_pmid_clash=False)

    clusters_map: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    for idx, r in enumerate(raw_records):
        clusters_map[find(idx)].append(r)

    return list(clusters_map.values())


# ---------------------------------------------------------------------------
# Metadata Extraction & Transparent Bilingual PRISMA Screening Classifier
# ---------------------------------------------------------------------------
def _detect_geography(text_zh: str, text_en: str, is_chinese_db: bool) -> Tuple[str, str]:
    combined_low = f"{text_zh} {text_en}".lower()

    # Check HK / Taiwan / Macau first
    for htm in HK_TW_MO_TERMS:
        if htm in combined_low:
            # Verify no mainland location dominates
            mainland_hits = [
                loc for loc in CHINA_MAINLAND_LOCATIONS_ZH[:-1] if loc in text_zh
            ]
            if not mainland_hits:
                return "China_HK_TW_MO", htm.title()

    # Check China Mainland provinces/cities
    matched_zh = [loc for loc in CHINA_MAINLAND_LOCATIONS_ZH[:-1] if loc in text_zh]
    if matched_zh:
        return "China_Mainland", matched_zh[0]

    matched_en = []
    for loc in CHINA_MAINLAND_LOCATIONS_EN:
        if re.search(rf"\b{re.escape(loc)}\b", combined_low):
            matched_en.append(loc.title())
    if matched_en:
        specific = [x for x in matched_en if x not in ("China", "Chinese")]
        return "China_Mainland", (specific[0] if specific else "China")

    # Global country detection BEFORE defaulting Chinese DB English papers to China
    g_hits = []
    for c in GLOBAL_COUNTRIES_EN:
        if re.search(rf"\b{re.escape(c.lower())}\b", combined_low):
            g_hits.append(c)
    if g_hits and not has_cjk(text_zh[:120]):
        return "Global_NonChina", " / ".join(dict.fromkeys(g_hits[:3]))

    if is_chinese_db and has_cjk(text_zh[:120]):
        # Check if explicitly about a foreign country in a Chinese journal
        foreign_zh = ["美国", "欧洲", "日本", "韩国", "澳大利亚", "英国", "荷兰", "摩洛哥", "越南", "泰国", "印度", "南非", "全球", "肯尼亚", "伊朗"]
        f_hits = [f for f in foreign_zh if f in text_zh]
        if f_hits and "中国" not in text_zh and "我国" not in text_zh:
            return "Global_NonChina", f_hits[0]
        return "China_Mainland", "China (unspecified region)"

    if g_hits:
        return "Global_NonChina", " / ".join(dict.fromkeys(g_hits[:3]))

    return "Global_NonChina", "Unspecified"


def _extract_serology_hints(full_text: str) -> Tuple[str, str, str, str]:
    """Return (sampling_frame, assay_antigen_hint, cutoff_unit_hint, sampling_period_hint)."""
    low = full_text.lower()

    # 1. Sampling frame
    if any(
        k in low
        for k in (
            "孕妇", "产妇", "孕产妇", "育龄妇女", "脐带血", "脐血", "母婴", "母传抗体",
            "胎传抗体", "母源抗体", "母体抗体", "新生儿", "pregnant", "maternal",
            "cord blood", "transplacental", "mother-infant", "antenatal",
        )
    ):
        frame = "maternal_cord_neonatal"
    elif any(
        k in low
        for k in (
            "献血", "blood donor", "blood donors", "plasma donor",
        )
    ):
        frame = "blood_donors"
    elif any(
        k in low
        for k in (
            "医务人员", "医护", "新兵", "军人", "口岸", "healthcare worker",
            "health care worker", "hospital staff", "military", "recruits", "conscripts",
        )
    ):
        frame = "occupational_hcw_or_military"
    elif any(
        k in low
        for k in (
            "剩余血清", "residual sera", "residual serum", "serobank", "serum bank",
        )
    ):
        frame = "residual_sera_serobank"
    elif any(
        k in low
        for k in (
            "体检", "physical examination", "health check",
        )
    ):
        frame = "health_checkup"
    elif any(
        k in low
        for k in (
            "大学新生", "大学生", "学生", "学校", "学龄", "university", "college",
            "schoolchildren", "school-aged", "students",
        )
    ):
        frame = "school_or_university"
    elif any(
        k in low
        for k in (
            "健康人群", "自然人群", "社区人群", "全人群", "常住人口", "一般人群",
            "普通人群", "居民", "健康儿童", "community", "general population",
            "healthy population", "population-based", "household",
        )
    ):
        frame = "community_general_population"
    else:
        frame = "unspecified_or_other"

    # 2. Assay / antigen hint
    if any(
        k in low
        for k in (
            "anti-pt", "pt-igg", "pt igg", "百日咳毒素igg", "百日咳毒素抗体",
            "抗百日咳毒素", "抗-pt", "pertussis toxin igg", "igg antibodies against pertussis toxin",
            "anti-pertussis toxin",
        )
    ):
        if any(k in low for k in ("fha", "丝状血凝素", "prn", "粘附素")):
            antigen = "anti-PT + FHA/PRN multi-antigen"
        else:
            antigen = "pure_or_primary_anti-PT_IgG"
    elif any(k in low for k in ("凝集抗体", "微量凝集", "agglutin")):
        antigen = "agglutination_antibody"
    elif any(k in low for k in ("百日咳igg", "百日咳抗体", "pertussis igg", "pertussis antibod")):
        antigen = "pertussis_IgG_target_to_verify"
    else:
        antigen = "unspecified"

    # 3. Cutoff / unit hint
    cutoffs = re.findall(r"(?:≥|>=|>)?\s*(\d{1,3})\s*(IU/m[lL]|FDA-U/m[lL]|EU/m[lL]|U/m[lL])", full_text)
    if cutoffs:
        cutoff_hint = "; ".join(dict.fromkeys(f"{v} {u}" for v, u in cutoffs[:4]))
    elif "1:320" in full_text or "1∶320" in full_text:
        cutoff_hint = "1:320 (agglutination)"
    elif "iu/ml" in low:
        cutoff_hint = "IU/mL"
    else:
        cutoff_hint = ""

    # 4. Sampling period hint
    m_yr_range = re.search(r"\b(19\d{2}|20[0-2]\d)\s*[～~—–－\-至/]\s*(19\d{2}|20[0-2]\d)\s*年?", full_text)
    m_single = re.search(r"\b(19\d{2}|20[0-2]\d)\s*年", full_text)
    if m_yr_range:
        period_hint = f"{m_yr_range.group(1)}-{m_yr_range.group(2)}"
    elif m_single:
        period_hint = m_single.group(1)
    else:
        period_hint = ""

    return frame, antigen, cutoff_hint, period_hint


def classify_and_merge_cluster(
    cluster_idx: int,
    group: List[Dict[str, str]],
    benchmarks: Dict[str, Any],
) -> Dict[str, Any]:
    # Choose best bibliographic fields across sources
    pmids = sorted({r["pmid"] for r in group if r.get("pmid")})
    pmcids = sorted({r["pmcid"] for r in group if r.get("pmcid")})
    dois = sorted({clean_doi(r["doi"]) for r in group if clean_doi(r.get("doi"))})
    sinos = sorted({r["sinomed_id"] for r in group if r.get("sinomed_id")})
    legacy_ids = sorted(
        {r["legacy_search_xlsx_id"] for r in group if r.get("legacy_search_xlsx_id")}
    )
    legacy_statuses = [
        f"{r['legacy_search_xlsx_id']}: {r['legacy_screen_status']}"
        for r in group
        if r.get("legacy_search_xlsx_id") and r.get("legacy_screen_status")
    ]

    # Prefer Chinese native title for Chinese-origin studies if available alongside English title
    zh_titles = [
        t
        for r in group
        for t in (r.get("title", ""), r.get("alt_title", ""))
        if t and has_cjk(t)
    ]
    en_titles = [
        t
        for r in group
        for t in (r.get("title", ""), r.get("alt_title", ""))
        if t and not has_cjk(t)
    ]
    has_non_legacy_en = any(
        r["source_db"] in ("PubMed", "Europe PMC") for r in group
    )
    if zh_titles and not (en_titles and has_non_legacy_en and not sinos and not any("Wanfang" in r["source_db"] or "CNKI" in r["source_db"] for r in group)):
        primary_title = max(zh_titles, key=len)
        alt_title = max(en_titles, key=len) if en_titles else ""
    elif en_titles:
        primary_title = max(en_titles, key=len)
        alt_title = max(zh_titles, key=len) if zh_titles else ""
    else:
        primary_title = max((r.get("title", "") for r in group), key=len)
        alt_title = ""

    best_abs = max((r.get("abstract", "") for r in group), key=len, default="")
    authors = max((r.get("authors", "") for r in group), key=len, default="")
    journal = next(
        (
            r["journal"]
            for r in sorted(
                group,
                key=lambda x: (
                    x["source_db"] in ("PubMed", "Wanfang_Export", "Legacy_CNKI", "SinoMed"),
                    len(x.get("journal", "")),
                ),
                reverse=True,
            )
            if r.get("journal")
        ),
        "",
    )
    years = [r["year"] for r in group if r.get("year") and r["year"].isdigit() and 1900 <= int(r["year"]) <= 2027]
    year = max(years) if years else ""
    url = next(
        (
            r["url"]
            for r in group
            if r.get("url") and r["url"].startswith("http")
        ),
        (f"https://pubmed.ncbi.nlm.nih.gov/{pmids[0]}/" if pmids else (f"https://doi.org/{dois[0]}" if dois else "")),
    )

    dbs = sorted(
        {
            r["source_db"]
            for r in group
            if not r["source_db"].startswith("Legacy_")
        }
    )
    legacy_dbs = sorted(
        {
            r["source_db"].removeprefix("Legacy_")
            for r in group
            if r["source_db"].startswith("Legacy_")
        }
    )
    all_dbs_display = " | ".join(dbs + ([f"search.xlsx({','.join(legacy_dbs)})"] if legacy_dbs else []))

    doc_types = " | ".join(dict.fromkeys(r["doc_type_raw"] for r in group if r.get("doc_type_raw")))
    keywords = "; ".join(dict.fromkeys(k.strip() for r in group for k in (r.get("keywords") or "").split(";") if k.strip()))

    # Determine document category
    dt_low = doc_types.lower()
    if any(k in dt_low for k in ("专利", "成果", "科技报告", "patent")):
        doc_category = "patent_or_report"
    elif any(k in dt_low for k in ("学位", "dissertation", "thesis")) or "master" in journal.lower() or "大学" in journal and not any(k in journal for k in ("学报", "杂志")):
        doc_category = "thesis_dissertation"
    elif any(k in dt_low for k in ("会议", "论文集", "conference")) or "论文集" in journal or "学术年会" in journal or "学术大会" in journal:
        doc_category = "conference_abstract"
    elif "preprint" in dt_low or any(k in journal.lower() for k in ("medrxiv", "biorxiv", "research square", "ssrn")):
        doc_category = "preprint"
    else:
        doc_category = "journal_article"

    is_chinese_lang = bool(zh_titles) or any(
        r.get("language_raw", "").lower() in ("zh", "chi", "chinese") for r in group
    )
    lang_track = "Chinese" if is_chinese_lang else "English_or_International"

    is_cn_db = any(
        r["source_db"]
        in (
            "SinoMed",
            "Wanfang_Export",
            "CNKI_Export",
            "VIP_Export",
            "CMA_Journal_TOC",
            "PubScholar",
            "PubScholar_Export",
        )
        or r["source_db"].startswith("Legacy_C")
        or r["source_db"].startswith("Legacy_W")
        or r["source_db"].startswith("Legacy_V")
        or r["source_db"].startswith("Legacy_N")
        for r in group
    )
    geo_track, location_hint = _detect_geography(
        f"{primary_title} {alt_title} {journal} {best_abs[:400]}",
        f"{primary_title} {alt_title} {best_abs[:600]}",
        is_cn_db,
    )

    combined_text = f"{primary_title} {alt_title} {keywords} {best_abs}"
    title_both = f"{primary_title} {alt_title}"
    t_low = title_both.lower()
    c_low = combined_text.lower()

    frame, antigen_hint, cutoff_hint, period_hint = _extract_serology_hints(combined_text)

    # Match against `denovo_review` benchmark ledger
    denovo_match: Optional[Dict[str, str]] = None
    dmap = benchmarks["denovo_by_key"]
    for p in pmids:
        if f"pmid:{p}" in dmap:
            denovo_match = dmap[f"pmid:{p}"]
            break
    if not denovo_match:
        for d in dois:
            if f"doi:{d}" in dmap:
                denovo_match = dmap[f"doi:{d}"]
                break
    if not denovo_match:
        for s in sinos:
            if f"sinomed:{s}" in dmap:
                denovo_match = dmap[f"sinomed:{s}"]
                break
    if not denovo_match:
        for t in (primary_title, alt_title):
            tk = normalize_title_key(t)
            if tk and f"title:{tk}" in dmap:
                denovo_match = dmap[f"title:{tk}"]
                break

    # Match against 14 NC calibration studies
    in_nc14 = False
    nc_tokens = benchmarks["nc_tokens"]
    if any(p.lower() in nc_tokens for p in pmids) or any(d.lower() in nc_tokens for d in dois):
        in_nc14 = True

    # Check legacy search.xlsx inclusion status
    legacy_fulltext_yes = any("全文=Yes" in st for st in legacy_statuses)
    legacy_screen_yes = any("初筛=Yes" in st for st in legacy_statuses)
    legacy_explicit_no = any(
        any(tag in st for tag in ("No, review", "No, unrelative", "No, case", "No, not he"))
        for st in legacy_statuses
    )

    # -----------------------------------------------------------------------
    # Transparent Bilingual PRISMA Rule Engine
    # -----------------------------------------------------------------------
    is_review_flag = bool(
        re.search(
            r"系统评价|meta分析|meta-analysis|荟萃分析|systematic review|scoping review|"
            r"研究进展|防控进展|专家共识|指南|文献综述|综述|narrative review|guideline|"
            r"consensus statement|editorial|commentary|correspondence|author's reply|reply to|erratum|corrigendum|"
            r"perspective|viewpoint|prevailing non-vaccine type",
            t_low,
        )
    ) or ("review" in dt_low and not re.search(r"cross-sectional|serosurvey|调查|监测", t_low))

    # Require pertussis in title OR explicit pertussis serology in abstract (prevents multi-vaccine papers that omit pertussis)
    title_mentions_other_vaccines_without_pertussis = (
        not bool(re.search(r"百日咳|百白破|pertussis|whooping cough|bordetella|\bdtap\b|\btdap\b|\bdtp\b", t_low))
        and bool(re.search(r"measles|mumps|rubella|varicella|hepatitis|tetanus|polio|麻疹|风疹|腮腺炎|乙肝|白喉|破伤风", t_low))
        and not bool(re.search(r"anti-pt|pertussis toxin igg|seroprevalence of pertussis|百日咳.*抗体阳性率", c_low))
    )

    has_pertussis = (
        bool(re.search(r"百日咳|百白破|pertussis|whooping cough|bordetella|pt-igg|anti-pt", c_low))
        and not title_mentions_other_vaccines_without_pertussis
    )

    is_animal_or_qc = bool(
        re.search(
            r"小鼠|豚鼠|动物模型|恒河猴|狒狒|cho细胞|国家参考品|参考品的标定|纯化及初步鉴定|"
            r"疫苗质控|质量趋势分析|体外|格林-巴利|脓毒血症|dc细胞|25-羟维生素d|维生素d|降钙素原|细胞因子|"
            r"\bmice\b|\bmurine\b|\bbaboon\b|\banimal model\b|vaccine lot|potency assay|"
            r"controlled human .*infection|human challenge|phthalate|polyfluoroalkyl|\bpfas\b|heavy metal|"
            r"binding epitopes|monoclonal antibod|omis|omv vaccination",
            t_low,
        )
    )

    is_pure_model = bool(
        re.search(
            r"年龄结构模型的研究|疾病模型分析|传播动力学|动力学模型|动力学建模|数学模型|仓室模型|"
            r"cost-effectiveness|economic evaluation|cost-utility|mathematical model|dynamic model|"
            r"compartmental model|transmission dynamics|seir|seiar",
            t_low,
        )
    ) and not bool(re.search(r"血清流行病学调查|抗体水平调查|健康人群.*调查|serosurvey|seroprevalence survey", t_low))

    is_vax_trial = bool(
        re.search(
            r"随机对照|临床试验|安全性及免疫原性|免疫原性和安全性|免疫原性观察|不同免疫程序.*免疫原性|"
            r"联合疫苗的免疫持久性|疫苗免疫效果探讨|两种百白破.*基础免疫后|干预措施的研究|接种.*疫苗后|"
            r"randomized|clinical trial|phase [123i]|immunogenicity and safety|safety and immunogenicity|reactogenicity|"
            r"vaccination during pregnancy|vaccination in pregnancy|maternal .*immunization|maternal exposure to .*vaccine|"
            r"tdap vaccine in|tdap-vaccinated|following .*booster vaccination|after .*vaccination|vaccine-induced immunity",
            t_low,
        )
    )

    is_clinical_patients = bool(
        re.search(
            r"患儿|百日咳患者|例百日咳|小儿百日咳|重症百日咳|严重程度|并发支气管肺炎|慢性咳嗽|迁延性咳嗽|痉挛性咳嗽|"
            r"住院儿童|住院婴儿|临床诊断|早期诊断|诊断价值|临床应用|临床特征|疑似百日咳|病例对照|接触者|"
            r"patients with|prolonged cough|chronic cough|suspected pertussis|hospitalized|severity of pertussis|"
            r"unvaccinated infants with|children with rheumatologic|hiv exposed|immunocompromised|transplant|"
            r"diagnostic value|diagnostic accuracy|clinical characteristics|case series|outbreak",
            t_low,
        )
    ) and not bool(re.search(r"健康人群|社区人群|自然人群|健康对照.*血清流行病学|population-based serosurvey", t_low))

    has_sero_endpoint = bool(
        re.search(
            r"血清流行病学|血清学调查|血清调查|血清阳性|血清学监测|抗体水平|毒素抗体|免疫水平|"
            r"抗体滴度|抗体监测|抗体检测|母传抗体|胎传抗体|母体抗体|母源抗体|pt-igg|igg抗体|百白破免疫水平|"
            r"seroprevalen|seroepidemiolog|serosurvey|serosurveillance|seropositiv|serological survey|"
            r"serologic survey|antibody level|antibody prevalen|antibody titer|antibody titre|"
            r"antibody decay|pertussis antibod|pertussis toxin igg|anti-pt|igg antibodies against pertussis|"
            r"maternal antibod|transplacental antibod|population immunity|serological profile|serological testing",
            c_low,
        )
    )

    has_title_sero = bool(
        re.search(
            r"血清|抗体|免疫水平|免疫状况|免疫监测|pt-igg|igg|"
            r"sero|antibod|igg|immunity|maternal|transplacental",
            t_low,
        )
    )

    has_pop_frame_signal = (frame != "unspecified_or_other") or bool(
        re.search(
            r"人群|居民|儿童|青少年|成人|成年人|孕妇|产妇|新生儿|脐带血|学生|大学|调查|监测|"
            r"population|community|healthy|children|adolescent|adult|pregnant|cord blood|donor|residual|survey|cross-sectional",
            c_low,
        )
    )

    # Adjudicate final PRISMA decision
    decision = ""
    exclusion_code = ""
    reason = ""

    # 1. Check authoritative prior verifications first
    if in_nc14:
        decision = "include_population_serosurvey"
        reason = "Verified WHO-standardized exact-integer full-text calibration serosurvey (NC 14-study panel)."
    elif denovo_match and denovo_match.get("decision") == "include":
        if geo_track == "China_HK_TW_MO":
            decision = "include_hk_tw_mo_separate"
            reason = f"Verified population serosurvey in {location_hint} (tracked separately from Mainland China per protocol)."
        else:
            decision = "include_population_serosurvey"
            reason = f"Verified eligible population serosurvey in denovo_review ({denovo_match.get('report_id', '')})."
    elif denovo_match and denovo_match.get("decision") == "linked_report":
        decision = "linked_secondary_report"
        reason = f"Linked duplicate/companion report of an included cohort ({denovo_match.get('branch_decisions', '')[:120]})."
    elif denovo_match and denovo_match.get("decision") == "exclude":
        decision = "exclude"
        br = denovo_match.get("branch_decisions", "")
        if any(k in br.lower() for k in ("review", "综述", "commentary", "回复")):
            exclusion_code = "EX6_REVIEW_GUIDELINE_COMMENTARY"
        elif any(k in br.lower() for k in ("vax", "vaccine", "免疫原性", "干预")):
            exclusion_code = "EX3_VACCINE_TRIAL_IMMUNOGENICITY_QC"
        elif any(k in br.lower() for k in ("clinical", "病例", "症状", "患儿", "cough")):
            exclusion_code = "EX2_CLINICAL_CASES_DIAGNOSTIC"
        elif any(k in br.lower() for k in ("model", "assay", "试剂")):
            exclusion_code = "EX5_MODELLING_OR_METHODS"
        elif any(k in br.lower() for k in ("geography",)):
            if geo_track == "China_HK_TW_MO":
                decision = "include_hk_tw_mo_separate"
                exclusion_code = ""
            else:
                exclusion_code = "EX7_OUTSIDE_TARGET_GEOGRAPHY"
        else:
            exclusion_code = "EX4_NO_ELIGIBLE_POPULATION_SERA"
        reason = f"Previously verified exclusion in denovo_review: {br[:160]}"
    elif legacy_fulltext_yes and not legacy_explicit_no:
        decision = "include_population_serosurvey"
        reason = f"Included in legacy search.xlsx full-text set ({', '.join(legacy_ids)})."

    # 2. Apply rule engine to all newly discovered / unresolved records
    if not decision:
        if doc_category == "patent_or_report":
            decision = "exclude"
            exclusion_code = "EX3_VACCINE_TRIAL_IMMUNOGENICITY_QC"
            reason = f"Non-serosurvey patent/technical achievement record ({doc_types})."
        elif not has_pertussis:
            decision = "exclude"
            exclusion_code = "EX1_NOT_PERTUSSIS_SEROLOGY"
            reason = "No pertussis / Bordetella pertussis endpoint (other pathogen or D/T only)."
        elif is_review_flag:
            decision = "exclude"
            exclusion_code = "EX6_REVIEW_GUIDELINE_COMMENTARY"
            reason = "Systematic review, meta-analysis, narrative review, guideline, or commentary."
        elif is_animal_or_qc:
            decision = "exclude"
            exclusion_code = "EX3_VACCINE_TRIAL_IMMUNOGENICITY_QC"
            reason = "Animal experiment, in-vitro assay development, or vaccine reference/lot QC study."
        elif is_pure_model:
            decision = "exclude"
            exclusion_code = "EX5_MODELLING_OR_METHODS"
            reason = "Mathematical transmission modelling or health-economic evaluation without original serosurvey."
        elif is_vax_trial:
            decision = "exclude"
            exclusion_code = "EX3_VACCINE_TRIAL_IMMUNOGENICITY_QC"
            reason = "Vaccine clinical trial or post-vaccination interventional immunogenicity study."
        elif is_clinical_patients:
            decision = "exclude"
            exclusion_code = "EX2_CLINICAL_CASES_DIAGNOSTIC"
            reason = "Clinical symptomatic/suspected pertussis cases or diagnostic performance evaluation."
        elif not has_sero_endpoint and not has_title_sero:
            decision = "exclude"
            exclusion_code = "EX4_NO_ELIGIBLE_POPULATION_SERA"
            reason = "Epidemiological notifications, isolate genomics, or coverage study without population serology."
        else:
            # Candidate or confirmed population serosurvey!
            strong_title_serosurvey = bool(
                re.search(
                    r"(健康人群|自然人群|社区人群|全人群|常住人口|一般人群|普通人群|居民|孕妇|产妇|新生儿|脐带血|"
                    r"大学新生|未成年人群|学龄前儿童|健康儿童|人群).*(百日咳|百白破).*(血清|抗体|免疫水平)|"
                    r"(百日咳|百白破).*(健康人群|自然人群|社区人群|全人群|孕妇|产妇|新生儿|脐带血|人群).*(血清|抗体|免疫水平)|"
                    r"百日咳血清流行病学|百日咳毒素igg抗体水平调查|"
                    r"(seroprevalence|seroepidemiolog\w*|serosurvey\w*|serosurveillance).*(pertussis|whooping cough)|"
                    r"(pertussis|whooping cough).*(seroprevalence|seroepidemiolog\w*|serosurvey\w*|serosurveillance)|"
                    r"(serological|serology|antibody|antibodies|igg).*(pertussis|whooping cough).*(population-based|cross-sectional|healthy population|community)|"
                    r"(pertussis|whooping cough).*(serological|serology|antibody|antibodies|igg).*(population-based|cross-sectional|healthy population|community)",
                    t_low,
                )
            )
            has_quant_abstract = bool(best_abs) and bool(
                re.search(r"\d+\.?\d*\s*%|iu/ml|阳性率|检出率|gmc|gmt|seropositiv", best_abs.lower())
            )
            if doc_category in ("conference_abstract", "thesis_dissertation") and strong_title_serosurvey:
                decision = "include_candidate_fulltext_needed"
                reason = f"Eligible {doc_category} population serosurvey; check overlap with journal publication & verify full table."
            elif geo_track == "China_HK_TW_MO" and (strong_title_serosurvey or has_quant_abstract):
                decision = "include_hk_tw_mo_separate"
                reason = f"Population serosurvey in {location_hint} (tracked separately from Mainland China)."
            elif (strong_title_serosurvey and has_quant_abstract) or (legacy_screen_yes and not legacy_explicit_no and has_title_sero):
                decision = "include_population_serosurvey"
                reason = "Population sampling frame and quantitative pertussis antibody results confirmed in title/abstract."
            elif strong_title_serosurvey:
                decision = "include_candidate_fulltext_needed"
                reason = "Title explicitly identifies a population pertussis serosurvey; retrieve full text for exact age-stratum counts."
            elif has_title_sero and has_pop_frame_signal:
                decision = "include_candidate_fulltext_needed"
                reason = "Title/abstract indicates pertussis antibody testing in human population; verify sampling frame in full text."
            else:
                decision = "exclude"
                exclusion_code = "EX4_NO_ELIGIBLE_POPULATION_SERA"
                reason = "Mentions pertussis/antibodies without an identifiable non-clinical population serosurvey frame."

    # Canonical study ID
    if pmids:
        study_uid = f"PMID:{pmids[0]}"
    elif sinos:
        study_uid = f"SINOMED:{sinos[0]}"
    elif dois:
        study_uid = f"DOI:{dois[0]}"
    elif legacy_ids:
        study_uid = f"LEGACY:{legacy_ids[0]}"
    else:
        study_uid = f"SERO-{cluster_idx:04d}"

    in_old_search = bool(legacy_ids)
    in_denovo = denovo_match is not None

    if in_old_search:
        gap_vs_search = f"in_search.xlsx ({', '.join(legacy_ids)})"
    elif decision in ("include_population_serosurvey", "include_candidate_fulltext_needed"):
        yr_num = int(year) if year.isdigit() else 0
        if yr_num >= 2025:
            gap_vs_search = "NEWLY_RECOVERED_2025_2026 (post-cutoff)"
        elif yr_num == 2024:
            gap_vs_search = "NEWLY_RECOVERED_2024 (missed/late-2024)"
        else:
            gap_vs_search = "NEWLY_RECOVERED_HISTORICAL (missed_pre2024)"
    else:
        gap_vs_search = "not_in_search.xlsx"

    return {
        "study_uid": study_uid,
        "prisma_decision": decision,
        "exclusion_code": exclusion_code,
        "geographic_track": geo_track,
        "location_hint": location_hint,
        "language_track": lang_track,
        "doc_category": doc_category,
        "year": year,
        "title": primary_title,
        "alt_title": alt_title,
        "authors": authors,
        "journal": journal,
        "doi": " | ".join(dois),
        "pmid": " | ".join(pmids),
        "pmcid": " | ".join(pmcids),
        "sinomed_id": " | ".join(sinos),
        "databases_found": all_dbs_display,
        "num_sources_matched": len(dbs) + (1 if legacy_dbs else 0),
        "in_old_search_xlsx": "yes" if in_old_search else "no",
        "legacy_search_xlsx_ids": " | ".join(legacy_ids),
        "legacy_search_xlsx_status": " ;; ".join(legacy_statuses),
        "gap_vs_search_xlsx": gap_vs_search,
        "in_denovo_20261125": "yes" if in_denovo else "no",
        "denovo_report_id": denovo_match.get("report_id", "") if denovo_match else "",
        "in_nc_14_fulltext_calibration": "yes" if in_nc14 else "no",
        "sampling_frame": frame,
        "assay_antigen_hint": antigen_hint,
        "cutoff_unit_hint": cutoff_hint,
        "sampling_period_hint": period_hint,
        "is_reference_review": "yes"
        if (
            exclusion_code == "EX6_REVIEW_GUIDELINE_COMMENTARY"
            and re.search(r"系统评价|meta分析|meta-analysis|systematic review|荟萃", t_low)
        )
        else "no",
        "screening_reason": reason,
        "has_abstract": "yes" if best_abs else "no",
        "url": url,
        "abstract": best_abs[:2500],
    }


def run_dedup_and_screening(
    raw_records: List[Dict[str, str]],
    repo_root: Path,
) -> List[Dict[str, Any]]:
    benchmarks = load_benchmarks(repo_root)
    clusters = deduplicate_records(
        raw_records, bilingual_pairs=benchmarks["bilingual_title_pairs"]
    )
    merged: List[Dict[str, Any]] = []
    for idx, grp in enumerate(clusters, start=1):
        merged.append(classify_and_merge_cluster(idx, grp, benchmarks))

    # Sort newest first, prioritizing included & candidate serosurveys
    decision_rank = {
        "include_population_serosurvey": 0,
        "include_candidate_fulltext_needed": 1,
        "include_hk_tw_mo_separate": 2,
        "linked_secondary_report": 3,
        "exclude": 4,
    }
    merged.sort(
        key=lambda r: (
            decision_rank.get(r["prisma_decision"], 9),
            0 if r["geographic_track"] == "China_Mainland" else 1,
            -(int(r["year"]) if str(r["year"]).isdigit() else 0),
            r["study_uid"],
        )
    )
    return merged
