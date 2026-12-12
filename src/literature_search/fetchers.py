#!/usr/bin/env python3
"""
fetchers.py
===========
Automated, cached, checksum-audited bibliographic retrieval from open
English & Chinese biomedical APIs and portals:
  1. PubMed (NCBI E-utilities: Global + China supplement)
  2. Europe PMC REST API (Global + China supplement, including preprints)
  3. OpenAlex REST API (English global + China + Native Chinese queries)
  4. Crossref REST API (Chinese & recent English pertussis serology DOIs)
  5. SinoMed / CBM (中国生物医学文献服务系统: 6 expanded native Chinese queries + detail abstracts)
  6. CMA Journal TOCs (《中华预防医学杂志》 2024–2026 issue tables of contents)

Note on CAPTCHA/gated portals (CNKI, Wanfang web, VIP):
  Per strict research integrity and anti-bot compliance rules, gated portals
  are NEVER scraped or bypassed; instead, batch export files (.xlsx/.ris/.txt/.csv)
  are ingested cleanly by `importers.py`.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin
from xml.etree import ElementTree as ET

import requests
from bs4 import BeautifulSoup

from .cdp_pubscholar import check_cdp_available, search_pubscholar_via_cdp
from .queries import (
    CROSSREF_QUERIES,
    OPENALEX_QUERIES,
    PUBSCHOLAR_QUERIES,
    SINOMED_QUERIES,
    build_epmc_china_supplement_query,
    build_epmc_global_query,
    build_pubmed_china_supplement_query,
    build_pubmed_global_query,
)

POLITE_HEADERS = {
    "User-Agent": "BP_serology-systematic-review/2.0 (mailto:chentianmu@xmu.edu.cn)"
}
NCBI_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
EPMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
OPENALEX_URL = "https://api.openalex.org/works"
CROSSREF_URL = "https://api.crossref.org/works"
SINOMED_SEARCH_URL = "https://www.sinomed.ac.cn/crossSearch.do"
ZHYFYXZZ_CATALOG_URL = "https://zhyfyxzz.yiigle.com/gkmc/index.htm"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clean_doi(raw: Optional[str]) -> str:
    if not raw:
        return ""
    s = str(raw).strip()
    s = re.sub(r"^\s*doi\s*:\s*", "", s, flags=re.I)
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.I)
    return s.strip().rstrip(".,;").lower()


def clean_ws(text: Optional[str]) -> str:
    if not text:
        return ""
    return " ".join(str(text).split())


def _xml_text(node: Optional[ET.Element]) -> str:
    if node is None:
        return ""
    return clean_ws("".join(node.itertext()))


def cached_http_get(
    url: str,
    params: Optional[Dict[str, Any]],
    cache_file: Path,
    refresh: bool = False,
    timeout: int = 60,
    expect_non_html: bool = False,
    headers: Optional[Dict[str, str]] = None,
    sleep_sec: float = 0.0,
) -> Tuple[bytes, str, int]:
    """Fetch URL with gzip disk cache and exponential backoff."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file = cache_file.with_suffix(cache_file.suffix + ".meta.json")
    if cache_file.exists() and not refresh:
        raw = gzip.decompress(cache_file.read_bytes())
        final_url = url
        status = 200
        if meta_file.exists():
            try:
                m = json.loads(meta_file.read_text(encoding="utf-8"))
                final_url = m.get("url", url)
                status = int(m.get("status", 200))
            except Exception:
                pass
        return raw, final_url, status

    if sleep_sec > 0:
        time.sleep(sleep_sec)

    hdrs = dict(POLITE_HEADERS)
    if headers:
        hdrs.update(headers)

    last_exc: Optional[Exception] = None
    for attempt in range(4):
        try:
            resp = requests.get(url, params=params, headers=hdrs, timeout=timeout)
            resp.raise_for_status()
            data = resp.content
            if expect_non_html and data.lstrip()[:20].lower().startswith(b"<!doctype html") or (
                expect_non_html and data.lstrip()[:10].lower().startswith(b"<html")
            ):
                raise RuntimeError(f"Expected API payload (JSON/XML) but got HTML from {resp.url}")
            cache_file.write_bytes(gzip.compress(data, mtime=0))
            meta_file.write_text(
                json.dumps(
                    {
                        "url": resp.url,
                        "status": resp.status_code,
                        "retrieved_utc": utc_now(),
                        "sha256": sha256_bytes(data),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            return data, resp.url, resp.status_code
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(1.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def make_empty_record() -> Dict[str, str]:
    return {
        "source_db": "",
        "query_id": "",
        "source_record_id": "",
        "title": "",
        "alt_title": "",
        "authors": "",
        "journal": "",
        "year": "",
        "pub_date": "",
        "volume": "",
        "issue": "",
        "pages": "",
        "doi": "",
        "pmid": "",
        "pmcid": "",
        "sinomed_id": "",
        "doc_type_raw": "",
        "language_raw": "",
        "abstract": "",
        "keywords": "",
        "url": "",
        "legacy_search_xlsx_id": "",
        "legacy_screen_status": "",
    }


# ---------------------------------------------------------------------------
# 1. PubMed Fetcher
# ---------------------------------------------------------------------------
def fetch_pubmed_query(
    query_id: str, query_str: str, cache_dir: Path, refresh: bool = False
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    t0 = utc_now()
    search_cache = cache_dir / "pubmed" / f"{query_id}_esearch.json.gz"
    raw_search, search_url, status = cached_http_get(
        NCBI_BASE + "esearch.fcgi",
        {"db": "pubmed", "term": query_str, "retmax": 9999, "retmode": "json"},
        search_cache,
        refresh=refresh,
        expect_non_html=True,
        sleep_sec=0.35,
    )
    es = json.loads(raw_search)["esearchresult"]
    ids: List[str] = es.get("idlist", [])
    hit_count = int(es.get("count", len(ids)))

    records: List[Dict[str, str]] = []
    batch_size = 150
    pages = 0
    for offset in range(0, len(ids), batch_size):
        pages += 1
        batch_ids = ids[offset : offset + batch_size]
        xml_cache = cache_dir / "pubmed" / f"{query_id}_efetch_{pages:03d}.xml.gz"
        raw_xml, _, _ = cached_http_get(
            NCBI_BASE + "efetch.fcgi",
            {"db": "pubmed", "id": ",".join(batch_ids), "retmode": "xml"},
            xml_cache,
            refresh=refresh,
            expect_non_html=True,
            sleep_sec=0.38,
        )
        tree = ET.fromstring(raw_xml)

        for book in tree.findall("PubmedBookArticle/BookDocument"):
            pmid = book.findtext("PMID") or ""
            rec = make_empty_record()
            rec.update(
                source_db="PubMed",
                query_id=query_id,
                source_record_id=pmid,
                pmid=pmid,
                title=_xml_text(book.find("ArticleTitle"))
                or _xml_text(book.find("Book/BookTitle")),
                year=book.findtext("Book/PubDate/Year") or "",
                doc_type_raw="Book",
                abstract=_xml_text(book.find("Abstract")),
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            )
            records.append(rec)

        for art_wrap in tree.findall("PubmedArticle"):
            pmid = art_wrap.findtext("./MedlineCitation/PMID") or ""
            article = art_wrap.find("./MedlineCitation/Article")
            if article is None:
                continue
            id_map = {
                (x.get("IdType") or ""): (x.text or "")
                for x in art_wrap.findall("./PubmedData/ArticleIdList/ArticleId")
            }
            pubdate = article.find("./Journal/JournalIssue/PubDate")
            year = ""
            if pubdate is not None:
                year = pubdate.findtext("Year") or (
                    pubdate.findtext("MedlineDate") or ""
                )[:4]
            m = re.search(r"\b(19|20)\d{2}\b", year or "")
            year = m.group(0) if m else ""

            authors_list = []
            for au in article.findall("./AuthorList/Author"):
                ln = au.findtext("LastName") or au.findtext("CollectiveName") or ""
                fn = au.findtext("Initials") or au.findtext("ForeName") or ""
                full = f"{ln} {fn}".strip()
                if full:
                    authors_list.append(full)

            vernacular = _xml_text(article.find("VernacularTitle"))
            eng_title = _xml_text(article.find("ArticleTitle"))
            journal = (
                article.findtext("./Journal/Title")
                or article.findtext("./Journal/ISOAbbreviation")
                or ""
            )
            vol = article.findtext("./Journal/JournalIssue/Volume") or ""
            iss = article.findtext("./Journal/JournalIssue/Issue") or ""
            pg = article.findtext("./Pagination/MedlinePgn") or ""
            langs = "|".join(
                clean_ws(x.text) for x in article.findall("./Language") if x.text
            )
            ptypes = "|".join(
                _xml_text(x)
                for x in article.findall("./PublicationTypeList/PublicationType")
            )
            abs_text = " ".join(
                (
                    (f"{x.get('Label')}: " if x.get("Label") else "") + _xml_text(x)
                ).strip()
                for x in article.findall("./Abstract/AbstractText")
            )
            mesh_kw = [
                _xml_text(d)
                for d in art_wrap.findall(
                    "./MedlineCitation/MeshHeadingList/MeshHeading/DescriptorName"
                )
            ] + [
                _xml_text(k)
                for k in art_wrap.findall("./MedlineCitation/KeywordList/Keyword")
            ]

            rec = make_empty_record()
            rec.update(
                source_db="PubMed",
                query_id=query_id,
                source_record_id=pmid,
                pmid=pmid,
                pmcid=id_map.get("pmc", ""),
                doi=clean_doi(id_map.get("doi", "")),
                title=eng_title,
                alt_title=vernacular,
                authors="; ".join(authors_list),
                journal=clean_ws(journal),
                year=year,
                volume=vol,
                issue=iss,
                pages=pg,
                doc_type_raw=ptypes,
                language_raw=langs,
                abstract=clean_ws(abs_text),
                keywords="; ".join(dict.fromkeys(k for k in mesh_kw if k)),
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            )
            records.append(rec)

    run_log = {
        "database": "PubMed",
        "query_id": query_id,
        "query": query_str,
        "run_start_utc": t0,
        "run_end_utc": utc_now(),
        "stated_hits": hit_count,
        "retrieved_records": len(records),
        "pages": pages,
        "status": "ok" if len(records) == len(ids) else "partial",
        "url": search_url,
    }
    return records, run_log


# ---------------------------------------------------------------------------
# 2. Europe PMC Fetcher
# ---------------------------------------------------------------------------
def fetch_epmc_query(
    query_id: str, query_str: str, cache_dir: Path, refresh: bool = False
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    t0 = utc_now()
    cursor = "*"
    page = 0
    records: List[Dict[str, str]] = []
    hit_count = 0
    first_url = EPMC_URL

    while True:
        page += 1
        cache_file = cache_dir / "epmc" / f"{query_id}_page_{page:03d}.json.gz"
        raw, final_url, _ = cached_http_get(
            EPMC_URL,
            {
                "query": query_str,
                "format": "json",
                "resultType": "core",
                "cursorMark": cursor,
                "pageSize": 500,
            },
            cache_file,
            refresh=refresh,
            expect_non_html=True,
            sleep_sec=0.25,
        )
        if page == 1:
            first_url = final_url
        body = json.loads(raw)
        hit_count = int(body.get("hitCount", 0))
        results = body.get("resultList", {}).get("result", [])
        for r in results:
            src = r.get("source", "")
            rid = r.get("id", "")
            title = BeautifulSoup(r.get("title", ""), "html.parser").get_text(
                " ", strip=True
            )
            abstract = BeautifulSoup(r.get("abstractText", ""), "html.parser").get_text(
                " ", strip=True
            )
            jinfo = r.get("journalInfo", {}) or {}
            jtitle = (jinfo.get("journal", {}) or {}).get("title", "") or r.get(
                "bookOrReportDetails", {}
            ).get("publisher", "")
            kw_list = r.get("keywordList", {}).get("keyword", []) or []
            ptypes = r.get("pubTypeList", {}).get("pubType", []) or []

            rec = make_empty_record()
            rec.update(
                source_db="Europe PMC",
                query_id=query_id,
                source_record_id=f"{src}:{rid}",
                pmid=str(r.get("pmid", "") or ""),
                pmcid=str(r.get("pmcid", "") or ""),
                doi=clean_doi(r.get("doi", "")),
                title=title,
                authors=clean_ws(r.get("authorString", "")),
                journal=clean_ws(jtitle),
                year=str(r.get("pubYear", "") or ""),
                pub_date=str(r.get("firstPublicationDate", "") or ""),
                volume=str(jinfo.get("volume", "") or ""),
                issue=str(jinfo.get("issue", "") or ""),
                pages=str(r.get("pageInfo", "") or ""),
                doc_type_raw="|".join(str(x) for x in ptypes if x),
                language_raw=str(r.get("language", "") or ""),
                abstract=abstract,
                keywords="; ".join(str(k) for k in kw_list if k),
                url=f"https://europepmc.org/article/{src}/{rid}",
            )
            records.append(rec)

        if len(records) >= hit_count or not results:
            break
        next_cursor = body.get("nextCursorMark", "")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor

    run_log = {
        "database": "Europe PMC",
        "query_id": query_id,
        "query": query_str,
        "run_start_utc": t0,
        "run_end_utc": utc_now(),
        "stated_hits": hit_count,
        "retrieved_records": len(records),
        "pages": page,
        "status": "ok" if len(records) == hit_count else "partial",
        "url": first_url,
    }
    return records, run_log


# ---------------------------------------------------------------------------
# 3. OpenAlex Fetcher (English & Native Chinese)
# ---------------------------------------------------------------------------
def _reconstruct_openalex_abstract(inv: Optional[Dict[str, List[int]]]) -> str:
    if not inv:
        return ""
    pos_map: Dict[int, str] = {}
    for word, positions in inv.items():
        for pos in positions:
            pos_map[pos] = word
    return clean_ws(" ".join(pos_map[idx] for idx in sorted(pos_map)))


def fetch_openalex_query(
    query_id: str, filter_str: str, cache_dir: Path, refresh: bool = False
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    t0 = utc_now()
    cursor = "*"
    page = 0
    records: List[Dict[str, str]] = []
    hit_count = 0
    first_url = OPENALEX_URL

    while True:
        page += 1
        cache_file = cache_dir / "openalex" / f"{query_id}_page_{page:03d}.json.gz"
        params: Dict[str, Any] = {
            "filter": filter_str,
            "per_page": 200,
            "select": "id,doi,title,publication_year,publication_date,language,ids,abstract_inverted_index,primary_location,type,authorships,biblio",
        }
        if cache_file.exists() and not refresh:
            params["cursor"] = cursor
        else:
            params["page"] = page
        try:
            raw, final_url, _ = cached_http_get(
                OPENALEX_URL,
                params,
                cache_file,
                refresh=refresh,
                expect_non_html=True,
                sleep_sec=0.15,
            )
        except Exception as exc:
            if records:
                print(
                    f"        [WARN] OpenAlex {query_id} page {page} stopped ({exc}); keeping {len(records)}/{hit_count} records.",
                    flush=True,
                )
                break
            raise
        if page == 1:
            first_url = final_url
        payload = json.loads(raw)
        hit_count = int((payload.get("meta") or {}).get("count", 0))
        results = payload.get("results") or []
        for w in results:
            oid = (w.get("id") or "").split("/")[-1]
            ids_obj = w.get("ids") or {}
            pmid_raw = (ids_obj.get("pmid") or "").split("/")[-1]
            pmcid_raw = (ids_obj.get("pmcid") or "").split("/")[-1]
            loc = w.get("primary_location") or {}
            src_obj = loc.get("source") or {}
            biblio = w.get("biblio") or {}
            authors = [
                ((a.get("author") or {}).get("display_name") or "")
                for a in (w.get("authorships") or [])
            ]
            pages_str = "-".join(
                p
                for p in [biblio.get("first_page") or "", biblio.get("last_page") or ""]
                if p
            )
            rec = make_empty_record()
            rec.update(
                source_db="OpenAlex",
                query_id=query_id,
                source_record_id=oid,
                title=clean_ws(w.get("title") or ""),
                authors="; ".join(a for a in authors if a),
                journal=clean_ws(src_obj.get("display_name") or ""),
                year=str(w.get("publication_year") or ""),
                pub_date=str(w.get("publication_date") or ""),
                volume=str(biblio.get("volume") or ""),
                issue=str(biblio.get("issue") or ""),
                pages=pages_str,
                doi=clean_doi(w.get("doi") or ""),
                pmid=pmid_raw if pmid_raw.isdigit() else "",
                pmcid=pmcid_raw,
                doc_type_raw=str(w.get("type") or ""),
                language_raw=str(w.get("language") or ""),
                abstract=_reconstruct_openalex_abstract(
                    w.get("abstract_inverted_index")
                ),
                url=str(loc.get("landing_page_url") or w.get("id") or ""),
            )
            records.append(rec)

        next_cursor = (payload.get("meta") or {}).get("next_cursor")
        if len(records) >= hit_count or not results or (page >= 10):
            break
        if next_cursor:
            cursor = next_cursor

    run_log = {
        "database": "OpenAlex",
        "query_id": query_id,
        "query": filter_str,
        "run_start_utc": t0,
        "run_end_utc": utc_now(),
        "stated_hits": hit_count,
        "retrieved_records": len(records),
        "pages": page,
        "status": "ok" if len(records) == hit_count else "partial",
        "url": first_url,
    }
    return records, run_log


# ---------------------------------------------------------------------------
# 4. Crossref Fetcher
# ---------------------------------------------------------------------------
def fetch_crossref_query(
    query_id: str, spec: Dict[str, str], cache_dir: Path, refresh: bool = False
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    t0 = utc_now()
    params: Dict[str, Any] = {"rows": int(spec.get("rows", "100"))}
    if "query_bibliographic" in spec:
        params["query.bibliographic"] = spec["query_bibliographic"]
    if "query_title" in spec:
        params["query.title"] = spec["query_title"]
    if "from_pub_date" in spec:
        params["filter"] = f"from-pub-date:{spec['from_pub_date']}"

    cache_file = cache_dir / "crossref" / f"{query_id}.json.gz"
    raw, final_url, _ = cached_http_get(
        CROSSREF_URL,
        params,
        cache_file,
        refresh=refresh,
        expect_non_html=True,
        sleep_sec=0.2,
    )
    payload = json.loads(raw)
    msg = payload.get("message") or {}
    items = msg.get("items") or []
    total_results = int(msg.get("total-results", len(items)))

    records: List[Dict[str, str]] = []
    for item in items:
        titles = item.get("title") or []
        orig_titles = item.get("original-title") or []
        primary_title = clean_ws(titles[0]) if titles else ""
        alt_title = clean_ws(orig_titles[0]) if orig_titles else ""
        if not primary_title and alt_title:
            primary_title, alt_title = alt_title, ""
        # Filter Crossref fuzzy bibliographic noise: keep only records mentioning pertussis / 百日咳 / 百白破
        combined_t = f"{primary_title} {alt_title}".lower()
        if not any(
            kw in combined_t
            for kw in ("pertussis", "whooping cough", "百日咳", "百白破", "bordetella")
        ):
            continue

        authors = []
        for au in item.get("author") or []:
            nm = f"{au.get('family', '')} {au.get('given', '')}".strip() or au.get(
                "name", ""
            )
            if nm:
                authors.append(nm)
        containers = item.get("container-title") or []
        date_parts = (
            (item.get("published") or item.get("issued") or {}).get("date-parts")
            or [[]]
        )[0]
        year = str(date_parts[0]) if date_parts else ""
        abs_raw = item.get("abstract") or ""
        abs_clean = (
            BeautifulSoup(abs_raw, "html.parser").get_text(" ", strip=True)
            if abs_raw
            else ""
        )
        doi = clean_doi(item.get("DOI") or "")

        rec = make_empty_record()
        rec.update(
            source_db="Crossref",
            query_id=query_id,
            source_record_id=doi,
            title=primary_title,
            alt_title=alt_title if alt_title != primary_title else "",
            authors="; ".join(authors),
            journal=clean_ws(containers[0]) if containers else "",
            year=year,
            volume=str(item.get("volume") or ""),
            issue=str(item.get("issue") or ""),
            pages=str(item.get("page") or ""),
            doi=doi,
            doc_type_raw=str(item.get("type") or ""),
            language_raw=str(item.get("language") or ""),
            abstract=abs_clean,
            url=str(item.get("URL") or (f"https://doi.org/{doi}" if doi else "")),
        )
        records.append(rec)

    run_log = {
        "database": "Crossref",
        "query_id": query_id,
        "query": json.dumps(spec, ensure_ascii=False),
        "run_start_utc": t0,
        "run_end_utc": utc_now(),
        "stated_hits": total_results,
        "retrieved_records": len(records),
        "pages": 1,
        "status": "ok_filtered_relevant",
        "url": final_url,
    }
    return records, run_log


# ---------------------------------------------------------------------------
# 5. SinoMed (CBM 中国生物医学文献服务系统) Fetcher + Detail Abstract Cache
# ---------------------------------------------------------------------------
def _parse_sinomed_page(html_bytes: bytes) -> List[Dict[str, str]]:
    soup = BeautifulSoup(html_bytes, "html.parser")
    found: List[Dict[str, str]] = []
    for area in soup.select("div.right-wztxt"):
        key = area.select_one("input[name=ids]")
        if not key:
            continue
        source_id = (key.get("id") or "").strip()
        if not source_id:
            continue
        parts = re.findall(r"'([^']*)'", key.get("mydata", ""))
        en = area.select_one("h4 a")
        found.append(
            {
                "sinomed_id": source_id,
                "title": (key.get("title") or "").strip(),
                "alt_title": en.get_text("", strip=True) if en else "",
                "authors": parts[4].strip() if len(parts) > 4 else "",
                "citation": " ".join(parts[6].split()) if len(parts) > 6 else "",
                "url": f"https://www.sinomed.ac.cn/zh/detail.do?ui={source_id}",
            }
        )
    return found


def _fetch_sinomed_single_query(
    query_id: str,
    query_str: str,
    cache_dir: Path,
    refresh: bool = False,
    offline: bool = False,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    t0 = utc_now()
    q_dir = cache_dir / "sinomed" / query_id
    q_dir.mkdir(parents=True, exist_ok=True)
    p1_cache = q_dir / "page_001.html.gz"
    meta_sql_cache = q_dir / "session_sql.json"

    session = requests.Session()
    session.headers.update(POLITE_HEADERS)

    if not refresh and p1_cache.exists():
        html1 = gzip.decompress(p1_cache.read_bytes())
        soup1 = BeautifulSoup(html1, "html.parser")
        pager = soup1.select_one(".pageright")
        m_cnt = (
            re.search(r"共\s*([\d,]+)\s*篇", pager.get_text(" ", strip=True))
            if pager
            else None
        )
        hit_count = int(m_cnt.group(1).replace(",", "")) if m_cnt else 0
        tp_node = soup1.select_one("#totalPages")
        total_pages = int(tp_node.get_text(strip=True)) if tp_node else (1 if hit_count else 0)
        all_page_caches = [q_dir / f"page_{p:03d}.html.gz" for p in range(1, total_pages + 1)]
        if all(p.exists() for p in all_page_caches):
            rows: List[Dict[str, str]] = []
            for p_file in all_page_caches:
                rows.extend(_parse_sinomed_page(gzip.decompress(p_file.read_bytes())))
            return rows, {
                "database": "SinoMed",
                "query_id": query_id,
                "query": query_str,
                "run_start_utc": t0,
                "run_end_utc": utc_now(),
                "stated_hits": hit_count,
                "retrieved_records": len(rows),
                "pages": total_pages,
                "status": "ok_cached" if len(rows) == hit_count else "partial_cached",
                "url": SINOMED_SEARCH_URL,
            }

    if offline:
        return [], {
            "database": "SinoMed",
            "query_id": query_id,
            "query": query_str,
            "run_start_utc": t0,
            "run_end_utc": utc_now(),
            "stated_hits": 0,
            "retrieved_records": 0,
            "pages": 0,
            "status": "skipped_uncached_offline",
            "url": SINOMED_SEARCH_URL,
        }

    def _sino_get(params_dict: Dict[str, Any]) -> requests.Response:
        last_err: Optional[Exception] = None
        for att in range(3):
            try:
                r = session.get(SINOMED_SEARCH_URL, params=params_dict, timeout=50)
                r.raise_for_status()
                return r
            except Exception as exc:
                last_err = exc
                if att < 2:
                    time.sleep(1.5 * (att + 1))
        assert last_err is not None
        raise last_err

    # Live paginated SinoMed session (same session preserves server-side query token)
    params1 = {
        "searchExpression": query_str,
        "searchword": query_str,
        "dbs": "zh",
        "change": "true",
    }
    resp1 = _sino_get(params1)
    p1_cache.write_bytes(gzip.compress(resp1.content, mtime=0))
    soup1 = BeautifulSoup(resp1.content, "html.parser")
    pager = soup1.select_one(".pageright")
    m_cnt = (
        re.search(r"共\s*([\d,]+)\s*篇", pager.get_text(" ", strip=True))
        if pager
        else None
    )
    hit_count = int(m_cnt.group(1).replace(",", "")) if m_cnt else 0
    if hit_count == 0:
        return [], {
            "database": "SinoMed",
            "query_id": query_id,
            "query": query_str,
            "run_start_utc": t0,
            "run_end_utc": utc_now(),
            "stated_hits": 0,
            "retrieved_records": 0,
            "pages": 0,
            "status": "ok_zero_hits",
            "url": resp1.url,
        }

    tp_node = soup1.select_one("#totalPages")
    total_pages = int(tp_node.get_text(strip=True)) if tp_node else 1
    sql_node = soup1.select_one("#sql")
    sql_val = sql_node["value"] if sql_node else ""
    meta_sql_cache.write_text(
        json.dumps({"hit_count": hit_count, "total_pages": total_pages}, indent=2),
        encoding="utf-8",
    )

    rows = _parse_sinomed_page(resp1.content)
    for page in range(2, total_pages + 1):
        time.sleep(0.15)
        params_p = {
            "sql": sql_val,
            "dbs": "zh",
            "db": "zh",
            "pageNo": page,
            "pageSize": 20,
            "ajax": "items",
            "searchword": query_str,
            "cmode": "tl",
            "orderBy": "",
            "flag": "true",
            "selected": "",
            "hType": "",
        }
        resp_p = _sino_get(params_p)
        (q_dir / f"page_{page:03d}.html.gz").write_bytes(
            gzip.compress(resp_p.content, mtime=0)
        )
        rows.extend(_parse_sinomed_page(resp_p.content))

    return rows, {
        "database": "SinoMed",
        "query_id": query_id,
        "query": query_str,
        "run_start_utc": t0,
        "run_end_utc": utc_now(),
        "stated_hits": hit_count,
        "retrieved_records": len(rows),
        "pages": total_pages,
        "status": "ok" if len({r["sinomed_id"] for r in rows}) == hit_count else "partial",
        "url": resp1.url,
    }


def _fetch_sinomed_detail(
    stub: Dict[str, str],
    detail_cache_dir: Path,
    refresh: bool = False,
    offline: bool = False,
) -> Dict[str, Any]:
    ui = stub["sinomed_id"]
    cfile = detail_cache_dir / f"{ui}.json.gz"
    if cfile.exists() and not refresh:
        try:
            return json.loads(gzip.decompress(cfile.read_bytes()).decode("utf-8"))
        except Exception:
            pass
    if offline:
        return {
            "sinomed_id": ui,
            "abstract": "",
            "doi": "",
            "keywords": "",
            "journal": "",
            "year": "",
            "detail_status": "offline_uncached",
        }

    url = stub["url"]
    abstract = ""
    doi = ""
    keywords = ""
    journal = ""
    year = ""
    citation = stub.get("citation", "")
    m_yr = re.search(r"\b((?:19|20)\d{2})(?:\.\d{1,2}){0,2}\s*;", citation)
    if m_yr:
        year = m_yr.group(1)
    if citation:
        journal = citation.split("20")[0].split("19")[0].strip().rstrip(".,;")

    for attempt in range(3):
        try:
            resp = requests.get(url, headers=POLITE_HEADERS, timeout=25)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, "html.parser")
            for li in soup.select("ul.info li"):
                txt = li.get_text(" ", strip=True)
                if txt.startswith(("摘要：", "摘要:")):
                    abstract = txt[3:].strip()
                elif txt.startswith(("关键词：", "关键词:", "主题词：", "主题词:")):
                    keywords = (
                        (keywords + "; " + txt.split("：", 1)[-1].split(":", 1)[-1].strip())
                        .strip("; ")
                    )
            if not abstract:
                for tag in soup.find_all(
                    string=lambda s: s and s.strip() in ("摘要：", "摘要:", "摘要")
                ):
                    raw_p = tag.parent.parent.get_text(" ", strip=True)
                    if raw_p.startswith(("摘要：", "摘要:")) and len(raw_p) > 10:
                        abstract = raw_p[3:].strip()
                        break
            full_txt = soup.get_text(" ", strip=True)
            m_doi = re.search(r"DOI[：:\s]+(10\.\d{4,9}/[^\s，。；;]+)", full_txt, re.I)
            if m_doi:
                doi = clean_doi(m_doi.group(1))
            if not year:
                m_y2 = re.search(r"\b(19\d{2}|20[0-2]\d)\b", citation or full_txt)
                if m_y2:
                    year = m_y2.group(1)
            payload = {
                "sinomed_id": ui,
                "abstract": clean_ws(abstract),
                "doi": doi,
                "keywords": clean_ws(keywords),
                "journal": clean_ws(journal),
                "year": year,
                "detail_status": "ok",
            }
            detail_cache_dir.mkdir(parents=True, exist_ok=True)
            cfile.write_bytes(
                gzip.compress(
                    json.dumps(payload, ensure_ascii=False).encode("utf-8"), mtime=0
                )
            )
            return payload
        except Exception as exc:
            if attempt == 2:
                return {
                    "sinomed_id": ui,
                    "abstract": "",
                    "doi": "",
                    "keywords": "",
                    "journal": clean_ws(journal),
                    "year": year,
                    "detail_status": type(exc).__name__,
                }
            time.sleep(1.0 * (attempt + 1))
    return {"sinomed_id": ui, "abstract": "", "doi": "", "keywords": "", "journal": "", "year": year}


def fetch_all_sinomed(
    cache_dir: Path, refresh: bool = False, offline: bool = False
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    raw_stubs_by_query: List[Tuple[str, Dict[str, str]]] = []
    unique_stubs: Dict[str, Dict[str, str]] = {}
    logs: List[Dict[str, Any]] = []

    for qid, qstr in SINOMED_QUERIES.items():
        try:
            rows, rlog = _fetch_sinomed_single_query(
                qid, qstr, cache_dir, refresh=refresh, offline=offline
            )
            print(
                f"        [SinoMed {qid}] -> {len(rows)} records (stated {rlog['stated_hits']})",
                flush=True,
            )
            logs.append(rlog)
            for r in rows:
                raw_stubs_by_query.append((qid, r))
                unique_stubs.setdefault(r["sinomed_id"], r)
        except Exception as exc:
            print(f"        [WARN] SinoMed {qid} failed: {exc}", flush=True)
            logs.append(
                {
                    "database": "SinoMed",
                    "query_id": qid,
                    "query": qstr,
                    "run_start_utc": utc_now(),
                    "run_end_utc": utc_now(),
                    "stated_hits": 0,
                    "retrieved_records": 0,
                    "pages": 0,
                    "status": f"error:{type(exc).__name__}",
                    "url": SINOMED_SEARCH_URL,
                }
            )

    # Also ensure any frozen SinoMed baseline records from denovo_review/china/records.csv are retained
    import csv as _csv

    frozen_sino = cache_dir.parents[2] / "denovo_review/china/records.csv"
    frozen_meta: Dict[str, Dict[str, str]] = {}
    if frozen_sino.exists():
        with frozen_sino.open(encoding="utf-8-sig", newline="") as fh:
            for fr in _csv.DictReader(fh):
                ui = (fr.get("source_id") or "").strip()
                if ui:
                    frozen_meta[ui] = fr
                    if ui not in unique_stubs:
                        unique_stubs[ui] = {
                            "sinomed_id": ui,
                            "title": fr.get("title", ""),
                            "alt_title": fr.get("english_title", ""),
                            "authors": fr.get("authors", ""),
                            "citation": fr.get("citation", ""),
                            "url": fr.get("url", f"https://www.sinomed.ac.cn/zh/detail.do?ui={ui}"),
                        }
                        raw_stubs_by_query.append(("S_FROZEN_BASELINE", unique_stubs[ui]))

    detail_dir = cache_dir / "sinomed" / "details"
    details_map: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        futs = {
            pool.submit(_fetch_sinomed_detail, stub, detail_dir, False, offline): ui
            for ui, stub in unique_stubs.items()
        }
        for fut in concurrent.futures.as_completed(futs):
            ui = futs[fut]
            det = fut.result()
            if ui in frozen_meta:
                if not det.get("doi") and frozen_meta[ui].get("doi"):
                    det["doi"] = clean_doi(frozen_meta[ui]["doi"])
                if not det.get("year") and frozen_meta[ui].get("publication_year"):
                    det["year"] = frozen_meta[ui]["publication_year"]
            details_map[ui] = det

    # Emit one record per unique SinoMed ID, recording all matching query IDs
    qids_per_ui: Dict[str, List[str]] = {}
    for qid, r in raw_stubs_by_query:
        qids_per_ui.setdefault(r["sinomed_id"], [])
        if qid not in qids_per_ui[r["sinomed_id"]]:
            qids_per_ui[r["sinomed_id"]].append(qid)

    records: List[Dict[str, str]] = []
    for ui in sorted(unique_stubs):
        stub = unique_stubs[ui]
        det = details_map.get(ui, {})
        rec = make_empty_record()
        rec.update(
            source_db="SinoMed",
            query_id="|".join(qids_per_ui.get(ui, [])),
            source_record_id=ui,
            sinomed_id=ui,
            title=clean_ws(stub.get("title", "")),
            alt_title=clean_ws(stub.get("alt_title", "")),
            authors=clean_ws(stub.get("authors", "")),
            journal=det.get("journal", "") or clean_ws(stub.get("citation", "")),
            year=det.get("year", ""),
            doi=det.get("doi", ""),
            doc_type_raw="期刊",
            language_raw="zh",
            abstract=det.get("abstract", ""),
            keywords=det.get("keywords", ""),
            url=stub.get("url", ""),
        )
        records.append(rec)

    return records, logs


# ---------------------------------------------------------------------------
# 6. Chinese Medical Association Journal TOC Scanner (2024–2026)
# ---------------------------------------------------------------------------
def fetch_cma_journal_tocs(
    cache_dir: Path, refresh: bool = False
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    t0 = utc_now()
    toc_dir = cache_dir / "cma_toc"
    records: List[Dict[str, str]] = []
    try:
        idx_raw, idx_url, _ = cached_http_get(
            ZHYFYXZZ_CATALOG_URL, None, toc_dir / "index.html.gz", refresh=refresh, timeout=25
        )
        soup = BeautifulSoup(idx_raw, "html.parser")
        issue_links: List[Tuple[str, str]] = []
        seen_u = set()
        for a in soup.select("a[href]"):
            label = a.get_text("", strip=True)
            m = re.match(r"(202[456])年\d+卷\d+期", label)
            if m:
                u = urljoin(ZHYFYXZZ_CATALOG_URL, a["href"])
                if u not in seen_u:
                    seen_u.add(u)
                    issue_links.append((m.group(1), u))

        seen_cma: set[str] = set()
        for idx, (yr, u) in enumerate(sorted(issue_links)):
            iraw, _, _ = cached_http_get(
                u, None, toc_dir / f"issue_{idx:03d}.html.gz", refresh=refresh, timeout=25
            )
            isoup = BeautifulSoup(iraw, "html.parser")
            for a in isoup.select("a[href]"):
                title = clean_ws(a.get_text("", strip=True))
                href = urljoin(u, a["href"])
                if (
                    any(k in title for k in ("百日咳", "百白破"))
                    and "/cmaid/" in href
                ):
                    cmaid = href.split("/cmaid/", 1)[-1].strip("/")
                    if cmaid in seen_cma:
                        continue
                    seen_cma.add(cmaid)
                    rec = make_empty_record()
                    rec.update(
                        source_db="CMA_Journal_TOC",
                        query_id="CMA_ZHYFYXZZ_2024_2026",
                        source_record_id=f"cma:{cmaid}",
                        title=title,
                        journal="中华预防医学杂志",
                        year=yr,
                        doc_type_raw="期刊",
                        language_raw="zh",
                        url=href,
                    )
                    records.append(rec)

        return records, {
            "database": "CMA_Journal_TOC",
            "query_id": "CMA_ZHYFYXZZ_2024_2026",
            "query": "《中华预防医学杂志》2024–2026已发布卷期目录题名含百日咳/百白破",
            "run_start_utc": t0,
            "run_end_utc": utc_now(),
            "stated_hits": len(records),
            "retrieved_records": len(records),
            "pages": len(issue_links),
            "status": "ok",
            "url": idx_url,
        }
    except Exception as exc:
        return [], {
            "database": "CMA_Journal_TOC",
            "query_id": "CMA_ZHYFYXZZ_2024_2026",
            "query": "《中华预防医学杂志》2024–2026已发布卷期目录题名含百日咳/百白破",
            "run_start_utc": t0,
            "run_end_utc": utc_now(),
            "stated_hits": 0,
            "retrieved_records": 0,
            "pages": 0,
            "status": f"error:{type(exc).__name__}",
            "url": ZHYFYXZZ_CATALOG_URL,
        }


# ---------------------------------------------------------------------------
# 7. PubScholar (中国科学院公益学术平台 https://pubscholar.cn) Portal & ChinaXiv Check
# ---------------------------------------------------------------------------
PUBSCHOLAR_WEB_URL = "https://pubscholar.cn/"


def fetch_pubscholar_portal(
    cache_dir: Path, refresh: bool = False, offline: bool = False
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    """
    Retrieves CAS PubScholar (https://pubscholar.cn) search results:
      1. Reads cached CDP JSON (`raw_cache/pubscholar/{qid}_cdp.json.gz`) if present.
      2. If not cached (or `refresh=True`) and local headless Chromium CDP
         (`http://127.0.0.1:9222`) is active, renders PubScholar's Vue search UI
         and extracts up to 3 pages of bibliographic items per query (strictly
         halting if any CAPTCHA/verification gate is detected).
      3. Otherwise falls back to polite SSR check + `PubScholar_Export` files.
    """
    ps_dir = cache_dir / "pubscholar"
    ps_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, str]] = []
    logs: List[Dict[str, Any]] = []
    cdp_ready = False if offline else check_cdp_available("http://127.0.0.1:9222")

    def _items_to_records(qid: str, items: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        out_recs: List[Dict[str, str]] = []
        for idx, it in enumerate(items, start=1):
            t = clean_ws(str(it.get("title") or ""))
            t = re.sub(r"\s*「[^」]{1,25}」\s*", " ", t).strip()
            abs_s = clean_ws(str(it.get("abstract") or ""))
            abs_s = re.sub(r"^(?:引用\s*|翻译\s*)+", "", abs_s).strip()
            if not t:
                continue
            # Guard against unfiltered explore feed items
            if not any(
                kw in f"{t} {abs_s}".lower()
                for kw in ("百日咳", "百白破", "pertussis", "whooping cough", "bordetella")
            ):
                continue
            j_str = clean_ws(str(it.get("journal") or ""))
            yr_str = clean_ws(str(it.get("year") or ""))
            m_jyr = re.search(r"》\s*((?:19|20)\d{2})\b", f"{j_str} {abs_s}")
            if m_jyr:
                yr_str = m_jyr.group(1)
            j_str = re.sub(r"^《|》.*$", "", j_str).strip() or j_str
            doi = clean_doi(str(it.get("doi") or ""))
            href = clean_ws(str(it.get("url") or ""))
            rec = make_empty_record()
            rec.update(
                source_db="PubScholar",
                query_id=qid,
                source_record_id=f"ps:{qid}:{idx}:{sha256_bytes((href or t).encode())[:10]}",
                title=t,
                authors=clean_ws(str(it.get("authors") or "")),
                journal=j_str,
                year=yr_str,
                doi=doi,
                doc_type_raw=clean_ws(str(it.get("type") or "期刊论文")),
                language_raw="zh" if re.search(r"[\u4e00-\u9fff]", t) else "en",
                abstract=abs_s,
                url=href or (f"https://doi.org/{doi}" if doi else ""),
            )
            out_recs.append(rec)
        return out_recs

    for qid, qstr in PUBSCHOLAR_QUERIES.items():
        t0 = utc_now()
        cdp_cache = ps_dir / f"{qid}_cdp.json.gz"

        # 1. Cached CDP JSON
        if cdp_cache.exists() and not refresh:
            payload = json.loads(gzip.decompress(cdp_cache.read_bytes()).decode("utf-8"))
            items = payload.get("items") or []
            meta = payload.get("meta") or {}
            q_recs = _items_to_records(qid, items)
            records.extend(q_recs)
            logs.append(
                {
                    "database": "PubScholar",
                    "query_id": qid,
                    "query": qstr,
                    "run_start_utc": t0,
                    "run_end_utc": utc_now(),
                    "stated_hits": int(meta.get("stated_hits", len(q_recs))),
                    "retrieved_records": len(q_recs),
                    "pages": int(meta.get("pages", 1)),
                    "status": f"{meta.get('status', 'ok_cdp_rendered')}_cached",
                    "url": meta.get("url", PUBSCHOLAR_WEB_URL),
                }
            )
            continue

        # 2. Live headless Chromium CDP (`http://127.0.0.1:9222`)
        if cdp_ready and not offline:
            try:
                items, meta = search_pubscholar_via_cdp(
                    qid, qstr, max_pages=5, cdp_http="http://127.0.0.1:9222"
                )
                cdp_cache.write_bytes(
                    gzip.compress(
                        json.dumps({"meta": meta, "items": items}, ensure_ascii=False, indent=2).encode(
                            "utf-8"
                        ),
                        mtime=0,
                    )
                )
                q_recs = _items_to_records(qid, items)
                records.extend(q_recs)
                print(
                    f"        [PubScholar CDP {qid}] -> {len(q_recs)} records (stated {meta.get('stated_hits', 0)}, status={meta.get('status')})",
                    flush=True,
                )
                logs.append(
                    {
                        "database": "PubScholar",
                        "query_id": qid,
                        "query": qstr,
                        "run_start_utc": t0,
                        "run_end_utc": utc_now(),
                        "stated_hits": int(meta.get("stated_hits", len(q_recs))),
                        "retrieved_records": len(q_recs),
                        "pages": int(meta.get("pages", 1)),
                        "status": meta.get("status", "ok_cdp_rendered"),
                        "url": meta.get("url", PUBSCHOLAR_WEB_URL),
                    }
                )
                continue
            except Exception as exc:
                print(f"        [WARN] PubScholar CDP {qid} error: {exc}", flush=True)

        # 3. Fallback SSR / offline check
        try:
            if offline and not (ps_dir / f"{qid}.html.gz").exists():
                logs.append(
                    {
                        "database": "PubScholar",
                        "query_id": qid,
                        "query": qstr,
                        "run_start_utc": t0,
                        "run_end_utc": utc_now(),
                        "stated_hits": 0,
                        "retrieved_records": 0,
                        "pages": 0,
                        "status": "skipped_offline",
                        "url": PUBSCHOLAR_WEB_URL,
                    }
                )
                continue
            raw, final_url, _ = cached_http_get(
                PUBSCHOLAR_WEB_URL,
                {"q": qstr},
                ps_dir / f"{qid}.html.gz",
                refresh=refresh,
                timeout=25,
                expect_non_html=False,
                sleep_sec=0.3,
            )
            soup = BeautifulSoup(raw, "html.parser")
            txt = soup.get_text(" ", strip=True)
            status = (
                "human_verification_gate_use_export"
                if any(k in txt for k in ("人机校验", "验证码", "captcha", "verify you are human"))
                else "spa_client_rendered_use_pubscholar_export"
            )
            logs.append(
                {
                    "database": "PubScholar",
                    "query_id": qid,
                    "query": qstr,
                    "run_start_utc": t0,
                    "run_end_utc": utc_now(),
                    "stated_hits": 0,
                    "retrieved_records": 0,
                    "pages": 1,
                    "status": status,
                    "url": final_url,
                }
            )
        except Exception as exc:
            logs.append(
                {
                    "database": "PubScholar",
                    "query_id": qid,
                    "query": qstr,
                    "run_start_utc": t0,
                    "run_end_utc": utc_now(),
                    "stated_hits": 0,
                    "retrieved_records": 0,
                    "pages": 0,
                    "status": f"error:{type(exc).__name__}",
                    "url": PUBSCHOLAR_WEB_URL,
                }
            )

    return records, logs


# ---------------------------------------------------------------------------
# Master Live / Cached Fetch Orchestrator
# ---------------------------------------------------------------------------
def fetch_all_online_sources(
    cache_dir: Path, refresh: bool = False, offline: bool = False
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    all_records: List[Dict[str, str]] = []
    all_logs: List[Dict[str, Any]] = []

    def _safe_run(db_name: str, qid: str, qstr: str, fn, *args) -> None:
        t0 = utc_now()
        try:
            recs, rlog = fn(*args)
            print(
                f"        -> {len(recs)} records (stated {rlog.get('stated_hits', len(recs))})",
                flush=True,
            )
            all_records.extend(recs)
            all_logs.append(rlog)
        except Exception as exc:
            print(f"        [WARN] {db_name} {qid} failed: {exc}", flush=True)
            all_logs.append(
                {
                    "database": db_name,
                    "query_id": qid,
                    "query": qstr,
                    "run_start_utc": t0,
                    "run_end_utc": utc_now(),
                    "stated_hits": 0,
                    "retrieved_records": 0,
                    "pages": 0,
                    "status": f"error:{type(exc).__name__}:{str(exc)[:120]}",
                    "url": "",
                }
            )

    # 1. PubMed (Global + China supplement)
    for qid, qfn in [
        ("E1_PUBMED_GLOBAL", build_pubmed_global_query),
        ("E2_PUBMED_CHINA_SUPP", build_pubmed_china_supplement_query),
    ]:
        qstr = qfn()
        print(f"[fetch] Running PubMed {qid} ...", flush=True)
        _safe_run("PubMed", qid, qstr, fetch_pubmed_query, qid, qstr, cache_dir, refresh)

    # 2. Europe PMC (Global + China supplement)
    for qid, qfn in [
        ("E3_EPMC_GLOBAL", build_epmc_global_query),
        ("E4_EPMC_CHINA_SUPP", build_epmc_china_supplement_query),
    ]:
        qstr = qfn()
        print(f"[fetch] Running Europe PMC {qid} ...", flush=True)
        _safe_run("Europe PMC", qid, qstr, fetch_epmc_query, qid, qstr, cache_dir, refresh)

    # 3. OpenAlex (English Global + China + Native Chinese)
    for qid, spec in OPENALEX_QUERIES.items():
        fstr = spec["filter"]
        print(f"[fetch] Running OpenAlex {qid} ...", flush=True)
        _safe_run("OpenAlex", qid, fstr, fetch_openalex_query, qid, fstr, cache_dir, refresh)

    # 4. Crossref (Chinese & recent English DOIs)
    for qid, spec in CROSSREF_QUERIES.items():
        print(f"[fetch] Running Crossref {qid} ...", flush=True)
        _safe_run(
            "Crossref",
            qid,
            json.dumps(spec, ensure_ascii=False),
            fetch_crossref_query,
            qid,
            spec,
            cache_dir,
            refresh,
        )

    # 5. SinoMed (S01-S06 + detail abstracts)
    print("[fetch] Running SinoMed S01–S06 + abstract details ...", flush=True)
    try:
        sino_recs, sino_logs = fetch_all_sinomed(
            cache_dir, refresh=refresh, offline=offline
        )
        print(
            f"        -> {len(sino_recs)} unique SinoMed records with details",
            flush=True,
        )
        all_records.extend(sino_recs)
        all_logs.extend(sino_logs)
    except Exception as exc:
        print(f"        [WARN] SinoMed failed: {exc}", flush=True)
        all_logs.append(
            {
                "database": "SinoMed",
                "query_id": "S01_S06",
                "query": "SinoMed S01-S06",
                "run_start_utc": utc_now(),
                "run_end_utc": utc_now(),
                "stated_hits": 0,
                "retrieved_records": 0,
                "pages": 0,
                "status": f"error:{type(exc).__name__}:{str(exc)[:120]}",
                "url": SINOMED_SEARCH_URL,
            }
        )

    # 6. CMA Journal TOCs (2024-2026)
    print("[fetch] Scanning CMA 《中华预防医学杂志》 2024–2026 TOCs ...", flush=True)
    cma_recs, cma_log = fetch_cma_journal_tocs(cache_dir, refresh=refresh)
    print(f"        -> {len(cma_recs)} CMA TOC records ({cma_log['status']})", flush=True)
    all_records.extend(cma_recs)
    all_logs.append(cma_log)

    # 7. PubScholar (CAS 公益学术平台 https://pubscholar.cn)
    print("[fetch] Checking CAS PubScholar (pubscholar.cn) PS1–PS4 ...", flush=True)
    ps_recs, ps_logs = fetch_pubscholar_portal(
        cache_dir, refresh=refresh, offline=offline
    )
    print(
        f"        -> {len(ps_recs)} PubScholar records ({ps_logs[0]['status'] if ps_logs else 'n/a'})",
        flush=True,
    )
    all_records.extend(ps_recs)
    all_logs.extend(ps_logs)

    return all_records, all_logs
