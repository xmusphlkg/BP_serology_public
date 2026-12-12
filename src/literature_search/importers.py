#!/usr/bin/env python3
"""
importers.py
============
Parsers for local bibliographic workbooks and batch exports:
  1. Wanfang multi-section `.xlsx` exports (e.g., `*@WanFangdata.xlsx`)
  2. Legacy `data/serology/workbooks/search.xlsx` (`CNKI`, `Wanfang`, `Weipu`, `NSTL`, `Pubmed`),
     preserving exact legacy IDs (`CNKI-*`, `WF-*`, `VP-*`, `NSTL-*`, `PM-*`)
  3. Generic drop-in manual exports in `manual_exports/`:
       - CNKI `.xlsx` / `.txt` (NoteExpress/EndNote/RefWorks tags)
       - VIP (Weipu) `.xlsx`
       - Web of Science / Embase / Scopus `.ris`, `.csv`, `.tsv`
  4. Citation-chasing benchmark cross-reference from `denovo_review/primary/referral_review.csv`
     (`Ma2026` 164 records + `Zhu2024` 39 records) so grey-literature theses/proceedings
     not indexed in public APIs are also captured and audited.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openpyxl import load_workbook

from .fetchers import clean_doi, clean_ws, make_empty_record


def _cell_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return clean_ws(str(val))


def _extract_year(*candidates: Any) -> str:
    for c in candidates:
        s = _cell_str(c)
        if not s:
            continue
        m = re.search(r"\b(19[5-9]\d|20[0-2]\d)\b", s)
        if m:
            return m.group(1)
    return ""


# ---------------------------------------------------------------------------
# 1. Wanfang Data Batch Export (.xlsx) Parser
# ---------------------------------------------------------------------------
WANFANG_SECTIONS = {"期刊", "学位", "会议", "专利", "科技报告", "成果", "标准", "法规"}


def parse_wanfang_export_xlsx(path: Path) -> List[Dict[str, str]]:
    wb = load_workbook(path, read_only=True, data_only=True)
    records: List[Dict[str, str]] = []
    try:
        for sname in wb.sheetnames:
            ws = wb[sname]
            current_section = "期刊"
            header_map: Dict[str, int] = {}
            for row_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
                vals = [_cell_str(v) for v in row]
                if not any(vals):
                    continue
                if vals[0] in WANFANG_SECTIONS and not any(vals[1:]):
                    current_section = vals[0]
                    continue
                if "题名" in vals and ("作者" in vals or "序号" in vals):
                    header_map = {h: i for i, h in enumerate(vals) if h}
                    continue
                if not header_map:
                    # Fallback standard Wanfang export column layout:
                    # [0:'', 1:'序号', 2:'作者', 3:'题名', 4:'刊名', 5:'年', 6:'卷', 7:'期', 8:'页码', 9:'DOI']
                    header_map = {
                        "序号": 1,
                        "作者": 2,
                        "题名": 3,
                        "刊名": 4,
                        "年": 5,
                        "卷": 6,
                        "期": 7,
                        "页码": 8,
                        "DOI": 9,
                    }

                def get_col(name: str) -> str:
                    idx = header_map.get(name)
                    if idx is None or idx >= len(vals):
                        return ""
                    return vals[idx]

                title = get_col("题名")
                if not title or title == "题名":
                    continue
                seq = get_col("序号") or str(row_idx)
                yr = _extract_year(get_col("年"), get_col("期"), get_col("刊名"))
                issue = get_col("期")
                if issue == yr:
                    issue = ""
                doi = clean_doi(get_col("DOI"))

                rec = make_empty_record()
                rec.update(
                    source_db="Wanfang_Export",
                    query_id=f"WF_XLSX:{path.name}",
                    source_record_id=f"{path.stem}:{current_section}:{seq}",
                    title=title,
                    authors=get_col("作者").rstrip("."),
                    journal=get_col("刊名"),
                    year=yr,
                    volume=get_col("卷"),
                    issue=issue,
                    pages=get_col("页码"),
                    doi=doi,
                    doc_type_raw=current_section,
                    language_raw="zh",
                    abstract=get_col("摘要"),
                    keywords=get_col("关键词"),
                    url=f"https://doi.org/{doi}" if doi else "",
                )
                records.append(rec)
    finally:
        wb.close()
    return records


# ---------------------------------------------------------------------------
# 2. Legacy `data/serology/workbooks/search.xlsx` Parser (Preserves Exact IDs)
# ---------------------------------------------------------------------------
def parse_legacy_search_xlsx(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    wb = load_workbook(path, read_only=True, data_only=True)
    records: List[Dict[str, str]] = []
    sheet_specs = [
        {
            "sheet": "CNKI",
            "prefix": "CNKI",
            "db": "Legacy_CNKI",
            "id": "ID",
            "title": "Title-题名",
            "authors": "Author-作者",
            "journal": "Source-文献来源",
            "year": "Year-年",
            "pub_date": "PubTime-发表时间",
            "volume": "Volume-卷",
            "issue": "Period-期",
            "pages": "PageCount-页码",
            "doi": "DOI-DOI",
            "url": "URL-网址",
            "abstract": "Summary-摘要",
            "keywords": "Keyword-关键词",
            "doc_type": "SrcDatabase-来源库",
            "checks": ["Check1-初筛", "Check2-全文"],
            "lang": "zh",
        },
        {
            "sheet": "Wanfang",
            "prefix": "WF",
            "db": "Legacy_Wanfang",
            "id": "序号",
            "title": "题名",
            "authors": "作者",
            "journal": "刊名",
            "year": "年",
            "volume": "卷",
            "issue": "期",
            "pages": "页码",
            "doi": "DOI",
            "checks": ["Check1-CNKI", "Check2-初筛", "Check3-全文"],
            "lang": "zh",
        },
        {
            "sheet": "Weipu",
            "prefix": "VP",
            "db": "Legacy_VIP",
            "id": "序  号",
            "title": "题\u3000名",
            "authors": "作\u3000者",
            "journal": "刊\u3000名",
            "year": "年",
            "volume": "卷",
            "issue": "期",
            "pages": "页\u3000码",
            "url": "网\u3000址",
            "abstract": "文\u3000摘",
            "keywords": "关键词",
            "checks": ["Check1-CNKI-Wanfang", "Check2-初筛", "Check3-全文"],
            "lang": "zh",
        },
        {
            "sheet": "NSTL",
            "prefix": "NSTL",
            "db": "Legacy_NSTL",
            "id": "id",
            "title": "Title",
            "authors": "Authors",
            "journal": "Journal",
            "year": "Publication year",
            "pub_date": "Date published",
            "volume": "Volume",
            "checks": ["Check1-CNKI-Wanfang-weipu", "Check2-初筛"],
            "lang": "zh",
        },
        {
            "sheet": "Pubmed",
            "prefix": "PM",
            "db": "Legacy_PubMed",
            "id": "id",
            "pmid": "PMID",
            "pmcid": "PMCID",
            "title": "Title",
            "alt_title": "Chinese-title",
            "authors": "Authors",
            "journal": "Journal/Book",
            "year": "Publication Year",
            "pub_date": "Create Date",
            "doi": "DOI",
            "checks": ["Check1-Chinese dataset", "Check2-初筛", "Check3-全文"],
            "lang": "en",
        },
    ]
    try:
        for spec in sheet_specs:
            sname = spec["sheet"]
            if sname not in wb.sheetnames:
                continue
            ws = wb[sname]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue
            headers = [_cell_str(h) for h in rows[0]]
            hmap = {
                h.replace("\u3000", "").replace(" ", "").lower(): idx
                for idx, h in enumerate(headers)
                if h
            }

            def g(r: Tuple[Any, ...], key_name: Optional[str]) -> str:
                if not key_name:
                    return ""
                norm_k = key_name.replace("\u3000", "").replace(" ", "").lower()
                col = hmap.get(norm_k)
                if col is None or col >= len(r):
                    return ""
                return _cell_str(r[col])

            for r_idx, r in enumerate(rows[1:], start=2):
                if not any(_cell_str(x) for x in r):
                    continue
                raw_id = g(r, spec["id"])
                title = g(r, spec["title"])
                if not title:
                    continue
                legacy_key = f"{spec['prefix']}-{raw_id}" if raw_id else f"{spec['prefix']}-row{r_idx}"
                alt_t = g(r, spec.get("alt_title"))
                if alt_t.lower() == "none":
                    alt_t = ""
                pmid = g(r, spec.get("pmid"))
                doi = clean_doi(g(r, spec.get("doi")))
                yr = _extract_year(g(r, spec.get("year")), g(r, spec.get("pub_date")))
                checks_str = " | ".join(
                    f"{ck}={g(r, ck)}" for ck in spec["checks"] if g(r, ck)
                )

                rec = make_empty_record()
                rec.update(
                    source_db=spec["db"],
                    query_id=f"LEGACY_SEARCH_XLSX:{sname}",
                    source_record_id=f"{legacy_key}@row{r_idx}",
                    title=title,
                    alt_title=alt_t,
                    authors=g(r, spec.get("authors")),
                    journal=g(r, spec.get("journal")),
                    year=yr,
                    pub_date=g(r, spec.get("pub_date")),
                    volume=g(r, spec.get("volume")),
                    issue=g(r, spec.get("issue")),
                    pages=g(r, spec.get("pages")),
                    doi=doi,
                    pmid=pmid if pmid.isdigit() else "",
                    pmcid=g(r, spec.get("pmcid")),
                    doc_type_raw=g(r, spec.get("doc_type")) or "期刊",
                    language_raw=spec["lang"],
                    abstract=g(r, spec.get("abstract")),
                    keywords=g(r, spec.get("keywords")),
                    url=g(r, spec.get("url"))
                    or (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid.isdigit() else ""),
                    legacy_search_xlsx_id=legacy_key,
                    legacy_screen_status=checks_str,
                )
                records.append(rec)
    finally:
        wb.close()
    return records


# ---------------------------------------------------------------------------
# 3. Drop-In Manual Exports Parser (CNKI / VIP / RIS / CSV / Tagged TXT)
# ---------------------------------------------------------------------------
def parse_ris_file(path: Path) -> List[Dict[str, str]]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    records: List[Dict[str, str]] = []
    cur: Dict[str, List[str]] = {}
    last_tag = ""

    def flush_entry(idx: int) -> None:
        if not cur:
            return
        title = " ".join(cur.get("TI") or cur.get("T1") or [])
        if not title:
            return
        doi = clean_doi(" ".join(cur.get("DO") or []))
        yr = _extract_year(" ".join(cur.get("PY") or cur.get("Y1") or cur.get("DA") or []))
        sp = " ".join(cur.get("SP") or [])
        ep = " ".join(cur.get("EP") or [])
        pages = f"{sp}-{ep}".strip("-")
        rec = make_empty_record()
        rec.update(
            source_db="Manual_RIS_Export",
            query_id=f"RIS:{path.name}",
            source_record_id=f"{path.stem}:{idx}",
            title=clean_ws(title),
            alt_title=clean_ws(" ".join(cur.get("T2") or []))
            if not (cur.get("JO") or cur.get("JF"))
            else "",
            authors="; ".join(cur.get("AU") or cur.get("A1") or []),
            journal=clean_ws(
                " ".join(cur.get("JO") or cur.get("JF") or cur.get("T2") or [])
            ),
            year=yr,
            volume=clean_ws(" ".join(cur.get("VL") or [])),
            issue=clean_ws(" ".join(cur.get("IS") or [])),
            pages=pages,
            doi=doi,
            pmid=clean_ws(" ".join(cur.get("AN") or []))
            if clean_ws(" ".join(cur.get("AN") or [])).isdigit()
            else "",
            doc_type_raw=clean_ws(" ".join(cur.get("TY") or [])),
            language_raw=clean_ws(" ".join(cur.get("LA") or [])),
            abstract=clean_ws(" ".join(cur.get("AB") or cur.get("N2") or [])),
            keywords="; ".join(cur.get("KW") or []),
            url=clean_ws(" ".join(cur.get("UR") or cur.get("L1") or [])),
        )
        records.append(rec)

    entry_idx = 0
    for line in text.splitlines():
        m = re.match(r"^([A-Z0-9]{2})\s+-\s?(.*)$", line)
        if m:
            tag, val = m.group(1), m.group(2).strip()
            if tag == "TY":
                if cur:
                    entry_idx += 1
                    flush_entry(entry_idx)
                cur = {"TY": [val]}
            elif tag == "ER":
                entry_idx += 1
                flush_entry(entry_idx)
                cur = {}
            else:
                cur.setdefault(tag, []).append(val)
            last_tag = tag
        elif line.strip() and last_tag and cur:
            cur[last_tag][-1] += " " + line.strip()
    if cur:
        entry_idx += 1
        flush_entry(entry_idx)
    return records


def parse_cnki_or_vip_xlsx(path: Path) -> List[Dict[str, str]]:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    if not rows:
        return []
    first_vals = [_cell_str(x) for x in rows[0]]
    # Check if it's actually a Wanfang multi-section file
    if first_vals and first_vals[0] in WANFANG_SECTIONS:
        return parse_wanfang_export_xlsx(path)

    hmap = {h: i for i, h in enumerate(first_vals) if h}

    def pick(r: Tuple[Any, ...], *names: str) -> str:
        for nm in names:
            for h, idx in hmap.items():
                if nm.lower() in h.replace("\u3000", "").replace(" ", "").lower():
                    if idx < len(r) and _cell_str(r[idx]):
                        return _cell_str(r[idx])
        return ""

    db_label = (
        "CNKI_Export"
        if any("Title-题名" in h or "SrcDatabase" in h for h in first_vals)
        else "VIP_Export"
        if any("文\u3000摘" in h or "维普" in path.name.lower() for h in first_vals)
        else "Manual_XLSX_Export"
    )
    out: List[Dict[str, str]] = []
    for idx, r in enumerate(rows[1:], start=1):
        title = pick(r, "Title-题名", "题名", "title")
        if not title:
            continue
        doi = clean_doi(pick(r, "DOI"))
        yr = _extract_year(pick(r, "Year-年", "年", "PubTime", "发表时间", "year"))
        rec = make_empty_record()
        rec.update(
            source_db=db_label,
            query_id=f"XLSX:{path.name}",
            source_record_id=f"{path.stem}:{idx}",
            title=title,
            authors=pick(r, "Author-作者", "作者", "author"),
            journal=pick(r, "Source-文献来源", "刊名", "journal", "source"),
            year=yr,
            pub_date=pick(r, "PubTime-发表时间", "发表时间"),
            volume=pick(r, "Volume-卷", "卷", "volume"),
            issue=pick(r, "Period-期", "期", "issue"),
            pages=pick(r, "PageCount-页码", "页码", "pages"),
            doi=doi,
            doc_type_raw=pick(r, "SrcDatabase-来源库") or "期刊",
            language_raw="zh",
            abstract=pick(r, "Summary-摘要", "文摘", "摘要", "abstract"),
            keywords=pick(r, "Keyword-关键词", "关键词", "keywords"),
            url=pick(r, "URL-网址", "网址", "url"),
        )
        out.append(rec)
    return out


def parse_bibtex_file(path: Path) -> List[Dict[str, str]]:
    """Parse BibTeX (.bib) exports (e.g., exported from PubScholar / Zotero / JabRef)."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    out: List[Dict[str, str]] = []
    db_label = (
        "PubScholar_Export"
        if "pubscholar" in path.name.lower()
        else "Manual_BibTeX_Export"
    )
    entries = re.split(r"(?=@\w+\s*\{)", text)
    for idx, ent in enumerate(entries, start=1):
        ent = ent.strip()
        if not ent.startswith("@"):
            continue
        m_type = re.match(r"^@(\w+)\s*\{\s*([^,]*),", ent)
        entry_type = m_type.group(1).lower() if m_type else "article"
        cite_key = m_type.group(2).strip() if m_type else str(idx)
        fields: Dict[str, str] = {}
        for fm in re.finditer(
            r"(\w+)\s*=\s*(?:\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}|\"([^\"]*)\"|(\d+))",
            ent,
            re.S,
        ):
            k = fm.group(1).lower()
            v = fm.group(2) if fm.group(2) is not None else (fm.group(3) if fm.group(3) is not None else fm.group(4) or "")
            fields[k] = clean_ws(v.replace("{", "").replace("}", ""))
        title = fields.get("title", "")
        if not title:
            continue
        doi = clean_doi(fields.get("doi", ""))
        yr = _extract_year(fields.get("year", ""), fields.get("date", ""))
        rec = make_empty_record()
        rec.update(
            source_db=db_label,
            query_id=f"BIB:{path.name}",
            source_record_id=f"{path.stem}:{cite_key}",
            title=title,
            authors=fields.get("author", "").replace(" and ", "; "),
            journal=fields.get("journal", "") or fields.get("booktitle", "") or fields.get("school", ""),
            year=yr,
            volume=fields.get("volume", ""),
            issue=fields.get("number", ""),
            pages=fields.get("pages", ""),
            doi=doi,
            pmid=fields.get("pmid", "") if fields.get("pmid", "").isdigit() else "",
            doc_type_raw=entry_type,
            language_raw=fields.get("language", "") or ("zh" if re.search(r"[\u4e00-\u9fff]", title) else "en"),
            abstract=fields.get("abstract", ""),
            keywords=fields.get("keywords", ""),
            url=fields.get("url", "") or (f"https://doi.org/{doi}" if doi else ""),
        )
        out.append(rec)
    return out


def parse_csv_or_json_export(path: Path) -> List[Dict[str, str]]:
    """Parse CSV/TSV/JSON bibliographic exports (including PubScholar / Zotero CSV or JSON)."""
    import json as _json

    db_label = (
        "PubScholar_Export"
        if "pubscholar" in path.name.lower()
        else "Manual_CSV_JSON_Export"
    )
    out: List[Dict[str, str]] = []
    if path.suffix.lower() == ".json":
        payload = _json.loads(path.read_text(encoding="utf-8-sig"))
        items = payload if isinstance(payload, list) else (payload.get("items") or payload.get("data") or payload.get("records") or [])
        for idx, it in enumerate(items, start=1):
            if not isinstance(it, dict):
                continue
            title = clean_ws(str(it.get("title") or it.get("题名") or it.get("zhTitle") or it.get("enTitle") or ""))
            if not title:
                continue
            alt_t = clean_ws(str(it.get("enTitle") or it.get("alt_title") or ""))
            if alt_t == title:
                alt_t = ""
            authors_raw = it.get("authors") or it.get("author") or it.get("creator") or ""
            if isinstance(authors_raw, list):
                authors_str = "; ".join(
                    (f"{a.get('family','')} {a.get('given','')}".strip() or str(a.get("name", "")))
                    if isinstance(a, dict)
                    else str(a)
                    for a in authors_raw
                )
            else:
                authors_str = clean_ws(str(authors_raw))
            doi = clean_doi(str(it.get("doi") or it.get("DOI") or ""))
            yr = _extract_year(it.get("year"), it.get("publishYear"), it.get("pubYear"), it.get("date"))
            rec = make_empty_record()
            rec.update(
                source_db=db_label,
                query_id=f"JSON:{path.name}",
                source_record_id=str(it.get("id") or f"{path.stem}:{idx}"),
                title=title,
                alt_title=alt_t,
                authors=authors_str,
                journal=clean_ws(str(it.get("journal") or it.get("source") or it.get("publicationTitle") or "")),
                year=yr,
                doi=doi,
                doc_type_raw=clean_ws(str(it.get("type") or it.get("resourceType") or "")),
                language_raw="zh" if re.search(r"[\u4e00-\u9fff]", title) else "en",
                abstract=clean_ws(str(it.get("abstract") or it.get("abstractNote") or it.get("summary") or "")),
                keywords=clean_ws(str(it.get("keywords") or "")),
                url=clean_ws(str(it.get("url") or (f"https://doi.org/{doi}" if doi else ""))),
            )
            out.append(rec)
        return out

    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        for idx, r in enumerate(reader, start=1):
            norm_r = {k.strip().lower(): clean_ws(v) for k, v in r.items() if k}
            title = (
                norm_r.get("title")
                or norm_r.get("题名")
                or norm_r.get("item title")
                or norm_r.get("article title")
                or ""
            )
            if not title:
                continue
            doi = clean_doi(norm_r.get("doi") or "")
            yr = _extract_year(
                norm_r.get("publication year"),
                norm_r.get("year"),
                norm_r.get("年"),
                norm_r.get("date"),
            )
            rec = make_empty_record()
            rec.update(
                source_db=db_label,
                query_id=f"CSV:{path.name}",
                source_record_id=f"{path.stem}:{idx}",
                title=title,
                authors=norm_r.get("author") or norm_r.get("authors") or norm_r.get("作者") or "",
                journal=norm_r.get("publication title") or norm_r.get("journal") or norm_r.get("刊名") or norm_r.get("source title") or "",
                year=yr,
                volume=norm_r.get("volume") or norm_r.get("卷") or "",
                issue=norm_r.get("issue") or norm_r.get("期") or "",
                pages=norm_r.get("pages") or norm_r.get("页码") or "",
                doi=doi,
                pmid=norm_r.get("pmid") or "",
                doc_type_raw=norm_r.get("item type") or norm_r.get("document type") or "",
                language_raw=norm_r.get("language") or ("zh" if re.search(r"[\u4e00-\u9fff]", title) else "en"),
                abstract=norm_r.get("abstract note") or norm_r.get("abstract") or norm_r.get("摘要") or "",
                keywords=norm_r.get("manual tags") or norm_r.get("keywords") or norm_r.get("关键词") or "",
                url=norm_r.get("url") or (f"https://doi.org/{doi}" if doi else ""),
            )
            out.append(rec)
    return out


def parse_noteexpress_txt(path: Path) -> List[Dict[str, str]]:
    """Parse CNKI / NoteExpress / EndNote `%T` tagged `.txt` export files."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if "%T " not in text and "{Title}" not in text:
        return []
    out: List[Dict[str, str]] = []
    blocks = re.split(r"\n\s*\n", text.strip())
    for idx, blk in enumerate(blocks, start=1):
        fields: Dict[str, List[str]] = {}
        for line in blk.splitlines():
            m = re.match(r"^%([A-Z0-9])\s+(.*)$", line.strip())
            if m:
                fields.setdefault(m.group(1), []).append(m.group(2).strip())
        title = " ".join(fields.get("T") or [])
        if not title:
            continue
        doi = clean_doi(" ".join(fields.get("R") or []))
        yr = _extract_year(" ".join(fields.get("D") or []))
        rec = make_empty_record()
        rec.update(
            source_db="CNKI_TXT_Export",
            query_id=f"TXT:{path.name}",
            source_record_id=f"{path.stem}:{idx}",
            title=clean_ws(title),
            authors="; ".join(fields.get("A") or []),
            journal=clean_ws(" ".join(fields.get("J") or [])),
            year=yr,
            volume=clean_ws(" ".join(fields.get("V") or [])),
            issue=clean_ws(" ".join(fields.get("N") or [])),
            pages=clean_ws(" ".join(fields.get("P") or [])),
            doi=doi,
            doc_type_raw=clean_ws(" ".join(fields.get("0") or [])) or "期刊",
            language_raw="zh",
            abstract=clean_ws(" ".join(fields.get("X") or [])),
            keywords="; ".join(fields.get("K") or []),
            url=clean_ws(" ".join(fields.get("U") or [])),
        )
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 4. Citation-Chasing Records from Published Reviews (Ma2026 & Zhu2024)
# ---------------------------------------------------------------------------
def load_citation_chasing_records(referral_csv: Path) -> List[Dict[str, str]]:
    if not referral_csv.exists():
        return []
    out: List[Dict[str, str]] = []
    with referral_csv.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("match_status") != "reference_only":
                continue
            orig_t = clean_ws(r.get("original_title", ""))
            en_t = clean_ws(r.get("title", ""))
            primary_t = orig_t or en_t
            alt_t = en_t if orig_t and en_t and orig_t != en_t else ""
            cit = clean_ws(r.get("original_citation", ""))
            loc = clean_ws(r.get("evidence_locator", ""))
            yr = _extract_year(cit, primary_t)
            m_doi = re.search(r"10\.\d{4,9}/[^\s|]+", loc)
            m_pmid = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", loc)
            m_sino = re.search(r"sinomed\.ac\.cn/zh/detail\.do\?ui=(\d+)", loc)
            rec = make_empty_record()
            rec.update(
                source_db="Citation_Chasing_Reviews",
                query_id=f"REVIEW_REF:{r.get('review', '')}",
                source_record_id=r.get("canonical_referral_id", ""),
                title=primary_t,
                alt_title=alt_t,
                authors=cit.split(";")[0].strip() if ";" in cit else "",
                journal=cit,
                year=yr,
                doi=clean_doi(m_doi.group(0)) if m_doi else "",
                pmid=m_pmid.group(1) if m_pmid else "",
                sinomed_id=m_sino.group(1) if m_sino else "",
                doc_type_raw="Citation_Followup",
                language_raw="zh" if re.search(r"[\u4e00-\u9fff]", primary_t) else "en",
                abstract=clean_ws(r.get("reason", "")),
                url=loc.split(" | ")[-1] if "http" in loc else "",
            )
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Master Local Importer Orchestrator
# ---------------------------------------------------------------------------
def ingest_all_local_sources(
    workbooks_dir: Path,
    manual_exports_dir: Path,
    denovo_dir: Path,
    include_legacy_search_xlsx: bool = True,
    include_citation_chasing: bool = True,
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    all_records: List[Dict[str, str]] = []
    logs: List[Dict[str, Any]] = []
    repo_root = Path(__file__).resolve().parents[2]

    def _rel_url(p: Path) -> str:
        try:
            return p.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return p.name

    # 1. Wanfang export files placed directly in data/serology/workbooks/
    for wf_file in sorted(workbooks_dir.glob("*WanFangdata*.xlsx")):
        recs = parse_wanfang_export_xlsx(wf_file)
        print(f"[import] Parsed Wanfang export {wf_file.name}: {len(recs)} records", flush=True)
        all_records.extend(recs)
        logs.append(
            {
                "database": "Wanfang_Export",
                "query_id": f"WF_XLSX:{wf_file.name}",
                "query": f"Local Wanfang batch export ({wf_file.name})",
                "run_start_utc": "",
                "run_end_utc": "",
                "stated_hits": len(recs),
                "retrieved_records": len(recs),
                "pages": 1,
                "status": "ok_local_export",
                "url": _rel_url(wf_file),
            }
        )

    # 2. Any additional manual exports placed in manual_exports_dir
    manual_exports_dir.mkdir(parents=True, exist_ok=True)
    for fpath in sorted(manual_exports_dir.iterdir()):
        if not fpath.is_file() or fpath.name.startswith("."):
            continue
        suf = fpath.suffix.lower()
        recs = []
        if suf == ".xlsx":
            recs = parse_cnki_or_vip_xlsx(fpath)
        elif suf == ".ris":
            recs = parse_ris_file(fpath)
        elif suf == ".bib":
            recs = parse_bibtex_file(fpath)
        elif suf in (".csv", ".tsv", ".json"):
            recs = parse_csv_or_json_export(fpath)
        elif suf == ".txt":
            recs = parse_noteexpress_txt(fpath)
        if recs:
            print(f"[import] Parsed manual export {fpath.name}: {len(recs)} records", flush=True)
            all_records.extend(recs)
            logs.append(
                {
                    "database": recs[0]["source_db"],
                    "query_id": recs[0]["query_id"],
                    "query": f"Manual export file ({fpath.name})",
                    "run_start_utc": "",
                    "run_end_utc": "",
                    "stated_hits": len(recs),
                    "retrieved_records": len(recs),
                    "pages": 1,
                    "status": "ok_local_export",
                    "url": _rel_url(fpath),
                }
            )

    # 3. Legacy search.xlsx (preserves exact CNKI-*, WF-*, VP-*, NSTL-*, PM-* keys)
    if include_legacy_search_xlsx:
        legacy_path = workbooks_dir / "search.xlsx"
        lrecs = parse_legacy_search_xlsx(legacy_path)
        print(f"[import] Loaded legacy search.xlsx baseline: {len(lrecs)} records", flush=True)
        all_records.extend(lrecs)
        logs.append(
            {
                "database": "Legacy_search.xlsx",
                "query_id": "LEGACY_SEARCH_XLSX_ALL",
                "query": "Baseline CNKI/Wanfang/Weipu/NSTL/Pubmed records from search.xlsx",
                "run_start_utc": "",
                "run_end_utc": "",
                "stated_hits": len(lrecs),
                "retrieved_records": len(lrecs),
                "pages": 5,
                "status": "ok_legacy_baseline",
                "url": _rel_url(legacy_path),
            }
        )

    # 4. Citation-chasing follow-up from Ma2026 & Zhu2024 systematic reviews
    if include_citation_chasing:
        ref_csv = denovo_dir / "primary" / "referral_review.csv"
        crecs = load_citation_chasing_records(ref_csv)
        if crecs:
            print(f"[import] Loaded citation-chasing benchmark records: {len(crecs)} records", flush=True)
            all_records.extend(crecs)
            logs.append(
                {
                    "database": "Citation_Chasing_Reviews",
                    "query_id": "MA2026_ZHU2024_REFERRALS",
                    "query": "Citation chasing from Ma et al. (2026) and Zhu et al. (2024) systematic reviews",
                    "run_start_utc": "",
                    "run_end_utc": "",
                    "stated_hits": len(crecs),
                    "retrieved_records": len(crecs),
                    "pages": 1,
                    "status": "ok_citation_followup",
                    "url": _rel_url(ref_csv),
                }
            )

    return all_records, logs
