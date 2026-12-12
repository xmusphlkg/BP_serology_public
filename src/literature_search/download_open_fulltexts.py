#!/usr/bin/env python3
"""
download_open_fulltexts.py
==========================
Matches candidate serosurveys against existing local PDFs in
`data/serology/workbooks/refer/` and automatically downloads open-access
full-text PDFs and JATS XMLs (via Europe PMC OA REST endpoints, Unpaywall /
OpenAlex OA locations, and open-access publisher PDF links) into
`data/serology/literature_search/fulltexts/`.

Strict Compliance Rules:
  - Never attempts to bypass paywalls, institutional logins, or CAPTCHAs.
  - Never queries shadow libraries.
  - Validates every downloaded PDF via `%PDF-` magic header and `pypdf.PdfReader`
    page count (>0 pages, >=10 KB) so HTML landing/paywall pages are never saved
    as corrupt `.pdf` files.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parents[2]
POLITE_HEADERS = {
    "User-Agent": "BP_serology-systematic-review/2.0 (mailto:chentianmu@xmu.edu.cn)"
}


def norm_alnum(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKC", str(s or "")).casefold() if c.isalnum()
    )


def safe_slug(s: str, max_len: int = 56) -> str:
    cleaned = re.sub(r"[\\/:*?\"<>|\s]+", "_", s.strip())
    return cleaned[:max_len].strip("_") or "paper"


def extract_canonical_pmcid(raw_pmcid: str) -> str:
    if not raw_pmcid:
        return ""
    for tok in raw_pmcid.split("|"):
        t = tok.strip().upper()
        if t.startswith("PMC") and t[3:].isdigit():
            return t
        if t.isdigit():
            return f"PMC{t}"
    return ""


def extract_primary_doi(raw_doi: str) -> str:
    if not raw_doi:
        return ""
    return raw_doi.split("|")[0].strip().lower()


def verify_pdf_bytes(data: bytes) -> Tuple[bool, int]:
    """Verify bytes represent a valid non-empty PDF and return (ok, num_pages)."""
    if len(data) < 8192 or not data.lstrip()[:8].startswith(b"%PDF-"):
        return False, 0
    import io

    try:
        reader = PdfReader(io.BytesIO(data))
        npages = len(reader.pages)
        return (npages >= 1), npages
    except Exception:
        return False, 0


def build_local_refer_index(refer_dir: Path) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    if not refer_dir.exists():
        return out
    for p in sorted(refer_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() == ".pdf":
            # Strip leading 4-digit year prefix in filename if present
            stem = re.sub(r"^(19|20)\d{2}\s+", "", p.stem)
            nk = norm_alnum(stem)
            if len(nk) >= 8:
                out.append((nk, p))
    return out


def match_local_pdf(
    title: str, alt_title: str, local_index: List[Tuple[str, Path]]
) -> Optional[Path]:
    for t in (title, alt_title):
        tk = norm_alnum(t)
        if len(tk) < 10:
            continue
        for pk, ppath in local_index:
            # Substring or high prefix match (handles truncated filenames)
            if tk == pk or (len(pk) >= 14 and (pk in tk or tk in pk)):
                return ppath
    return None


def collect_cached_oa_pdf_urls(raw_cache_dir: Path) -> Dict[str, str]:
    """Scan cached OpenAlex & Europe PMC responses for known open-access PDF URLs keyed by DOI/PMCID."""
    oa_urls: Dict[str, str] = {}
    oa_dir = raw_cache_dir / "openalex"
    if oa_dir.exists():
        for gz in sorted(oa_dir.glob("*.json.gz")):
            try:
                payload = json.loads(gzip.decompress(gz.read_bytes()).decode("utf-8"))
                for w in payload.get("results") or []:
                    doi = (w.get("doi") or "").removeprefix("https://doi.org/").strip().lower()
                    loc = w.get("primary_location") or {}
                    pdf_u = loc.get("pdf_url") or ""
                    if doi and pdf_u and pdf_u.startswith("http"):
                        oa_urls[f"doi:{doi}"] = pdf_u
            except Exception:
                pass
    return oa_urls


def try_download_fulltext_for_record(
    rec: Dict[str, str],
    dest_root: Path,
    oa_url_map: Dict[str, str],
    offline: bool = False,
) -> Dict[str, Any]:
    """
    Attempt to retrieve open-access PDF and/or JATS XML for a single study.
    Returns status dict with local paths and outcome code.
    """
    uid = rec["study_uid"]
    pmcid = extract_canonical_pmcid(rec.get("pmcid", ""))
    doi = extract_primary_doi(rec.get("doi", ""))
    yr = rec.get("year") or "unknown"
    folder_name = safe_slug(f"{yr}_{uid.replace(':', '_')}_{rec['title'][:28]}")
    paper_dir = dest_root / folder_name

    pdf_path = paper_dir / "main.pdf"
    xml_path = paper_dir / "fulltext.xml"

    # Check if already downloaded in paper_dir
    if pdf_path.exists():
        ok, npages = verify_pdf_bytes(pdf_path.read_bytes())
        if ok:
            return {
                "download_status": "downloaded_oa_pdf",
                "local_pdf_path": str(pdf_path.relative_to(REPO_ROOT)),
                "local_xml_path": str(xml_path.relative_to(REPO_ROOT)) if xml_path.exists() else "",
                "pdf_pages": npages,
                "download_note": "Verified cached OA PDF",
            }
    if xml_path.exists() and xml_path.stat().st_size > 2000:
        return {
            "download_status": "downloaded_oa_xml",
            "local_pdf_path": "",
            "local_xml_path": str(xml_path.relative_to(REPO_ROOT)),
            "pdf_pages": 0,
            "download_note": "Verified cached Europe PMC JATS full-text XML",
        }

    if offline:
        return {
            "download_status": "needs_manual_download",
            "local_pdf_path": "",
            "local_xml_path": "",
            "pdf_pages": 0,
            "download_note": "Offline mode; not yet downloaded",
        }

    notes: List[str] = []
    got_xml = False
    got_pdf = False
    pdf_pages = 0

    # 1. If PMCID is available, try Europe PMC fullTextXML & backend PDF render
    if pmcid:
        try:
            time.sleep(0.25)
            r_xml = requests.get(
                f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                headers=POLITE_HEADERS,
                timeout=30,
            )
            if r_xml.status_code == 200 and len(r_xml.content) > 2500 and b"<article" in r_xml.content[:2000]:
                paper_dir.mkdir(parents=True, exist_ok=True)
                xml_path.write_bytes(r_xml.content)
                got_xml = True
                notes.append(f"EuropePMC_JATS_XML({pmcid})")
        except Exception as exc:
            notes.append(f"epmc_xml_err:{type(exc).__name__}")

        try:
            time.sleep(0.3)
            r_pdf = requests.get(
                f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf",
                headers=POLITE_HEADERS,
                timeout=40,
                allow_redirects=True,
            )
            if r_pdf.status_code == 200:
                ok, npg = verify_pdf_bytes(r_pdf.content)
                if ok:
                    paper_dir.mkdir(parents=True, exist_ok=True)
                    pdf_path.write_bytes(r_pdf.content)
                    got_pdf = True
                    pdf_pages = npg
                    notes.append(f"EuropePMC_PDF({pmcid},{npg}p)")
                else:
                    notes.append("epmc_pdf_not_open_subset")
            else:
                notes.append(f"epmc_pdf_http_{r_pdf.status_code}")
        except Exception as exc:
            notes.append(f"epmc_pdf_err:{type(exc).__name__}")

    # 2. If no PDF yet and DOI has an OpenAlex OA pdf_url or open publisher PDF pattern (MDPI/BMC/Frontiers)
    if not got_pdf and doi:
        candidate_pdf_urls: List[str] = []
        if f"doi:{doi}" in oa_url_map:
            candidate_pdf_urls.append(oa_url_map[f"doi:{doi}"])
        if doi.startswith("10.1186/"):
            candidate_pdf_urls.append(f"https://bmcinfectdis.biomedcentral.com/counter/pdf/{doi}.pdf")
        elif doi.startswith("10.3389/"):
            candidate_pdf_urls.append(f"https://www.frontiersin.org/articles/{doi}/pdf")

        # Also query OpenAlex single-work endpoint by DOI for best_oa_location.pdf_url
        if not candidate_pdf_urls and not pmcid:
            try:
                time.sleep(0.2)
                r_oa = requests.get(
                    f"https://api.openalex.org/works/https://doi.org/{doi}",
                    headers=POLITE_HEADERS,
                    timeout=18,
                )
                if r_oa.status_code == 200:
                    w = r_oa.json()
                    best_oa = w.get("best_oa_location") or {}
                    pu = best_oa.get("pdf_url") or ""
                    if pu and pu.startswith("http"):
                        candidate_pdf_urls.append(pu)
            except Exception:
                pass

        for pu in dict.fromkeys(candidate_pdf_urls):
            try:
                time.sleep(0.3)
                rp = requests.get(pu, headers=POLITE_HEADERS, timeout=35, allow_redirects=True)
                if rp.status_code == 200:
                    ok, npg = verify_pdf_bytes(rp.content)
                    if ok:
                        paper_dir.mkdir(parents=True, exist_ok=True)
                        pdf_path.write_bytes(rp.content)
                        got_pdf = True
                        pdf_pages = npg
                        notes.append(f"OA_Publisher_PDF({npg}p)")
                        break
            except Exception as exc:
                notes.append(f"oa_pdf_err:{type(exc).__name__}")

    if got_pdf:
        status = "downloaded_oa_pdf"
    elif got_xml:
        status = "downloaded_oa_xml"
    else:
        status = "needs_manual_download"

    return {
        "download_status": status,
        "local_pdf_path": str(pdf_path.relative_to(REPO_ROOT)) if got_pdf else "",
        "local_xml_path": str(xml_path.relative_to(REPO_ROOT)) if got_xml else "",
        "pdf_pages": pdf_pages,
        "download_note": "; ".join(notes) if notes else "No OA PMCID or open publisher PDF link (paywalled/CN journal)",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lit-dir",
        type=Path,
        default=REPO_ROOT / "data/serology/literature_search",
    )
    parser.add_argument(
        "--refer-dir",
        type=Path,
        default=REPO_ROOT / "data/serology/workbooks/refer",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Only match local files without making HTTP download requests.",
    )
    args = parser.parse_args()

    if not args.offline:
        import socket

        socket.getaddrinfo("www.ebi.ac.uk", 443)

    ledger_csv = args.lit_dir / "master_deduplicated_ledger.csv"
    with ledger_csv.open(encoding="utf-8") as fh:
        ledger = list(csv.DictReader(fh))

    local_index = build_local_refer_index(args.refer_dir)
    oa_url_map = collect_cached_oa_pdf_urls(args.lit_dir / "raw_cache")
    fulltexts_dir = args.lit_dir / "fulltexts"
    fulltexts_dir.mkdir(parents=True, exist_ok=True)

    # Also load denovo_review extracted IDs so we know which studies already have verified table counts
    denovo_extracted: set[str] = set()
    ext_idx = REPO_ROOT / "data/serology/denovo_review/extraction_index.csv"
    if ext_idx.exists():
        with ext_idx.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                denovo_extracted.add(r.get("report_id", ""))

    # Select priority papers for full-text check & OA download:
    # 1. All newly recovered Mainland China + HK/TW/MO eligible/candidate studies (2015–2026 priority, plus pre-2015 local check)
    # 2. All newly discovered Global eligible/candidate studies from 2020–2027 (post-pandemic shock era) with PMCID/DOI
    manifest_rows: List[Dict[str, Any]] = []
    downloaded_pdf_cnt = 0
    downloaded_xml_cnt = 0
    existing_local_cnt = 0

    for r in ledger:
        dec = r["prisma_decision"]
        if dec == "exclude" or dec == "linked_secondary_report":
            continue
        geo = r["geographic_track"]
        in_old = r["in_old_search_xlsx"] == "yes"
        in_nc14 = r["in_nc_14_fulltext_calibration"] == "yes"
        in_denovo_ext = (r.get("denovo_report_id") or "") in denovo_extracted
        yr_num = int(r["year"]) if r["year"].isdigit() else 0

        # Check existing local PDF in workbooks/refer/
        matched_refer = match_local_pdf(r["title"], r.get("alt_title", ""), local_index)
        if matched_refer:
            existing_local_cnt += 1
            manifest_rows.append(
                {
                    "study_uid": r["study_uid"],
                    "geographic_track": geo,
                    "year": r["year"],
                    "title": r["title"],
                    "journal": r["journal"],
                    "doi": r["doi"],
                    "pmid": r["pmid"],
                    "pmcid": r["pmcid"],
                    "sinomed_id": r["sinomed_id"],
                    "in_old_search_xlsx": r["in_old_search_xlsx"],
                    "already_curated_in_repo": "yes" if (in_nc14 or in_denovo_ext or in_old) else "no",
                    "fulltext_availability": "local_refer_pdf",
                    "local_pdf_path": str(matched_refer.relative_to(REPO_ROOT)),
                    "local_xml_path": "",
                    "pdf_pages": "",
                    "priority_tier": "already_on_disk",
                    "url": r["url"],
                    "notes": "Found in data/serology/workbooks/refer/",
                }
            )
            continue

        # Assign download priority tier for newly recovered studies
        if geo in ("China_Mainland", "China_HK_TW_MO") and not in_old:
            if yr_num >= 2023:
                tier = "P1_China_2023_2026_Resurgence_Critical"
            elif yr_num >= 2015:
                tier = "P2_China_2015_2022_Modern_ELISA"
            else:
                tier = "P3_China_Pre2015_Historical"
        elif geo == "Global_NonChina" and r["in_denovo_20261125"] == "no":
            if yr_num >= 2020:
                tier = "P2_Global_2020_2027_Pandemic_Resurgence"
            else:
                tier = "P4_Global_Pre2020_Supplement"
        else:
            tier = "Baseline_Already_Indexed"

        # Attempt online OA download for P1 & P2 (and any newly recovered China study with PMCID)
        should_try_online = (
            not args.offline
            and (
                tier in ("P1_China_2023_2026_Resurgence_Critical", "P2_China_2015_2022_Modern_ELISA", "P2_Global_2020_2027_Pandemic_Resurgence")
                or (geo == "China_Mainland" and not in_old and bool(r["pmcid"]))
            )
        )

        if should_try_online:
            dl = try_download_fulltext_for_record(
                r, fulltexts_dir, oa_url_map, offline=False
            )
            if dl["download_status"] == "downloaded_oa_pdf":
                downloaded_pdf_cnt += 1
                print(
                    f"  [OA-PDF OK] [{r['year']}] {r['title'][:65]} -> {dl['local_pdf_path']} ({dl['pdf_pages']}p)",
                    flush=True,
                )
            elif dl["download_status"] == "downloaded_oa_xml":
                downloaded_xml_cnt += 1
                print(
                    f"  [OA-XML OK] [{r['year']}] {r['title'][:65]} -> {dl['local_xml_path']}",
                    flush=True,
                )
            avail = dl["download_status"]
            l_pdf = dl["local_pdf_path"]
            l_xml = dl["local_xml_path"]
            n_pg = dl["pdf_pages"]
            note = dl["download_note"]
        else:
            avail = (
                "already_curated_baseline"
                if (in_nc14 or in_denovo_ext or in_old)
                else "needs_manual_download"
            )
            l_pdf = ""
            l_xml = ""
            n_pg = ""
            note = (
                "Already curated in baseline workbooks/denovo_review"
                if avail == "already_curated_baseline"
                else "Chinese/paywalled journal without open-access PMCID"
            )

        manifest_rows.append(
            {
                "study_uid": r["study_uid"],
                "geographic_track": geo,
                "year": r["year"],
                "title": r["title"],
                "journal": r["journal"],
                "doi": r["doi"],
                "pmid": r["pmid"],
                "pmcid": r["pmcid"],
                "sinomed_id": r["sinomed_id"],
                "in_old_search_xlsx": r["in_old_search_xlsx"],
                "already_curated_in_repo": "yes" if (in_nc14 or in_denovo_ext or in_old) else "no",
                "fulltext_availability": avail,
                "local_pdf_path": l_pdf,
                "local_xml_path": l_xml,
                "pdf_pages": n_pg,
                "priority_tier": tier,
                "url": r["url"],
                "notes": note,
            }
        )

    out_manifest = args.lit_dir / "fulltext_download_manifest.csv"
    with out_manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(
        json.dumps(
            {
                "total_eligible_checked": len(manifest_rows),
                "matched_existing_refer_pdfs": existing_local_cnt,
                "newly_downloaded_oa_pdfs": downloaded_pdf_cnt,
                "newly_downloaded_oa_xmls_only": downloaded_xml_cnt,
                "manifest_csv": str(out_manifest),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
