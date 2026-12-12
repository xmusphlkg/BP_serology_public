"""Run date-unrestricted native-language SinoMed queries without a seed bibliography."""
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import gettempdir

from bs4 import BeautifulSoup
import requests


ROOT = Path(__file__).resolve().parent
CACHE = Path(gettempdir()) / "pertussis_serology_denovo_china"
SINO = "https://www.sinomed.ac.cn/crossSearch.do"
TODAY = datetime.now(timezone.utc).date().isoformat()
QUERIES = {
    "S01": "百日咳 AND (血清流行病学 OR 血清调查 OR 血清阳性)",
    "S02": "百日咳 AND (健康人群 OR 健康儿童 OR 社区人群 OR 一般人群 OR 普通人群) AND (抗体 OR 免疫水平)",
    "S03": "百日咳 AND (抗体水平 OR 毒素抗体) AND (青少年 OR 学龄 OR 成年人 OR 孕妇 OR 老年人)",
}


def digest(data):
    return sha256(data).hexdigest()


def write(name, rows, fields):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def request(session, method, url, **kwargs):
    for attempt in range(3):
        try:
            response = session.request(method, url, timeout=24, **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 2:
                raise


def page_records(soup):
    found = []
    for area in soup.select("div.right-wztxt"):
        key = area.select_one("input[name=ids]")
        if not key:
            continue
        source_id = key["id"]
        parts = re.findall("'([^']*)'", key.get("mydata", ""))
        en = area.select_one("h4 a")
        found.append(dict(source_id=source_id, title=key["title"].strip(),
                          english_title=en.get_text("", strip=True) if en else "",
                          authors=parts[4].strip() if len(parts)>4 else "",
                          citation=" ".join(parts[6].split()) if len(parts)>6 else "",
                          url="https://www.sinomed.ac.cn/zh/detail.do?ui="+source_id))
    return found


def live_query(item):
    qid, query = item
    session = requests.Session()
    observations, log = [], []
    params = dict(searchExpression=query, searchword=query, dbs="zh", change="true")
    response = request(session, "GET", SINO, params=params)
    soup = BeautifulSoup(response.content, "html.parser")
    pager = soup.select_one(".pageright")
    count = re.search(r"共\s*([\d,]+)\s*篇", pager.get_text(" ", strip=True)) if pager else None
    if not count:
        raise ValueError(f"Missing hit count: {qid}")
    hit_count = int(count[1].replace(",", ""))
    pages = int(soup.select_one("#totalPages").get_text(strip=True))
    sql = soup.select_one("#sql")["value"]
    for page in range(1, pages + 1):
        if page > 1:
            params = dict(sql=sql, dbs="zh", db="zh", pageNo=page, pageSize=20, ajax="items",
                          searchword=query, cmode="tl", orderBy="", flag="true",
                          selected="", hType="")
            response = request(session, "GET", SINO, params=params)
            soup = BeautifulSoup(response.content, "html.parser")
        records = page_records(soup)
        observations.extend(dict(query_id=qid,page=page,rank_in_page=i,**r)
                            for i,r in enumerate(records,1))
        log.append(dict(query_id=qid, database="SinoMed", query=query, retrieved_utc=TODAY,
                        page=page, stated_hits=hit_count, hits_on_page=len(records),
                        http_status=response.status_code, url=response.url,
                        response_sha256=digest(response.content),
                        result_ids="|".join(r["source_id"] for r in records)))
    return log, observations


def detail(row):
    row={k:v for k,v in row.items() if k not in ("detail_status","abstract_sha256","doi","publication_year")}
    session = requests.Session()
    result = dict(row, detail_status="", abstract_sha256="", doi="", publication_year="")
    try:
        response = request(session, "GET", row["url"])
        soup = BeautifulSoup(response.content, "html.parser")
        abstract = ""
        for tag in soup.select("ul.info li"):
            raw = tag.get_text("", strip=True)
            if raw.startswith(("摘要：", "摘要:")):
                abstract = raw[3:].strip()
        if not abstract:
            for tag in soup.find_all(string=lambda s: s and s.strip() in ("摘要：","摘要:","摘要")):
                raw = tag.parent.parent.get_text("", strip=True)
                if raw.startswith(("摘要：","摘要:")) and len(raw)>10:
                    abstract=raw[3:].strip()
                    break
        (CACHE / (row["source_id"] + ".txt")).write_text(abstract,encoding="utf-8")
        result["detail_status"]=("first_paragraph" if "第一段" in abstract else "abstract") if abstract else "bibliographic_only"
        result["abstract_sha256"]=digest(abstract.encode()) if abstract else ""
        raw=soup.get_text(" ",strip=True)
        doi=re.search(r"DOI[：:\s]+(10\.\d{4,9}/[^\s，。]+)",raw,re.I)
        result["doi"]=doi[1].rstrip(".") if doi else ""
        year=re.search(r"\b((?:19|20)\d{2})(?:\.\d{1,2}){0,2}\s*;",row["citation"])
        result["publication_year"]=year[1] if year else ""
    except (requests.RequestException, OSError) as exc:
        result["detail_status"]=type(exc).__name__
    return result


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    logs, hits=[], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for log,observations in pool.map(live_query,QUERIES.items()):
            logs.extend(log)
            hits.extend(observations)
    write("search_log.csv",logs,list(logs[0]))
    write("search_hits.csv",hits,list(hits[0]))
    unique={}
    for hit in hits:
        unique[hit["source_id"]]={k:v for k,v in hit.items() if k not in ("query_id","page","rank_in_page")}
    for qid in QUERIES:
        log=next(r for r in logs if r["query_id"]==qid)
        n=len({r["source_id"] for r in hits if r["query_id"]==qid})
        if n != log["stated_hits"]:
            raise ValueError(f"{qid} returned {n} unique of {log['stated_hits']} stated hits")
    with ThreadPoolExecutor(max_workers=6) as pool:
        records=list(pool.map(detail, sorted(unique.values(), key=lambda r:r["source_id"])))
    write("records.csv", records, list(records[0]))
    print(len(hits), len(records), sum(bool(r["abstract_sha256"]) for r in records))


if __name__ == "__main__":
    if "--retry-missing" in sys.argv:
        with (ROOT/"records.csv").open() as f:
            records=list(csv.DictReader(f))
        unresolved=[r for r in records if not r["abstract_sha256"]]
        with ThreadPoolExecutor(max_workers=3) as pool:
            refreshed={r["source_id"]:r for r in pool.map(detail,unresolved)}
        receipts=[dict(source_id=k,date_utc=TODAY,status=r["detail_status"],abstract_sha256=r["abstract_sha256"],url=r["url"])
                  for k,r in refreshed.items()]
        write("missing_detail_retry.csv",receipts,list(receipts[0]))
        write("records.csv",[refreshed.get(r["source_id"],r) for r in records],list(records[0]))
    else:
        main()
