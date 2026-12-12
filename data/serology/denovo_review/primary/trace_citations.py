"""Post-search citation tracing of unlinked Chinese reports in the two reference lists."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "china"))
from search import CACHE, detail, page_records, SINO

QUERIES = {
    "Ma13": "新疆 AND 陈涛 AND 百日咳", "Ma23": "丽水 AND 百日咳 AND 儿童 AND 抗体",
    "Ma31": "肇庆 AND 风疹 AND 百日咳", "Ma32": "吉林 AND 王静 AND 百日咳",
    "Ma42": "乌鲁木齐 AND 汉族 AND 百日咳", "Ma44": "10种抗体 AND 1种抗原",
    "Ma50": "少数民族学生 AND 百日咳", "Ma51": "织金 AND 抗体",
    "Ma59": "高碑店 AND 抗体", "Ma61": "融水 AND 百日咳",
    "Ma66": "共和县 AND 免疫效果 AND 抗体", "Ma72": "锦屏县 AND 抗体",
    "Ma75": "高碑店 AND 吴 AND 百日咳", "Ma78": "垫江 AND 百日咳 AND 抗体",
    "Ma79": "互助县 AND 抗体水平", "Ma82": "广东 AND 百日咳 AND 刘美珍",
    "Ma83": "伊宁 AND 百日咳 AND 白喉", "Zhu12": "随州 AND 百日咳",
}


def fetch(item):
    key, terms = item
    url = requests.Request("GET", SINO, params=dict(searchExpression=terms, searchword=terms,
                           dbs="zh", change="true")).prepare().url
    outcome = dict(query_id=key, query=terms, url=url, retrieved_utc=datetime.now(timezone.utc).isoformat())
    try:
        r = requests.get(url, timeout=48)
        r.raise_for_status()
        soup = BeautifulSoup(r.content,"html.parser")
        outcome["first_page_records"] = page_records(soup)
        pager = soup.select_one(".pageright")
        outcome["pagination"] = pager.get_text(" ", strip=True) if pager else ""
        outcome["status"] = str(r.status_code)
    except requests.RequestException as e:
        outcome.update(status=type(e).__name__, first_page_records=[], pagination="")
    return outcome


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        runs = list(pool.map(fetch, QUERIES.items()))
    (HERE / "search_snapshots" / "postsearch_citations.json").write_text(
        json.dumps(runs, ensure_ascii=False), encoding="utf-8")
    selected_ids = {"2022389129","2017275942","2014230257","2013541321","2014427713","2014419218"}
    hits = {hit["source_id"]:hit for run in runs for hit in run["first_page_records"]
            if hit["source_id"] in selected_ids}
    originals = []
    CACHE.mkdir(parents=True, exist_ok=True)
    for hit in hits.values():
        item = detail(hit)
        item["abstract"] = ((CACHE / (item["source_id"] + ".txt")).read_text(encoding="utf-8")
                            if item["abstract_sha256"] else "")
        originals.append(item)
    (HERE / "search_snapshots" / "postsearch_originals.json").write_text(
        json.dumps(originals, ensure_ascii=False), encoding="utf-8")
