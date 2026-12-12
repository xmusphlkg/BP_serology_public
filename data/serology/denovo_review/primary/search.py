"""Purpose-specific Europe PMC searches for original repeated/age-comparative surveys."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
QUERIES = {
    "primary_cn_serial": 'TITLE_ABS:(pertussis AND (seroprevalence OR seroepidemiology OR seroepidemiological OR serosurvey) AND (China OR Chinese OR "repeated" OR "successive" OR "before and after" OR "serial cross-sectional" OR "pandemic"))',
    "primary_global_serial": 'TITLE_ABS:(pertussis AND (seroprevalence OR serosurvey* OR seroepidemiolog* OR "population-based serological" OR serosurveillance) AND (surveys OR successive OR repeated OR "serial" OR "two cross-sectional" OR "before and after" OR "before and" OR "pre-pandemic" OR trends OR "over time"))',
}


def session():
    client = requests.Session()
    client.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                 status_forcelist=(429, 500, 502, 503, 504))))
    return client


def run():
    client = session()
    raw_dir = HERE / "search_snapshots"
    raw_dir.mkdir(exist_ok=True)
    for key, query in QUERIES.items():
        cursor = "*"
        records, pages = [], []
        while True:
            response = client.get(f"{BASE}/search", params=dict(query=query, format="json",
                                  resultType="lite", cursorMark=cursor, pageSize=1000), timeout=100)
            response.raise_for_status()
            page = response.json()
            pages.append(dict(retrieved_utc=datetime.now(timezone.utc).isoformat(),
                              url=response.url, response=page))
            records.extend(page["resultList"]["result"])
            if len(records) >= page["hitCount"]:
                break
            cursor = page["nextCursorMark"]
        assert len(records) == page["hitCount"]
        (raw_dir / (key + ".json")).write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
        print(key, len(records), flush=True)
    with (HERE / "retrieved.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "source", "id", "pmid", "pmcid", "doi", "year", "authors", "title"])
        for key in QUERIES:
            for page in json.loads((raw_dir / (key + ".json")).read_text()):
                for r in page["response"]["resultList"]["result"]:
                    writer.writerow([key] + [r.get(k, "") for k in (
                        "source", "id", "pmid", "pmcid", "doi", "pubYear", "authorString", "title")])


if __name__ == "__main__":
    run()
