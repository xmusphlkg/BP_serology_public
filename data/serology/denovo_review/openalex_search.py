"""Supplement the two biomedical indexes with works not tagged as PubMed in OpenAlex."""

import gzip
import json
from datetime import datetime, timezone

import requests

from integrate import HERE, write

QUERY = "title.search:pertussis,title.search:seroprevalence|seroepidemiology|serosurvey|seroepidemiological,indexed_in:!pubmed"


def main():
    url = "https://api.openalex.org/works"
    params = {"filter": QUERY, "per_page": 100, "cursor": "*",
              "select": "id,doi,title,publication_year,ids,abstract_inverted_index,primary_location,type"}
    rows = []
    logs = []
    while True:
        r = requests.get(url, params=params, timeout=50)
        r.raise_for_status()
        raw = r.json()
        hits = raw["meta"]["count"]
        page = len(logs)+1
        name = f"openalex_{page}.json.gz"
        (HERE / name).write_bytes(gzip.compress(r.content, mtime=0))
        logs.append(dict(query=QUERY, url=r.url, utc=datetime.now(timezone.utc).isoformat(),
                         hits=hits, page=page, returned=len(raw["results"]), snapshot=name))
        for w in raw["results"]:
            words = {n:k for k, positions in (w["abstract_inverted_index"] or {}).items() for n in positions}
            rows.append(dict(id=w["id"].split("/")[-1], title=w["title"], year=w["publication_year"],
                             doi=(w["doi"] or "").removeprefix("https://doi.org/"),
                             pmid=(w["ids"].get("pmid") or "").split("/")[-1],
                             database="OpenAlex", type=w["type"],
                             url=(w["primary_location"] or {}).get("landing_page_url") or w["id"],
                             abstract=" ".join(words[n] for n in sorted(words))))
        if len(rows) >= hits or not raw["meta"]["next_cursor"]:
            break
        params["cursor"] = raw["meta"]["next_cursor"]
    assert len(rows) == hits == len({r["id"] for r in rows})
    write("openalex_records.csv", rows)
    write("openalex_runs.csv", logs)


if __name__ == "__main__":
    main()
