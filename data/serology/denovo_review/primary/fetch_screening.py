"""Capture title and abstract for each unique record discovered by search.py."""
import csv
import json
from datetime import datetime, timezone

from search import BASE, HERE, QUERIES, session

client = session()
needed = {(r["source"], r["id"]) for r in csv.DictReader((HERE / "retrieved.csv").open())}
records = {}
for query in QUERIES.values():
    page = client.get(f"{BASE}/search", params=dict(query=query, format="json", pageSize=1000,
                      resultType="core"), timeout=110)
    page.raise_for_status()
    for r in page.json()["resultList"]["result"]:
        key = r["source"], r["id"]
        if key in needed:
            records[key] = {k: r.get(k) for k in ("source", "id", "pmid", "pmcid", "doi", "title",
                            "authorString", "pubYear", "journalTitle", "abstractText", "pubTypeList")}
assert needed == set(records)
(HERE / "search_snapshots" / "screening_metadata.json").write_text(
    json.dumps(dict(retrieved_utc=datetime.now(timezone.utc).isoformat(),
                    records=list(records.values())), ensure_ascii=False))
