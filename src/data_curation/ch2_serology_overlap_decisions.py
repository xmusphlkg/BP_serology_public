#!/usr/bin/env python3
"""Build a publication-level overlap guard for six S61 workbook identifiers.

This is metadata for avoiding independent pooling. It does not alter the
registered S61 observations or promote any record to a model input.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path


ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
INPUT = ROOT / "data/tables/ch4_user_serology_observations.csv"
OUTPUT = ROOT / "data/tables/ch2_serology_publication_cohort_map.csv"
AUDIT = ROOT / "docs/audit_notes/ch2_serology_publication_cohort_map_audit.json"
EXPECTED_COUNTS = {
    "CNKI-86": 11,
    "PM-27": 11,
    "CNKI-58": 14,
    "PM-22": 14,
    "WF-36": 22,
    "PM-26": 33,
}
DECISIONS = (
    ("CNKI-86", "beijing_2012", "beijing_2012_2147", "confirmed_same_sample", "10.19914/j.cjvi.2014.06.014", "https://zgjm.cbpt.cnki.net/portal/journal/portal/client/paper/f6ae024b76474347939d3d517ab4ebc2", "Chinese preliminary anti-PT report; concentration median 5.029 IU/mL; age denominators absent in S61 rows"),
    ("PM-27", "beijing_2012", "beijing_2012_2147", "confirmed_same_sample", "10.1080/21645515.2015.1062954", "https://pmc.ncbi.nlm.nih.gov/articles/PMC4635875/", "English extension explicitly cites Chinese preliminary report; concentration mean 15.163 IU/mL; age denominators printed"),
    ("CNKI-58", "chongqing_2015", "", "overlap_guard_inferred", "10.3784/j.issn.1003-9961.2017.06.012", "https://www.jbjc.org/JBJC/html/article_8965.htm", "Chinese full text: six Chongqing districts and six age groups; anti-PT mean 5.53 IU/mL; age >100 rates agree with registered S76 counts"),
    ("PM-22", "chongqing_2015", "", "overlap_guard_inferred", "10.1016/j.puhe.2017.12.009", "https://www.sciencedirect.com/science/article/abs/pii/S0033350617304134", "Publisher indexed preview matches six districts and six age groups; English mean 7.65 IU/mL; S61 age >100 rates do not align with registered S76 counts"),
    ("WF-36", "tianjin_2010_2012", "", "overlap_suspected", "10.3760/cma.j.issn.0254-6450.2014.12.009", "https://html.rhhz.net/zhlxbx/20141209.htm", "Chinese paper: >=40 IU/mL anti-PT rate 10.96%; S61 nominal 30 IU/mL block 2.25% violates nesting; S61 age row 562 has 16-20.9 n=186 versus original Table 2 age 17- n=176; S61 age denominators sum to 1835 versus original 1825"),
    ("PM-26", "tianjin_2010_2012", "", "overlap_suspected", "10.1016/j.vaccine.2015.10.133", "https://pubmed.ncbi.nlm.nih.gov/26562317/", "English abstract: generic anti-pertussis antibody rate 49.15%; treating all three S61 rows as annual gives about 50.1%, inconsistent with the abstract; S61 nominal 2012 age rates align arithmetically with three-year pooled age denominators and 897/1825=49.15% but original English table unavailable; assay and 30 IU/mL cutoff unverified"),
)
FIELDS = (
    "study_id", "source_id", "publication_doi", "overlap_group_id",
    "confirmed_cohort_id", "overlap_status", "independent_pooling_allowed",
    "formal_model_input", "source_row_count", "primary_source_url",
    "version_difference_or_blocker",
)


def build() -> tuple[bytes, bytes]:
    source = INPUT.read_bytes()
    rows = list(csv.DictReader(io.StringIO(source.decode("utf-8-sig"))))
    if len(rows) != 898 or any(row["source_id"] != "S61" for row in rows):
        raise ValueError("S61 source must retain exactly 898 registered aggregate rows")
    counts = Counter(row["study_id"] for row in rows)
    if len(counts) != 65:
        raise ValueError("S61 source must retain 65 publication identifiers")
    for study_id, expected in EXPECTED_COUNTS.items():
        if counts[study_id] != expected:
            raise ValueError(f"{study_id}: expected {expected} source rows, found {counts[study_id]}")
        if any(row["formal_model_input"].lower() != "false" for row in rows if row["study_id"] == study_id):
            raise ValueError(f"{study_id}: a source row is unexpectedly marked formal_model_input")
    if {entry[0] for entry in DECISIONS} != set(EXPECTED_COUNTS):
        raise ValueError("decision IDs and guarded source IDs differ")
    groups = {}
    for study_id, group_id, cohort_id, status, *_ in DECISIONS:
        groups.setdefault(group_id, []).append((study_id, cohort_id, status))
    if set(groups) != {"beijing_2012", "chongqing_2015", "tianjin_2010_2012"}:
        raise ValueError("unexpected overlap groups")
    if any(len(group) != 2 for group in groups.values()):
        raise ValueError("each overlap group must contain exactly two publications")
    if {cohort for _, cohort, _ in groups["beijing_2012"]} != {"beijing_2012_2147"}:
        raise ValueError("Beijing publications must share one confirmed cohort")
    if any(cohort for group in ("chongqing_2015", "tianjin_2010_2012") for _, cohort, _ in groups[group]):
        raise ValueError("inferred or suspected overlap cannot be labelled a confirmed cohort")
    if {status for _, _, status in groups["chongqing_2015"]} != {"overlap_guard_inferred"}:
        raise ValueError("Chongqing status changed")
    if {status for _, _, status in groups["tianjin_2010_2012"]} != {"overlap_suspected"}:
        raise ValueError("Tianjin status changed")

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for study_id, group_id, cohort_id, status, doi, url, difference in DECISIONS:
        writer.writerow({
            "study_id": study_id,
            "source_id": "S61",
            "publication_doi": doi,
            "overlap_group_id": group_id,
            "confirmed_cohort_id": cohort_id,
            "overlap_status": status,
            "independent_pooling_allowed": "false",
            "formal_model_input": "false",
            "source_row_count": counts[study_id],
            "primary_source_url": url,
            "version_difference_or_blocker": difference,
        })
    csv_bytes = stream.getvalue().encode("utf-8")
    audit = {
        "schema_version": "s61-publication-overlap-v2",
        "input": str(INPUT.relative_to(ROOT)),
        "input_sha256": hashlib.sha256(source).hexdigest(),
        "input_rows": len(rows),
        "source_study_id_count": len(counts),
        "guarded_publications": len(DECISIONS),
        "guarded_rows": sum(EXPECTED_COUNTS.values()),
        "overlap_groups": {name: [x[0] for x in members] for name, members in groups.items()},
        "all_independent_pooling_allowed": False,
        "all_formal_model_input": False,
        "output_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "evidence_notes": [
            "notes/ch2_serology_cross_database_duplicate_adjudication_20261029.md",
            "notes/ch2_tianjin_fulltext_source_audit_20261030.md",
        ],
    }
    return csv_bytes, (json.dumps(audit, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare registered derived outputs without writing")
    args = parser.parse_args()
    csv_bytes, audit_bytes = build()
    if args.check:
        for path, expected in ((OUTPUT, csv_bytes), (AUDIT, audit_bytes)):
            if path.read_bytes() != expected:
                raise SystemExit(f"stale derived overlap decision: {path}")
        print("PASS: six S61 publications mapped to three guarded overlap groups")
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(csv_bytes)
    AUDIT.write_bytes(audit_bytes)
    print("Wrote six publication decisions; S61 source unchanged")


if __name__ == "__main__":
    main()
