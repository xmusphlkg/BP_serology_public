#!/usr/bin/env python3
"""Prepare disjoint serology categories from registered aggregate counts.

Counts are obtained by exact subtraction of nested counts, never from rates.
One age/sample group contributes one multinomial observation. Total rows and
nested school rows are retained only for validation, not as extra observations.
This prepares the serology component, not a national infection posterior.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / ".bp_serology_root").is_file()), Path(__file__).resolve().parents[2])
SPECS = {
    "S84": {
        "directory": "gaobeidian_serology_2012_2013",
        "stem": "ch4_gaobeidian_serology_2012_2013",
        "ages": ["3–6", "7–11", "12–18"],
        "columns": ["tested", "anti_pt_ge40_positive", "anti_pt_gt100_recent_infection"],
        "labels": ["<40", "[40,100]", ">100"],
        "metadata": {
            "study_id": "wu2014_gaobeidian_serology",
            "location": "Gaobeidian, Hebei, China; kindergartens, primary and secondary schools",
            "sample_start_date": "2012-10-01", "sample_end_date": "2013-06-30",
            "source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9151102/",
            "assay": "Serion ELISA anti-PT-IgG; WHO 06/140 calibrated",
            "threshold_definition": "anti-PT-IgG ≥40 IU/mL seroprevalence; >100 IU/mL recent infection",
            "formal_model_input": "false", "data_status": "external_only",
        },
    },
    "S87": {
        "directory": "zhejiang_serology_2020",
        "stem": "ch4_zhejiang_serology_2020",
        "ages": ["<1", "1–2", "3–4", "5–6", "7–9", "10–14", "15–19", "20–29", "30–39", "40–59"],
        "columns": ["tested", "anti_pt_ge80_n", "anti_pt_ge100_n"],
        "labels": ["<80", "[80,100)", ">=100"],
        "metadata": {
            "study_id": "he2022_zhejiang_serology",
            "location": "Zhejiang Province, China; all 11 cities",
            "sample_start_date": "2020-01-01", "sample_end_date": "2020-12-31",
            "source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9581792/",
            "assay": "ELISA anti-PT-IgG; IU/mL",
            "threshold_definition": "<5 IU/mL undetectable; ≥20 IU/mL seropositive; ≥80 and ≥100 IU/mL are antibody thresholds; the study considers ≥80 an indicator of recent infection only if no pertussis vaccine was received in the preceding year; these counts are not stratified by recent vaccination",
            "formal_model_input": "false", "data_status": "external_only",
        },
        "excluded_measure": "ge20 age counts sum to 1330 but published total is 1329; retain raw table, omit this inconsistent cutoff from joint input. lt5 not used in this high-cutoff projection.",
    },
}
FIELDS = (
    "source_id", "study_id", "observation_group", "age_group_raw", "tested",
    "category_order", "category_label", "threshold_unit", "category_count",
    "location", "sample_start_date", "sample_end_date", "sample_date_precision",
    "source_url", "source_table", "derivation", "likelihood_role", "formal_model_input",
)


def integer(value, name):
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)):
        raise ValueError(f"{name} must be an explicit nonnegative integer")
    return int(value)


def disjoint_counts(n, exceedances):
    """Exceedances must represent nested sets in increasing cutoff order."""
    n = integer(n, "tested")
    if n == 0:
        raise ValueError("tested must be positive")
    cumulative = [integer(v, "cumulative count") for v in exceedances]
    if not cumulative or any(a < b for a, b in zip([n] + cumulative, cumulative + [0])):
        raise ValueError("cumulative counts are not nested within the denominator")
    return [a - b for a, b in zip([n] + cumulative, cumulative + [0])]


def category_probabilities(exceedance_probabilities):
    """Map model-predicted exceedance probabilities to one simplex."""
    p = list(exceedance_probabilities)
    if not p or any(not math.isfinite(x) or not 0 <= x <= 1 for x in p):
        raise ValueError("invalid exceedance probabilities")
    if any(a < b for a, b in zip(p, p[1:])):
        raise ValueError("exceedance probabilities must decrease")
    return [a - b for a, b in zip([1.0] + p, p + [0.0])]


def multinomial_logpmf(counts, probabilities):
    counts = [integer(c, "category count") for c in counts]
    if len(counts) != len(probabilities) or any(not math.isfinite(p) or p < 0 for p in probabilities) or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-12):
        raise ValueError("category probabilities must be a matching simplex")
    out = math.lgamma(sum(counts) + 1) - sum(math.lgamma(c + 1) for c in counts)
    for c, p in zip(counts, probabilities):
        if c and p == 0:
            return -math.inf
        if c:
            out += c * math.log(p)
    return out


def prepare_source(source, rows):
    spec = SPECS[source]
    by_age = {}
    for row in rows:
        if row["source_id"] != source:
            raise ValueError("source identity mismatch")
        for field, expected_value in spec["metadata"].items():
            if row.get(field) != expected_value:
                raise ValueError(f"source metadata mismatch: {field}")
        label = row["age_group_raw"]
        if label in by_age:
            raise ValueError(f"duplicate age/sample group: {label}")
        by_age[label] = row
        for column in spec["columns"]:
            integer(row[column], column)
    expected = set(spec["ages"]) | {"Total"}
    if source == "S84":
        expected |= {"12–18 secondary schools 1–3", "12–18 secondary schools 4–7"}
    if set(by_age) != expected:
        raise ValueError("missing or unexpected source age/sample groups")
    # Validate every published count column, not just the sample totals.
    for column in spec["columns"]:
        if sum(integer(by_age[a][column], column) for a in spec["ages"]) != integer(by_age["Total"][column], column):
            raise ValueError(f"age-to-total inconsistency: {column}")
        if source == "S84":
            schools = ("12–18 secondary schools 1–3", "12–18 secondary schools 4–7")
            if sum(integer(by_age[a][column], column) for a in schools) != integer(by_age["12–18"][column], column):
                raise ValueError(f"school-to-parent inconsistency: {column}")
    output, groups = [], []
    for age, row in by_age.items():
        n = integer(row["tested"], "tested")
        if source == "S84":
            exceedances = [row["anti_pt_ge40_positive"], row["anti_pt_gt100_recent_infection"]]
            derivation = "[N-ge40, ge40-gt100, gt100]; exact subtraction of published counts"
        else:
            exceedances = [row["anti_pt_ge80_n"], row["anti_pt_ge100_n"]]
            derivation = "[N-ge80, ge80-ge100, ge100]; antibody categories only, not recent infection counts; recent vaccination not stratified; ge20 omitted due to source age/total conflict, not corrected"
        counts = disjoint_counts(n, exceedances)
        if age not in spec["ages"]:
            continue
        group_id = f"{source}:{row['study_id']}:{age}"
        groups.append({"source_id": source, "group_id": group_id, "age_group_raw": age,
                       "tested": n, "category_labels": spec["labels"], "counts": counts})
        for i, (label, count) in enumerate(zip(spec["labels"], counts), 1):
            output.append(dict(zip(FIELDS, (
                source, row["study_id"], group_id, age, n, i, label, "IU/mL", count,
                row["location"], row["sample_start_date"], row["sample_end_date"],
                "month bounds" if source == "S84" else "year bounds; exact sampling dates unassigned",
                row["source_url"], "Table 1 age rows", derivation,
                "joint_multinomial_serology_component", "false",
            ))))
    return output, groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/audit_notes/ch4_serology_joint_contract.json")
    args = parser.parse_args(argv)
    report = {"schema_version": "ch4-serology-joint-v1", "scope": "regional_serology_observation_component",
              "posterior_available": False, "formal_fusion_ready": False, "sources": [], "groups": [],
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "stan_function": "src/data_curation/ch4_serology_joint_functions.stan",
              "stan_function_sha256": hashlib.sha256((ROOT / "src/data_curation/ch4_serology_joint_functions.stan").read_bytes()).hexdigest(),
              "limitations": ["Source-native age groups are not split or re-labelled into model ages.",
                              "Model-predicted antibody category probabilities still require validated infection/vaccination/waning mapping.",
                              "Total rows and nested school rows are validation constraints, not additional observations."]}
    for source, spec in SPECS.items():
        directory = ROOT / "data/serology/raw_provenance/shared_web" / spec["directory"] / "aggregate"
        path = directory / (spec["stem"] + ".csv")
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        output, groups = prepare_source(source, rows)
        target = directory / (spec["stem"] + "_ordered_categories.csv")
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader(); writer.writerows(output)
        report["sources"].append({"source_id": source, "input": str(path.relative_to(ROOT)),
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                  "output": str(target.relative_to(ROOT)), "observation_groups": len(groups),
                                  "excluded_overlap_rows": len(rows) - len(groups),
                                  "excluded_measure": spec.get("excluded_measure", "none")})
        report["groups"].extend(groups)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sources": len(report["sources"]), "observation_groups": len(report["groups"]),
                      "posterior_available": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
