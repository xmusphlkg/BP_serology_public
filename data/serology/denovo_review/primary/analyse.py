"""Rebuild within-report contrasts from public counts, in percentage points."""
import csv
from collections import defaultdict
from math import hypot, sqrt
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "serology_denovo_primary_contrasts.csv"
Z = NormalDist().inv_cdf(.975)
BANDS = ["3–5", "6–12", "13–16", "17–19", "≥20"]


def wilson(events, n):
    p = events / n
    denom = 1 + Z**2 / n
    middle = (p + Z**2 / (2*n)) / denom
    h = Z * sqrt(p*(1-p)/n + Z**2/(4*n**2)) / denom
    return p, max(0, middle-h), min(1, middle+h)


def summarize(raw, pmid, first, last):
    rows = [r for r in raw if r["pmid"] == pmid and first <= int(r["year"]) <= last]
    assert len(rows) == last-first+1
    n = sum(int(r["n"]) for r in rows)
    count = sum(int(r["events"]) for r in rows)
    return n, count, *wilson(count, n)


def standardized(cells, weights, first, last):
    total = 0
    for band, w in weights.items():
        selected = [r for r in cells if r["age_years"] == band and first <= int(r["year"]) <= last]
        # Work directly with reported percentages, retaining their two-decimal precision.
        total += w * sum(int(r["n"])*float(r["reported_pct"]) for r in selected) / sum(int(r["n"]) for r in selected)
    return total


def main():
    raw = list(csv.DictReader((HERE / "annual_counts.csv").open()))
    cells = list(csv.DictReader((HERE / "shandong_age_cells.csv").open()))
    shandong_n = {int(r["year"]):int(r["n"]) for r in raw if r["pmid"] == "41136990"}
    weights = defaultdict(int)
    for r in cells:
        weights[r["age_years"]] += int(r["n"])
    assert sum(weights.values()) == sum(shandong_n.values()) == 7702
    weights = {band:n/7702 for band,n in weights.items()}
    for year,n in shandong_n.items():
        assert n == sum(int(r["n"]) for r in cells if int(r["year"]) == year)
    fields = ["pmid", "comparison", "location", "age_years", "analyte", "cutoff", "unit", "table",
              "first_period", "first_events", "first_n", "first_pct", "first_low95", "first_high95",
              "second_period", "second_events", "second_n", "second_pct", "second_low95", "second_high95",
              "difference_pp", "diff_low95", "diff_high95", "standardized_first_pct", "standardized_second_pct",
              "standardized_difference_pp", "sampling", "vaccination", "interval_method"]
    specs = [
        ("41136990","common_two_year_periods",2018,2019,2020,2021),
        ("36530663","common_two_year_periods",2018,2019,2020,2021),
        ("41136990","later_followup",2020,2021,2022,2023),
        ("41136990","common_single_years",2019,2019,2020,2020),
        ("36530663","common_single_years",2019,2019,2020,2020),
        ("35746480","common_single_years",2019,2019,2020,2020),
    ]
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for pmid, comp, a, b, c, d in specs:
            r = next(r for r in raw if r["pmid"] == pmid)
            out = {k:r[k] for k in ["pmid","location","age_years","analyte","cutoff","unit","table","sampling","vaccination"]}
            n, e, p, l1, u1 = summarize(raw, pmid, a, b)
            m, j, q, l2, u2 = summarize(raw, pmid, c, d)
            diff = q-p
            out.update(comparison=comp, first_period=str(a) if a == b else f"{a}–{b}",
                       first_events=e, first_n=n, second_period=str(c) if c == d else f"{c}–{d}",
                       second_events=j, second_n=m,
                       interval_method="样本比例Wilson；后期减前期Newcombe独立样本法；未校正聚类及可能重复参加")
            for k, v in zip(("first_pct","first_low95","first_high95","second_pct","second_low95",
                             "second_high95","difference_pp","diff_low95","diff_high95"),
                            (p,l1,u1,q,l2,u2,diff,diff-hypot(q-l2,u1-p),diff+hypot(u2-q,p-l1))):
                out[k] = f"{100*v:.6f}"
            if pmid == "41136990":
                v1, v2 = standardized(cells, weights, a, b), standardized(cells, weights, c, d)
                out.update(standardized_first_pct=f"{v1:.4f}",standardized_second_pct=f"{v2:.4f}",
                           standardized_difference_pp=f"{v2-v1:.4f}")
            writer.writerow(out)


if __name__ == "__main__":
    main()
