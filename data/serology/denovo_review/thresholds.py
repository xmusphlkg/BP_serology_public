"""Recalculate nested antibody counts from the European, Beijing and Casablanca surveys."""

import argparse
import csv
import re
from pathlib import Path
from statistics import NormalDist
from xml.etree import ElementTree as ET

import requests

HERE = Path(__file__).resolve().parent


def cells(row):
    return ["".join(c.itertext()).strip() for c in row.findall("td")]


def wilson(x, n):
    z = NormalDist().inv_cdf(.975)
    p = x / n
    d = 1 + z**2 / n
    a = (p + z**2 / (2*n)) / d
    b = z * (p*(1-p)/n + z**2/(4*n**2))**.5 / d
    return [round(v*100, 3) for v in (p, max(0, a-b), min(1, a+b))]


def load(pmc, cache):
    path = cache / (pmc + ".xml")
    if not path.exists():
        response = requests.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML", timeout=45)
        response.raise_for_status()
        path.write_bytes(response.content)
    return ET.parse(path)


def europe(xml):
    t1, t2 = xml.findall(".//table-wrap")[:2]
    metadata = {}
    for row in t1.findall(".//tbody/tr"):
        country, years, _, _, n, frame, _ = cells(row)
        metadata[re.search(r"\((\w+)\)$", country)[1]] = (country, years, int(n), frame)
    for row in t2.findall(".//tbody/tr"):
        c = cells(row)
        if c[1] == "40–49":
            code = c[0]
        if c[0] == "Total":
            country, years, n, frame = metadata[code]
            assert int(c[1]) == n
            middle, high = int(c[4]), int(c[7])
            assert abs(high/n*100 - float(c[5].rstrip("b"))) <= .051
            yield ["34001895", "Tables 1, 2; country Total; uncorrected counts", country, years,
                   "40–59", frame, 50, n, high+middle, high]


def beijing(xml):
    t1 = xml.findall(".//table-wrap")[0]
    for row in t1.findall(".//tbody/tr"):
        c = cells(row)
        if "Total" in c:
            year, _, n, _, _, low_count, _, high_count, _ = c
            yield ["35746480", "Table 1; year Total", "Beijing, China", year, "20–39",
                   "Hospital-based health examinations", 40, int(n), int(low_count), int(high_count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Directory for public primary-source XML")
    cache = parser.parse_args().cache
    cache.mkdir(exist_ok=True, parents=True)
    rows = list(europe(load("PMC8128873", cache))) + list(beijing(load("PMC9227865", cache)))
    assert len(rows) == 21 and sum(r[7] for r in rows[:18]) == 10302
    with (HERE / "casablanca_table2.csv").open() as fp:
        groups = list(csv.DictReader(fp))
    low, mid, high = (sum(int(g[key]) for g in groups) for key in ("lt40", "ge40_lt100", "ge100"))
    assert low + mid + high == 91
    rows.append(["10.34874/PRSM.mjph-vol2iss1.27142", "Zinoune et al., p. 69, Table II; both sexes, all age strata",
                 "Casablanca, Morocco", "28 days; calendar dates not given", "20–61 observed",
                 "One regional transfusion centre, blood donors", 40, low+mid+high, mid+high, high])
    with (HERE / "nested_thresholds.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["pmid_or_doi", "locator", "location", "period", "age_years", "sample_frame",
                         "lower_cutoff_ge_IU_mL", "tested", "ge_lower", "ge_100",
                         "lower_to_below_100", "ge_lower_pct", "ge_lower_low95", "ge_lower_high95",
                         "ge_100_pct", "ge_100_low95", "ge_100_high95",
                         "difference_pp", "difference_low95", "difference_high95"])
        for row in rows:
            n, low, high = row[-3:]
            assert 0 <= high <= low <= n
            writer.writerow(row + [low-high] + wilson(low,n) + wilson(high,n) + wilson(low-high,n))


if __name__ == "__main__":
    main()
