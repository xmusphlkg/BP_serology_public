"""Extract integer counts from the public article tables for the three Chinese series."""
import argparse
import csv
import hashlib
import io
import re
from pathlib import Path
from lxml import etree

from search import BASE, HERE, session

SOURCES = {
    "PMC12551178": ("41136990", "山东", "≥3", "Tab4", "≥100", "EUROIMMUN ELISA", "分层抽取地市、县及各年龄组常住居民，按年选点", "原文估算部分排除过去12个月含百日咳疫苗接种者，并限3岁及以上"),
    "PMC9754053": ("36530663", "江苏盐城、淮安", "≥15", "T1", "≥100", "Virion/Serion ELISA", "盐城及淮安年度健康人群抗体监测，四年共六县", "未取得个人接种史"),
    "PMC9227865": ("35746480", "北京海淀", "20–39", "vaccines-10-00872-t001", "≥100", "Virion/Serion ELISA", "同一医院体检中心健康体检剩余血清，各轮采血月份不同", "未取得个人接种史"),
}


def cells(row):
    return [" ".join("".join(e.itertext()).split()) for e in row.xpath("./td|./th")]


def extract(cache):
    client = session()
    series, hashes = [], []
    for pmc, (pmid, location, age, table, cutoff, assay, frame, vaccine) in SOURCES.items():
        url = f"{BASE}/{pmc}/fullTextXML"
        local = cache / (pmc + ".xml") if cache else None
        if local and local.exists():
            data = local.read_bytes()
        else:
            response = client.get(url, timeout=100)
            response.raise_for_status()
            data = response.content
        root = etree.parse(io.BytesIO(data))
        assert root.xpath('//article-meta/article-id[@pub-id-type="pmid"]/text()') == [pmid]
        original = root.xpath('//table-wrap[@id=$table]', table=table)[0]
        label = original.find("label").xpath("string()")
        hashes.append([pmid, pmc, url, hashlib.sha256(data).hexdigest(), label])
        for row in original.xpath(".//tr"):
            values = cells(row)
            if not values or not re.fullmatch(r"20\d\d", values[0]):
                continue
            if pmid == "35746480":
                assert values[1] == "Total"
                n, count = int(values[2]), int(values[7])
            elif pmid == "36530663":
                n, count = int(values[1]), int(values[6].split()[0])
            else:
                n, count = int(values[1]), int(values[2])
            assert 0 <= count <= n
            series.append([pmid, pmc, location, age, values[0], cutoff, "IU/mL", "anti-PT IgG",
                           assay, frame, vaccine, n, count, label, " | ".join(values)])
        if pmid == "41136990":
            # Table 2 supplies n and rounded percentages, not positive counts.
            # Save these as reported for a standardization sensitivity analysis.
            tab2 = root.xpath('//table-wrap[@id="Tab2"]')[0]
            age_cells = []
            for row in tab2.xpath(".//tr"):
                v = cells(row)
                if not v or not re.fullmatch(r"20\d\d", v[0]):
                    continue
                for column, band in [(3,"3–5"), (5,"6–12"), (7,"13–16"), (9,"17–19"), (11,"≥20")]:
                    cell = v[column]
                    m = re.match(r"(\d+)\s*\(\s*(\d+\.\d+)", cell)
                    assert m, cell
                    age_cells.append([v[0], band, int(m[1]), m[2], cell])
            assert len(age_cells) == 35
            save("shandong_age_cells.csv", ["year","age_years","n","reported_pct","source_cell"], age_cells)
    assert len(series) == 14
    save("annual_counts.csv", ["pmid", "pmcid", "location", "age_years", "year", "cutoff",
         "unit", "analyte", "assay", "sampling", "vaccination", "n", "events", "table", "source_row"], series)
    save("table_sources.csv", ["pmid", "pmcid", "xml_url", "xml_sha256", "table"], hashes)


def save(name, columns, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, help="optional directory with <PMCID>.xml original files")
    extract(parser.parse_args().cache)
