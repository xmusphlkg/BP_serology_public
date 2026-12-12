"""Link fresh database records first, then compare the frozen set with reviews."""

import csv
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent


def read(path):
    with (HERE / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def title_key(value):
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def keys(record):
    if record.get("pmid"):
        yield "PMID", record["pmid"]
    if record.get("doi"):
        yield "DOI", record["doi"].lower().removeprefix("https://doi.org/").rstrip(".")
    for field in ("title", "english_title"):
        if record.get(field):
            yield "title", title_key(record[field])


def entries():
    for r in read("global/records.csv"):
        yield "global", r["record_id"], r
    for r in read("china/records.csv"):
        yield "china", r["source_id"], dict(r, year=r["publication_year"])
    for r in read("primary/retrieved.csv"):
        yield "primary", r["source"] + ":" + r["id"], r
    for r in read("openalex_records.csv"):
        yield "openalex", r["id"], r
    for r in read("china/portal_records.csv"):
        yield "portal", r["record_id"], dict(r, database=r["source"])


def collect(extra_pairs=()):
    records = defaultdict(list)
    aliases = defaultdict(set)
    for branch, id_, row in entries():
        source_id = branch + "/" + id_
        records[source_id].append(row)
        for k in keys(row):
            aliases[k].add(source_id)
    links = {s: {s} for s in records}
    reliable = []
    for (kind, _), group in aliases.items():
        pmids = {r["pmid"] for s in group for r in records[s] if r.get("pmid")}
        dois = {r["doi"].lower() for s in group for r in records[s] if r.get("doi")}
        if kind != "title" or (len(pmids) <= 1 and len(dois) <= 1):
            reliable.append(group)
    for group in [*reliable, *extra_pairs]:
        if not set(group) <= set(records):
            raise ValueError(f"Unknown source identifier in {group}")
        merged = set.union(*(links[s] for s in group))
        for s in merged:
            links[s] = merged
    groups = sorted({tuple(sorted(v)) for v in links.values()})
    return [(group, [r for s in group for r in records[s]]) for group in groups]


def unique_values(rows, field):
    return " | ".join(dict.fromkeys(r[field] for r in rows if r.get(field)))


def evidence_sets(groups, labels):
    index = defaultdict(set)
    ledger = []
    for group, rows in groups:
        pmids = {r["pmid"] for r in rows if r.get("pmid")}
        if len(pmids) > 1:
            raise ValueError(f"Conflicting PMIDs: {group}")
        chosen = next((r for r in rows if r.get("record_id")), rows[0])
        report_id = ("pmid:" + next(iter(pmids)) if pmids else
                     next((s for s in group if s.startswith("china/")), group[0]))
        for r in rows:
            for k in keys(r):
                index[k].add(report_id)
        decisions = [labels[s] for s in group if s in labels]
        resolved = {d["decision"] for d in decisions} - {"pending"}
        status = (resolved.pop() if len(resolved) == 1 else "discordant" if resolved else "pending")
        ledger.append(dict(report_id=report_id, decision=status, year=chosen.get("year",""),
                           title=chosen["title"], other_titles=" | ".join(dict.fromkeys(
                               r[k] for r in rows for k in ("title","english_title")
                               if r.get(k) and r[k] != chosen["title"])),
                           pmid=unique_values(rows,"pmid"), doi=unique_values(rows,"doi"),
                           entries=" | ".join(group),
                           database_sources=" | ".join(sorted({src for r in rows for src in
                               (r.get("sources","").split("|") + [r.get("database","")]) if src}
                               | {"Europe PMC" for s in group if s.startswith("primary/")}
                               | {"SinoMed" for s in group if s.startswith("china/") and not s.startswith("china/WF")})),
                           branch_decisions=unique_values(decisions,"details")))
    return ledger, index


def benchmark(index):
    comparison = []
    old = [("Ma2026", r["local_id"], r) for r in read("../ch1_serology/historical_records.csv")
           if r["secondary_source"] == "Ma2026"]
    old += [("Zhu2024", r["study_id"], r) for r in read("../../web/ch1_china_serology_review/zhu_studies.csv")]
    # Published bilingual aliases, used only to link an old reference to the search.
    aliases = defaultdict(list)
    for r in read("../ch1_serology/historical_records.csv"):
        aliases[r["report_uid"]].append(r)
    for review, id_, r in old:
        variants = [r, *aliases.get(r.get("report_uid"), [])]
        matched = {(k[0], key) for v in variants for k in keys(v) for key in index.get(k, ())}
        strong = {(kind, key) for kind, key in matched if kind in {"PMID", "DOI"}}
        if strong:
            matched = strong
        ids = sorted({i for _, i in matched})
        comparison.append(dict(review=review, review_row=id_, title=r["title"],
                               doi=r["doi"], pmid=r["pmid"], report_ids=" | ".join(ids),
                               match="exact" if len(ids) == 1 else "multiple" if ids else "unresolved",
                               basis=" | ".join(sorted({kind for kind,_ in matched}))))
    return comparison


def workbook(sheets):
    book = Workbook()
    book.remove(book.active)
    for name, path in sheets:
        ws = book.create_sheet(name)
        rows = read(path)
        if not rows:
            continue
        ws.append(list(rows[0]))
        for r in rows:
            cells = []
            for key, value in r.items():
                numeric = re.fullmatch(r"-?\d+(?:\.\d+)?", value or "")
                keep_text = key in {"id","pmid","pmid_or_doi","review_row","result_ids","report_ids","source_id"}
                cells.append((float(value) if "." in value else int(value)) if numeric and not keep_text else value)
            ws.append(cells)
            for c in ws[ws.max_row]:
                if c.data_type == "f":
                    c.data_type = "s"
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        for c in ws[1]:
            c.fill = PatternFill("solid", fgColor="245267")
            c.font = Font(bold=True, color="FFFFFF")
            c.alignment = Alignment(vertical="center")
            examples = [str(ws.cell(i,c.column).value or "") for i in range(2,min(ws.max_row,80)+1)]
            ws.column_dimensions[get_column_letter(c.column)].width = max(13,min(65,max(map(len,[c.value,*examples]))+2))
    book.save(HERE / "独立检索与证据核查.xlsx")


def decisions():
    labels = {}
    for branch in ["global","china","primary","openalex"]:
        path = "openalex_screening.csv" if branch == "openalex" else branch+"/screening.csv"
        for r in read(path):
            if branch == "primary":
                id_ = r["source"] + ":" + r["id"]
            elif branch == "china":
                id_ = r["record_id"].removeprefix("sinomed:")
            else:
                id_ = r.get("record_id") or r["id"]
            status = r["decision"]
            generic = status if status in {"include","exclude","linked_report"} else "pending"
            labels[branch+"/"+id_] = dict(decision=generic, details=branch+": "+status+"; "+r["reason"])
    for r in read("portal_screening.csv"):
        labels["portal/"+r["id"]] = dict(decision=r["decision"], details="journal/portal: "+r["reason"])
    return labels


def main():
    labels = decisions()
    extra_pairs = []
    if (HERE / "identity_links.csv").exists():
        extra_pairs = [(r["entry_a"],r["entry_b"]) for r in read("identity_links.csv")]
    groups = collect(extra_pairs)
    ledger, index = evidence_sets(groups, labels)
    entries_to_id = {s:r["report_id"] for r in ledger for s in r["entries"].split(" | ")}
    reports = {r["report_id"]:r for r in ledger}
    assert set(labels) == set(entries_to_id)
    comparison = benchmark(index)
    references = {(r["review"],r["review_row"]):r for r in read("primary/referral_review.csv")}
    extra = {}
    for b in comparison:
        ref = references.get((b["review"],b["review_row"]))
        b["trace_status"] = "identified_in_search" if b["match"] == "exact" else "not_resolved"
        b["referral_id"] = ""
        if ref and ref["matched_report_id"]:
            rid = ref["matched_report_id"]
            if rid not in reports:
                rid = entries_to_id[rid]
            b.update(trace_status="identified_in_search", report_ids=rid,
                     basis=ref["match_basis"], match="verified")
        elif ref and ref["match_status"] == "reference_only" and b["match"] != "exact":
            rid = "ref:"+ref["canonical_referral_id"]
            b.update(trace_status="citation_only", referral_id=rid)
            extra[rid] = dict(report_id=rid, decision=ref["decision"], year="",
                              title=ref["original_title"] or ref["title"], other_titles=ref["title"],
                              pmid=b["pmid"], doi=b["doi"], entries=rid, database_sources="citation follow-up",
                              branch_decisions=ref["reason"]+" | "+ref["evidence_locator"])
    for r in read("adjudication.csv") if (HERE / "adjudication.csv").exists() else []:
        target = reports[r["report_id"]]
        target["decision"] = r["decision"]
        target["branch_decisions"] += " | final: "+r["reason"]
    flow = [dict(stage="database_records_deduplicated", category="all", count=len(ledger)),
            dict(stage="citation_only_deduplicated", category="all", count=len(extra))]
    for stage, rows in [("database_decisions",ledger), ("citation_only_decisions",list(extra.values()))]:
        flow.extend(dict(stage=stage, category=k, count=v) for k,v in sorted(Counter(r["decision"] for r in rows).items()))
    for review in sorted({r["review"] for r in comparison}):
        flow.extend(dict(stage=review+"_check", category=k, count=v) for k,v in sorted(Counter(
            r["trace_status"] for r in comparison if r["review"] == review).items()))
    ledger.extend(extra.values())
    mapped = defaultdict(lambda: defaultdict(list))
    for path, branch in [("global/estimates.csv","global"), ("china/estimates.csv","china"),
                         ("primary/annual_counts.csv","primary"),("nested_thresholds.csv","nested")]:
        for n, r in enumerate(read(path), 2):
            if branch == "global":
                key = "global/"+r["record_id"]
            elif branch == "china":
                key = "china/"+r["record_id"].removeprefix("sinomed:")
            elif branch == "primary":
                key = "primary/MED:"+r["pmid"]
            else:
                key = "global/pmid:"+r["pmid_or_doi"] if r["pmid_or_doi"].isdigit() else "openalex/W3183769196"
            rid = entries_to_id[key]
            mapped[rid][path].append(str(n))
    estimate_map = [dict(report_id=rid, decision=reports[rid]["decision"], title=reports[rid]["title"],
                         file=path, csv_line_numbers=" | ".join(numbers), rows=len(numbers))
                    for rid,files in sorted(mapped.items()) for path,numbers in files.items()]
    for r in ledger:
        r["extraction_files"] = " | ".join(mapped.get(r["report_id"],{}))
    flow.append(dict(stage="direct_structured_extraction", category="distinct_report_records", count=len(mapped)))
    write("extraction_index.csv", estimate_map)
    write("flow.csv", flow)
    write("screening_ledger.csv", ledger)
    write("review_check.csv", comparison)
    workbook([("流程","flow.csv"),("逐篇总台账","screening_ledger.csv"),("原始估计定位","extraction_index.csv"),
              ("原综述逐篇比对","review_check.csv"),("追溯依据","primary/referral_review.csv"),
              ("全球原始估计","global/estimates.csv"),("中文原始估计","china/estimates.csv"),
              ("全球报告证据","global/report_evidence.csv"),("中国样本重叠","china/possible_cohort_overlap.csv"),
              ("跨期重算","serology_denovo_primary_contrasts.csv"),
              ("同批标本阈值","nested_thresholds.csv"),("跨期年度原表","primary/annual_counts.csv"),
              ("全球检索式","global/search_runs.csv"),("中文检索分页","china/search_log.csv"),
              ("跨索引补检","openalex_runs.csv"),("中文筛选","china/screening.csv"),
              ("全球筛选","global/screening.csv"),("跨期检索筛选","primary/screening.csv"),
              ("跨索引筛选","openalex_screening.csv"),("期刊与平台","china/portal_search_log.csv"),
              ("目录手检","portal_screening.csv")])


if __name__ == "__main__":
    main()
