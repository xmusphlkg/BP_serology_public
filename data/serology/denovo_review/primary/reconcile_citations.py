"""Match translated references after the independent search and check original evidence."""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import integrate as merge

MA = {8,13,17,23,24,26,31,32,37,42,44,48,49,50,51,58,59,60,61,63,66,67,72,73,75,78,
      79,82,83,84,86,103,108,116,120,123,132,142,164}
ZHU = {3,12,13,25,29,30,31,36,38}
TRACED = {
    31: ("2022389129","肇庆四县区2020年分层随机抽取240份血清，摘要分列总IgG与PT-IgG阳性。"),
    42: ("2017275942","乌鲁木齐七区一县350名儿童，摘要列维吾尔族和汉族抗体结果。"),
    44: ("2014230257","白果镇八年龄组十种抗体可分离百日咳抗体阳性20.4%，摘要未给抗原及界值。"),
    50: ("2013541321","随机抽取2529名少数民族学生测定四种IgG，摘要分别列百日咳结果。"),
    66: ("2014427713","1042名10个月至1岁已接种儿童的免疫规划抽样监测；结局限定于接种后抗体。"),
    79: ("2014419218","互助县两乡0–14岁健康儿童实测百日咳抗体；摘要可分离四种疾病各自阳性比例。"),
}


def by_id(file, key):
    return {r[key]:r for r in merge.read("../ch1_serology/" + file)}


def run():
    manual = merge.HERE / "identity_links.csv"
    extra_pairs = [(r["entry_a"],r["entry_b"]) for r in merge.read(manual.name)] if manual.exists() else []
    groups = merge.collect(extra_pairs)
    ledger, index = merge.evidence_sets(groups, {})
    tag_to_id = {s:r["report_id"] for r in ledger for s in r["entries"].split(" | ")}
    cross = by_id("historical_seed_source_map.csv","historical_record_id")
    cn = by_id("china_seed_followup_decisions.csv","record_id")
    old_records = by_id("historical_records.csv","historical_record_id")
    reviewed = by_id("screening_ledger.csv","record_id")
    zhu = by_id("zhu_report_crosswalk.csv","study_id")
    native = {r["source_id"]:r for q in json.loads((HERE / "search_snapshots" / "postsearch_citations.json").read_text())
              for r in q["first_page_records"]}
    evidence = {r["record_id"]:r for r in merge.read("../ch1_serology/included_estimates.csv")}
    out = []
    for item in merge.benchmark(index):
        is_ma = item["review"] == "Ma2026"
        rownum = int(item["review_row"])
        if rownum not in (MA if is_ma else ZHU) and item["match"] == "exact":
            continue
        sid = f"MA-S2-{rownum:03}" if is_ma else zhu[str(rownum)]["record_id"]
        canon = cross[sid]["canonical_record_id"] if sid in cross else sid
        prev = reviewed[canon]
        local = cn.get(canon, cn.get(sid, {}))
        biblio = old_records.get(sid,{})
        original = local.get("chinese_title") or prev["title"]
        locator = prev["evidence_locator"]
        reason = prev["reason"]
        level = prev["access_level"]
        original_id = canon
        traced = is_ma and rownum in TRACED
        if traced:
            recovered, reason = TRACED[rownum]
            source = native[recovered]
            original, locator, level = source["title"], source["url"], "abstract"
            original_id = "sinomed:" + recovered
            native_citation = f'{source["authors"]}. {source["citation"]}'
            decision = "include"
        else:
            m = re.search(r"SinoMed\s+(\d{10})|sinomed.ac.cn/zh/detail.do\?ui=(\d{10})",locator,re.I)
            recovered = (m[1] or m[2]) if m else ""
            native_citation = ""
            decision = prev["decision"] if prev["decision"] in {"include","exclude"} else "pending"
        extra = evidence.get(canon, {})
        if not traced and decision == "include" and extra:
            quote = " ".join(filter(None, [extra["group"], extra["outcome"], extra["threshold_operator"]+extra["cutoff"],
                                  extra["assay_unit"], extra["estimate"], extra["unit"]]))
            reason += " 公开原研究提取示例：" + quote
        matched = set()
        bases = []
        if item["match"] == "exact":
            matched.add(item["report_ids"])
            bases.append(item["basis"])
        if recovered and "china/"+recovered in tag_to_id:
            matched.add(tag_to_id["china/"+recovered])
            bases.append("原始 SinoMed 标识符及中英文来源对应")
        for label, variant in (("原始中文或期刊题名", {"title":original}), ("原始记录PMID/DOI", prev)):
            for key in merge.keys(variant):
                if key[0] == "title" and label.endswith("DOI"):
                    continue
                hits = index.get(key, set())
                if len(hits) == 1:
                    matched.update(hits)
                    bases.append(label)
        if len(matched) > 1:
            status, match_id = "resolve_multiple", ""
        elif matched:
            status, match_id = "database_hit", next(iter(matched))
        else:
            status, match_id = "reference_only", ""
        if status == "reference_only":
            bases.append("核对题名、期刊信息及来源入口，未在独立检索集建成同篇链接")
        if not native_citation:
            native_citation = "; ".join(filter(None,[biblio.get(k, "") for k in
                                         ("authors","publication_year","journal","volume","issue","pages")]))
        out.append(dict(review=item["review"],review_row=rownum,title=item["title"],original_title=original,
                   original_record_id=original_id,canonical_referral_id=canon,matched_report_id=match_id,
                   match_status=status,decision=decision,access_level=level,reason=reason,
                   evidence_locator=locator,match_basis=" | ".join(dict.fromkeys(bases)),
                   original_citation=native_citation, initially_indexed_match=item["match"]))
    with (HERE / "referral_review.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    return out


if __name__ == "__main__":
    run()
