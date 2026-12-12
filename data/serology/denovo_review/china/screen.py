"""Reproduce the title/abstract decisions for the frozen native-language search."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
reasons = {}
for label, ids in {
    "研究病原或检测指标为其他疾病": "1994198963 1997163199 2002215475 2007214181 2007227047 2010461360 2010528180 2010540149 2011210386 2014166263 2015841858 2016262502 2019329323",
    "免疫原性试验或特定接种方案的干预研究": "2002114810 2007227926 2008034731 2009348339 2011217573 2011631825 2013215034 2017223526 2017346983",
    "特殊抗体或试剂性能评价，无人群血清比例的抽样框": "2001280864 2005076830 2006349763 2007364992 2021272769",
    "以临床病例、疑似病例或有症状患者为抽样条件": "2012574852 2012672086 2013120887 2013491225 2018148787 2022118310 2022192005 2022336489 2023278274 2023292777 2023301687 2024176215 2025202160 2025278972 2025278973 2026326301",
    "综述或研究设计讨论，无独立原始人群调查": "2002259454 2020359880 2022214545 2024225412 2025208989",
    "监测、接种服务或病例传播分析，未检测目标人群血清": "2011524074 2011683549 2013568824 2026330760 2026441968",
    "动物免疫研究": "2021523005",
}.items():
    for key in ids.split():
        assert key not in reasons
        reasons[key] = label

with (ROOT / "records.csv").open() as f:
    records = list(csv.DictReader(f))
narrative = {
    "1997050825":"1029份有明确接种记录的样本比较了两个程序下凝集抗体，分组原表待取",
    "2001047925":"1997年新绛健康人群中比较不同年龄的百日咳抗体，分年龄数值待取",
    "2002274498":"太原458名儿童、产妇及脐血受检对象，已报告年龄间IgG浓度次序，组别浓度待取",
    "2003240410":"萧山区1986–1998年接种后凝集抗体GMT监测，年度分母待取",
    "2003648767":"沂水598人调查，原文仅给出三个年龄组共同保护率下界",
    "2005071731":"汕头3年龄组各60人，原摘要提供凝集抗体阳性率与保护率的组间范围",
    "2009172119":"单列445名健康对照儿童的IgG年龄分布；另有163名疑似病例",
    "2010342978":"杭州滨江4个年龄组每组50人，摘要报告抗体水平年龄排序",
    "2012259245":"宜昌城区796名儿童检测百日咳等疫苗相关疾病IgG，各病种分母及阳性数待核",
    "2015435156":"安徽16市1787名0–6岁儿童的抗PT IgG调查，0岁抗体GMC为10.33 IU/mL",
    "2020441481":"深圳南山2018年随机抽取150人，检测抗PT IgG浓度",
    "2020498039":"73名健康成人分别测定抗PT及抗FHA IgG浓度和亲和力",
    "2021375143":"都江堰224名健康居民，原摘要只报告阳性比例最高年龄组的数值",
    "2021569368":"平顶山165名学龄前及学龄儿童独立接受血清监测，另列75名报告病例",
    "2022187273":"平顶山0–14岁健康儿童检测血清抗体，年龄段仅给上界",
    "2023295832":"洛阳1838名健康居民多阶段分层随机调查，有原报抗PT IgG阳性率及区间",
    "2024144556":"遵义健康儿童分年龄抽样，两个年龄层仅给阳性率上界",
    "2024309983":"义乌及永城分别对≥3岁社区居民抽样，两地报告抗PT IgG的GMC",
    "2025410072":"乌鲁木齐505名健康受试者及配对母婴血样，摘要报告年龄分布及配对相关性",
    "2006252068":"原文首段确认2005年5月对徐州健康居民开展百白破抗体监测，待取结果",
    "2007356319":"原文首段确认太原3县区3–5岁儿童进行了百日咳抗体检测，待取结果",
    "2008040782":"原文首段确认高淳县部分儿童和成人于2005年4月检测百日咳抗体，待取结果",
    "2011122905":"原文首段确认舟山在2008–2009年对健康人群检测百日咳等抗体，待取结果",
    "2011760069":"原文首段确认金华2009年对0–60岁健康人群开展血清监测，待取结果",
    "2012241499":"原文首段确认2004年宜昌对1–7岁儿童开展了接种后的抗体监测，待取结果",
    "2013388654":"原文首段确认宜昌2010年监测1–15岁健康人群的百日咳等抗体，待取结果",
    "2013466641":"原文首段确认2011年五乡镇209名居民的百日咳等血清抗体调查，待取结果",
    "2014111388":"现场报告明确山西四县区311名健康受检者和血清IgG检测，待取结果",
    "2020610079":"屯留和潞城随机抽取500人并检测血清百日咳等抗体，待取结果",
    "2012103127":"湖北4地7个年龄组采用ELISA检测IgG；公开摘要的阳性率数串存在排版歧义，保留定性纳入",
}
with (ROOT / "estimates.csv").open() as f:
    estimates = Counter(row["record_id"].split(":", 1)[1] for row in csv.DictReader(f))
rows = []
for record in records:
    key = record["source_id"]
    if estimates[key]:
        decision, reason = "include", "原始研究的调查人群和定量抗体结果已核对并录入"
    elif key in narrative:
        decision, reason = "include", narrative[key]
    elif key in reasons:
        decision, reason = "exclude", reasons[key]
    elif not record["abstract_sha256"]:
        decision, reason = "awaiting_full_text", "只有题录，尚待原报告明确入选人群及血清结果"
    elif key in {"1994208007","1997053101","2007211139","2020362094"}:
        decision, reason = "awaiting_full_text", "当前资料不足以核定目标调查人群或提取单独的血清学结果"
    else:
        decision, reason = "awaiting_full_text", "当前摘要未充分报告可分离的人群抗体结局"
    stage=("numeric extraction" if estimates[key] else "narrative evidence" if key in narrative else
           "ineligible" if decision=="exclude" else "eligibility unresolved")
    rows.append(dict(record_id="sinomed:"+key,title=record["title"],decision=decision,extraction_status=stage,
                     reason=reason,estimate_rows=estimates[key],evidence_locator=record["url"],
                     abstract_sha256=record["abstract_sha256"]))
assert not (set(reasons) - {r["source_id"] for r in records})
with (ROOT / "screening.csv").open("w",newline="",encoding="utf-8") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
