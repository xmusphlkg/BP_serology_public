# 五地哨点医院百日咳 Table 1 完整年龄—临床聚合（S67）

- 原始论文：Cai J, Liu Q, Chen B, et al. *Waning immunity, prevailing non-vaccine type ptxP3 and macrolide-resistant strains in the 2024 pertussis outbreak in China: a multicentre cross-sectional descriptive study*. The Lancet Regional Health—Western Pacific. 2025;60:101628。
- DOI：`10.1016/j.lanwpc.2025.101628`；PMID：`40688167`；PMCID：`PMC12272891`。
- 公开全文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC12272891/>；开放获取。
- 研究窗口：2024年1月1日至9月30日；上海、安徽、福建、海南和内蒙古五家哨点医院；14,874例PCR确诊病例，年龄0—17岁。
- 聚合文件：`aggregate/ch6_cai2025_multicentre_table1_full.csv`，与 `thesis/assets/tables/ch6_cai2025_multicentre_table1_full.csv` 同步。
- Table 1完整保留9个年龄/总计行和8个指标：病例数、住院、并发症、肺炎、惊厥、脑病、肺动脉高压和ICU。Table 1没有死亡列，脚本不补造死亡数；正文及补充表的其他临床字段不在本资产中。
- 提取脚本：`analysis/scripts/ch6_cai2025_multicentre_table1_full.py`，输入为公开BioC XML `/tmp/PMC12272891.xml`。

## 使用边界

所有分母都是五家哨点医院的PCR确诊病例，病例构成的分母为14,874，年龄别临床事件的分母为对应年龄组PCR确诊病例数。该样本框不提供全国人口分母、全国住院率或死亡率；S67仅用于第4章直接检测和第6章病原可见性/临床严重度外部校准，`formal_model_input` 固定为 `false`，不进入第7章S7正式病例输入。
