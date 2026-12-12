# 北京市 2012 年常住人口百日咳血清学全文聚合（S78）

- 原始论文：Li 等，*Seroepidemiology of diphtheria and pertussis in Beijing, China: A cross-sectional study*，Human Vaccines & Immunotherapeutics，2015；11(10):2434–2439。
- DOI：`10.1080/21645515.2015.1062954`；PMID：`26177302`；PMCID：`PMC4635875`。
- 公开全文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC4635875/>；Table 1 为公开可访问的全文表格。该文章在 PMC 元数据中标记为非开放许可，因此仓库只保存逐行聚合转录，不保存全文、图像或原始样本。
- 研究窗口和抽样框：2012 年，北京市 9/18 个区县、10 个年龄组、居住至少 6 个月的常住人群；总样本量 2,147。
- 聚合文件：`aggregate/ch4_beijing_serology_2012_fulltext.csv`，与 `thesis/assets/tables/ch4_beijing_serology_2012_fulltext.csv` 同步。

Table 1 报告每个年龄组的样本量、anti-PT-IgG 阳性率（阈值 ≥28 IU/mL）和均值及95%区间，但未打印年龄组阳性整数。因此 `numerator` 保持为空，`numerator_status=not_reported_in_age_table`；不能用阳性率乘以样本量重建整数，也不能把该表送入第4章正式二项似然。该聚合仅用于外部血清学构念校验和与用户工作簿 CNKI-86 的全文回链。

原刊 Table 1 未满1岁组阳性率为22.33%，摘要和结果正文均写22.23%，本表保留 Table 1 值和区间，并在该行记录冲突，未自行判断哪一值正确。结果段报告实际样本年龄范围为3个月至74岁，故表1的未满1岁组不应视为包含0—2月龄样本。

S78 的 `formal_model_input` 固定为 `false`。若后续取得作者或出版社提供的年龄组原始阳性整数、抽样日期和检测批次，须另行登记版本，不能覆盖当前率-only表。
