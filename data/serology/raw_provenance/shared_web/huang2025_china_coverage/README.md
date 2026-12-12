# S72：2020—2021年出生儿童国家免疫规划接种覆盖与及时性

- **原始研究**：Huang W, Xu M, Diao Z, et al. *Vaccination coverage by age 24 months among children born in 2020 and 2021 in China, during the COVID-19 pandemic: A study based on the national immunization information system*. Vaccine. 2025;64:127717. DOI: [10.1016/j.vaccine.2025.127717](https://doi.org/10.1016/j.vaccine.2025.127717); PMID [40945181](https://pubmed.ncbi.nlm.nih.gov/40945181/)。
- **研究设计**：原刊摘要核实在浙江、重庆和山西各随机抽取3个县，使用省级免疫规划信息系统研究2020—2021年出生儿童；二手转录称纳入86,646名儿童，尚待原刊全文核验。研究用24月龄覆盖率、Kaplan–Meier年龄别覆盖率和预先定义的及时接种指标描述国家免疫规划疫苗实施情况。
- **公开可核验入口**：论文 DOI、PubMed 摘要，以及公开的中文结果转录页（[Ebiotrade](https://www.ebiotrade.com/newsf/2025-9/20250919005652452.htm)）。本次可访问的原刊摘要仅直接支持三省各3县、第4剂及时率及区间、漏种和延迟原因比例；总样本量及其他剂次明细只见二手转录，尚未由原刊全文核验。逐剂次风险集也未取得，故这些二手明细在登记表中仅供追溯，不作正文结论或正式模型输入。详见 [证据级别复核](../../../notes/ch5_huang2025_primary_secondary_scope_audit_20261030.md)。
- **登记转录项目（核验级别见上）**：DTaP1/DTaP4 的24月龄覆盖率（93.92%/85.62%）；DTaP3 的Kaplan–Meier覆盖率（12月龄85.23%，36月龄92.37%）；DTaP1、DTaP3、DTaP4及时率（90.82%、84.32%、78.96%，DTaP4 95% CI 78.70%—79.25%）；全部国家免疫规划剂次中未及时剂次112,350/1,126,398（10.0%）及其原因构成。
- **数据边界**：DTaP剂次覆盖和及时率的整数分母、接种日期、逐剂次风险集和省别分层没有公开；全队列随访结束日亦未在可访问来源中给出，故表内 `followup_end` 留空。2020-01-01至2021-12-31仅按报告的出生年份编码，不代表核得的逐日入组边界。表中不从百分比反推剂次数，也不把全部NIP剂次分母当作DTaP分母。该表的 `formal_model_input` 固定为 `false`，仅作三省九县的地区外部实施参照。
- **许可与隐私**：仅保存公开聚合数据，不复制免疫信息系统个体记录。

生成脚本：`analysis/scripts/ch5_huang2025_china_coverage.py`。
