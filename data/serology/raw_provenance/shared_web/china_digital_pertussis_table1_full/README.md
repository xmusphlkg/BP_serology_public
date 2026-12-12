# 四城市数字平台百日咳 Table 1 完整城市—年龄—性别聚合（S68）

- 原始论文：Xiang C, Lei Z, You T, et al. *IS481-based pertussis positivity transition from preschool to school-aged children and the ptxP3 predominance in high-load subset: a digital platform surveillance study in China*. Emerging Microbes & Infections. 2026;15(1):2695527。
- DOI：`10.1080/22221751.2026.2695527`；PMID：`42419305`；PMCID：`PMC13353460`。
- 公开全文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC13353460/>。
- 研究窗口：2024年5月至2025年8月；北京、广州—深圳和上海的症状平台参与者，共67,238人、IS481 RT-PCR阳性3,356人。
- 聚合文件：`aggregate/ch6_china_digital_pertussis_table1_full.csv`，与 `thesis/assets/tables/ch6_china_digital_pertussis_table1_full.csv` 同步。
- Table 1保留四个城市层级的PCR检测分母/阳性数、阳性病例年龄构成（5组）和性别构成（2组），全部为公开整数分子/分母。S26保留了其中的总体摘要；S68是可复核的完整城市×分层扩展。
- 提取脚本：`analysis/scripts/ch6_china_digital_pertussis_table1_full.py`，输入为公开BioC XML `/tmp/PMC13353460.xml`。

## 使用边界

分母是有呼吸道症状且自述存在呼吸道疾病的数字平台参与者，具有就诊入口和居家平台选择偏倚；年龄和性别构成的分母是各城市PCR阳性病例。该研究不提供全国人口分母，不能外推全国感染率；S68仅用于第4章直接检测和第6章病原可见性外部校准，`formal_model_input` 固定为 `false`，不进入第7章S7正式输入。
