# 济南肺炎患儿百日咳血清学率（S66）

- 原始论文：*Seroprevalence of diphtheria and pertussis immunoglobulin G among children with pneumonia in Ji'nan, China*. BMC Pediatrics. 2018;18:359。
- DOI：`10.1186/s12887-018-1337-y`；PMID：`30518371`；PMCID：`PMC6282317`。
- 公开全文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC6282317/>。
- 研究窗口与抽样框：2014年8月至2015年3月，齐鲁儿童医院呼吸科住院肺炎患儿，Table 1分析集484人，4个年龄层。
- 聚合文件：`aggregate/ch4_jinan_pneumonia_serology_2014_2015.csv`，与 `thesis/assets/tables/ch4_jinan_pneumonia_serology_2014_2015.csv` 同步。
- Table 1公开anti-PT-IgG ≥40 IU/mL阳性率及95% CI和年龄层分母，但没有独立阳性整数。脚本保留分母和原文率，`numerator`固定为空，不从率反推计数。

## 使用边界

这是单院肺炎患儿样本，不是健康人群或全国年龄—年份抽样框。它可用于检测阈值和儿童血清学率的外部参照，但没有与全国报告过程相容的分母；`formal_model_input` 固定为 `false`，不进入第4章正式后验或第7章 S7 输入。
