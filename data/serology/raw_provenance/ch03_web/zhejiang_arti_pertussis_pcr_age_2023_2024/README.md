# S82：浙江 ARTI 患者 2023—2024 年百日咳 PCR 年龄分层

## 来源与许可

- 文章：Wang H, Fu M, Chen W, Ma Y. *Post-COVID-19 pandemic changes in pertussis incidence among patients with acute respiratory tract infections in Zhejiang, China*.
- 期刊：*Frontiers in Microbiology*（2024）
- DOI：<https://doi.org/10.3389/fmicb.2024.1448997>
- PMCID：PMC11342075
- 开放许可：Creative Commons Attribution 4.0 International（CC BY 4.0）
- 研究时间：2023-01-01 至 2024-05-31
- 地理范围：浙江省三家医院

## 字段与分母

Table 1 给出五个年龄组和总计的 PCR 检测数及阳性数：0—4岁 431/3,256、5—10岁 1,270/3,841、11—18岁 199/692、19—40岁 61/416、>40岁 58/355，总计 2,019/8,560（阳性/检测）。`negative_pcr` 是检测总数减去阳性数，仅用于显式检查计数恒等式。

分母是因急性呼吸道感染就诊并接受百日咳 DNA 检测的医院患者，不是浙江或全国人口分母。论文展示按周/月份的检测趋势，但没有公开完整年龄×月份整数表，本文不从图形重建。`formal_model_input=false`，仅用于第4章近期医院检测入口和年龄梯度的外部校准。

## 生成与边界

由 `analysis/scripts/ch4_zhejiang_arti_pertussis_pcr_age_2023_2024.py` 从开放全文 Table 1 生成安全聚合表。不含个体记录、原始序列或拟合对象。
