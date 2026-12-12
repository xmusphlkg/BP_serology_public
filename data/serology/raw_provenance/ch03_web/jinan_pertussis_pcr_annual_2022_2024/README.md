# S81：济南儿童医院 2022—2024 年百日咳 T-NGS 年度聚合

## 来源与许可

- 文章：Molecular epidemiological characteristics of pertussis in a pediatric hospital in Jinan City, China, 2022 to 2024
- 期刊：*Frontiers in Public Health*（2025）
- DOI：<https://doi.org/10.3389/fpubh.2025.1657953>
- PMCID：PMC12436086
- 开放许可：Creative Commons Attribution 4.0 International（CC BY 4.0）
- 研究时间：2022-01-01 至 2024-12-31
- 地理范围：山东济南一所三级儿童医院

## 字段与分母

`ch4_jinan_pertussis_pcr_annual_2022_2024.csv` 保存文章 Table 1 与结果段落中的年度 T-NGS 阳性数和检测总数。2022 年为 409/2,810，2023 年为 450/13,797，2024 年为 1,113/3,452；三年合计 1,972/20,059。`negative_pcr` 是检测总数减去阳性数，且仅用于复现文章报告的整数检测分母。

分母是因急性呼吸道感染就诊的儿童呼吸道标本 T-NGS 检测数，不能解释为济南或山东人口发病率。论文给出了年龄×年份的阳性病例数和阳性病例构成比例，但没有公布年龄分层检测分母；本项目不从比例反推年龄分母，也不把年度表改写为年龄×月份输入。`formal_model_input=false`，仅用于第4章地区医院检测入口和年度变化的外部校准。

## 生成与边界

由 `analysis/scripts/ch4_jinan_pertussis_pcr_annual_2022_2024.py` 从公开 Table 1/结果段落的整数值生成。仅保留安全的年度聚合，不包含个体记录、原始测序数据或拟合对象。
