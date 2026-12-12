# S47：上海市含百日咳成分疫苗及时性（2018—2023）

来源为 Huang 等发表于 *Human Vaccines & Immunotherapeutics* 的开放获取论文：
“Impact of the COVID-19 pandemic on the timeliness of pertussis-containing vaccination: A cohort study in Shanghai, China”，DOI：
<https://doi.org/10.1080/21645515.2025.2541496>。文章采用上海市综合疫苗管理和接种服务信息系统，
从 331,633 条记录中随机抽取 10% 进行分析，最终纳入 32,967 名儿童，并按疫情时期分组。
文章正文 Table 1 报告各组样本量及第 1—3 剂及时率均值（标准差），Table 2 报告第 1—3 剂
Kaplan–Meier 接种时间和最终接种比例。论文为 CC BY-NC 4.0。

脚本 `analysis/scripts/ch5_shanghai_timeliness.py` 逐项转录这两张公开表。表 1 的及时率
原文以比例表示，输出中的 `estimate_pct` 和 `sd_pct` 仅作乘以 100 的单位转换；未从均值和
样本量反推整数及时接种数。表 2 的 `coverage_km` 行保留原文的 90%/95% 接种时间（周）、
95% CI 和最终接种比例（%）。

- 输出：`aggregate/ch5_shanghai_pertussis_timeliness_2018_2023.csv`
- 行数：24（3 个时期样本量、9 个及时率均值/标准差、12 个 Kaplan–Meier 覆盖率端点）
- 研究时段：出生记录覆盖 2018-09-01 至 2023-08-30；疫情时期按文章定义
- SHA-256：`95776f133156863759804d510c8a55c8cda8470969747a90f606f95fbe60ded3`

该数据是上海市抽样接种记录的外部程序及时性证据，不代表全国覆盖率，也不提供可重建的
逐剂次日期或分省分母，因此不进入 S7 全国正式接种输入。表 2 未报告第 4 剂，不能用于
推断 DTaP4 覆盖率。

2026-11-01核对原文Table 2：基线期第3剂点估计98.95%低于其所列95% CI下限99.00%。保留原文点值和区间，不自行改正；该行注记标为内部不一致、待来源澄清，不用于区间推断。此前未标注版本SHA-256为 `908e2d4792586ef28405c7f8288225c88a9496b35e163fa44eea9638b7ded723`。

2026-11-01复核原文：摘要与Methods将2018-09-01—2023-08-30描述为出生日期范围，Results则称记录登记范围；摘要与Methods按接种资格窗口说明分期，Results按首剂接种时点描述分组。公开聚合不足以确定这些描述的对应关系，表格逐行保留该限制，不将其作为可直接对照的同一日期字段。
