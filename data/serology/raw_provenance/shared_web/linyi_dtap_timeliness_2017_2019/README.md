# S48：山东临沂 2017 年出生队列 DTaP 覆盖与及时性

来源为 Zhu 等发表于 *China CDC Weekly* 的开放获取论文：
“Effectiveness of DTaP Against Pertussis in ≤2-Year-Old Children — Linyi Prefecture,
Shandong Province, China, 2017–2019”，DOI：
<https://doi.org/10.46234/ccdcw2023.071>，全文：
<https://weekly.chinacdc.cn/en/article/doi/10.46234/ccdcw2023.071>。
研究纳入 194,981 名 2017 年出生儿童。Table 1 给出第 1—4 剂接种状态计数；结果正文
给出 2 岁前累计覆盖率和按推荐月龄加 1 个月宽限期定义的及时率。论文为开放获取。

脚本 `analysis/scripts/ch5_linyi_dtap_timeliness.py` 将两种公开覆盖率呈现分开保存：
Table 1 的剂次状态计数（92.24%、90.60%、88.67%、71.42%）与结果正文的 2 岁前累计覆盖率
（92.30%、90.73%、88.89%、73.34%）。两者四舍五入结果不完全相同，因此不强行合并。
及时率（69.77%、52.36%、39.27%、27.30%）保留正文原值，未从比例反推整数及时接种数。

- 输出：`aggregate/ch5_linyi_dtap_timeliness_2017_2019.csv`
- 行数：12（4 个 Table 1 剂次状态、4 个 2 岁前累计覆盖、4 个及时率端点）
- 队列：山东省临沂市 2017 年出生儿童，旧程序 3、4、5、18 月龄
- SHA-256：`fcc8cc3236c5d3b3db6dd94991481cce65ea6a649a7ab830e9de751180626f8a`

该数据提供单一地区、单一出生队列的旧程序外部先验，不代表全国覆盖或 2025 年程序，
也不提供逐儿童接种日期。因此仅用于第5章及时性和剂次递减方向的外部校验，不进入 S7
全国正式 `vaccination_schedule` 输入。
