# S73：重庆市五岁以下百日咳病例与免疫史聚合表（2019—2023）

来源：Liu 等，*Human Vaccines & Immunotherapeutics*，题目为
“Pertussis epidemiological surveillance and immunization history in children under five years in a megacity in China from 2019 to 2023”。

- DOI：10.1080/21645515.2025.2460273
- PMID：39924641；PMCID：PMC11812399
- 公开全文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC11812399/>

Table 1 提供 2019—2023 年五个年龄组（0—2、3—5、6—18、19—24 和 >24 月龄）的逐年整数病例数，共 4,135 例。Table 2 提供同一年龄组按 0、1、2、3、4 剂 DTaP 接种史分层的病例整数计数。正文仅给出这些年龄组的 2019—2023 年平均报告发病率；逐年龄×年份人口分母和月度年龄交叉表未公开。

脚本保留病例计数、五年平均发表率和接种史计数，人口分母为空，不从率反推分母，所有行 `formal_model_input=false`。该资产可用于重庆地区年龄结构与免疫史外部校准，不能解除第4章年龄—年份病例—人口契约，也不能写入 S7 的正式 `case_monthly.csv`。

生成脚本：`analysis/scripts/ch4_chongqing_under5_2019_2023.py`。
