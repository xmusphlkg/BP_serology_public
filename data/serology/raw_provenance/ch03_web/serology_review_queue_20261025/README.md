# 血清学来源审核队列（2026-10-25）

`notes/ch4_serology_review_queue_20261025.csv` 由
`analysis/scripts/ch4_serology_review_queue.py` 从上游
`PertussisChina/data/interim/serology_extraction.csv` 的研究级字段生成。输出只保存每项研究的行数、字段完整性、审核原因计数和公开文献定位信息，不复制测试分母、阳性率、实验方法原文、阳性数或个体记录。

上游审计显示共有 60 项研究、811 行，`accepted_rows=0`；当前所有阳性数均由 `Size + PostiveRate` 反推，不能提升为 `data/processed/serology.csv`。本队列中的 `metadata_verified` 仅表示地区、时间窗、样本规模或年龄范围与公开记录相符，不表示逐行分子/分母已核验。

公开定位记录：

- 重庆沙坪坝区：<https://www.jbjc.org/article/doi/10.3784/jbjc.202405280308>
- 河南安阳：<https://www.syyfyx.com/CN/10.3969/j.issn.1006-3110.2024.10.012>
- 河南省 2022—2023 年血清学：<https://www.sinomed.ac.cn/article.do?ui=2024407213>
- 中国五省 2017—2018 年研究：<https://pmc.ncbi.nlm.nih.gov/articles/PMC11572084/>
- 江苏省 2019—2022 年研究：<https://pmc.ncbi.nlm.nih.gov/articles/PMC10962620/>

下一步需要在上游作者维护的工作簿中补入原文明确的 `Positive` 精确计数，并确认 PT-IgG、阈值、年龄层、采样日期及同一样本多阈值嵌套键。队列中的所有记录保持 `blocked_review_only`，不会触发模型拟合或产生后验结果。
