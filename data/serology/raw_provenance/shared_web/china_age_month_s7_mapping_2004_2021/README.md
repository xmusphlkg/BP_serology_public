# S46：全国年龄—月份报告到 S7 年龄组的透明映射候选

S46 由论文仓库脚本 `analysis/scripts/ch4_age_month_s7_mapping.py` 读取已登记的
S39（公共卫生科学数据中心 `ReportAgeMonth` 公开报表），按发布的年龄带映射到
S7 的 12 个年龄组。1—9 岁及 10—14、15—19、20—39、40 岁以上均按年龄带直接
归并；0 岁报告带按 2/12、2/12、2/12、6/12 分配到四个婴儿组。`不详`病例不
被丢弃，逐月保存在映射审计表中。

- 映射候选：`aggregate/ch4_china_age_month_s7_candidate_2004_2021.csv`
- 守恒审计：`aggregate/ch4_china_age_month_s7_mapping_audit_2004_2021.csv`
- 映射表 2,308 行；2004—2021 年 216 个月；映射病例 118,360 例
- 未详病例 2 例；原始 S39 总计 118,362 例
- 候选表 SHA-256：`d81e8f9e5a02199035c74c744b91828217a1cd0dddb573eef9397d4a2b9e404d`
- 审计表 SHA-256：`950f52dfa35dfd295f34312feba09f41e233dcc7edcc0ade4514fbfabf97fd9a`

S46 是派生的全国报告计数候选，不是原始逐省病例表。它缺少人口分母、报告
延迟、诊断变更和完整年龄—月份单元，且0岁月龄分配是敏感性假设；因此只用于
外部年龄—月份方向核验，不写入上游 `data/processed/case_monthly.csv`。
