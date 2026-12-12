# 中国百日咳年龄—月份报告聚合外部校验（S39）

该目录保存中国公共卫生科学数据中心公开报表系统 `ReportAgeMonth.rptdesign` 对百日咳（`diseaseId=23`）按年份和月份查询得到的全国年龄组报告病例、报告死亡、报告发病率和报告死亡率聚合结果，覆盖 2004—2021 年 216 个年月查询。原始导出按年龄标签稀疏返回，缺失年龄—月份行保持缺失，不在本目录中补写为零。

- 数据库元数据页：<https://www.phsciencedata.cn/Share/ky_sjml.jsp?id=09163f05-0e42-4e24-a524-dc6ddf8206ac>
- 报表模板：`https://www.phsciencedata.cn/Share/frameset?__report=ReportAgeMonth.rptdesign&years={YEAR}&diseaseId=23&months={MONTH}&__format=xls`
- 获取日期：2026-10-25
- 聚合文件：`aggregate/ch4_china_age_month_2004_2021.csv`（3,137 条年龄—月份记录）
- 相关年度报表：S27 的 2004—2020 年年龄—年份聚合；2021 年与接口年龄报表的 9,611 例总数一致。

## 使用边界

该表是全国报告监测构念的年龄—月份外部校验，不是潜在感染模型的正式输入。报表未提供与 S7 12 个年龄组完全一致的映射、逐省分层、逐行人口分母、报告延迟、检测入口、诊断标准变更或不确定性区间。虽然 2004—2020 年按年龄—月份合计与 S27 年度报告病例逐年一致，但这只说明两个公开报表维度在报告计数上相容，不能将报告率解释为感染率，也不能由年龄别报告率反推出人口分母。该表不进入第4章四层 Bayesian 观测似然，也不直接写入 S7 `data/processed/case_monthly.csv`。
