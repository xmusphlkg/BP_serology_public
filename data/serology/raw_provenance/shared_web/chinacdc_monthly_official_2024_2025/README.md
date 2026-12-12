# 中国疾控中心法定传染病月报中的百日咳全国聚合（S40）

该目录保存中国疾病预防控制中心“全国法定传染病疫情情况”月度页面中的百日咳报告病例数和死亡数，覆盖2024年1月至2025年12月。每行对应一个月度页面，保留原始页面 URL、报告区间和统计口径。月报注释说明发病数和死亡数按终审日期统计。

- 页面索引：<https://www.chinacdc.cn/jksj/jksj01/index.html>；<https://www.chinacdc.cn/jksj/jksj01/index_1.html>；<https://www.chinacdc.cn/jksj/jksj01/index_2.html>
- 提取脚本：`analysis/scripts/ch4_chinacdc_monthly_official.py`
- 获取日期：2026-10-25
- 聚合文件：`aggregate/ch4_chinacdc_monthly_official_2024_2025.csv`（24个月）
- 论文镜像：`thesis/assets/tables/ch4_chinacdc_monthly_official_2024_2025.csv`

## 使用边界

这是官方全国月度报告监测序列，不包含年龄、人口分母、省级分层、疫苗覆盖率、检测入口或报告延迟字段。2024年月度计数合计494,321例，2025年合计35,679例；这些合计与S22年度终审表中的年度计数分别保留为不同来源，不强行拼接或校正。该表用于时间趋势和官方报告口径的外部核验，不进入第4章正式四层观测似然，也不直接写入S7正式`case_monthly`输入。
