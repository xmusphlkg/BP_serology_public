# 广东省 2010 年百日咳血清学年龄分层聚合（S65）

- 原始论文：*The seroepidemiology of immunoglobulin G antibodies against pertussis toxin in China: a cross sectional study*. BMC Infectious Diseases. 2012;12:138。
- DOI：`10.1186/1471-2334-12-138`；PMID：`22892100`；PMCID：`PMC3447642`。
- 公开全文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC3447642/>；许可：开放获取。
- 研究窗口与抽样框：2010年9月，广东省21个地级市所属县或行政区随机抽样；1,313名0—95岁健康受试者完成分析。
- 聚合文件：`aggregate/ch4_guangdong_serology_2010.csv`，与 `thesis/assets/tables/ch4_guangdong_serology_2010.csv` 同步。
- Table 1提供9个年龄层及总计的样本量、平均anti-PT-IgG（95% CI）和三列计数/百分比。提取脚本保留 `<30 IU/mL`、论文原表标为 `≥30 IU/mL` 的列以及 `≥100 IU/mL` 列的原始整数计数。

## 内部一致性边界

原表中 `≥30 IU/mL` 列的年龄行计数合计117（与摘要报告的117/1,313一致），但总计单元格为93（7.08%，等于117减去≥100列的24）。因此脚本将该列标记为 `ge30_column`，保留原始年龄行和总计，不把它解释为可直接合并的包容性阈值。`<30` 和 `≥100` 两列分别与总计1,196和24一致。该内部不一致是可审查的阻断项，不能通过比例反推或自动校正。

## 年龄和近期接种定义

Table 1将最末年龄组写作 `>51`，Methods分组文字写作 `≥51`；该汇总表沿用表1的 `gt51y` 标签，但恰为51岁的受试者归属未明，不能认为这一标签解决了原文冲突。原文将≥100 IU/mL解释为近期或活动性感染还要求前一年未接受加强免疫；抗体阈值本身不是确诊感染。

## 使用边界

这是广东省单月健康人群血清学横断面，不是全国年龄—年份感染负担。表格计数可作为成人、青少年和儿童血清学年龄梯度的外部校准候选；`formal_model_input` 固定为 `false`，不进入第4章正式后验或第7章 S7 输入。
