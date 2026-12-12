# 湖州百日咳血清学年龄分层聚合（S63）

- 原始论文：Liu Y, Zhang C, Wang Y, et al. *Seroepidemiology of pertussis in Huzhou: A population-based, cross-sectional study*. PLOS ONE. 2024;19(5):e0303508。
- DOI：10.1371/journal.pone.0303508；PMID：38768133；PMCID：PMC11104605。
- 公开全文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC11104605/>；许可：CC BY。
- 研究窗口：2023年9月1日至10月1日；浙江省湖州市；Table 1 纳入1,015名常住居民，九个年龄层和总计行。
- 聚合文件：`aggregate/ch4_huzhou_serology_2024.csv`；与 `thesis/assets/tables/ch4_huzhou_serology_2024.csv` 同步。
- 提取内容：Table 1 明确报告的 anti-PT-IgG <5、≥40 和 ≥100 IU/mL 计数、百分比与各层分母。九个年龄层分母合计1,015，三个阈值计数分别合计411、116和16，与论文总计行一致。
- 提取脚本：`analysis/scripts/ch4_huzhou_serology_2024.py`；输入为受控工作区的 `/tmp/huzhou.xml`，不把 XML、个体记录或原始检测读数纳入论文仓库。

## 使用边界

这是湖州市单市、单次横断面健康人群血清学外部校准候选，不代表中国全国感染负担。阈值计数反映论文定义的抗体构念，不能与报告病例直接相加，也不能在没有抽样框、抗体动力学和观测过程校准时直接进入第4章正式后验或第7章 S7 输入；`formal_model_input` 固定为 `false`。
