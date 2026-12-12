# S87 — Zhejiang pertussis serology, 2020

- **Source:** He H, Zhu Y, Jin M, et al. *The decline in immunity and circulation of pertussis among Chinese population during the COVID-19 pandemic: A cross-sectional sero-epidemiological study*. Vaccine. 2022;40(48):6956–6962. DOI: 10.1016/j.vaccine.2022.10.020. PMCID: PMC9581792.
- **Sampling:** 2020 cross-sectional survey across all 11 Zhejiang cities; 4,459 participants aged 0–59 years, sampled by age strata.
- **Aggregate:** Table 1 gives age-stratified integer counts for anti-PT IgG <5, ≥20, ≥80 and ≥100 IU/mL. The age rows sum to 4,459; ≥20 age counts sum to 1,330, whereas the published total is 1,329, ≥80 to 427, and ≥100 to 319.
- **Boundary:** Provincial single-window health survey; no national age-year population denominator or reporting-process linkage. All rows are `formal_model_input=false`; no rate-to-count reconstruction or national incidence conversion is performed.

原文内部不一致经Europe PMC全文XML再次确认：≥20年龄计数之和为1330、总计1329，未自行修正。高阈值联合输入只使用闭合的≥80/≥100计数；原始<5和≥20列保留在原表。派生表 `_ordered_categories.csv` 为十个年龄组的<80、80–<100、≥100互斥计数，不纳入Total行。

原刊Methods将≥80 IU/mL作为近期感染指标时要求前一年未接种含百日咳成分疫苗；Table 1的年龄计数没有按该条件分层，且包含婴幼儿。因此，两表中的高阈值类别仅为抗体浓度分类，不能直接作为近期感染人数或概率。数值和年龄组均未变，表内定义与派生说明已同步该限制。
