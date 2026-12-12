# 武进区 2024 年百日咳病例与血清学聚合（S64）

- 原始论文：*Pertussis epidemiology and seroprevalence in Wujin District, Changzhou, China, 2024*，BMC Infectious Diseases，2026；DOI `10.1186/s12879-026-12799-5`，PMID `41680669`，PMCID `PMC13005502`。
- 公开全文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC13005502/>；许可：CC BY 4.0。
- 病例窗口：2024年全年，武进区报告百日咳病例28例。Table 1直接报告 `<1`、`1–4`、`5–9` 和 `≥10` 岁病例数、病例构成百分比和年龄别报告发病率。
- 血清学窗口：论文标记为2024年横断面调查，纳入521名3个月至74岁健康受试者。Table 2直接报告九个年龄层及总计的anti-PT-IgG ≥20 IU/mL阳性数和作者的近期感染分类（≥80 IU/mL且前一年未接种百日咳疫苗），以及样本数、百分比和抗体中位数（IQR）。作者明确超过15岁人群的接种登记无法获取。原文结果段另报告总体≥80 IU/mL为12/521，排除前一年接种的1人后为11/521；年龄层的未排除计数未公布，不能将1人分配至某年龄组。
- 聚合文件：`aggregate/ch4_wujin_pertussis_2024.csv`；与 `thesis/assets/tables/ch4_wujin_pertussis_2024.csv` 同步。
- 提取脚本：`analysis/scripts/ch4_wujin_pertussis_2024.py`；输入为公开 BioC XML `/tmp/PMC13005502.xml`。论文仓库不保存 XML、个体记录或原始检测读数。

## 使用边界

这是单区、单年度病例监测与单次健康人群血清学调查。病例分母是该区报告病例总数，血清学分母是调查参加者，二者都不是全国年龄—年份人口或检测入口分母。作者定义的近期感染分类是抗体阈值和接种史的复合指标，并非确诊感染，也不能视为年龄别无条件≥80抗体计数；原文接种记录缺失进一步限制其解释。`formal_model_input` 固定为 `false`，不得进入第4章正式后验或第7章 S7 输入。血清学人数取自论文表格和结果段，不由百分比反推。
