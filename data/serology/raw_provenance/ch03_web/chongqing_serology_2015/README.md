# S76：重庆市2015年健康人群百日咳血清学全文聚合

- 原始研究：姚宁、王青、周春碚。《2015年重庆市健康人群百日咳抗体水平特征分析》，《疾病监测》2017，32(6)：490–493，DOI `10.3784/j.issn.1003-9961.2017.06.012`。
- 来源入口：[DOI页面](https://doi.org/10.3784/j.issn.1003-9961.2017.06.012)；开放PDF镜像：[csmedlab PDF](https://csmedlab.com/wp-content/uploads/2021/03/2015%E5%B9%B4%E9%87%8D%E5%BA%86%E5%B8%82%E5%81%A5%E5%BA%B7%E4%BA%BA%E7%BE%A4%E7%99%BE%E6%97%A5%E5%92%B3%E6%8A%97%E4%BD%93%E6%B0%B4%E5%B9%B3%E7%89%B9%E5%BE%81%E5%88%86%E6%9E%90_%E5%A7%9A%E5%AE%81.pdf)。
- Table 1提供6个年龄层（1–2、3–4、5–6、7–14、15–19和≥20岁）及3个互斥的 anti-PT-IgG 分类。排除近一年接种含百日咳成分疫苗者后，分析样本为944人；`<40 IU/mL`、`40–100 IU/mL`和`>100 IU/mL`分别为903、30和11人。
- 聚合表：`aggregate/ch4_chongqing_serology_2015_fulltext.csv`，共18行。脚本为 `analysis/scripts/ch4_chongqing_serology_2015_fulltext.py`。
- 数据边界：该研究是重庆六个区县的健康人群横断面调查，未提供全国年龄—年份抽样框、人口分母、报告概率或纵向抗体动力学。`>100 IU/mL`按原文作为近期感染分类保留，但不换算为全国感染率；全部行固定为 `formal_model_input=false`，仅用于第4章外部血清学校准。
- 复核记录：开放PDF镜像 SHA-256 为 `e67864ce9c1976b9951b815dd63d315044eca4a8e19e87c1eb575646a5fc1768`；本仓库只保存聚合表，不保存PDF或个体记录。
