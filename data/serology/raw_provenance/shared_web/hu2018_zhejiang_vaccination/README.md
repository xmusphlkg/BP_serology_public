# S75：浙江省免疫规划信息系统出生队列覆盖与及时性（2010—2016）

- 原始研究：Hu Y, Chen Y, Liang H, Wang Y. *Routine vaccination coverage of children aged 1–7 years in Zhejiang province, China*. Human Vaccines & Immunotherapeutics. 2018;14(12):2876–2883. DOI: [10.1080/21645515.2018.1504523](https://doi.org/10.1080/21645515.2018.1504523); PMID [30047821](https://pubmed.ncbi.nlm.nih.gov/30047821/); PMCID [PMC6343626](https://pmc.ncbi.nlm.nih.gov/articles/PMC6343626/)。
- 数据范围：浙江省10个城市（湖州未纳入该信息系统研究），2010—2016年出生且登记于ZJIIS的4,613,160名儿童；数据提取日期为2017-12-31。
- 纳入结果：Table 2的2010—2016出生队列DTP≥3覆盖率及城市队列规模；Table 3的2010—2015出生队列、24月龄前DTP≥4覆盖率；Table 4的2010—2012出生队列、4岁前DTP≥4覆盖率；Table 5的2010出生队列、7岁时DTP≥4覆盖率；Table 7的2016出生队列DTP3延迟类别（无延迟、延迟1—3个月、延迟≥3个月）。
- 数据边界：文章公开的是百分比和ZJIIS队列规模，未公开逐剂次整数分子、个体接种日期或城市级及时性风险集。脚本保留发表的比例与分母字段，不以比例重构分子；所有行固定为 `formal_model_input=false`，仅作第5章和第7章省级外部实施校验。
- 及时性定义：除出生剂次外，按推荐月龄后30日内为及时；多剂次疫苗只评价最后一剂。该定义来自文章方法段，不能直接替代2025程序的逐剂次日期记录。
- 许可与隐私：只保存开放论文中的聚合表，不复制ZJIIS个体记录。

生成脚本：`analysis/scripts/ch5_hu2018_zhejiang_vaccination.py`。
