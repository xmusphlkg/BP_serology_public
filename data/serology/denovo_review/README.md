# 全球百日咳人群血清调查：中国疾病负担的证据

[打开核查工作簿](独立检索与证据核查.xlsx) · [绪论第1.2.4节](../../../thesis/chapters/01_introduction.md#124-人群血清学调查中的百日咳暴露与年龄差异) · [第3章方法与讨论](../../../thesis/chapters/03_true_burden.md)

本轮从数据库重新建立文献集，检索日为2026年11月25日。研究问题是中国报告病例的年龄和时期变化有多少独立的血清暴露证据，以及国际调查的哪些结果可以在相同定义下解释。三位代理分别负责全球检索、中文检索及重复调查，主代理补检OpenAlex、合并题录、裁决冲突和核算结果。正文主要数据另行按原始来源核查。全体题录的判断采用代理辅助题名摘要筛查，部分采用规则辅助，未经两名人类研究者独立双筛。研究方案在检索当日形成，未预注册。

## 查阅和复算

| 文件 | 可以检查的内容 |
| --- | --- |
| [方案](protocol.md)、[全球检索](global/search_runs.csv)、[中文检索](china/search_log.csv)、[OpenAlex补检](openalex_runs.csv)、[期刊手检及未成功的平台](china/portal_search_log.csv) | 检索词、实际返回、时间及覆盖。两项专题检索的原始响应另见 [primary/search_snapshots](primary/search_snapshots/) |
| [流程计数](flow.csv)、[逐篇总台账](screening_ledger.csv) | 按数据库和引文追溯分别统计。include表示有原始人群调查依据；pending保留资格或原始结果尚不明确的文献；linked_report标注关联发表 |
| [原始估计定位](extraction_index.csv)、[中文研究](china/estimates.csv)、[全球研究](global/estimates.csv) | 从稳定题录号定位CSV具体行；结构化提取、摘要可纳入叙述、只有题名三者分别标明。每个原始文件保存原单位、分母与证据位置 |
| [跨期差值](../../../analysis/results/serology_denovo_primary_contrasts.csv)、[跨期原表及设计](primary/README.md)、[嵌套界值比较](nested_thresholds.csv) | 原报整数、分组分母、Wilson区间、独立样本Newcombe差值区间及山东的直接年龄标准化 |
| [与既有综述逐篇比对](review_check.csv)、[按引文追到的原文及判定](primary/referral_review.csv) | Ma 2026的164条与朱瑶等2024年的39条有可核清单。独立检索先冻结，再做标识符、双语题名及文献定位核对。仅引文追溯找到的文献单独计数 |

PubMed与Europe PMC大量交叠。OpenAlex补检以题名中的疾病与血清流行病学词根为限，专查该索引未标记PubMed的记录，跨库仍按标识符和题名去重。中文检索以SinoMed为主，另查《中华预防医学杂志》近两年的期刊目录。万方及知网未能导出可核查的完整结果。摘要明示原始人群和抗体指标的报告可用于叙述。主分析进一步要求抽样年龄、阈值、时段和可复核计数；没有原报分子时保留缺失。课题组的旧工作簿未作为数据库主题检索的起点。早先已核实的题录别名和原始来源仅在引文追溯轮使用。

## 对论文判断的影响

- **跨期变化**。从2018—2019到2020—2021年，山东3岁及以上样本中anti-PT IgG ≥100 IU/mL比例下降2.01个百分点（82/2 428至31/2 271，95% CI下降1.15～2.90），江苏盐城和淮安15岁及以上样本则上升4.56个百分点（5/560至24/440，95% CI上升2.44～7.15）。固定山东七年样本的年龄构成后下降方向保留。北京同院体检者2019和2020年各检出1人。三地各自呈现检测时期内的样本变化，调查点、年龄及接种史限制跨地外推。[原文位置和补算](primary/README.md)
- **学龄儿童与成人**。江苏六市2023—2024年抽样中，3岁及以上2 192名受检者有130人同时满足anti-PT IgG ≥80 IU/mL且过去一年未接种。7～9岁组高于15～19岁组。复燃前的广西居民样本中，7～10岁和11～20岁组达到100 IU/mL的比例接近。这些设计可检验当地学龄儿童暴露，不能从不同研究的最高比例推出全国年龄排序。[江苏原始记录](https://www.sinomed.ac.cn/zh/detail.do?ui=2026293908) · [广西人群调查](https://doi.org/10.3967/bes2024.069)
- **一项早于旧综述截止日、独立补检得到的研究**。Zinoune等2021年发表于摩洛哥期刊。对照Ma等表S2全部题名、作者、DOI、国家和调查资料，无该报告。正文第68页给出anti-PT IgG ≥100 IU/mL定义，第69页表II在六个性别年龄组的高阈值人数合计6/91（6.59%，Wilson 95% CI 3.06%～13.65%）。当地单一献血中心采样，未交代历年采样日期及个人接种史。它补充了一个成人暴露地点；导致两次检索覆盖不同的具体原因无从断定。[原刊全文](https://revues.imist.ma/index.php/MJPH/article/download/27142/14315) · [逐格计数](casablanca_table2.csv)
- **界值选择**。欧洲研究中荷兰采自人群调查的同一批1 644份血样，221人达到50 IU/mL，89人达到100 IU/mL，中间区间正好132人。计算两种阳性比例差的区间时使用这一互斥区间的计数。同一多国研究还有剩余血清、医院标本等不同抽样来源。[原文表1和表2](https://doi.org/10.1038/s41467-021-23114-y)

不同抗原、操作符、单位、疫苗排除和抗体时间窗不作统一换算。15岁以上与3岁以上的样本、同批血样的嵌套界值、同队列多篇发表均不作独立队列累计。简单二项区间只反映给定样本量的计数变异。全文可得性及抽样代表性会影响进入定量比较的研究。Meng等所列研究和朱瑶等2022年综述均缺少可逐篇确认的完整纳入清单，未计算其召回比例。医保、报告或住院资料的独立系统检索不在本轮范围。

## 运行顺序

从仓库根目录执行。可直接从冻结的CSV重建汇总。重新联网检索宜复制目录另存新快照，保留本次返回及筛选判断。PubMed、Europe PMC、OpenAlex及SinoMed返回的内容会更新。

```bash
python3 sources/review/ch1_serology_denovo/primary/analyse.py
python3 sources/review/ch1_serology_denovo/thresholds.py /tmp/pertussis-threshold-primary
python3 sources/review/ch1_serology_denovo/primary/reconcile_citations.py
python3 sources/review/ch1_serology_denovo/integrate.py
```

全球分支的抓取和筛查流程见 [global/README.md](global/README.md)，中文分支见 [china/README.md](china/README.md)。OpenAlex检索由 [openalex_search.py](openalex_search.py) 重放。各原文按其期刊或数据库所列条款使用。摩洛哥PDF的SHA-256为 `5134d32985b5bfa96544c519e009defa3788d409062868fe11fb3cd8d9e3111b`，卡萨布兰卡表保留公开原表的聚合计数。
