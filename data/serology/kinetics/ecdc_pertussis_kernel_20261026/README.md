# S97 ECDC 百日咳抗体来源模型适配

ECDC官方seroincidence 2.0.0软件页：https://www.ecdc.europa.eu/en/publications-data/seroincidence-calculator-tool 。软件按其建议引用为2018版。原始包、GPL-3许可、完整3000×7联合参数和官方R函数对照均保存在外部 `external_kinetics_cache/kinetics_open_model_20261026/`；不把RData或参数大对象复制入论文。作者模型参数Monte Carlo行不是个体原记录，也不是3000人的样本量。

论文原创Python适配在analysis/scripts/ch4_ecdc_pertussis_kernel.py；外部S97目录code有本次快照，metadata保留输入/代码/输出hash。原行序配对不拆散，使用模型4的指数上升和幂律下降，按40/80/100的来源IgG-PT IU单位计算17个指定日龄的响应类别概率。这里日龄从来源模型时间原点计，不等同精确感染获得日；官方方法以症状起点代理感染时间。

另在6个预设年发生强度、3个阈值上与官方.rhoCdf4的m=0、age=NA结果对照，18项最大差5.55e-16。该检验不包括有限年龄、既往疫苗、实验室误差或自然增强；固定时间核和Poisson最近事件积分后的横断面CDF分开实现。4项独立数学/边界测试通过。新鲜上下文核验见notes/ch4_ecdc_kernel_independent_review_20261026.md。

分布的2.5%、50%、97.5%分位描述来源模型的响应异质性及其混合估计不确定性，不是参数后验CI，不再额外附加binomial CI。IU标签来自软件教程；尚未证明原RIVM U/ml转换链、WHO06/140和中国各试剂可互换。原临床症状病例抽样也不直接代表全部无症状感染者。来源模型现在可计算，科学迁移及中国感染负担校准仍未完成。禁止以formal_model_input=false之外的标记自动晋级。
