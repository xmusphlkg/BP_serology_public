# Prem 2021 中国接触矩阵聚合结果

- **source_id**: S28
- **原始论文**: Prem K, van Zandvoort K, Klepac P, et al. *Projecting contact matrices in 177 geographical regions: An update and comparison with empirical data for the COVID-19 era*. PLoS Computational Biology. 2021;17(7):e1009098. DOI: [10.1371/journal.pcbi.1009098](https://doi.org/10.1371/journal.pcbi.1009098)
- **数据接口**: `contactdata` 1.1.0, 中国 `data_source = "2020"`；接口仓库为 [socialcontactdata/contactdata](https://github.com/socialcontactdata/contactdata)。
- **获取与转换**: 从 S7 上游 `data/interim/contact_matrix_prem2021.csv` 同步已审计的 12 年龄组长表。该表由上游公开 contactdata 矩阵经人口加权年龄映射和互惠校正得到，保留 `all`、`home`、`school`、`work`、`other` 五个场景。
- **数据边界**: 720 行，5 个场景×12×12 年龄配对；中国全国合成矩阵，不是 31 省实测接触调查。0—4 岁拆分为月龄和低龄组、5—9 岁拆分为学龄组，均沿用上游公开转换规则。
- **用途**: 第5章接触结构外部参照和第7章 S7 接触率输入候选。它不能补充病例年龄、人口分母、接种及时性或血清学分母，也不单独使 S7 正式拟合就绪。
- **许可**: 原始论文和数据按 CC BY 4.0；本目录只保存公开聚合长表和校验说明，不保存原始 RDS 或个体记录。

## 校验

```text
SHA-256: 5b7dec9e62830eeafcf883da0fbc3d40daefdb6cd7c5f668ff5e6f75188186ce
行数: 720
每个场景: 144 行
is_synthetic: 全部为 False
互惠校正后最大误差: 1.19×10^-7（上游诊断）
```

校验脚本为 `analysis/scripts/ch7_contact_matrix_external.py`。该脚本只读取本仓库聚合表，不生成模型结果。
