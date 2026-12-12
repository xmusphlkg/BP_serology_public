# 中国百日咳全国监测统一融合数据源（跨章共用）

本目录保存由 `analysis/scripts/build_china_surveillance_unified.py` 统一生成的全国百日咳监测标准数据源，供论文各章直接读取，避免不同章节重复拼装或混用统计口径。

## 文件清单

- `china_pertussis_age_year_2004_2024_26groups.csv`：2004—2024年26个精细互斥年龄组（0～9岁单岁组 + 10～85+岁5岁组；含2004年2例不详）订正年报，系公共卫生科学数据中心（PHSDC）26行报表与大疫情网（NNDRS）19组年报逐单元格交叉锚定合并而成（全部21年×20组=420个单元格病例差与死亡差均为0），2010—2024年统一配用UN WPP 2024单岁人口分母。
- `china_pertussis_age_year_2004_2025_19groups.csv`：2004—2025年22个完整年度的大疫情网19个互斥年龄组订正年报（含2025年33364例、死亡0例的完整19组年龄结构）。
- `china_pertussis_age_year_2010_2024_5bands.csv` / `china_pertussis_age_year_2010_2024_8groups.csv`：2010—2024年标准化5年龄段与全生命周期8年龄组年度发病率表（统一UN WPP 2024分母）。
- `china_pertussis_monthly_2010_2025_unified.csv`：2010年1月—2025年12月（192个月）国家卫健委/国家疾控局公开月报（终审日期口径，与第2章主序列完全一致）并列大疫情网2010—2024年（180个月）发病日期月报敏感性序列（对数相关 r = 0.9948）。
- `china_pertussis_surveillance_reconciliation_2004_2025.csv` & `audit_summary.json`：2004—2025年三套口径年度对账审计表。
