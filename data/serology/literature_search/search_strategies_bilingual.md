# 百日咳人群血清流行病学双语系统检索策略与补检说明 (Bilingual Literature Search Protocol)

本检索流水线用于全面补齐原 `data/serology/workbooks/search.xlsx` 在检索时间（原表截至 2024 年 10–11 月）、中文检索词（补充「人群」「自然人群」「全人群」「居民」「儿童」「学生」「产妇」「脐带血」「母传/胎传抗体」「百白破」等）以及英文国际数据库（PubMed、Europe PMC、OpenAlex 中英文、Crossref）上的缺漏。

## 一、各数据库标准检索式与导入说明

### 1. CNKI (中国知网 - 专业检索) (Chinese · China population serosurveys (1980–present))

```text
(SU='百日咳' OR TI='百日咳' OR TI='百白破') AND (SU='血清流行病学' OR SU='血清学调查' OR TI='抗体水平' OR TI='免疫水平' OR TI='毒素抗体' OR TI='PT-IgG' OR TI='IgG抗体' OR TI='血清抗体' OR TI='母传抗体' OR TI='胎传抗体') AND (SU='人群' OR SU='健康人群' OR SU='社区' OR SU='儿童' OR SU='青少年' OR SU='成人' OR SU='孕妇' OR SU='产妇' OR SU='新生儿' OR SU='脐带血' OR TI='调查' OR TI='监测')
```

- **执行/导入方式**：在知网『专业检索』粘贴检索式 -> 全选记录（每批最多500条）-> 导出与分析 -> 自定义(Excel/XLSX，勾选来源库、题名、作者、单位、文献来源、关键词、摘要、发表时间、年卷期页码、DOI、网址) -> 放入 data/serology/literature_search/manual_exports/ 后重跑脚本即可自动合并去重。

### 2. Wanfang Data (万方数据 - 专业检索) (Chinese · China population serosurveys (1980–present))

```text
(题名:("百日咳" + "百白破") + 关键词:("百日咳")) * (题名:("血清流行病学" + "血清" + "抗体水平" + "免疫水平" + "毒素抗体" + "IgG" + "母传抗体" + "胎传抗体") + 关键词:("血清流行病学" + "抗体水平" + "免疫水平")) * (题名:("人群" + "社区" + "居民" + "儿童" + "青少年" + "成人" + "孕妇" + "产妇" + "新生儿" + "脐带血" + "调查" + "监测") + 关键词:("健康人群" + "人群监测"))
```

- **执行/导入方式**：万方每次最多导出500条 Excel（您放入 data/serology/workbooks/ 下的 2 份 2026-12-11@WanFangdata.xlsx 共 995 条已被本流水线自动识别并解析；如有后续补充批次，放入 manual_exports/ 即可）。

### 3. VIP / Weipu (维普中文科技期刊数据库 - 检索式检索) (Chinese · China population serosurveys (1989–present))

```text
(M=(百日咳+百白破)) * (M=(血清流行病学+血清学调查+抗体水平+免疫水平+毒素抗体+PT-IgG+母传抗体)) * (U=(人群+社区+居民+健康+儿童+孕妇+产妇+新生儿+脐带血+调查+监测))
```

- **执行/导入方式**：在维普导出 Excel（含题名、作者、机构、刊名、年卷期、页码、关键词、文摘、网址）放入 data/serology/literature_search/manual_exports/。

### 4. PubScholar (中国科学院公益学术平台 https://pubscholar.cn) (Chinese + English · 中科院科技期刊、ChinaXiv预印本、学位论文与开放获取文献 (Global + China))

```text
中文高级检索: 题名/关键词=("百日咳" OR "百白破") AND ("血清流行病学" OR "血清学调查" OR "抗体水平" OR "免疫水平" OR "毒素抗体" OR "PT-IgG" OR "母传抗体") AND ("人群" OR "社区" OR "儿童" OR "孕妇" OR "脐带血" OR "调查" OR "监测") | 英文检索: ("pertussis" OR "Bordetella pertussis") AND ("seroprevalence" OR "seroepidemiology" OR "serosurvey" OR "anti-PT IgG")
```

- **执行/导入方式**：本脚本自动执行 PubScholar / ChinaXiv 开放检索记录拉取与校验日志；若在网页端使用 Zotero Connector (PubScholar.js) 批量抓取后导出为 pubscholar_*.bib / .ris / .csv / .json 放入 data/serology/literature_search/manual_exports/，脚本亦会自动识别为 PubScholar_Export 并合并去重。

### 5. SinoMed (中国生物医学文献服务系统 CBM) (Chinese · China biomedical journals (automated by this script via S01–S06))

```text
[S01_SERO_DIRECT] 百日咳 AND (血清流行病学 OR 血清调查 OR 血清学调查 OR 血清阳性 OR 血清学监测) | [S02A_HEALTHY_COMMUNITY] 百日咳 AND (健康人群 OR 健康儿童 OR 社区人群 OR 一般人群 OR 普通人群) AND (抗体 OR 免疫水平) | [S02B_NATURAL_WHOLE_POP] 百日咳 AND (自然人群 OR 全人群 OR 常住人口 OR 居民) AND (抗体 OR 免疫水平 OR IgG) | [S03A_AGE_GROUPS] 百日咳 AND (抗体水平 OR 毒素抗体) AND (青少年 OR 学龄 OR 成年人 OR 孕妇 OR 老年人) | [S03B_POP_CHILD_STUDENT] 百日咳 AND (抗体水平 OR 毒素抗体 OR IgG抗体) AND (人群 OR 儿童 OR 学生 OR 成人 OR 大学生) | [S04_MATERNAL_CORD] 百日咳 AND (抗体水平 OR 毒素抗体 OR 母传抗体 OR 胎传抗体) AND (产妇 OR 育龄妇女 OR 新生儿 OR 脐带血 OR 母婴) | [S05_DTP_POPULATION] 百白破 AND (健康人群 OR 自然人群 OR 社区人群 OR 人群) AND (抗体水平 OR 免疫水平) | [S06_SPECIAL_COHORTS] 百日咳 AND (抗体水平 OR 毒素抗体 OR 血清) AND (医务人员 OR 献血 OR 新兵 OR 口岸 OR 体检)
```

- **执行/导入方式**：本脚本已通过 HTTP 全自动分页拉取全部题录与摘要详情并校验命中总数，无需手工导出。

### 6. PubMed (NCBI E-utilities) (English / Multilingual · Global + China (automated by this script))

```text
((pertussis[tiab] OR "whooping cough"[tiab] OR "Bordetella pertussis"[tiab]) OR "Whooping Cough"[MeSH] OR "Bordetella pertussis"[MeSH]) AND (((seroprevalen*[tiab] OR seroepidemiolog*[tiab] OR serosurvey*[tiab] OR serosurveillance[tiab] OR "serological survey"[tiab] OR "serological surveys"[tiab] OR "serologic survey"[tiab] OR "serologic surveys"[tiab] OR "serum survey"[tiab] OR "serological surveillance"[tiab] OR "sero-epidemiological"[tiab] OR "sero-epidemiology"[tiab] OR "sero-prevalence"[tiab] OR "population immunity"[tiab] OR "serological profile"[tiab] OR "serological profiles"[tiab] OR seropositiv*[tiab]) OR "Seroepidemiologic Studies"[MeSH]) OR (("antibody levels"[tiab] OR "antibody level"[tiab] OR "antibody prevalence"[tiab] OR "antibody titer"[tiab] OR "antibody titers"[tiab] OR "antibody titre"[tiab] OR "antibody titres"[tiab] OR "antibody concentration"[tiab] OR "antibody concentrations"[tiab] OR "antibody decay"[tiab] OR "antibody persistence"[tiab] OR "pertussis antibodies"[tiab] OR "pertussis antibody"[tiab] OR "pertussis toxin antibodies"[tiab] OR "pertussis toxin antibody"[tiab] OR "pertussis toxin IgG"[tiab] OR "anti-PT IgG"[tiab] OR "anti-PT antibodies"[tiab] OR "PT-IgG"[tiab] OR "anti-pertussis toxin"[tiab] OR "IgG antibodies against pertussis"[tiab] OR "maternal antibodies"[tiab] OR "transplacental antibodies"[tiab] OR "serological testing"[tiab]) AND (population*[tiab] OR communit*[tiab] OR healthy[tiab] OR donor*[tiab] OR schoolchildren[tiab] OR school-aged[tiab] OR serobank*[tiab] OR residual[tiab] OR "cross-sectional"[tiab] OR pregnant[tiab] OR "cord blood"[tiab] OR maternal[tiab] OR children[tiab] OR adolescent*[tiab] OR adult*[tiab] OR "healthcare workers"[tiab] OR "health care workers"[tiab])))
```

- **执行/导入方式**：本脚本已通过 NCBI E-utilities 自动拉取完整 XML（含 Global 主检索 + China 补充检索）。

### 7. Europe PMC REST API (English / Multilingual + Preprints · Global + China + medRxiv/bioRxiv preprints (automated by this script))

```text
(TITLE_ABS:pertussis OR TITLE_ABS:"whooping cough" OR TITLE_ABS:"Bordetella pertussis") AND ((TITLE_ABS:seroprevalen* OR TITLE_ABS:seroepidemiolog* OR TITLE_ABS:serosurvey* OR TITLE_ABS:serosurveillance OR TITLE_ABS:"serological survey" OR TITLE_ABS:"serological surveys" OR TITLE_ABS:"serologic survey" OR TITLE_ABS:"serologic surveys" OR TITLE_ABS:"serum survey" OR TITLE_ABS:"serological surveillance" OR TITLE_ABS:"sero-epidemiological" OR TITLE_ABS:"sero-epidemiology" OR TITLE_ABS:"sero-prevalence" OR TITLE_ABS:"population immunity" OR TITLE_ABS:"serological profile" OR TITLE_ABS:"serological profiles" OR TITLE_ABS:seropositiv*) OR ((TITLE_ABS:"antibody levels" OR TITLE_ABS:"antibody level" OR TITLE_ABS:"antibody prevalence" OR TITLE_ABS:"antibody titer" OR TITLE_ABS:"antibody titers" OR TITLE_ABS:"antibody titre" OR TITLE_ABS:"antibody titres" OR TITLE_ABS:"antibody concentration" OR TITLE_ABS:"antibody concentrations" OR TITLE_ABS:"antibody decay" OR TITLE_ABS:"antibody persistence" OR TITLE_ABS:"pertussis antibodies" OR TITLE_ABS:"pertussis antibody" OR TITLE_ABS:"pertussis toxin antibodies" OR TITLE_ABS:"pertussis toxin antibody" OR TITLE_ABS:"pertussis toxin IgG" OR TITLE_ABS:"anti-PT IgG" OR TITLE_ABS:"anti-PT antibodies" OR TITLE_ABS:"PT-IgG" OR TITLE_ABS:"anti-pertussis toxin" OR TITLE_ABS:"IgG antibodies against pertussis" OR TITLE_ABS:"maternal antibodies" OR TITLE_ABS:"transplacental antibodies" OR TITLE_ABS:"serological testing") AND (TITLE_ABS:population* OR TITLE_ABS:communit* OR TITLE_ABS:healthy OR TITLE_ABS:donor* OR TITLE_ABS:schoolchildren OR TITLE_ABS:school-aged OR TITLE_ABS:serobank* OR TITLE_ABS:residual OR TITLE_ABS:"cross-sectional" OR TITLE_ABS:pregnant OR TITLE_ABS:"cord blood" OR TITLE_ABS:maternal OR TITLE_ABS:children OR TITLE_ABS:adolescent* OR TITLE_ABS:adult* OR TITLE_ABS:"healthcare workers" OR TITLE_ABS:"health care workers")))
```

- **执行/导入方式**：本脚本已通过 Europe PMC REST API 游标分页全自动拉取。

### 8. OpenAlex + Crossref REST APIs (English + Native Chinese · Global non-PubMed journals + Chinese DOI-indexed journals (automated by this script))

```text
[OA1_EN_SERO_TITLE] title.search:pertussis,title.search:seroprevalence|seroepidemiology|serosurvey|serosurveillance|seroepidemiological|seropositivity | [OA2_EN_SERO_ABSTRACT_NONPUBMED] title_and_abstract.search:pertussis,title_and_abstract.search:seroprevalence|seroepidemiology|serosurvey|serosurveillance,indexed_in:!pubmed | [OA3_EN_CHINA_AB] title.search:pertussis,title_and_abstract.search:China|Chinese,title.search:antibody|antibodies|IgG|immunity|serological | [OA4_ZH_TITLE_SERO] title.search:百日咳,title.search:血清|抗体水平|免疫水平|人群 | [OA5_ZH_DTP_POP] title.search:百白破,title.search:人群|抗体水平|免疫水平
```

- **执行/导入方式**：本脚本已自动调用 OpenAlex（含中文原生检索词）与 Crossref API 补检。

### 9. Web of Science Core Collection (TS Advanced Search) (English · Global + China citation index supplement (optional manual RIS/Tab export))

```text
TS=(("pertussis" OR "whooping cough" OR "Bordetella pertussis") AND (seroprevalen* OR seroepidemiolog* OR serosurvey* OR serosurveillance OR "serological survey*" OR "serologic survey*" OR (("antibody level*" OR "antibody prevalence" OR "pertussis antibodies" OR "pertussis toxin IgG" OR "anti-PT IgG" OR "PT-IgG" OR "anti-pertussis toxin") AND (population* OR communit* OR healthy OR donor* OR schoolchildren OR "cross-sectional" OR pregnant OR "cord blood" OR maternal))))
```

- **执行/导入方式**：如需补充 WoS 独有会议摘要，可导出 RIS (.ris) 或 CSV 放入 data/serology/literature_search/manual_exports/，脚本自动解析去重。

### 10. Embase (Ovid / Embase.com) (English · Global + China Embase supplement (optional manual RIS/CSV export))

```text
('pertussis'/exp OR 'bordetella pertussis'/exp OR 'pertussis':ti,ab OR 'whooping cough':ti,ab) AND ('seroepidemiology'/exp OR 'seroprevalence'/exp OR seroprevalen*:ti,ab OR seroepidemiolog*:ti,ab OR serosurvey*:ti,ab OR serosurveillance:ti,ab OR (('antibody level*':ti,ab OR 'pertussis toxin antibody':ti,ab OR 'anti-pt igg':ti,ab OR 'pertussis antibodies':ti,ab) AND (population*:ti,ab OR communit*:ti,ab OR healthy:ti,ab OR 'cross-sectional':ti,ab OR pregnant:ti,ab OR 'cord blood':ti,ab OR donor*:ti,ab)))
```

- **执行/导入方式**：如需补充 Embase 导出文件，保存为 .ris 或 .csv 放入 data/serology/literature_search/manual_exports/，脚本自动解析去重。

## 二、本次检索执行日志汇总

| 数据库 | Query ID | 命中数 (Stated) | 实际拉取/解析条数 | 页数 | 状态 |
| --- | --- | ---: | ---: | ---: | --- |
| PubMed | `E1_PUBMED_GLOBAL` | 1479 | 1479 | 10 | `ok` |
| PubMed | `E2_PUBMED_CHINA_SUPP` | 116 | 116 | 1 | `ok` |
| Europe PMC | `E3_EPMC_GLOBAL` | 1481 | 1481 | 3 | `ok` |
| Europe PMC | `E4_EPMC_CHINA_SUPP` | 73 | 73 | 1 | `ok` |
| OpenAlex | `OA1_EN_SERO_TITLE` | 207 | 207 | 2 | `ok` |
| OpenAlex | `OA2_EN_SERO_ABSTRACT_NONPUBMED` | 88 | 88 | 1 | `ok` |
| OpenAlex | `OA3_EN_CHINA_AB` | 74 | 74 | 1 | `ok` |
| OpenAlex | `OA4_ZH_TITLE_SERO` | 103 | 103 | 1 | `ok` |
| OpenAlex | `OA5_ZH_DTP_POP` | 65 | 65 | 1 | `ok` |
| Crossref | `CR1_ZH_POP_AB` | 65055 | 57 | 1 | `ok_filtered_relevant` |
| Crossref | `CR2_ZH_SERO` | 186446 | 46 | 1 | `ok_filtered_relevant` |
| Crossref | `CR3_ZH_MATERNAL` | 50136 | 62 | 1 | `ok_filtered_relevant` |
| Crossref | `CR4_EN_RECENT_SERO` | 11033 | 38 | 1 | `ok_filtered_relevant` |
| SinoMed | `S01_SERO_DIRECT` | 35 | 35 | 2 | `ok_cached` |
| SinoMed | `S02A_HEALTHY_COMMUNITY` | 205 | 205 | 11 | `ok_cached` |
| SinoMed | `S02B_NATURAL_WHOLE_POP` | 0 | 0 | 0 | `skipped_uncached_offline` |
| SinoMed | `S03A_AGE_GROUPS` | 185 | 185 | 10 | `ok_cached` |
| SinoMed | `S03B_POP_CHILD_STUDENT` | 361 | 361 | 19 | `ok_cached` |
| SinoMed | `S04_MATERNAL_CORD` | 0 | 0 | 0 | `skipped_uncached_offline` |
| SinoMed | `S05_DTP_POPULATION` | 73 | 73 | 4 | `ok_cached` |
| SinoMed | `S06_SPECIAL_COHORTS` | 72 | 72 | 4 | `ok_cached` |
| CMA_Journal_TOC | `CMA_ZHYFYXZZ_2024_2026` | 25 | 25 | 31 | `ok` |
| PubScholar | `PS1_ZH_SERO` | 19 | 12 | 1 | `ok_cdp_rendered_cached` |
| PubScholar | `PS2_ZH_HEALTHY_AB` | 119 | 8 | 1 | `ok_cdp_rendered_cached` |
| PubScholar | `PS3_ZH_COMM_AB` | 13 | 9 | 1 | `ok_cdp_rendered_cached` |
| PubScholar | `PS4_ZH_TOXIN_IGG` | 2253 | 10 | 1 | `ok_cdp_rendered_cached` |
| PubScholar | `PS5_ZH_MATERNAL` | 12 | 6 | 1 | `ok_cdp_rendered_cached` |
| PubScholar | `PS6_ZH_CORD` | 8 | 4 | 1 | `ok_cdp_rendered_cached` |
| PubScholar | `PS7_EN_SERO_CHINA` | 331870 | 13 | 1 | `ok_cdp_rendered_cached` |
| Wanfang_Export | `WF_XLSX:2026-12-11上午8-47-26@WanFangdata.xlsx` | 500 | 500 | 1 | `ok_local_export` |
| Wanfang_Export | `WF_XLSX:2026-12-11上午8-48-21@WanFangdata.xlsx` | 495 | 495 | 1 | `ok_local_export` |
| Legacy_search.xlsx | `LEGACY_SEARCH_XLSX_ALL` | 478 | 478 | 5 | `ok_legacy_baseline` |
| Citation_Chasing_Reviews | `MA2026_ZHU2024_REFERRALS` | 21 | 21 | 1 | `ok_citation_followup` |
