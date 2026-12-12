# 百日咳人群血清流行病学双语系统检索与 PRISMA 筛查流水线 (`src/literature_search`)

本模块实现了**全球 + 中国**双轨、**中英文多数据库**高召回文献检索、跨库去重、中英双语题录关联、规则化 PRISMA 初筛，以及相对旧版 [`data/serology/workbooks/search.xlsx`](../../data/serology/workbooks/search.xlsx) 的漏检文献自动追回审计。

## 1. 解决旧版 `search.xlsx` 的哪些缺漏？

1. **时间范围延伸至最新（2026 年）**：旧版 `search.xlsx` 截断于 2024 年 10–11 月，缺失了 2024 年底至 2026 年发表的百日咳复燃期及 2025 免疫程序调整前夕人群血清调查。
2. **中文检索词与人群词根全面扩充**：
   - 旧版检索漏掉了仅使用「**人群**」「**自然人群**」「**全人群**」「**常住人口**」「**居民**」「**儿童**」「**未成年人群**」「**学生 / 大学新生**」「**产妇 / 育龄妇女**」「**脐带血 / 脐血 / 新生儿**」「**母传抗体 / 胎传抗体 / 母体抗体**」以及题名以「**百白破**」表述的人群免疫水平调查。
   - 本模块通过 **SinoMed (CBM) 六组扩展检索式 (`S01`–`S06`)**、**PubScholar（中国科学院公益学术平台 `pubscholar.cn` `PS1`–`PS4` 检索与导出导入）**、**OpenAlex 原生中文检索 (`OA4`–`OA5`)**、**Crossref 中文题录检索 (`CR1`–`CR3`)**、**《中华预防医学杂志》2024–2026 卷期目录扫描**，以及**万方/知网/维普/PubScholar 批量导出文件自动解析器**补齐中文文献。
3. **英文国际数据库全面覆盖**：
   - 旧版 `search.xlsx` 的 `Pubmed` 表仅含 36 篇中国研究。
   - 本模块自动检索 **PubMed（全球主检索 + 中国专项补检）**、**Europe PMC（含 medRxiv/bioRxiv 预印本）**、**OpenAlex（含非 PubMed 收录期刊）** 及 **Crossref**，并补齐 `"pertussis antibodies"`、`"anti-pertussis toxin"`、`"PT-IgG"`、`"antibody decay"`、`"cord blood"`、`"pregnant"`、`"serological testing"` 等高召回词组。
4. **100% 兼容既有 `data.xlsx` 行号契约**：
   - 原 `data/serology/workbooks/search.xlsx` 保持原封不动，确保 `data.xlsx` 及 `ch4_serology_fulltext_queue.py` 中 `CNKI-1..143`、`WF-1..178`、`VP-1..63`、`PM-1..36` 的行号对齐与单元测试 `make test` 不受破坏。
   - 新生成的总工作簿保存于 [`data/serology/workbooks/search_updated.xlsx`](../../data/serology/workbooks/search_updated.xlsx)，并在每条合并记录中保留 `legacy_search_xlsx_ids` 对照列。

## 2. 目录与模块结构

- `queries.py`：中英文各库可执行检索式定义，以及知网（CNKI）、万方（Wanfang）、维普（VIP）、Web of Science、Embase 标准复制粘贴检索式。
- `fetchers.py` / `fetch_cli.py`：在线 API 与开放数据库分页拉取、指数退避重试、`.gz` 原始响应快照与 SHA-256 校验缓存（存于 `data/serology/literature_search/raw_cache/`）。
- `importers.py`：本地导出表解析器，自动读取：
  - `data/serology/workbooks/*WanFangdata*.xlsx`（自动处理万方多分区表头「期刊/学位/会议/专利/科技报告/成果」及会议年份列偏移）
  - `data/serology/literature_search/manual_exports/` 下任意新增的知网/万方/维普 `.xlsx`、`.txt`（NoteExpress/RefWorks 标签格式）、**PubScholar**（Zotero Connector `PubScholar.js` 导出的 `pubscholar_*.bib` / `.ris` / `.csv` / `.json`）或 WoS/Embase `.ris` 文件
  - `data/serology/workbooks/search.xlsx` 基线记录与引文追溯基线
- `dedup_and_screen.py`：基于并查集（Union-Find）的跨库去重（PMID、PMCID、规范化 DOI、SinoMed UI、规范化中英文双语题名与作者-地区-采样期指纹）及透明规则化 PRISMA 筛查分类器。
- `export_workbooks.py`：输出多工作表格式化 Excel 工作簿 `search_updated.xlsx` 与版本化 CSV 台账。
- `run_bilingual_search.py`：一键式主入口脚本。

## 3. 运行方式

```bash
# 1. 联网拉取/更新在线数据库原始缓存（默认优先复用 raw_cache；加 --refresh 强制重新联网拉取）
python3 src/literature_search/fetch_cli.py

# 2. 解析本地导出文件 + 跨库去重 + PRISMA 规则筛查 + 生成 search_updated.xlsx（完全离线可复现）
python3 src/literature_search/run_bilingual_search.py
```

若后续从中国知网（CNKI）、万方、维普、Web of Science 或 Embase 导出了新的批次文件（`.xlsx` / `.ris` / `.txt`），直接放入 `data/serology/literature_search/manual_exports/` 目录后再次执行 `python3 src/literature_search/run_bilingual_search.py` 即可自动合并去重并刷新工作簿。
