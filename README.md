# `BP_serology_public` — Data, Code & Results

Public data, mechanistic modeling code, independent dual-engine verification scripts, and standardized analytical outputs accompanying the manuscript:

> **Epidemic waves distort and childhood boosters invert pertussis serosurveillance**

---

## 1. Overview

Cross-sectional anti-pertussis toxin (anti-PT) IgG serosurveys are widely inverted under endemic steady-state assumptions to estimate *Bordetella pertussis* infection rates. Across pandemic suppression, resurgence, and post-peak collapse cycles—and following childhood acellular booster schedule switches—long-lived post-infection antibody tails, natural subclinical immune boosting, and vaccine-derived antibody pulses violate steady-state inversion.

This self-contained repository provides the complete empirical datasets, Numba-accelerated Python transmission and Lagrangian birth-cohort antibody deconvolution engine, blinded observing-system simulation experiments (OSSEs), independent pure Base R dual-engine verification scripts, and publication figure scripts required to reproduce every table and figure in the paper:

1. **Bilingual PRISMA 2020 Systematic Synthesis & Multi-Cutoff Assay Architecture (`Fig. 1`)**:
   - 5,916 raw records $\rightarrow$ 2,845 deduplicated studies $\rightarrow$ 241 global reports and 60 deduplicated Chinese quantitative serosurveys (644 age-by-cutoff strata), with blinded dual-reviewer screening ($n = 324$, $\kappa = 0.970$) and dual full-text extraction ($n = 74$, $\kappa = 0.970$).
   - 20-country, 30-cohort same-sera multi-cutoff panel ($N = 21,780$) and three-level mixed-effects probit Shapley variance decomposition.
2. **Non-Equilibrium Cohort Filtering, Dynamic PPV Decomposition & Blinded Simulation–Recovery (`Fig. 2`, `Supp. Table 9`)**:
   - Four-channel Aumann–Shapley attribution of $\ge 100$ IU/mL seropositivity and 20-replicate blinded simulation–recovery across six incidence estimators, including triple structural misspecification.
3. **Joint Surveillance–Serology Calibration Across China, 2010–2025 (`Fig. 3`, `Supp. Tables 1–4, 10–11`)**:
   - 30-state, 8-age-group SVEIARS–SIRWS transmission model coupled to a 163-node daily Lagrangian birth-cohort antibody filter, calibrated jointly to 192 provisional public monthly national notifications ($N = 710,273$; reconciled against $N = 689,859$ finalized annual NNDRS cases) and 150 vaccine-screened ($\ge 3$ years) exact-integer strata across 22 WHO NIBSC 06/140 pure anti-PT IgG serosurveys in 12 Chinese provinces ($N = 54,407$), across a 240-cell 5D profile-likelihood grid, with strict leave-one-province-out (LOPO) validation on the 8-year Shandong Provincial CDC same-laboratory Euroimmun cohort (2017–2024, 40 $\ge 3$-year strata, $N = 9,282$).
4. **Factorial Attribution of China's 2021–2025 Age Shift, Resurgence & Collapse (`Fig. 4`, `Supp. Tables 5–6`)**:
   - Simultaneous three-stream joint likelihood comparison across five factorial models integrating empirical *ptxP3*-MT28 (`L1_02.07`) macrolide-resistant lineage expansion, multicenter clinical PCR testing denominators ($N = 143,400$), and held-out 2024–2025 age-specific collapse ($-93.0\%$ overall, $-94.9\%$ in 5–9-year-olds).
5. **Out-of-Country Mechanistic Transfer & Multi-Continent External Validation (`Fig. 5`, `Supp. Tables 18–25`)**:
   - Zero-serology-refit transfer of China's 9-cell 95% confidence ridge to the Netherlands (2010–2025 RIVM notifications, PIENTER-Corona 5-wave longitudinal incidence $N = 418$, October 2024 cross-sectional serology $N = 761$, PIENTER-3 baseline $N = 4,963$, and PiCo contact diaries), held-out Yiwu active community surveillance ($N = 1.86$ million), Vancouver paired adult sera, South Korea dual-platform serology ($N = 1,374$), Norway maternal–infant cohort ($N = 581$), 5-wave official Japan JIHS/NIID NESVPD serosurveys (FY2008–FY2025, $N = 6,630$) + 2026 Week 48 IDWR collapse, and 15-country WHO JRF trajectories.
6. **Post-2025 Childhood Booster Paradox & Prospective Dual-Marker Surveillance (`Fig. 6`, `Table 1`, `Supp. Table 26`)**:
   - Forward 2025–2032 evaluation of China's revised DTaP schedule (2, 4, 6, 18 months + 6-year booster) and 300-trial blinded Monte Carlo evaluation across six surveillance designs, sample sizes $N \in \{500, 1000, 2000, 5000\}$, and a 66-regime PT-IgA / Ttx-IgG operating-boundary sweep.

---

## 2. Repository Structure

```text
BP_serology_public/
├── Makefile                        # One-command reproduction, dual-engine verification & figure/table build
├── requirements.txt                # Pinned Python 3.11+ & R 4.3+ package versions
├── CITATION.cff                    # Citation metadata
├── LICENSE                         # MIT License (code) & CC BY 4.0 / third-party open data notice
├── docs/
│   ├── DATA_PROVENANCE_MANIFEST.md             # Complete inventory & access conditions of all datasets
│   └── RESULTS_COMPENDIUM_NATURE_COMMUNICATIONS.md # Executive quantitative compendium of all tables
├── data/
│   ├── tables/                     # Canonical curated CSVs:
│   │   ├── nc_china_fulltext_serology_2015_2025.csv      # 22 WHO 06/140 studies, 150 >=3y strata (N=54,407)
│   │   ├── nc_china_shandong_serial_2017_2024.csv        # 8-yr same-lab Euroimmun cohort (40 >=3y strata, N=9,282)
│   │   ├── nc_china_vaccine_age_confounding_audit.csv    # Vaccine-age & mixed-antigen screening audit
│   │   ├── nc_china_ptxp3_mt28_*.csv                     # Empirical ptxP3-MT28 genomic & macrolide-resistance series
│   │   ├── nc_china_pcr_denominator_timeseries_2018_2025.csv # Multi-year clinical PCR denominator series
│   │   └── nc_extval_*.csv                               # Netherlands, Japan NESVPD, WHO JRF & international cohorts
│   ├── serology/
│   │   ├── denovo_review/          # De novo global (241 reports) & China systematic review tables
│   │   ├── literature_search/      # Offline API cache, PRISMA 2020 ledgers & blinded dual-review CSVs
│   │   ├── workbooks/              # Master PRISMA search & dual-extraction Excel workbooks
│   │   ├── raw_provenance/         # Primary study & multicenter PCR aggregate provenance tables
│   │   └── kinetics/               # ECDC Model-4 & Serion-to-WHO 06/140 kernel calibration metadata
│   ├── surveillance/               # Unified 2004–2025 national monthly (192-mo) & age-stratified series
│   ├── demography_contact/         # UN WPP 2024 demography & Prem et al. 2021 China/Netherlands 16x16 matrices
│   └── external_open/              # Official Berbers 2021 EU, Dutch PiCo contact diaries & Japan NESVPD/IDWR CSVs
├── src/
│   ├── paths.py                    # Centralized repository path registry (.bp_serology_root anchored)
│   ├── literature_search/          # Bilingual database retrieval, deduplication, PRISMA screening & reconciliation
│   ├── core/                       # Baseline multi-tier pipeline (surveillance, M1–M4, multicenter, Shapley)
│   ├── data_curation/              # Primary study curation & ECDC/Serion antibody kernel modules
│   ├── nc_upgrades/                # Zero-Oracle mechanistic transmission, inference, OSSE & external validation:
│   │   ├── u00_curate_fulltext_serology.py
│   │   ├── nc_model_core.py
│   │   ├── u01_simulation_recovery.py
│   │   ├── u02_orthogonal_grid_scan.py
│   │   ├── u03_osse_serosurveillance_design.py
│   │   ├── u04_compile_results_tables.py
│   │   └── u05_external_validation.py
│   ├── validation_r/               # Pure Base R independent dual-engine cross-verification (79 + 88 = 167 checks)
│   └── figures_r/                  # Publication Figure 1–6 & Supp. Fig. 1–10 ggplot2 scripts + mm-collision QA
├── scripts/
│   ├── prepare_nc_extended_panel_data.py # Deterministic extended multi-panel plotting tables from primary datasets
│   └── build_source_data_xlsx.py   # Compiles results/Source_Data.xlsx across all panels of Main Figs 1–6 & Supp Figs S2, S4–S10
├── results/
│   ├── Source_Data.xlsx            # Complete Source Data workbook (Main Figs 1–6 & Supp Figs S2, S4–S10)
│   ├── nc_tables/                  # Standardized English Main Tables 1–6, Supp. Tables S1–S15 & figure QA TSVs
│   ├── nc_upgrades/                # Complete u00–u10 numerical outputs & JSON summaries
│   └── {fusion,expansion,dynamic_burden,multicenter_burden}/
├── figures/
│   └── nc_plan_a/                  # Vector (.pdf) & 450-dpi (.png) Main Figures 1–6 and Supp. Figures S1–S10
├── references/
│   ├── bp_serology.bib             # Complete BibTeX & CSL-JSON bibliography
│   └── primary_archives/           # Redistributable open-access primary data/software archives (WHO JRF, Gaasbeek 2026 Source Data, ECDC seroincidence, PHSDC)
└── tests/
    ├── test_nc_plan_a.py                  # Zero-oracle AST blinding audit, exact-integer serology & table/figure checks
    ├── test_bp_serology_standalone.py     # Standalone repository integrity, ECDC kernel math & dual-engine parity checks
    └── test_bilingual_literature_search.py # PRISMA 2020 dual-reviewer kappa & workbook reconciliation checks
```

---

## 3. System Requirements & Installation

- **Operating System**: Linux / macOS (tested on Linux `x86_64`)
- **Python**: Python `>= 3.11` (verified on Python `3.13.5`)
- **R**: R `>= 4.3` (verified on R `4.5.0`)

Install Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Required R packages for figure generation (`make crossverify` uses **pure Base R + `jsonlite` only**):

```r
install.packages(c(
  "jsonlite", "ggplot2", "readr", "dplyr", "tidyr",
  "tibble", "scales", "patchwork", "ggrepel"
))
```

---

## 4. Quick Start & Reproduction

### A. Instant Verification of Pre-Computed Results & Code Integrity (< 15 seconds)

```bash
# 1. Run all 40 unit, data-integrity, and AST zero-oracle blinding tests
make test

# 2. Run independent pure Base R dual-engine numerical cross-verification
#    (79/79 M1-M3 checks + 88/88 M4 RK4 ODE & 163-node convolution checks; max rel diff 4.78e-15)
make crossverify
```

### B. Regenerate Tables, Figures & `Source_Data.xlsx` (~1–2 minutes)

```bash
make lit-search      # Offline PRISMA deduplication & workbook build from cached search snapshots
make lit-reconcile   # Reconcile blinded Author 1 & Author 2 extractions (kappa = 0.970)
make nc-curate       # Curate 22 WHO-calibrated exact-integer Chinese serosurveys (150 strata, N = 54,407)
make nc-tables       # Compile Main Tables 1–6, Supp. Tables S1–S15 & Results Compendium
make nc-figures      # Render Main Figs 1–6 & Supp. Figs S1–S10 (.pdf + 450-dpi .png) with physical-mm QA
make source-data     # Compile results/Source_Data.xlsx covering every panel of Main Figs 1–6 & Supp. Figs S2, S4–S10
```

### C. Full End-to-End Mechanistic Re-Estimation

```bash
# Fast pilot run (~3–5 minutes on an 8-core machine):
make nc-pilot

# Full publication grid scan, 20-replicate simulation-recovery, 300-trial OSSE & external validation
# (adjust --workers in Makefile or invoke scripts directly according to available CPU cores):
make nc-full
```

---

## 5. License & Data Provenance

- **Code**: Released under the [MIT License](LICENSE).
- **Curated Tables & Source Data**: Original curated datasets (`data/tables/`, `results/nc_tables/`, `results/Source_Data.xlsx`) are released under **CC BY 4.0**; publicly archived third-party datasets retain their respective open licenses as detailed in [`docs/DATA_PROVENANCE_MANIFEST.md`](docs/DATA_PROVENANCE_MANIFEST.md). Copyrighted third-party publisher article PDFs are omitted from public redistribution and referenced by DOI/PMID/SinoMed ID in `references/bp_serology.bib` and `data/serology/literature_search/`.
