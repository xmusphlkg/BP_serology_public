# Quantitative Results Compendium & Standardized Table Book (*Nature Communications* Plan A)

> Auto-compiled from verified outputs by [`src/nc_upgrades/u04_compile_results_tables.py`](../src/nc_upgrades/u04_compile_results_tables.py). All CSV tables live in [`results/nc_tables/`](../results/nc_tables/).

---

## 1. Evidence Base & Multi-Stream Data Inventory

| Evidence Stream | Scope & Inclusion Rule | Exact Sample Size | Canonical File |
| :--- | :--- | :--- | :--- |
| **Global & Chinese serosurvey audit** | 241 global reports; 57 independent Chinese quantitative cohorts (58 deduplicated surveys) across `16–100 IU/mL` or `U/mL` & mixed kits | **616 age-by-cutoff strata** | [`ch4_ext2_china65_plotdata.csv`](../results/expansion/ch4_ext2_china65_plotdata.csv) |
| **20-country same-sera multi-cutoff RCDC panel** | 18 EU countries (Berbers 2021, `n=10,302`), Morocco, & 11 Chinese multi-cutoff cohorts (`n=11,387`) | **30 cohorts, `N = 21,780`** | [`ch4_m1_multicutoff_30cohorts.csv`](../results/fusion/ch4_m1_multicutoff_30cohorts.csv) |
| **Full-text exact-integer calibration serology** | 22 WHO `06/140` pure anti-PT IgG Chinese studies across 12 provinces (2015–2024), strictly vaccine-screened `>=3y` integers | **150 strata, `N = 54,407` (`k = 1,794`)** | [`Table1_Chinese_FullText_Serology_Calibration_Cohorts.csv`](../results/nc_tables/Table1_Chinese_FullText_Serology_Calibration_Cohorts.csv) |
| **Same-laboratory 8-year serial benchmark** | Shandong Provincial CDC, identical Euroimmun anti-PT IgG kit, annual consecutive waves (2017–2024) | **40 `>=3y` cells, `N = 9,282` (48 total)** | [`SuppTable_S2_Shandong_8Yr_SameLab_Euroimmun_2017_2024.csv`](../results/nc_tables/SuppTable_S2_Shandong_8Yr_SameLab_Euroimmun_2017_2024.csv) |
| **National statutory notifications (2010–2025)** | 192 provisional public monthly totals (`710,273` cases; 494,321 in 2024 → 35,679 in 2025) + 16-year × 8-age-group finalized NNDRS matrix (`689,859` cases; `476,690` in 2024 → `33,364` in 2025) | **`N = 689,859` finalized annual / `N = 710,273` provisional monthly** | [`china_pertussis_surveillance_reconciliation_2004_2025.csv`](../data/surveillance/unified/china_pertussis_surveillance_reconciliation_2004_2025.csv) |
| **Multicenter hospital PCR & clinical severity** | 6 clinical/community PCR & T-NGS testing networks + 5-center pediatric clinical severity cohort | **`N = 143,400` tests; `N = 14,874` cases** | [`Table4_Multicenter_PCR_Denominators_and_Clinical_Severity.csv`](../results/nc_tables/Table4_Multicenter_PCR_Denominators_and_Clinical_Severity.csv) |
| **Out-of-country & held-out external validation** | Netherlands PIENTER-3/PIENTER-Corona (Prem 2021 `NLD` matrix), Yiwu active surveillance, 15-country WHO JRF, Canada, Korea, Japan, Norway | **7 international/held-out streams** | [`Table6_Independent_External_Validation_Benchmarks.csv`](../results/nc_tables/Table6_Independent_External_Validation_Benchmarks.csv) |

---

## 2. Table 1 — Full-Text Exact-Integer Chinese Anti-PT IgG Calibration Cohorts (`N = 54,407`)

| Study ID | Province | Period | WHO `06/140` Platform | Cutoff | Screened Ages | Strata | `k_pos / n_tot` | Positivity (%) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Yao2017_CQ` | Chongqing | 2015 | Virion/Serion anti-PT IgG (WHO 06/140) | `100` | `>=5y (5–85y)` | 4 | `10 / 719` | 1.39% |
| `Zhang2022_SX` | Shaanxi | 2017-10/2017-12 | Virion/Serion anti-PT IgG (WHO 06/140) | `100` | `>=18y (18–59y)` | 4 | `53 / 4,307` | 1.23% |
| `Liang2024_GX` | Guangxi | 2018-08/2018-11 | Virion/Serion anti-PT IgG (WHO 06/140) | `100` | `>=4y (4–89y)` | 9 | `204 / 7,924` | 2.57% |
| `Chen2022_BJ_Serial` | Beijing | 2018–2020 | Virion/Serion anti-PT IgG (WHO 06/140) | `100` | `>=20y (20–39y)` | 6 | `4 / 2,021` | 0.20% |
| `Chen2022_JSA` | Jiangsu | 2018-2021 | Virion/Serion anti-PT IgG (WHO 06/140) | `100` | `>=15y (15–85y)` | 3 | `29 / 1,000` | 2.90% |
| `He2022_ZJ_COVID` | Zhejiang | 2020 | Wuhan Inst anti-PT IgG (WHO 06/140) | `100` | `>=5y (5–59y)` | 7 | `11 / 2,912` | 0.38% |
| `Sun2024_JS` | Jiangsu | 2019-06/2022-12 | Quantitative ELISA anti-PT IgG (WHO 06/140) | `80` | `>=5y (5–85y)` | 3 | `67 / 1,234` | 5.43% |
| `Liu2024_HZ` | Zhejiang | 2023 | Euroimmun anti-PT IgG (WHO 06/140) | `100` | `>=5y (5–85y)` | 5 | `9 / 630` | 1.43% |
| `Zhang2025_SD_Serial` | Shandong | 2017–2023 | Euroimmun anti-PT IgG (WHO 06/140) | `100` | `>=3y (3–81y)` | 35 | `183 / 7,702` | 2.38% |
| `Zhang2026_SD6` | Shandong | 2024-11/2024-12 | Euroimmun anti-PT IgG (WHO 06/140) | `100` | `>=3y (3–85y)` | 5 | `66 / 1,580` | 4.18% |
| `Xu2026_JS6` | Jiangsu | 2023-2024 | Zhengzhou Ete anti-PT IgG (WHO 06/140) | `80` | `>=3y (3–85y)` | 9 | `130 / 2,192` | 5.93% |
| `Yuan2026_WJ` | Jiangsu | 2024 | Zhengzhou Yite anti-PT IgG (WHO 06/140) | `80` | `>=6y (6–85y)` | 5 | `10 / 360` | 2.78% |
| `Li2025_BJ8` | Beijing | 2024-09/2025-02 | Euroimmun anti-PT IgG (WHO 06/140) | `100` | `>=5y (5–85y)` | 8 | `23 / 1,608` | 1.43% |
| `Liu2026_HN` | Henan | 2024 | Zhengzhou Ete anti-PT IgG (WHO 06/140) | `40` | `>=3y (3–79y)` | 4 | `615 / 7,776` | 7.91% |
| `Zhang2025_SX_Ped` | Shaanxi | 2017 | Virion/Serion anti-PT IgG (WHO 06/140) | `100` | `>=5y (5–14y)` | 2 | `14 / 1,314` | 1.07% |
| `Lan2025_XJ6` | Xinjiang | 2018 | Virion/Serion anti-PT IgG (WHO 06/140) | `40` | `>=5y (5–6y)` | 2 | `83 / 383` | 21.67% |
| `Wang2025_GD_GZ` | Guangdong | 2020-2022 | Virion/Serion anti-PT IgG (WHO 06/140) | `100` | `>=5y (5–87y)` | 5 | `4 / 167` | 2.40% |
| `Kong2026_GD_ZQ` | Guangdong | 2020-2023 | Virion/Serion anti-PT IgG (WHO 06/140) | `100` | `>=4y (4–88y)` | 6 | `1 / 351` | 0.28% |
| `Wang2025_XJ_KLMY` | Xinjiang | 2022-06 to 2023-10 | Virion/Serion anti-PT IgG (WHO 06/140) | `80` | `>=5y (5–87y)` | 8 | `31 / 3,024` | 1.03% |
| `Liu2026_Hunan` | Hunan | 2023-03 | Virion/Serion anti-PT IgG (WHO 06/140) | `100` | `>=3y (3–88y)` | 9 | `21 / 3,009` | 0.70% |
| `Duan2026_GD_SZ` | Guangdong | 2023 | Virion/Serion anti-PT IgG (WHO 06/140) | `100` | `>=4y (4–92y)` | 8 | `44 / 2,211` | 1.99% |
| `Fu2026_Jilin` | Jilin | 2024 | Euroimmun anti-PT IgG (WHO 06/140) | `40` | `>=5y (5–69y)` | 3 | `182 / 1,983` | 9.18% |

---

## 3. Table 2 & SuppTable S9 — Zero-Oracle Simulation-Recovery & Structural Misspecification Benchmarks (`u01`, 20 Replicates)

### Table 2 — Core Zero-Oracle Benchmark (`E1–E5`)

| Estimator | Overall rRMSE | 2019 Endemic (`Est/True`) | 2021 Trough (`Est/True`) | 2024 Peak (`Est/True`) | 2025 Post-Peak (`Est/True`) | `2024/2019` Surge (`True 2.76×`) | `2025/2024` Drop (`True 0.078×`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1: Classical static serocatalytic (-ln(1-p)/Omega)** | `310.3%` | `1.55x (0.88–2.33x)` | `5.81x (3.10–9.75x)` | `0.68x (0.47–0.98x)` | `9.58x (5.97–14.57x)` | `1.22×` | `1.101×` |
| **E2: Constant steady-state PPV adjustment (Domenech 2025)** | `182.3%` | `1.04x (0.58–1.45x)` | `3.72x (2.06–6.32x)` | `0.44x (0.31–0.62x)` | `5.87x (3.89–8.65x)` | `1.18×` | `1.040×` |
| **E3: Non-equilibrium Eulerian fixed-age deconvolution** | `22.1%` | `1.02x (0.87–1.14x)` | `0.88x (0.76–1.05x)` | `1.22x (1.04–1.37x)` | `1.44x (1.05–1.79x)` | `3.30×` | `0.093×` |
| **E4: Lagrangian birth-cohort SVEIARS-SIRWS (well-specified)** | `7.6%` | `1.00x (0.94–1.07x)` | `1.01x (0.93–1.08x)` | `0.99x (0.89–1.08x)` | `1.01x (0.81–1.35x)` | `2.74×` | `0.080×` |
| **E5: Lagrangian birth-cohort SVEIARS-SIRWS (blind uniform priors)** | `18.1%` | `1.03x (0.79–1.33x)` | `1.01x (0.82–1.37x)` | `1.02x (0.73–1.30x)` | `1.04x (0.70–1.37x)` | `2.73×` | `0.080×` |

### SuppTable S9 — Anti-Inverse-Crime Structural Misspecification Benchmark (`E6` vs. `E1`/`E2`)

- **Simultaneous structural perturbations in DGP**: age-varying boosting efficiency (`eta_b = 0.45` for `<18y`, `0.85` for `>=18y`), `1.22×` faster antibody decay kernel (`−18.0%` dwell time) with elevated background (`b0 = 0.0040`), and non-stationary `AR(1)` reporting drift (`rho = 0.75`, `sd = 0.18`). The unperturbed Lagrangian inverter (`E6`) runs strictly zero-oracle with blind Uniform priors.

| Estimator (Structurally Misspecified DGP) | 5-Epoch rRMSE | 4-Epoch rRMSE | 2019 (`Est/True`) | 2021 (`Est/True`) | 2024 (`Est/True`) | 2025 (`Est/True`) | `2024/2019` Surge (`True 2.72×`) | `2025/2024` Drop (`True 0.083×`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1 (misspecified DGP): Classical static serocatalytic (-ln(1-p)/Omega)** | `265.3%` | `319.2%` | `1.46x (0.82–2.65x)` | `4.89x (1.47–8.65x)` | `0.65x (0.37–1.05x)` | `8.11x (5.36–11.28x)` | `1.21x (0.60–2.54x)` | `1.041x (0.581–1.785x)` |
| **E2 (misspecified DGP): Constant steady-state PPV adjustment (Domenech 2025)** | `155.6%` | `186.8%` | `0.99x (0.65–1.71x)` | `3.10x (1.00–5.34x)` | `0.42x (0.27–0.65x)` | `5.07x (3.53–6.95x)` | `1.15x (0.59–2.25x)` | `1.006x (0.587–1.609x)` |
| **E6 (misspecified DGP): Unperturbed Lagrangian SVEIARS-SIRWS inverter (blind uniform priors)** | `32.9%` | `35.2%` | `1.04x (0.74–1.60x)` | `0.99x (0.67–1.46x)` | `1.17x (0.78–2.01x)` | `1.17x (0.73–2.17x)` | `3.04x (2.52–3.51x)` | `0.083x (0.071–0.110x)` |

---

## 4. Table 3A — 240-Cell Full 5D Profile Confidence Ridge vs. Dynamical Invariants (`u02`)

- **Interior `D_R` identifiability & boundary rejections**: The 95% profile confidence ridge (`ΔlogL >= −3.0`) comprises **9 cells** strictly interior at `D_R ∈ {50, 80} y`, `eta_b ∈ [0.70, 0.95]`, and `psi_boost ∈ [0.70, 1.00]`. Shorter immunity (`D_R = 20y`, rank `#10`, `ΔlogL = −4.26`), slower waning (`D_R = 120y`, rank `#22`, `ΔlogL = −5.79`), lifelong immunity (`D_R = 500y`, `ΔlogL = −37.39`), zero boosting (`eta_b = 0`, `ΔlogL = −8.88`), and nominal ECDC kinetics (`ΔlogL = −59.71`) are all rejected. Allowing `psi_boost = 1.20` (`D_R = 80y, eta_b = 0.90`) gives `ΔlogL = +1.06` with identical hysteresis invariants (`D(2021) = 3.55×`, `D(2024) = 0.46×`, `D(2025) = 9.14×`).
- **Shandong Leave-One-Province-Out (LOPO) out-of-sample validation (`SuppTable S10`)**: Fitting strictly on the `110` non-Shandong strata (`20` studies, `11` provinces, `N = 45,125`) and predicting all `40` held-out Shandong serial strata (`N = 9,282`) yields zero predictive degradation (`logL_BB = −124.27` LOPO OOS vs. `−124.06` full-sample; 40-stratum RMSE `2.699%` vs. `2.704%`; annual crude RMSE `0.948%` vs. `0.960%`).
- **Assay-family platform sensitivity (`SuppTable S11`)**: Adding free assay-family log-offsets (`Euroimmun`, `Domestic_WHO_IU` relative to `Virion_Serion`) across all `9` ridge cells and full 5D re-optimization is statistically non-significant (`2-df LRT = 1.04`, `P = 0.595` fixed-5D; `LRT = 1.09`, `P = 0.580` joint re-opt) and shifts dynamical hysteresis invariants `D(t)` by `<1.0%` (`D(2021): +0.40%`, `D(2024): +0.34%`, `D(2025): +0.98%`).

| Regime Group | Rank | Kernel | `(D_R, eta_b, psi)` | `ΔlogL` | `R0` | `ρ_2024` | 2024 Infections | `D(2021)` Overhang | `D(2024)` Peak Lag | `D(2025)` Hangover (Pred.) | `18–39y` PPV Swing | `2025/2024` Collapse |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 95% Profile Confidence Set (dLogL >= -3.0) | #1 | `serion_2008` | `(80.0y, 0.95, 1.00)` | `0.00` | `15.06` | `4.99%` | `50.6M` | **`3.54×`** | **`0.46×`** | **`9.20×`** | **`12.90×`** | **`0.049`** |
| 95% Profile Confidence Set (dLogL >= -3.0) | #2 | `serion_2008` | `(50.0y, 0.95, 0.70)` | `−0.59` | `13.83` | `4.05%` | `65.1M` | **`3.41×`** | **`0.45×`** | **`8.07×`** | **`12.66×`** | **`0.054`** |
| 95% Profile Confidence Set (dLogL >= -3.0) | #3 | `serion_2008` | `(50.0y, 0.85, 0.70)` | `−1.14` | `13.56` | `3.74%` | `68.2M` | **`3.37×`** | **`0.45×`** | **`7.67×`** | **`12.44×`** | **`0.057`** |
| 95% Profile Confidence Set (dLogL >= -3.0) | #4 | `serion_2008` | `(80.0y, 0.85, 1.00)` | `−1.50` | `14.63` | `4.57%` | `53.9M` | **`3.29×`** | **`0.45×`** | **`8.45×`** | **`10.83×`** | **`0.052`** |
| 95% Profile Confidence Set (dLogL >= -3.0) | #5 | `serion_2008` | `(50.0y, 0.95, 1.00)` | `−1.67` | `13.77` | `4.01%` | `65.1M` | **`3.40×`** | **`0.45×`** | **`8.07×`** | **`12.33×`** | **`0.055`** |
| 95% Profile Confidence Set (dLogL >= -3.0) | #6 | `serion_2008` | `(80.0y, 0.70, 1.00)` | `−1.68` | `14.34` | `4.11%` | `59.1M` | **`3.45×`** | **`0.44×`** | **`8.03×`** | **`11.98×`** | **`0.054`** |
| 95% Profile Confidence Set (dLogL >= -3.0) | #7 | `serion_2008` | `(50.0y, 0.85, 1.00)` | `−1.84` | `12.86` | `3.70%` | `71.1M` | **`3.31×`** | **`0.44×`** | **`7.71×`** | **`13.09×`** | **`0.056`** |
| 95% Profile Confidence Set (dLogL >= -3.0) | #8 | `serion_2008` | `(50.0y, 0.70, 0.70)` | `−2.07` | `12.41` | `3.24%` | `78.9M` | **`3.35×`** | **`0.43×`** | **`7.30×`** | **`11.93×`** | **`0.059`** |
| 95% Profile Confidence Set (dLogL >= -3.0) | #9 | `serion_2008` | `(50.0y, 0.70, 1.00)` | `−2.80` | `12.04` | `3.24%` | `80.8M` | **`3.34×`** | **`0.43×`** | **`7.45×`** | **`12.29×`** | **`0.057`** |
| Rejected Zero-Boosting Benchmark (eta_b = 0) | #34 | `serion_2008` | `(50.0y, 0.00, 0.00)` | `−8.88` | `9.46` | `1.29%` | `174.1M` | **`3.62×`** | **`0.40×`** | **`5.43×`** | **`11.37×`** | **`0.075`** |
| Rejected Lifelong-Immunity Benchmark (D_R = 500y) | #97 | `serion_2008` | `(500.0y, 0.95, 1.00)` | `−37.39` | `14.62` | `5.99%` | `39.9M` | **`3.72×`** | **`0.40×`** | **`8.48×`** | **`14.38×`** | **`0.046`** |
| Rejected Nominal ECDC Clinical Kernel | #121 | `nominal_ecdc` | `(120.0y, 0.95, 1.00)` | `−59.71` | `14.93` | `5.54%` | `44.5M` | **`3.48×`** | **`0.46×`** | **`9.60×`** | **`13.31×`** | **`0.047`** |

---

## 5. Table 3B — Five-Regime `ptxP3`-MRBP × Age-Asymmetric PCR True 3-Stream Factorial Matrix (2010–2025)

| Regime | Shedding / Trans. Mult. | School PCR Shift | `R0 (Pre → 2024)` | Monthly `logL` | Serology `logL` | Age-Matrix `logL` | 3-Stream `AIC` | `ΔAIC_3stream` | All-Age Epid. Share | `5–9y` Epid. Share | Pred. 2024 `5–9y` Share (`Obs 55.8%`) | Pred. 2025 `5–9y` Collapse (`Obs −94.9%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M2_ModerateMRBP_SchoolPCRShift` | `1.25× / 1.08×` | `True` | `9.77 → 12.45` | `−1399.7` | `−435.8` | `−834.0` | `5393.0` | **`+0.00`** | `58.4%` | `45.5%` | `46.6%` | `−95.1%` |
| `M1_SingleStrain_SchoolPCRShift` | `1.00× / 1.00×` | `True` | `12.97 → 12.97` | `−1403.1` | `−439.1` | `−828.5` | `5395.6` | **`+2.59`** | `54.1%` | `44.9%` | `46.7%` | `−95.1%` |
| `M3_StrongMRBP_SchoolPCRShift` | `1.40× / 1.18×` | `True` | `9.00 → 13.68` | `−1397.7` | `−435.8` | `−837.5` | `5396.1` | **`+3.16`** | `57.5%` | `43.2%` | `46.6%` | `−95.2%` |
| `M0_SingleStrain_NoAgePCRShift` | `1.00× / 1.00×` | `False` | `14.02 → 14.02` | `−1400.0` | `−439.2` | `−875.2` | `5470.9` | **`+77.94`** | `61.2%` | `60.3%` | `27.8%` | `−95.8%` |
| `M4_StrongMRBP_NoAgePCRShift` | `1.40× / 1.18×` | `False` | `9.00 → 13.68` | `−1396.8` | `−435.4` | `−890.8` | `5488.1` | **`+95.15`** | `67.1%` | `63.0%` | `24.5%` | `−95.8%` |

---

## 6. Table 4 — Empirical Multicenter Hospital PCR/T-NGS Denominators (`N = 143,400`) & Clinical Severity Inversion (`N = 14,874`)

| Evidence Stream | Cohort / Age Stratum | Denominator `N` | Events / Positives | Rate (`95% CI`) | Key Empirical Gradient |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Hospital PCR/T-NGS denominator | Beijing Children's Hospital (2018–2024Q1, PCR) | `7,732` | `1,531` | `19.80 (18.93–20.70)%` | 6–16y share among positives rose 20.8-fold from 1.96% (2018) to 40.82% (2024Q1) |
| Hospital PCR/T-NGS denominator | Jinan Children's Hospital (2022–2024, T-NGS) | `20,059` | `1,972` | `9.83 (9.43–10.25)%` | Positivity surged 9.89-fold from 3.26% (450/13,797 in 2023) to 32.24% (1,113/3,452 in 2024; chi2=2698.3) |
| Hospital PCR/T-NGS denominator | Zhejiang 3 hospitals ARTI patients (2023.01–2024.05, PCR) | `8,560` | `2,019` | `23.59 (22.70–24.50)%` | 5–10y peak positivity 33.06% (1,270/3,841) vs 0–4y 13.24% (PR=2.50); adults >=19y 14.7%–16.3% |
| Hospital PCR/T-NGS denominator | Hubei 3 hospitals suspected children (2023.10–2025.02, PCR) | `20,727` | `2,523` | `12.17 (11.73–12.62)%` | 5–9y peak positivity 18.98% (1,468/7,735) vs 1–4y 5.33% (PR=3.56; P<0.001) |
| Hospital PCR/T-NGS denominator | Chengdu Children's Hospital (2024.05–2025.04, PCR) | `19,084` | `3,905` | `20.46 (19.90–21.04)%` | School-age peak positivity 33.39% (2,215/6,633) vs toddlers 9.79% (PR=3.41) |
| Community symptom-platform PCR | 4-city digital symptom surveillance (2024.05–2025.08, IS481 PCR) | `67,238` | `3,356` | `4.99 (4.83–5.16)%` | 6–17y comprised 52.41% and >=18y adults 26.64% of community PCR-positives |
| 5-center clinical severity (N=14,874) | Unvaccinated young infants (0–2 months) | `426` | `227` | `53.29 (48.54–57.97) hospitalized%` | 2.86% of confirmed cases, yet 27.4% of hospitalizations, 68.1% of ICU (32/47), and 88.9% of pulmonary hypertension (8/9) |
| 5-center clinical severity (N=14,874) | School-age children (6–10 years) | `7,782` | `144` | `1.85 (1.57–2.17) hospitalized%` | 52.32% of confirmed cases (modal peak), yet 28.8-fold lower hospitalization risk than 0–2m and 0 ICU admissions (0/7,782) |

---

## 7. Table 5 — Post-2025 Schedule Switch (`2-4-6-18m + 6y DTaP`) Impact & Zero-Oracle OSSE (`N = 1,000`/wave, 300 Trials)

- **Epidemiological & clinical impact (2025–2032, `S1` vs `S0`)**: `5–9y` cumulative shedding infections `−5.73%` (`0.715M` averted), `5–9y` symptomatic cases `−12.86%`, `0–2m` infant infections `−6.19%`, **`0–2m` infant hospitalizations `−9.79%` (`3,564` averted)**, **`<1y` infant hospitalizations `−9.80%` (`12,474` averted)**, all-age shedding infections `−0.58%`.
- **Vaccine-seropositivity confounding paradox (`5–9y`, 2027–2032 mean)**: True annual infection rate drops `3,931.2 → 3,772.2 / 100k` (`−4.0%`), whereas observed raw `>=100 IU/mL` seropositivity **rises `5.14% → 7.63%` (`+48.4%` relative)** due to 6-year-old DTaP antibody pulses (while natural-only `>=100 IU/mL` drops `4.70% → 4.41%`).
- **PT-IgA & Ttx-IgG operating boundaries (`SuppTable S12`, `66` sweep cells)**: Dual-marker paired sera (`D4`/`D4b`) beat static single-cutoff `D1` on both `5–9y` bias and rRMSE across **100% of swept regimes**, retaining `<30%` absolute bias up to `pi_IgA,bst0 = 0.45` under well-calibrated or underestimated priors, breaking down only when `pi_IgA,bst0 >= 0.60` or under `+40%` prior overestimation at `pi_IgA,bst0 >= 0.30`; combined EPI + Ttx-IgG screening remains robust down to `80%` Ttx sensitivity.

| Surveillance Design (`N = 1,000`/wave) | Annual Draws | `5–9y` Rel. Bias | `5–9y` rRMSE | `5–9y` 95% CI Cov. | Community `>=1y` Bias | Community `>=1y` rRMSE | Est. `5–9y` Policy Effect (`True +4.0%`) | Sign-Reversal (`RR > 1`) | False-Alarm Surge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1: Single-cutoff (>=100 IU/mL) cross-sectional** | `1.0N (1x PT-IgG)` | `291.4%` | `329.0%` | `0.0%` | `177.7%` | `230.2%` | `−51.1%` | **`98.7%`** | `48.3%` |
| **D2: Multi-cutoff 4-bin (<5, 5–40, 40–100, >=100) cross-sectional** | `1.0N (1x quantitative PT-IgG)` | `68.9%` | `128.6%` | `1.0%` | `17.0%` | `105.5%` | `−10.4%` | **`68.0%`** | `4.0%` |
| **D3: Repeat cross-sectional Volterra deconvolution (registry vax prior)** | `1.0N (1x quantitative PT-IgG)` | `27.9%` | `132.8%` | `92.7%` | `−11.3%` | `91.6%` | `7.2%` | **`34.0%`** | `0.7%` |
| **D4: 12-month paired sera (PT-IgG + Ttx-IgG + PT-IgA, N pairs)** | `2.0N draws (+ Ttx/IgA screen on jumps)` | `−7.1%` | `60.6%` | `92.0%` | `−9.6%` | `44.3%` | `1.1%` | **`41.3%`** | `1.3%` |
| **D4b: 12-month paired sera (equal lab budget, N/2 pairs)** | `1.0N draws (N/2 pairs)` | `−8.6%` | `80.6%` | `95.3%` | `−10.2%` | `62.0%` | `−29.1%` | **`49.0%`** | `0.7%` |
| **D5: 6-month semi-annual paired sera (equal budget, N/3 pairs x 2)** | `1.0N incremental draws (N/3 pairs x 3)` | `−13.7%` | `78.2%` | `90.0%` | `−16.0%` | `60.4%` | `−14.7%` | **`48.0%`** | `0.7%` |

---

## 8. Table 6 — Independent Out-of-Country & Held-Out Active-Cohort External Validation (`u05`)

- **Netherlands zero-serology-refit transfer (`SuppTable S8`, Prem 2021 `NLD` contact matrix, `9`-cell 240-grid ridge)**: Monthly log-correlation `r = 0.954–0.956`, `R0 = 10.08–10.75`, out-of-sample 2025 collapse `−94.5%` to `−93.7%` (obs `−98.2%`), all-age 2-yr cumulative infection `4.83%–8.10%` (obs `6.3%`, 95% CI `4.4–8.2%`). Against `6–18y` 12-month longitudinal resurgence (`28.1%`), Gaasbeek 2026 Source Data Fig. 4 cross-sectional `>=100 IU/mL` (`3.15%`, `N = 64` vs. PIENTER-3 `10.95%`) yields only `0.18×` (static catalytic) and `0.07×` (constant PPV), versus `0.41×` for zero-refit frozen-immunology transfer.
- **PIENTER-3 platform-anchored RIVM-MIA calibration sensitivity (`SuppTable S13`, `72` rows)**: Fitting a single scalar RIVM-MIA-to-Serion log-hazard offset (`delta_MIA = 1.21–1.55`, hazard mult `3.34×–4.73×`) exclusively to pre-pandemic PIENTER-3 (2016/17) slashes PIENTER-3 `>=100 IU/mL` MAE (`4.72 → 1.12 pp`), but **increases** held-out Oct 2024 `>=100 IU/mL` MAE (`2.04 → 9.73 pp`), demonstrating that the Oct 2024 `6–18y` cross-sectional dip reflects post-peak waning rather than a static assay-platform bias while leaving ODE longitudinal shedding predictions strictly invariant.

| Cohort / Country | Primary Study | Sampling Window | Design & Sample Size | Mechanism Tested | Empirical Observation vs. Model Prediction |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Netherlands** | Gaasbeek et al. (2026) Nat. Commun. 17:2989 | `Nov 2022 – Oct 2024` | 5-wave longitudinal (N=418, Ttx-IgG vaccine-screened) + Oct 2024 cross-sectional (N=761) vs 2016/17 PIENTER-3 (N=4,963) | Longitudinal ground-truth resurgence incidence vs cross-sectional low-pass damping | 6–18y 2-yr cumulative infection reached 35.4% (95% CI: 26.2–44.6%; 6.3% all-age, peaking at 3.5% in Nov23–Apr24), yet Oct 2024 cross-sectional >=100 IU/mL in 6–18y was 3.15% (N=64) vs 10.95% in 2016/17 PIENTER-3 (N=845; 0.29x ratio), while 50–100 IU/mL stayed 11.10% (>=50 IU/mL: 14.25%) 6–7 months after the March–April 2024 peak (3,562–3,603 cases/mo) despite 4.0x higher 2024 statutory cases (18,180 WHO JRF / 18,208 RIVM vs 4,505 in 2017) |
| **Netherlands** | van Roon et al. (2026) Eurosurveillance 31(15):2500919 | `2012 – 2024` | National mandatory laboratory-confirmed surveillance & screening-method VE audit (Jan 2012 – Dec 2024, n=77,127 cases) | Independent statutory verification of Dutch 2024 resurgence amplitude, March 2024 peak timing, and maternal Tdap infant protection | Confirmed RIVM 2024 total of 18,208 statutory notifications (102/100k; March 2024 peak = 3,562–3,603 cases/mo) rebounding from a 2021 PHSM trough of 79 cases; maternal Tdap VE remained 91% (95% CI: 88–94%) overall and 90% (86–93%) against infant hospitalization (0–5m hospitalization proportion 53% [250/471] in 2024) |
| **Canada** | Reicherz et al. (2024) Vaccine 42:126004 | `2021 – 2023` | 3-wave annual longitudinal paired-sera adult cohort (ages 25–51 y) | PHSM suppression overhang & flat cross-sectional GMC masking paired seroconversion rebound | Cross-sectional anti-PT IgG GMC lagged PHSMs (6.4 IU/mL [4.9–8.2] in 2021 -> 4.8 IU/mL [3.8–5.9] in 2022 -> 6.5 IU/mL [4.9–8.5] in 2023; 2023/2021 ratio 1.02x), while paired seroconversion surged 3.24-fold from 4.6 to 14.9 per 100 person-years before Canada's 21,789-case 2024 peak |
| **South Korea** | Suh et al. (2026) J. Korean Med. Sci. 42:e46 | `Aug 2023 – Jul 2024` | Nationwide 8-hospital age-stratified residual-sera comparison (Euroimmun n=1,021 vs in-house ELISA n=1,252) | Assay platform inflation & post-DTaP adolescent immunity trough preceding 48,454-case surge | In-house ELISA inflated overall seropositivity 2.58-fold over WHO Euroimmun >=100 IU/mL (19.6% [245/1,252] vs 7.6% [78/1,021]); Euroimmun positivity decayed from 19.0% (1–5y) to 5.8% (6–10y) and 0.0% (0–1.6% in 11–20y) immediately prior to Korea's 166-fold 2024 resurgence |
| **Japan** | Shinozaki et al. (2026) Eurosurveillance 31(47):2600193; JIHS/NIID NESVPD FY2008–FY2025 CSVs & IDWR 2026 W48 | `FY2008–FY2025 serosurveys & 2018–2026 W48 surveillance` | 5-wave national seroepidemiological surveys (NESVPD 2008/2013/2018/2023/2025, N=6,630; >=5y N=5,691) linked to national NESID/IDWR surveillance (2018–2026 W48) | 17-year infant-only-DTaP baseline -> PHSM trough (2023) -> anti-phase resurgence (2025) -> booster-free susceptible-exhaustion collapse (2026) | Official JIHS NESVPD 5-wave CSVs (N=6,630) show stable pre-pandemic >=5y anti-PT IgG >=100 EU/mL (3.51% in 2008, 4.09% in 2013, 3.10% in 2018), a 6.8-fold PHSM trough in 2023 (0.45% [6/1,319]; >=18y 0.40%; 5–9y <10 EU/mL 70.6%), and an 8.1-fold rebound in 2025 (3.70% [37/999]: 5–9y 13.3x [0.70% to 9.30%], 10–17y 14.2x [0.53% to 7.53%], 18–39y 8.1x [0.36% to 2.93%]) during Japan's 2025 surge (89,387 NESID / 89,577 WHO JRF cases, +2,087% vs 2024), followed by an official JIHS IDWR 2026 W1–48 collapse to 5,206 cases (-94.2% vs 2025; 75 cases in W48) without introducing a school-entry booster |
| **Norway** | Greve-Isdahl et al. (2025) Eurosurveillance 30:2500450 | `2020 – 2023` | Prospective maternal (n=366) & pre-vaccination infant (n=215) cohort during PHSM suppression | Pre-immunization infant (<3 m) & maternal undetectable (<5 IU/mL) susceptibility gap | 71.6% (154/215) of pre-vaccination infants and 47.5% (174/366) of pregnant women lacked detectable anti-PT IgG (<5 IU/mL), closely matching China's 76.5% (53.9–91.2%) <3 m gap and preceding Norway's 10,209-case 2024 resurgence |
| **China (Yiwu & Yongcheng held-out)** | Dai et al. (2024) Microorganisms 12:2186; Dai et al. (2025) EJCMID 44:355 | `Jun 2021 – May 2022` | Prospective population-based active symptom + PCR/culture community & hospital surveillance (3.11M residents) | Out-of-sample verification of inferred absolute symptomatic incidence scale & rejection of zero boosting (eta_b=0) | Active surveillance measured 108.3/100k all-age symptomatic incidence (95% CrI: 91.7–126.4; 20–59y adults: 11.2/100k [6.3–17.7]), matching our held-out MLE prediction (104.1/100k; ridge 104.1–140.6) while refuting zero-boosting eta_b=0 (236.2/100k all-age; 135.3/100k in adults, 12.1x adult overestimate) |

---

## 9. Supplementary Tables Inventory (`results/nc_tables/`)

1. [`SuppTable_S1_150_ExactInteger_Serology_Strata.csv`](../results/nc_tables/SuppTable_S1_150_ExactInteger_Serology_Strata.csv) — Complete 150-stratum exact-integer full-text Chinese anti-PT IgG dataset (22 studies, 12 provinces, `N = 54,407`) with WPP demographic weights and provincial incidence ratios.
2. [`SuppTable_S2_Shandong_8Yr_SameLab_Euroimmun_2017_2024.csv`](../results/nc_tables/SuppTable_S2_Shandong_8Yr_SameLab_Euroimmun_2017_2024.csv) — Complete 48-cell (40 `>=3y` cells, `N = 9,282`) same-laboratory Shandong Provincial CDC serial cohort.
3. [`SuppTable_S3_240Cell_Full5D_Profile_Likelihood_Grid.csv`](../results/nc_tables/SuppTable_S3_240Cell_Full5D_Profile_Likelihood_Grid.csv) — All 240 orthogonal 5D structural MLE cells (`D_R ∈ {20, 33.5, 50, 80, 120, 500} y`, `eta_b ∈ {0.0, 0.35, 0.70, 0.85, 0.95}`, `psi_boost ∈ {0.0, 0.35, 0.70, 1.0}`, 2 kernels).
4. [`SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv`](../results/nc_tables/SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv) — Age-by-epoch 4-way Aumann–Shapley Dynamic PPV decomposition.
5. [`SuppTable_S5_Age_Surge_Collapse_Decomposition_M0_M4.csv`](../results/nc_tables/SuppTable_S5_Age_Surge_Collapse_Decomposition_M0_M4.csv) — Age-specific 2021→2024 surge and 2024→2025 collapse across regimes `M0–M4`.
6. [`SuppTable_S7_MultiCountry_WHO_JRF_Resurgence_Collapse_2018_2025.csv`](../results/nc_tables/SuppTable_S7_MultiCountry_WHO_JRF_Resurgence_Collapse_2018_2025.csv) — 15-country WHO JRF 2018–2025 pandemic suppression, 2023/2024 resurgence, and 2025 collapse versus delayed surge.
7. [`SuppTable_S8_Netherlands_ZeroRefit_Transfer_and_Estimator_Benchmark.csv`](../results/nc_tables/SuppTable_S8_Netherlands_ZeroRefit_Transfer_and_Estimator_Benchmark.csv) — Zero-serology-refit frozen-immunology transfer (9-cell 240-grid ridge, Prem 2021 NLD matrix, Gaasbeek 2026 official Source Data) vs. static cross-sectional estimators (`3.15%` vs. `10.95%`, `0.18×`/`0.07×`/`0.41×`) against 5-wave longitudinal truth in the Netherlands.
8. [`SuppTable_S9_Structural_Misspecification_Benchmark.csv`](../results/nc_tables/SuppTable_S9_Structural_Misspecification_Benchmark.csv) — Anti-inverse-crime structural misspecification benchmark (`E6` vs. `E1`/`E2`) across 20 Monte Carlo replicates under age-varying `eta_b`, `1.22×` faster antibody decay, elevated background `b0 = 0.0040`, and `AR(1)` reporting drift.
9. [`SuppTable_S10_Shandong_LOPO_OutOfSample_Validation.csv`](../results/nc_tables/SuppTable_S10_Shandong_LOPO_OutOfSample_Validation.csv) — Strict Leave-One-Province-Out (LOPO) annual out-of-sample trajectories (`2017–2024`) predicting all 40 held-out Shandong serial strata (`N = 9,282`) from 110 non-Shandong strata (`N = 45,125`).
10. [`SuppTable_S11_Assay_Family_Platform_Sensitivity.csv`](../results/nc_tables/SuppTable_S11_Assay_Family_Platform_Sensitivity.csv) — Assay-family log-offset sensitivity (`Euroimmun`, `Domestic_WHO_IU` vs. `Virion_Serion`) across all 9 ridge cells and joint 5D re-optimization (`2-df LRT P = 0.58–0.59`, `<1%` hysteresis shift).
11. [`SuppTable_S12_PT_IgA_and_Ttx_Operating_Boundaries.csv`](../results/nc_tables/SuppTable_S12_PT_IgA_and_Ttx_Operating_Boundaries.csv) — Complete 66-cell PT-IgA separation × prior misspecification × Ttx-IgG vaccine-screening sensitivity sweep defining paired-sera operating boundaries (`N = 1,000` and `5,000`).
12. [`SuppTable_S13_Netherlands_PIENTER3_Platform_Sensitivity.csv`](../results/nc_tables/SuppTable_S13_Netherlands_PIENTER3_Platform_Sensitivity.csv) — 72-row Netherlands RIVM-MIA vs. Serion platform-anchoring sensitivity calibrated solely to pre-pandemic PIENTER-3 (2016/17) with 100% of 2022–2024 longitudinal & Oct 2024 serology held out.
13. [`SuppTable_S14_Japan_5Wave_NESVPD_2008_2025_and_2026_Collapse.csv`](../results/nc_tables/SuppTable_S14_Japan_5Wave_NESVPD_2008_2025_and_2026_Collapse.csv) — Complete 5-wave official JIHS/NIID Japan NESVPD national anti-PT IgG archive (FY2008, FY2013, FY2018, FY2023, FY2025; `N = 6,630`, `>=5y N = 5,691`), showing stable pre-pandemic `3.10–4.09%` (`>=100 EU/mL`), `6.8×` PHSM depletion to `0.45%` in 2023, `8.1×` rebound to `3.70%` in 2025, and subsequent official JIHS IDWR 2026 W1–48 collapse to `5,206` cases (`−94.2%`).
