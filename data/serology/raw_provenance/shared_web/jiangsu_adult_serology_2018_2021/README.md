# S50 Jiangsu adolescent/adult pertussis serology aggregate

Source: Chen Q, Wang W, Shi X, et al. *Seroepidemiology of pertussis in the east of China: Estimates of incidence of infection in adolescents and adults pre- and post-COVID-19*. **Frontiers in Public Health**. 2022;10:1054617. DOI: [10.3389/fpubh.2022.1054617](https://doi.org/10.3389/fpubh.2022.1054617). Open full text: [PMC9754053](https://pmc.ncbi.nlm.nih.gov/articles/PMC9754053/).

The aggregate reproduces the published age-stratified Table 1 counts for healthy people aged ≥15 years in Jiangsu province. The four strata are 15–19, 20–29, 30–39 and ≥40 years, with sample sizes 361, 223, 206 and 210. The article reports anti-PT IgG positivity at ≥40 IU/mL and ≥100 IU/mL. The table prints the third stratum as “30–29”; it is retained as 30–39 because the surrounding age sequence and the article text identify this as the 30–39-year stratum. This correction is documented in the row note and does not alter any count.

The article's Table 1 does not report confidence intervals for these age-specific positivity percentages. The aggregate's four interval columns are Wilson 95% intervals calculated from the published numerators and denominators, rounded to two decimal places. The `interval_method` field explicitly labels these derived intervals; they are not attributed to the original article. Previously stored unlabeled intervals have been replaced.

The source is a cross-sectional Jiangsu sample collected through an annual monitoring project in 2018–2021. It is an external serology calibration candidate only. It does not provide a national age-by-year sampling frame, reporting probabilities, or individual records, and it is not used to claim a national infection rate or to unlock the formal S7 model.

The repository stores only the four-row aggregate counts and their derived intervals. No individual-level records, assay files or fitted objects are copied.
