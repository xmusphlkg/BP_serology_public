#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 4: China 2010–2025 Age Shift, ptxP3-MRBP Sweep, 2D Model-Selection
#                Plane, Surge Attribution, PCR Spectrum & 2025 Collapse (236 x 132 mm)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

mrbp_sum <- nc_read("nc",   "u02_mrbp_surge_sensitivity.csv")
mrbp_age <- nc_read("nc",   "u02_age_surge_decomposition_2021_2025.csv")
g19_nat  <- nc_read("surv", "china_pertussis_age_year_2004_2025_19groups.csv")
geno_cn  <- nc_read("tab",  "nc_china_ptxp3_mt28_genomic_series_2015_2025.csv") |>
  filter(iso3 == "CHN", year >= 2018) |>
  mutate(l102_pct = coalesce(sampling_corrected_l10207_pct, raw_l10207_pct)) |>
  filter(!is.na(l102_pct))

# --- Panel 4a: Panoramic 2010–2025 Statutory Case Age Shift + ptxP3-MT28 Sweep ---
age4_nat <- g19_nat |>
  filter(year >= 2010, age_group != "unknown") |>
  mutate(
    band4 = factor(case_when(
      age_group %in% c("0-1", "2-4")     ~ "0\u20134 y",
      age_group == "5-9"                 ~ "5\u20139 y",
      age_group %in% c("10-14", "15-19") ~ "10\u201319 y",
      TRUE                               ~ "\u226520 y"
    ), levels = c("0\u20134 y", "5\u20139 y", "10\u201319 y", "\u226520 y"))
  ) |>
  group_by(year, band4) |>
  summarise(cases = sum(cases), .groups = "drop") |>
  group_by(year) |>
  mutate(share_pct = cases / sum(cases) * 100) |>
  ungroup()

p4a <- ggplot() +
  geom_area(data = age4_nat, aes(x = year, y = share_pct, fill = band4),
            alpha = 0.88, colour = "white", linewidth = 0.18) +
  geom_line(data = geno_cn, aes(x = year, y = l102_pct),
            colour = "white", linewidth = 1.45, linetype = "solid") +
  geom_line(data = geno_cn, aes(x = year, y = l102_pct, colour = "ptxP3-MT28"),
            linewidth = 0.84, linetype = "solid") +
  geom_point(data = geno_cn, aes(x = year, y = l102_pct, colour = "ptxP3-MT28"),
             shape = 21, fill = "#F4C542", size = 1.45, stroke = 0.48) +
  scale_fill_manual(name = "Age:", values = c(nc_pal[["sky"]], nc_pal[["orange"]], nc_pal[["amber"]], nc_pal[["navy"]])) +
  scale_colour_manual(name = NULL, values = c("ptxP3-MT28" = "#141D24")) +
  scale_x_continuous(breaks = seq(2010, 2025, 3), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 102), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Calendar year", y = "Case or lineage share (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.2, txt_sz = 4.6, title_sz = 4.7, sp_x = 0.5) +
  guides(
    fill   = guide_legend(order = 1, nrow = 1, title.position = "left"),
    colour = guide_legend(order = 2, nrow = 1, override.aes = list(shape = 21, fill = "#F4C542", linewidth = 0.84))
  )

# --- Panel 4b: Redesigned 2D Factorial Model-Selection Plane (Zero M0–M4 Jargon) ---
min_aic4     <- min(mrbp_sum$aic_total_3stream)
obs_59_share <- unique(mrbp_sum$obs_5_9y_share_2024_pct)[1]

f4b_df <- mrbp_sum |>
  mutate(
    delta_aic = aic_total_3stream - min_aic4,
    pcr_grp   = factor(ifelse(allow_school_pcr_shift, "School PCR shift", "Flat PCR"),
                       levels = c("School PCR shift", "Flat PCR")),
    strain_grp = factor(case_when(
      mrbp_dur_mult <= 1.01 ~ "Single",
      mrbp_dur_mult <= 1.30 ~ "Mod. MRBP",
      TRUE                  ~ "Strong MRBP"
    ), levels = c("Single", "Mod. MRBP", "Strong MRBP")),
    aic_lbl = ifelse(delta_aic < 0.05, "\u0394AIC = 0", sprintf("+%.1f", delta_aic)),
    lx = case_when(
      regime_id == "M2_ModerateMRBP_SchoolPCRShift" ~ pred_5_9y_share_2024_pct - 1.6,
      regime_id == "M3_StrongMRBP_SchoolPCRShift"   ~ pred_5_9y_share_2024_pct - 1.6,
      regime_id == "M1_SingleStrain_SchoolPCRShift" ~ pred_5_9y_share_2024_pct - 1.6,
      regime_id == "M0_SingleStrain_NoAgePCRShift"  ~ pred_5_9y_share_2024_pct + 1.5,
      TRUE                                          ~ pred_5_9y_share_2024_pct + 1.5
    ),
    ly = case_when(
      regime_id == "M2_ModerateMRBP_SchoolPCRShift" ~ inf_2024_millions - 1.4,
      regime_id == "M3_StrongMRBP_SchoolPCRShift"   ~ inf_2024_millions + 2.6,
      regime_id == "M1_SingleStrain_SchoolPCRShift" ~ inf_2024_millions + 1.8,
      regime_id == "M0_SingleStrain_NoAgePCRShift"  ~ inf_2024_millions - 2.3,
      TRUE                                          ~ inf_2024_millions + 2.4
    ),
    lhj = ifelse(allow_school_pcr_shift, 1, 0)
  )

arr_4b <- tibble(
  x    = c(f4b_df$pred_5_9y_share_2024_pct[f4b_df$regime_id == "M0_SingleStrain_NoAgePCRShift"] + 1.4,
           f4b_df$pred_5_9y_share_2024_pct[f4b_df$regime_id == "M4_StrongMRBP_NoAgePCRShift"] + 1.4),
  xend = c(f4b_df$pred_5_9y_share_2024_pct[f4b_df$regime_id == "M1_SingleStrain_SchoolPCRShift"] - 1.6,
           f4b_df$pred_5_9y_share_2024_pct[f4b_df$regime_id == "M3_StrongMRBP_SchoolPCRShift"] - 1.6),
  y    = c(f4b_df$inf_2024_millions[f4b_df$regime_id == "M0_SingleStrain_NoAgePCRShift"],
           f4b_df$inf_2024_millions[f4b_df$regime_id == "M4_StrongMRBP_NoAgePCRShift"]),
  yend = c(f4b_df$inf_2024_millions[f4b_df$regime_id == "M1_SingleStrain_SchoolPCRShift"],
           f4b_df$inf_2024_millions[f4b_df$regime_id == "M3_StrongMRBP_SchoolPCRShift"])
)

p4b <- ggplot(f4b_df, aes(x = pred_5_9y_share_2024_pct, y = inf_2024_millions)) +
  annotate("rect", xmin = 20, xmax = 34.5, ymin = 42, ymax = 79, fill = nc_pal[["tint_red"]], alpha = 0.52) +
  annotate("rect", xmin = 42.5, xmax = 51.0, ymin = 42, ymax = 79, fill = nc_pal[["tint_grn"]], alpha = 0.62) +
  geom_vline(xintercept = obs_59_share, linetype = "solid", colour = nc_pal[["navy"]], linewidth = 0.56) +
  geom_segment(
    data = arr_4b, aes(x = x, xend = xend, y = y, yend = yend),
    inherit.aes = FALSE, colour = "#8998A4", linewidth = 0.52,
    arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")
  ) +
  geom_point(aes(colour = pcr_grp, fill = pcr_grp, shape = strain_grp),
             size = 2.65, stroke = 0.65) +
  geom_text(
    aes(x = lx, y = ly, label = aic_lbl, hjust = lhj, colour = pcr_grp),
    family = nc_font, fontface = ifelse(f4b_df$delta_aic < 0.05, "bold", "plain"),
    size = 4.6 / ggplot2::.pt, show.legend = FALSE
  ) +
  annotate("text", x = obs_59_share - 0.8, y = 76.5, hjust = 1, label = "Obs.",
           family = nc_font, fontface = "bold", size = 4.5 / ggplot2::.pt, colour = nc_pal[["navy"]]) +
  scale_colour_manual(name = "PCR:", values = c("School PCR shift" = nc_pal[["teal"]], "Flat PCR" = nc_pal[["orange"]])) +
  scale_fill_manual(name = "PCR:", values = c("School PCR shift" = nc_pal[["teal"]], "Flat PCR" = nc_pal[["orange"]])) +
  scale_shape_manual(name = "Strain:", values = c("Single" = 21, "Mod. MRBP" = 23, "Strong MRBP" = 24)) +
  scale_x_continuous(limits = c(20, 58), breaks = c(25, 35, 45, 55), expand = c(0, 0)) +
  scale_y_continuous(limits = c(42, 79), breaks = seq(45, 75, 10), expand = c(0, 0)) +
  labs(x = "Predicted 2024 5\u20139 y share (%)", y = "2024 infections (millions)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.4, title_sz = 4.5, sp_x = 0.85, box = "vertical") +
  theme(legend.spacing.y = grid::unit(0.12, "mm")) +
  guides(
    colour = guide_legend(order = 1, nrow = 1, title.position = "left"),
    fill   = guide_legend(order = 1, nrow = 1, title.position = "left"),
    shape  = guide_legend(order = 2, nrow = 1, title.position = "left",
                          override.aes = list(fill = nc_pal[["slate"]], colour = nc_pal[["ink"]], size = 2.0))
  )

# --- Panel 4c: Two-Factor Log-Additive Surge Attribution (2021 -> 2024) -------
agg_band_fn <- function(df) {
  b6 <- df |>
    mutate(band = case_when(
      age_key == "infant_0_2m"       ~ "0\u20132m",
      age_key == "infant_3_11m"      ~ "3\u201311m",
      age_key == "child_1_4y"        ~ "1\u20134y",
      age_key == "child_5_9y"        ~ "5\u20139y",
      age_key == "adolescent_10_17y" ~ "10\u201317y",
      TRUE                           ~ "\u226518y"
    )) |>
    group_by(regime_id, band) |>
    summarise(pred21 = sum(pred_cases_2021), pred24 = sum(pred_cases_2024),
              sym21 = sum(sym_true_2021), sym24 = sum(sym_true_2024), .groups = "drop")
  tot <- df |>
    group_by(regime_id) |>
    summarise(band = "All", pred21 = sum(pred_cases_2021), pred24 = sum(pred_cases_2024),
              sym21 = sum(sym_true_2021), sym24 = sum(sym_true_2024), .groups = "drop")
  bind_rows(b6, tot) |>
    mutate(
      F_mod   = pred24 / pmax(pred21, 1e-3),
      F_epi   = sym24  / pmax(sym21,  1e-3),
      log_epi = log(pmax(F_epi, 1.0)),
      log_det = pmax(0.0, log(pmax(F_mod / pmax(F_epi, 1e-3), 1.0))),
      log_tot = log_epi + log_det
    )
}

equiv_regs <- c("M1_SingleStrain_SchoolPCRShift", "M2_ModerateMRBP_SchoolPCRShift", "M3_StrongMRBP_SchoolPCRShift")
dec_all    <- agg_band_fn(mrbp_age |> filter(regime_id %in% equiv_regs))
band_lvls  <- rev(c("0\u20132m", "3\u201311m", "1\u20134y", "5\u20139y", "10\u201317y", "\u226518y", "All"))
best_reg   <- mrbp_sum$regime_id[which.min(mrbp_sum$aic_total_3stream)]

dec_best <- dec_all |> filter(regime_id == best_reg) |> mutate(band = factor(band, levels = band_lvls))
dec_rng  <- dec_all |> group_by(band) |> summarise(epi_lo = min(log_epi), epi_hi = max(log_epi), .groups = "drop") |>
  mutate(band = factor(band, levels = band_lvls))

comp_lvls <- c("Rebound", "PCR shift")
bars_4c <- bind_rows(
  dec_best |> transmute(band, comp = comp_lvls[1], val = log_epi),
  dec_best |> transmute(band, comp = comp_lvls[2], val = log_det)
) |> mutate(comp = factor(comp, levels = comp_lvls))

p4c <- ggplot() +
  geom_hline(yintercept = 1.5, linetype = "solid", colour = nc_pal[["grid_soft"]], linewidth = 0.42) +
  geom_col(data = bars_4c, aes(x = val, y = band, fill = comp),
           position = position_stack(reverse = TRUE), width = 0.62, alpha = 0.90) +
  geom_errorbar(data = dec_rng, aes(xmin = epi_lo, xmax = epi_hi, y = band),
                orientation = "y", width = 0.24, colour = "#141D24", linewidth = 0.46) +
  geom_point(data = dec_best, aes(x = log_epi, y = band),
             shape = 23, colour = "#141D24", fill = "#F4C542", size = 1.55, stroke = 0.50) +
  scale_fill_manual(name = "Driver:", values = setNames(c(nc_pal[["blue"]], nc_pal[["orange"]]), comp_lvls)) +
  scale_x_continuous(
    limits = c(0, max(6.3, ceiling(max(dec_best$log_tot) * 1.06 * 10) / 10)),
    breaks = c(0, log(5), log(25), log(125), log(400)),
    labels = c("1\u00d7", "5\u00d7", "25\u00d7", "125\u00d7", "400\u00d7"), expand = c(0, 0)
  ) +
  labs(x = "2021\u21922024 surge (log)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.6, title_sz = 4.7, sp_x = 0.5) +
  theme(axis.text.y = element_text(size = 5.3)) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 4d: Multicenter Hospital PCR/tNGS Age-Positivity Spectrum ----------
pcr_age <- nc_read("exp", "ch4_ext1_pcr_positivity_plotdata.csv") |>
  filter(age_mid <= 40) |>
  mutate(coh_en = factor(recode(cohort_id, "ZJ_ARTI" = "Zhejiang", "CD_PED" = "Chengdu",
                                "HB_3HOSP" = "Hubei", "BJ_BCH" = "Beijing"),
                         levels = c("Zhejiang", "Chengdu", "Hubei", "Beijing")))

p4d <- ggplot(pcr_age, aes(x = age_mid, y = pos_pct, colour = coh_en)) +
  annotate("rect", xmin = 5.0, xmax = 11.5, ymin = 0, ymax = 39, fill = nc_pal[["tint_warm"]], alpha = 0.78) +
  geom_hline(data = tibble(y = 32.24, c = "Jinan tNGS"), aes(yintercept = y, colour = c),
             inherit.aes = FALSE, linetype = "solid", linewidth = 0.56) +
  geom_errorbar(aes(ymin = ci_lo_pct, ymax = ci_hi_pct), width = 0.12, linewidth = 0.34, alpha = 0.72) +
  geom_line(linewidth = 0.78, linetype = "solid") +
  geom_point(aes(shape = coh_en), size = 1.55, fill = "white", stroke = 0.50) +
  scale_colour_manual(
    name   = "Cohort:",
    breaks = c("Zhejiang", "Chengdu", "Hubei", "Beijing", "Jinan tNGS"),
    values = c("Zhejiang" = nc_pal[["orange"]], "Chengdu" = nc_pal[["blue"]],
               "Hubei" = nc_pal[["teal"]], "Beijing" = nc_pal[["slate"]], "Jinan tNGS" = nc_pal[["purple"]])
  ) +
  scale_shape_manual(name = "Cohort:", values = c("Zhejiang" = 16, "Chengdu" = 17, "Hubei" = 15, "Beijing" = 21), guide = "none") +
  scale_x_sqrt(breaks = c(0.3, 1.5, 4.5, 8, 14, 29.5),
               labels = c("<1", "1\u20132", "3\u20135", "6\u201310", "11\u201317", "19\u201340"),
               limits = c(0.08, 40.5), expand = c(0.01, 0.02)) +
  scale_y_continuous(limits = c(0, 39), breaks = seq(0, 35, 10), expand = c(0, 0)) +
  labs(x = "Patient age (years, sqrt)", y = "PCR positivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.3, title_sz = 4.4, sp_x = 0.45) +
  theme(axis.text.x = element_text(size = 5.1)) +
  guides(colour = guide_legend(
    nrow = 2, byrow = TRUE, title.position = "left",
    override.aes = list(shape = c(16, 17, 15, 21, NA), linetype = "solid", fill = "white")
  ))

# --- Panel 4e: Five-Center Clinical Severity Inversion ------------------------
sev_raw      <- nc_read("exp", "ch4_ext1_severity_spectrum_plotdata.csv")
age_sev_lvls <- c("0-2m", "3-6m", "7-11m", "1-2y", "3-5y", "6-10y", "11-17y")
age_sev_lbls <- c("0\u20132m", "3\u20136m", "7\u201311m", "1\u20132y", "3\u20135y", "6\u201310y", "11\u201317y")

sev_cases <- sev_raw |>
  filter(outcome_key == "case_share") |>
  mutate(age_fac = factor(age_group, levels = age_sev_lvls, labels = age_sev_lbls))

sev_lines <- sev_raw |>
  filter(outcome_key %in% c("hospitalization", "pneumonia", "icu_admission")) |>
  mutate(
    age_fac = factor(age_group, levels = age_sev_lvls, labels = age_sev_lbls),
    out_lbl = factor(recode(outcome_key, "hospitalization" = "Hospitalized",
                            "pneumonia" = "Pneumonia", "icu_admission" = "ICU"),
                     levels = c("Hospitalized", "Pneumonia", "ICU"))
  )

p4e <- ggplot() +
  annotate("rect", xmin = 0.5, xmax = 1.5, ymin = 0, ymax = 60, fill = nc_pal[["tint_red"]], alpha = 0.65) +
  geom_col(data = sev_cases, aes(x = age_fac, y = rate_pct, fill = "Case share"), width = 0.56, alpha = 0.34) +
  geom_errorbar(data = sev_lines, aes(x = age_fac, ymin = ci_lo_pct, ymax = ci_hi_pct, colour = out_lbl),
                width = 0.14, linewidth = 0.36) +
  geom_line(data = sev_lines, aes(x = age_fac, y = rate_pct, colour = out_lbl, group = out_lbl),
            linewidth = 0.80, linetype = "solid") +
  geom_point(data = sev_lines, aes(x = age_fac, y = rate_pct, colour = out_lbl, shape = out_lbl),
             size = 1.55, fill = "white", stroke = 0.50) +
  scale_fill_manual(name = NULL, values = c("Case share" = nc_pal[["slate"]])) +
  scale_colour_manual(name = "Outcome:", values = c("Hospitalized" = nc_pal[["orange"]], "Pneumonia" = nc_pal[["purple"]], "ICU" = nc_pal[["blue"]])) +
  scale_shape_manual(name = "Outcome:", values = c("Hospitalized" = 16, "Pneumonia" = 15, "ICU" = 17)) +
  scale_y_sqrt(limits = c(0, 60), breaks = c(0, 2, 10, 25, 50), labels = c("0", "2", "10", "25", "50"), expand = c(0, 0)) +
  labs(x = "Confirmed patient age", y = "Risk or share (%, sqrt)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.4, title_sz = 4.5, sp_x = 0.68) +
  theme(axis.text.x = element_text(size = 5.0)) +
  guides(
    colour = guide_legend(order = 1, nrow = 1, title.position = "left"),
    shape  = guide_legend(order = 1, nrow = 1, title.position = "left"),
    fill   = guide_legend(order = 2, nrow = 1)
  )

# --- Panel 4f: Zero-Refit 2024 -> 2025 Age-Specific Collapse Parity -----------
col_25 <- mrbp_age |>
  filter(regime_id %in% equiv_regs) |>
  mutate(
    age_fac = factor(age_label,
                     levels = c("0-2m", "3-11m", "1-4y", "5-9y", "10-17y", "18-39y", "40-64y", ">=65y"),
                     labels = c("0\u20132m", "3\u201311m", "1\u20134y", "5\u20139y", "10\u201317y", "18\u201339y", "40\u201364y", "\u226565y")),
    reg_lbl = factor(recode(regime_id,
                            "M2_ModerateMRBP_SchoolPCRShift" = "Mod. MRBP",
                            "M3_StrongMRBP_SchoolPCRShift"   = "Strong MRBP",
                            "M1_SingleStrain_SchoolPCRShift" = "Single"),
                     levels = c("Mod. MRBP", "Strong MRBP", "Single"))
  )
obs_25 <- col_25 |> filter(regime_id == best_reg) |> distinct(age_fac, obs_collapse_2025_vs_2024_pct)

p4f <- ggplot() +
  geom_hline(yintercept = 0, linetype = "solid", colour = nc_pal[["rule"]], linewidth = 0.36) +
  geom_col(data = obs_25, aes(x = age_fac, y = obs_collapse_2025_vs_2024_pct, fill = "Obs."), width = 0.56, alpha = 0.32) +
  geom_line(data = col_25, aes(x = age_fac, y = sym_collapse_2025_vs_2024_pct, colour = reg_lbl, group = reg_lbl),
            linewidth = 0.74, linetype = "solid") +
  geom_point(data = col_25, aes(x = age_fac, y = sym_collapse_2025_vs_2024_pct, colour = reg_lbl, shape = reg_lbl), size = 1.55) +
  scale_fill_manual(name = NULL, values = c("Obs." = nc_pal[["slate"]])) +
  scale_colour_manual(name = "Model:", values = c(nc_pal[["teal"]], nc_pal[["orange"]], nc_pal[["blue"]])) +
  scale_shape_manual(name = "Model:", values = c(16, 17, 15)) +
  scale_y_continuous(limits = c(-100, 4), breaks = seq(-100, 0, 25),
                     labels = c("\u2212100", "\u221275", "\u221250", "\u221225", "0")) +
  labs(x = "Age group", y = "2025 vs 2024 (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.4, title_sz = 4.5, sp_x = 0.68) +
  theme(axis.text.x = element_text(angle = 20, hjust = 1, size = 4.9)) +
  guides(
    colour = guide_legend(order = 1, nrow = 1, title.position = "left"),
    shape  = guide_legend(order = 1, nrow = 1, title.position = "left"),
    fill   = guide_legend(order = 2, nrow = 1)
  )

# --- Assemble Asymmetric 12-Column Wide Mosaic & Export -----------------------
fig4_full <- nc_mosaic(
  panels = list(a = p4a, b = p4b, c = p4c, d = p4d, e = p4e, f = p4f),
  design = c(
    area(1, 1, 1, 5), area(1, 6, 1, 9), area(1, 10, 1, 12),
    area(2, 1, 2, 4), area(2, 5, 2, 8), area(2, 9,  2, 12)
  ),
  free_types = c("label", "label", "label", "label", "label", "label"),
  heights    = c(1.02, 0.98)
)

nc_save_figure(fig4_full, "Fig4_MRBP_Age_Surge_Collapse_2021_2025", width_mm = 236, height_mm = 132)
