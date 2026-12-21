#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 4: China 2010–2025 Age Shift, ptxP3-MRBP Sweep, 2D Model-Selection
#                Plane, Surge Attribution, PCR Spectrum & 2025 Collapse (236 x 150 mm)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

mrbp_sum <- nc_read("nc",   "u02_mrbp_surge_sensitivity.csv")
mrbp_age <- nc_read("nc",   "u02_age_surge_decomposition_2021_2025.csv")
g19_nat  <- nc_read("surv", "china_pertussis_age_year_2004_2025_19groups.csv")

z95_4a <- 1.959964
geno_cn <- nc_read("tab", "nc_china_ptxp3_mt28_genomic_series_2015_2025.csv") |>
  filter(iso3 == "CHN", year >= 2018) |>
  mutate(
    l102_pct = coalesce(sampling_corrected_l10207_pct, raw_l10207_pct),
    p_raw    = n_l10207_ptxp3_mt28 / pmax(n_focal_genomes, 1),
    den_w    = 1 + z95_4a^2 / pmax(n_focal_genomes, 1),
    cen_w    = (p_raw + z95_4a^2 / (2 * pmax(n_focal_genomes, 1))) / den_w,
    hlf_w    = (z95_4a * sqrt((p_raw * (1 - p_raw) + z95_4a^2 / (4 * pmax(n_focal_genomes, 1))) / pmax(n_focal_genomes, 1))) / den_w,
    lo_pct   = coalesce(sampling_corrected_cri95_lo_pct, pmax(0, (cen_w - hlf_w) * 100)),
    hi_pct   = coalesce(sampling_corrected_cri95_hi_pct, pmin(100, (cen_w + hlf_w) * 100)),
    cap_lo   = pmax(year - 0.13, 2010),
    cap_hi   = pmin(year + 0.13, 2025)
  ) |>
  filter(!is.na(l102_pct))

# --- Panel 4a: Panoramic 2010–2025 Statutory Case Age Shift + ptxP3-MT28 Sweep (with 95% CrI) ---
age4_nat <- g19_nat |>
  filter(year >= 2010, age_group != "unknown") |>
  mutate(
    band4 = factor(case_when(
      age_group %in% c("0-1", "2-4")     ~ "0\u20134 years",
      age_group == "5-9"                 ~ "5\u20139 years",
      age_group %in% c("10-14", "15-19") ~ "10\u201319 years",
      TRUE                               ~ "\u226520 years"
    ), levels = c("0\u20134 years", "5\u20139 years", "10\u201319 years", "\u226520 years"))
  ) |>
  group_by(year, band4) |>
  summarise(cases = sum(cases), .groups = "drop") |>
  group_by(year) |>
  mutate(share_pct = cases / sum(cases) * 99.999) |>
  ungroup()

x_brk_4a <- seq(2010, 2025, 3)
y_brk_4a <- seq(0, 100, 25)

p4a <- ggplot() +
  geom_area(data = age4_nat, aes(x = year, y = share_pct, fill = band4),
            alpha = 0.88, colour = "white", linewidth = 0.18) +
  geom_linerange(data = geno_cn, aes(x = year, ymin = lo_pct, ymax = hi_pct),
                 colour = "white", linewidth = 0.82, show.legend = FALSE) +
  geom_segment(data = geno_cn, aes(x = cap_lo, xend = cap_hi, y = lo_pct, yend = lo_pct),
               colour = "white", linewidth = 0.82, show.legend = FALSE) +
  geom_segment(data = geno_cn, aes(x = cap_lo, xend = cap_hi, y = hi_pct, yend = hi_pct),
               colour = "white", linewidth = 0.82, show.legend = FALSE) +
  geom_linerange(data = geno_cn, aes(x = year, ymin = lo_pct, ymax = hi_pct),
                 colour = "#141D24", linewidth = 0.42, show.legend = FALSE) +
  geom_segment(data = geno_cn, aes(x = cap_lo, xend = cap_hi, y = lo_pct, yend = lo_pct),
               colour = "#141D24", linewidth = 0.42, show.legend = FALSE) +
  geom_segment(data = geno_cn, aes(x = cap_lo, xend = cap_hi, y = hi_pct, yend = hi_pct),
               colour = "#141D24", linewidth = 0.42, show.legend = FALSE) +
  geom_line(data = geno_cn, aes(x = year, y = l102_pct),
            colour = "white", linewidth = 1.45, linetype = "solid") +
  geom_line(data = geno_cn, aes(x = year, y = l102_pct, colour = "ptxP3 (L1_02.07)"),
            linewidth = 0.84, linetype = "solid") +
  geom_point(data = geno_cn, aes(x = year, y = l102_pct, colour = "ptxP3 (L1_02.07)"),
             shape = 21, fill = "#F4C542", size = 1.45, stroke = 0.48) +
  scale_fill_manual(name = "Age:", values = c("#7FA5C3", nc_sem[["age_5_9"]], "#D49A35", "#1B3B5A")) +
  scale_colour_manual(name = NULL, values = c("ptxP3 (L1_02.07)" = "#141D24")) +
  scale_x_continuous(breaks = x_brk_4a, limits = range(x_brk_4a), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_4a, limits = range(y_brk_4a), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Calendar year", y = "Case or lineage share (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.7, sp_x = 0.95, box = "vertical") +
  theme(legend.spacing.y = grid::unit(0.15, "mm")) +
  guides(
    fill   = guide_legend(order = 1, nrow = 1, byrow = TRUE, title.position = "left"),
    colour = guide_legend(order = 2, nrow = 1, override.aes = list(shape = 21, fill = "#F4C542", linewidth = 0.84))
  )

# --- Panel 4b: Direct-Labeled 2D Factorial Model-Selection Plane (No Bottom Legend) ---
min_aic4     <- min(mrbp_sum$aic_total_3stream)
obs_59_share <- unique(mrbp_sum$obs_5_9y_share_2024_pct)[1]
x_brk_4b     <- seq(20, 60, 10)
y_brk_4b     <- seq(40, 80, 10)

f4b_df <- mrbp_sum |>
  mutate(
    delta_aic = aic_total_3stream - min_aic4,
    pcr_grp   = factor(ifelse(allow_school_pcr_shift, "School PCR expansion", "Constant PCR"),
                       levels = c("School PCR expansion", "Constant PCR")),
    strain_grp = factor(case_when(
      mrbp_dur_mult <= 1.01 ~ "Single strain",
      mrbp_dur_mult <= 1.30 ~ "Moderate MRBP",
      TRUE                  ~ "Strong MRBP"
    ), levels = c("Single strain", "Moderate MRBP", "Strong MRBP")),
    aic_part = ifelse(delta_aic < 0.05, "\u0394AIC = 0", sprintf("+%.1f", delta_aic)),
    pt_lbl   = aic_part,
    lx = case_when(
      regime_id == "M2_ModerateMRBP_SchoolPCRShift" ~ pred_5_9y_share_2024_pct - 1.5,
      regime_id == "M3_StrongMRBP_SchoolPCRShift"   ~ pred_5_9y_share_2024_pct - 1.5,
      regime_id == "M1_SingleStrain_SchoolPCRShift" ~ pred_5_9y_share_2024_pct - 1.5,
      regime_id == "M0_SingleStrain_NoAgePCRShift"  ~ pred_5_9y_share_2024_pct + 1.4,
      TRUE                                          ~ pred_5_9y_share_2024_pct + 1.4
    ),
    ly = case_when(
      regime_id == "M2_ModerateMRBP_SchoolPCRShift" ~ inf_2024_millions - 1.4,
      regime_id == "M3_StrongMRBP_SchoolPCRShift"   ~ inf_2024_millions + 2.6,
      regime_id == "M1_SingleStrain_SchoolPCRShift" ~ inf_2024_millions + 2.4,
      regime_id == "M0_SingleStrain_NoAgePCRShift"  ~ inf_2024_millions - 2.6,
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
  annotate("rect", xmin = min(x_brk_4b), xmax = 34.5, ymin = min(y_brk_4b), ymax = max(y_brk_4b),
           fill = nc_pal[["tint_red"]], alpha = 0.52) +
  annotate("rect", xmin = 42.5, xmax = 51.5, ymin = min(y_brk_4b), ymax = max(y_brk_4b),
           fill = nc_pal[["tint_grn"]], alpha = 0.62) +
  annotate("text", x = 27.25, y = 77.6, label = "Constant PCR",
           family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = "#C84B31") +
  annotate("text", x = 47.0, y = 77.6, label = "School PCR expansion",
           family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = "#2E6F32") +
  geom_vline(xintercept = obs_59_share, linetype = "solid", colour = nc_pal[["navy"]], linewidth = 0.56) +
  geom_segment(
    data = arr_4b, aes(x = x, xend = xend, y = y, yend = yend),
    inherit.aes = FALSE, colour = "#8998A4", linewidth = 0.52,
    arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")
  ) +
  geom_point(aes(colour = pcr_grp, fill = pcr_grp, shape = strain_grp),
             size = 2.55, stroke = 0.65) +
  geom_text(
    aes(x = lx, y = ly, label = pt_lbl, hjust = lhj, colour = pcr_grp),
    family = nc_font, fontface = ifelse(f4b_df$delta_aic < 0.05, "bold", "plain"),
    size = nc_sizes[["annot"]] / ggplot2::.pt, show.legend = FALSE
  ) +
  annotate("text", x = obs_59_share + 1.8, y = 60.0, angle = 90, hjust = 0.5, vjust = 0.5,
           label = "Observed", family = nc_font, fontface = "bold",
           size = nc_sizes[["annot"]] / ggplot2::.pt, colour = nc_pal[["navy"]]) +
  scale_colour_manual(values = c("School PCR expansion" = "#3B8B3E", "Constant PCR" = "#C84B31"), guide = "none") +
  scale_fill_manual(values = c("School PCR expansion" = "#3B8B3E", "Constant PCR" = "#C84B31"), guide = "none") +
  scale_shape_manual(name = "Strain:", values = c("Single strain" = 21, "Moderate MRBP" = 23, "Strong MRBP" = 24)) +
  scale_x_continuous(breaks = x_brk_4b, limits = range(x_brk_4b), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_4b, limits = range(y_brk_4b), expand = c(0, 0)) +
  labs(x = "Predicted 2024 5\u20139 years share (%)", y = "2024 infections (millions)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, sp_x = 1.1) +
  guides(
    colour = "none",
    fill   = "none",
    shape  = guide_legend(nrow = 1, title.position = "left",
                          override.aes = list(fill = nc_pal[["slate"]], colour = nc_pal[["ink"]], size = 2.0))
  )

# --- Panel 4c: Two-Factor Log-Additive Surge Attribution (2021 -> 2024) -------
agg_band_fn <- function(df) {
  b6 <- df |>
    mutate(band = case_when(
      age_key == "infant_0_2m"       ~ "0\u20132 months",
      age_key == "infant_3_11m"      ~ "3\u201311 months",
      age_key == "child_1_4y"        ~ "1\u20134 years",
      age_key == "child_5_9y"        ~ "5\u20139 years",
      age_key == "adolescent_10_17y" ~ "10\u201317 years",
      TRUE                           ~ "\u226518 years"
    )) |>
    group_by(regime_id, band) |>
    summarise(pred21 = sum(pred_cases_2021), pred24 = sum(pred_cases_2024),
              sym21 = sum(sym_true_2021), sym24 = sum(sym_true_2024), .groups = "drop")
  tot <- df |>
    group_by(regime_id) |>
    summarise(band = "All ages", pred21 = sum(pred_cases_2021), pred24 = sum(pred_cases_2024),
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
band_lvls  <- rev(c("0\u20132 months", "3\u201311 months", "1\u20134 years", "5\u20139 years", "10\u201317 years", "\u226518 years", "All ages"))
best_reg   <- mrbp_sum$regime_id[which.min(mrbp_sum$aic_total_3stream)]

dec_best <- dec_all |> filter(regime_id == best_reg) |> mutate(band = factor(band, levels = band_lvls))
dec_rng  <- dec_all |> group_by(band) |> summarise(epi_lo = min(log_epi), epi_hi = max(log_epi), .groups = "drop") |>
  mutate(band = factor(band, levels = band_lvls))

comp_lvls <- c("Rebound", "PCR expansion")
bars_4c <- bind_rows(
  dec_best |> transmute(band, comp = comp_lvls[1], val = log_epi),
  dec_best |> transmute(band, comp = comp_lvls[2], val = log_det)
) |> mutate(comp = factor(comp, levels = comp_lvls))

x_brk_4c <- log(c(1, 5, 25, 125, 625))

p4c <- ggplot() +
  geom_hline(yintercept = 1.5, linetype = "solid", colour = nc_pal[["grid_soft"]], linewidth = 0.42) +
  geom_col(data = bars_4c, aes(x = val, y = band, fill = comp),
           position = position_stack(reverse = TRUE), width = 0.62, alpha = 0.90) +
  geom_errorbar(data = dec_rng, aes(xmin = epi_lo, xmax = epi_hi, y = band),
                orientation = "y", width = 0.24, colour = "#141D24", linewidth = 0.46) +
  geom_point(data = dec_best, aes(x = log_epi, y = band, shape = "Best model"),
             colour = "#141D24", fill = "#F4C542", size = 1.55, stroke = 0.50) +
  scale_fill_manual(name = "Driver:", values = setNames(c("#246B96", "#D96B27"), comp_lvls)) +
  scale_shape_manual(name = NULL, values = c("Best model" = 23)) +
  scale_x_continuous(
    breaks = x_brk_4c,
    labels = c("1", "5", "25", "125", "625"),
    limits = range(x_brk_4c), expand = c(0, 0)
  ) +
  labs(x = "2021\u21922024 surge ratio (log)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, sp_x = 1.1, box = "vertical") +
  theme(legend.spacing.y = grid::unit(0.15, "mm")) +
  guides(
    fill  = guide_legend(order = 1, nrow = 1, title.position = "left"),
    shape = guide_legend(order = 2, nrow = 1,
                         override.aes = list(fill = "#F4C542", colour = "#141D24", size = 1.8, stroke = 0.50))
  )

# --- Panel 4d: Multicenter Hospital PCR/tNGS Age-Positivity Spectrum (Color Only, 1-Row Legend) ---
jinan_age_2024 <- readr::read_csv(
  file.path(nc_paths$root, "data/serology/raw_provenance/ch03_web/jinan_pertussis_pcr_annual_2022_2024/aggregate/ch4_jinan_pertussis_tngs_age_2022_2024.csv"),
  show_col_types = FALSE
) |>
  filter(year == 2024) |>
  transmute(
    age_mid   = age_mid,
    pos_pct   = pos_pct,
    ci_lo_pct = ci_lo_pct,
    ci_hi_pct = ci_hi_pct,
    coh_en    = "Jinan tNGS"
  )

pcr_age <- nc_read("exp", "ch4_ext1_pcr_positivity_plotdata.csv") |>
  filter(age_mid <= 40) |>
  transmute(
    age_mid   = age_mid,
    pos_pct   = pos_pct,
    ci_lo_pct = ci_lo_pct,
    ci_hi_pct = ci_hi_pct,
    coh_en    = recode(cohort_id, "ZJ_ARTI" = "Zhejiang", "CD_PED" = "Chengdu",
                       "HB_3HOSP" = "Hubei", "BJ_BCH" = "Beijing")
  ) |>
  bind_rows(jinan_age_2024) |>
  mutate(coh_en = factor(coh_en, levels = c("Zhejiang", "Chengdu", "Hubei", "Beijing", "Jinan tNGS")))

x_brk_4d <- c(0, 1, 4, 9, 16, 25, 36)
y_brk_4d <- seq(0, 80, 20)

p4d <- ggplot(pcr_age, aes(x = age_mid, y = pos_pct, colour = coh_en)) +
  annotate("rect", xmin = 5.0, xmax = 11.5, ymin = 0, ymax = max(y_brk_4d), fill = nc_pal[["tint_warm"]], alpha = 0.78) +
  geom_errorbar(aes(ymin = ci_lo_pct, ymax = ci_hi_pct), width = 0.12, linewidth = 0.34, alpha = 0.72) +
  geom_line(linewidth = 0.78, linetype = "solid") +
  geom_point(shape = 16, size = 1.55) +
  scale_colour_manual(
    name   = NULL,
    breaks = c("Zhejiang", "Chengdu", "Hubei", "Beijing", "Jinan tNGS"),
    values = c("Zhejiang" = "#B5447B", "Chengdu" = "#1D7887",
               "Hubei" = "#6B8E23", "Beijing" = "#5A6570", "Jinan tNGS" = "#76549A")
  ) +
  scale_x_sqrt(breaks = x_brk_4d, labels = as.character(x_brk_4d),
               limits = range(x_brk_4d), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_4d, limits = range(y_brk_4d), expand = c(0, 0)) +
  labs(x = "Patient age (years, square-root scale)", y = "PCR / tNGS positivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.4, sp_x = 0.9) +
  guides(colour = guide_legend(
    ncol = 4, byrow = TRUE,
    override.aes = list(shape = 16, linetype = "solid", size = 1.5)
  ))

# --- Panel 4e: Five-Center Clinical Severity Inversion (Dual Y-Axis: Sqrt Risk vs Linear Case Share) ---
sev_raw      <- nc_read("exp", "ch4_ext1_severity_spectrum_plotdata.csv")
age_sev_lvls <- c("0-2m", "3-6m", "7-11m", "1-2y", "3-5y", "6-10y", "11-17y")
age_sev_lbls <- c("0\u20132\nmo", "3\u20136\nmo", "7\u201311\nmo",
                  "1\u20132\nyr", "3\u20135\nyr", "6\u201310\nyr", "11\u201317\nyr")

y_vals_4e <- c(0, 3, 12, 30, 60)
y_brk_4e  <- sqrt(y_vals_4e)
u_max_4e  <- max(y_brk_4e)

sev_cases <- sev_raw |>
  filter(outcome_key == "case_share") |>
  mutate(
    age_fac = factor(age_group, levels = age_sev_lvls, labels = age_sev_lbls),
    u_bar   = (rate_pct / 60.0) * u_max_4e
  )

sev_lines <- sev_raw |>
  filter(outcome_key %in% c("hospitalization", "pneumonia", "icu_admission")) |>
  mutate(
    age_fac = factor(age_group, levels = age_sev_lvls, labels = age_sev_lbls),
    out_lbl = factor(recode(outcome_key, "hospitalization" = "Hospitalized",
                            "pneumonia" = "Pneumonia", "icu_admission" = "ICU"),
                     levels = c("Hospitalized", "Pneumonia", "ICU")),
    u_val   = sqrt(pmax(rate_pct, 0)),
    u_lo    = sqrt(pmax(ci_lo_pct, 0)),
    u_hi    = sqrt(pmax(ci_hi_pct, 0))
  )

pd_4e <- position_dodge(width = 0.28)

p4e <- ggplot() +
  annotate("rect", xmin = 0.5, xmax = 1.5, ymin = 0, ymax = u_max_4e, fill = nc_pal[["tint_red"]], alpha = 0.65) +
  geom_col(data = sev_cases, aes(x = age_fac, y = u_bar, fill = "Case share"), width = 0.56, alpha = 0.42) +
  geom_errorbar(data = sev_lines, aes(x = age_fac, ymin = u_lo, ymax = u_hi, colour = out_lbl, group = out_lbl),
                position = pd_4e, width = 0.14, linewidth = 0.36) +
  geom_line(data = sev_lines, aes(x = age_fac, y = u_val, colour = out_lbl, group = out_lbl),
            position = pd_4e, linewidth = 0.80, linetype = "solid") +
  geom_point(data = sev_lines, aes(x = age_fac, y = u_val, colour = out_lbl, shape = out_lbl, group = out_lbl),
             position = pd_4e, size = 1.55, fill = "white", stroke = 0.50) +
  scale_fill_manual(name = NULL, values = c("Case share" = "#B6C0C9")) +
  scale_colour_manual(name = NULL, values = c("Hospitalized" = "#9E2A2B", "Pneumonia" = "#218380", "ICU" = "#4650A8")) +
  scale_shape_manual(name = NULL, values = c("Hospitalized" = 16, "Pneumonia" = 15, "ICU" = 17)) +
  scale_y_continuous(
    breaks = y_brk_4e,
    labels = as.character(y_vals_4e),
    limits = range(y_brk_4e),
    expand = c(0, 0),
    name   = "Clinical risk (%, square-root)",
    sec.axis = sec_axis(~ (. / u_max_4e) * 60.0, name = "Case share (%)", breaks = seq(0, 60, 20))
  ) +
  coord_cartesian(clip = "off") +
  labs(x = "Confirmed patient age") +
  nc_theme() +
  nc_bot_leg(key_w = 1.5, sp_x = 1.1, box = "vertical") +
  theme(axis.text.x = element_text(lineheight = 0.90),
        legend.spacing.y = grid::unit(0.15, "mm")) +
  guides(
    colour = guide_legend(order = 1, nrow = 1),
    shape  = guide_legend(order = 1, nrow = 1),
    fill   = guide_legend(order = 2, nrow = 1, override.aes = list(alpha = 0.55))
  )

# --- Panel 4f: Zero-Refit 2024 -> 2025 Collapse Parity (Dual Y-Axis: Drop % vs 2024 Cases) ---
age_4f_lvls <- c("0-2m", "3-11m", "1-4y", "5-9y", "10-17y", "18-39y", "40-64y", ">=65y")
age_4f_lbls <- c("0\u20132\nmo", "3\u201311\nmo", "1\u20134\ny", "5\u20139\ny",
                 "10\u201317\ny", "18\u201339\ny", "40\u201364\ny", "\u226565\ny")

col_25 <- mrbp_age |>
  filter(regime_id %in% equiv_regs) |>
  mutate(
    age_fac = factor(age_label, levels = age_4f_lvls, labels = age_4f_lbls),
    x_idx   = as.numeric(age_fac),
    reg_lbl = factor(recode(regime_id,
                            "M2_ModerateMRBP_SchoolPCRShift" = "Moderate MRBP",
                            "M3_StrongMRBP_SchoolPCRShift"   = "Strong MRBP",
                            "M1_SingleStrain_SchoolPCRShift" = "Single strain"),
                     levels = c("Moderate MRBP", "Strong MRBP", "Single strain")),
    x_off   = x_idx + c(-0.06, 0.06, 0.18)[as.integer(reg_lbl)]
  )

obs_25 <- col_25 |>
  filter(regime_id == best_reg) |>
  distinct(age_fac, x_idx, obs_cases_2024, obs_collapse_2025_vs_2024_pct) |>
  mutate(
    x_off    = x_idx - 0.18,
    cases_k  = obs_cases_2024 / 1000.0,
    y_bar_hi = -100.0 + (cases_k / 300.0) * 100.0
  )

lvls_4f_mod <- c("Moderate MRBP", "Strong MRBP", "Single strain")
cols_4f_mod <- setNames(c("#1D4E3E", "#8C5A1B", "#5A67B8"), lvls_4f_mod)
y_brk_4f    <- seq(-100, 0, 25)

p4f <- ggplot() +
  geom_hline(yintercept = 0, linetype = "solid", colour = nc_pal[["rule"]], linewidth = 0.36) +
  geom_rect(
    data = obs_25,
    aes(xmin = x_idx - 0.28, xmax = x_idx + 0.28, ymin = -100.0, ymax = y_bar_hi, fill = "2024 cases"),
    alpha = 0.30
  ) +
  geom_line(data = col_25, aes(x = x_off, y = sym_collapse_2025_vs_2024_pct, group = reg_lbl),
            colour = "white", linewidth = 1.30, alpha = 0.85, show.legend = FALSE) +
  geom_line(data = col_25, aes(x = x_off, y = sym_collapse_2025_vs_2024_pct, colour = reg_lbl, group = reg_lbl),
            linewidth = 0.74, linetype = "solid") +
  geom_point(data = col_25, aes(x = x_off, y = sym_collapse_2025_vs_2024_pct, colour = reg_lbl, shape = reg_lbl),
             size = 1.45, fill = "white", stroke = 0.48) +
  geom_point(data = obs_25, aes(x = x_off, y = obs_collapse_2025_vs_2024_pct, fill = "Observed"),
             shape = 21, colour = "#37474F", size = 1.70, stroke = 0.62) +
  scale_fill_manual(name = NULL, breaks = c("Observed", "2024 cases"),
                    values = c("Observed" = "white", "2024 cases" = "#84929E")) +
  scale_colour_manual(name = NULL, breaks = lvls_4f_mod, values = cols_4f_mod) +
  scale_shape_manual(name = NULL, breaks = lvls_4f_mod, values = setNames(c(16, 17, 15), lvls_4f_mod)) +
  scale_x_continuous(breaks = 1:8, labels = age_4f_lbls, limits = c(0.45, 8.55), expand = c(0, 0)) +
  scale_y_continuous(
    breaks = y_brk_4f,
    labels = c("\u2212100", "\u221275", "\u221250", "\u221225", "0"),
    limits = range(y_brk_4f),
    expand = c(0, 0),
    name   = "2025 vs 2024 change (%)",
    sec.axis = sec_axis(~ (. + 100.0) * 3.0, name = "2024 cases (thousands)", breaks = seq(0, 300, 100))
  ) +
  labs(x = "Age group") +
  nc_theme() +
  nc_bot_leg(key_w = 1.4, sp_x = 1.0, box = "vertical") +
  theme(axis.text.x = element_text(size = 5.4, lineheight = 0.88),
        legend.spacing.y = grid::unit(0.15, "mm"),
        legend.justification = c(1, 0.5)) +
  guides(
    fill = guide_legend(
      order = 1, nrow = 1,
      override.aes = list(shape = c(21, 22), colour = c("#37474F", NA),
                          fill = c("white", "#84929E"), alpha = c(1, 0.48),
                          size = c(1.7, 2.5), stroke = c(0.62, 0))
    ),
    colour = guide_legend(order = 2, nrow = 1, override.aes = list(fill = "white")),
    shape  = guide_legend(order = 2, nrow = 1)
  )

# --- Assemble Asymmetric 24-Column Wide Mosaic & Export -----------------------
fig4_full <- nc_mosaic(
  panels = list(a = p4a, b = p4b, c = p4c, d = p4d, e = p4e, f = p4f),
  design = c(
    area(1, 1, 1, 10), area(1, 11, 1, 18), area(1, 19, 1, 24),
    area(2, 1, 2, 8),  area(2, 9,  2, 17), area(2, 18, 2, 24)
  ),
  free_types = c("label", "label", "label", "label", "label", "label"),
  heights    = c(1.02, 0.98)
)

nc_save_figure(fig4_full, "Fig4_MRBP_Age_Surge_Collapse_2021_2025", width_mm = 236, height_mm = 150)
