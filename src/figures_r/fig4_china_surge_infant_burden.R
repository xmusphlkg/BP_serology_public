#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 4: China's 2023–2024 School-Age Resurgence, Infant Clinical
#                Severity Inversion & 2025 Collapse (236 x 146 mm; 4 panels a–d)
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

# --- Panel 4a: 2010–2025 Statutory Case Age Shift + ptxP3-MT28 Sweep ---------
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
             shape = 21, fill = "#F4C542", size = 1.50, stroke = 0.48) +
  scale_fill_manual(name = "Age:", values = c("#7FA5C3", nc_sem[["age_5_9"]], "#D49A35", "#1B3B5A")) +
  scale_colour_manual(name = NULL, values = c("ptxP3 (L1_02.07)" = "#141D24")) +
  scale_x_continuous(breaks = x_brk_4a, limits = range(x_brk_4a), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_4a, limits = range(y_brk_4a), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Calendar year", y = "Case or lineage share (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, txt_sz = 6.1, title_sz = 6.1, sp_x = 0.7, box = "horizontal") +
  guides(
    fill   = guide_legend(order = 1, nrow = 1, byrow = TRUE, title.position = "left"),
    colour = guide_legend(order = 2, nrow = 1, override.aes = list(shape = 21, fill = "#F4C542", linewidth = 0.84))
  )

# --- Panel 4b: Two-Factor Log-Additive Surge Attribution (2021 -> 2024) ------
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

comp_lvls <- c("Genuine rebound", "PCR expansion")
bars_4b <- bind_rows(
  dec_best |> transmute(band, comp = comp_lvls[1], val = log_epi),
  dec_best |> transmute(band, comp = comp_lvls[2], val = log_det)
) |> mutate(comp = factor(comp, levels = comp_lvls))

x_brk_4b <- log(c(1, 5, 25, 125, 625))

p4b <- ggplot() +
  geom_hline(yintercept = 1.5, linetype = "solid", colour = nc_pal[["grid_soft"]], linewidth = 0.42) +
  geom_col(data = bars_4b, aes(x = val, y = band, fill = comp),
           position = position_stack(reverse = TRUE), width = 0.62, alpha = 0.90) +
  geom_errorbar(data = dec_rng, aes(xmin = epi_lo, xmax = epi_hi, y = band),
                orientation = "y", width = 0.24, colour = "#141D24", linewidth = 0.46) +
  geom_point(data = dec_best, aes(x = log_epi, y = band, shape = "Best model"),
             colour = "#141D24", fill = "#F4C542", size = 1.65, stroke = 0.50) +
  scale_fill_manual(name = "Driver:", values = setNames(c("#246B96", "#D96B27"), comp_lvls)) +
  scale_shape_manual(name = NULL, values = c("Best model" = 23)) +
  scale_x_continuous(
    breaks = x_brk_4b,
    labels = c("1", "5", "25", "125", "625"),
    limits = range(x_brk_4b), expand = c(0, 0)
  ) +
  labs(x = "2021\u21922024 notification surge ratio (log)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, txt_sz = 6.2, title_sz = 6.2, sp_x = 1.0, box = "horizontal") +
  guides(
    fill  = guide_legend(order = 1, nrow = 1, title.position = "left"),
    shape = guide_legend(order = 2, nrow = 1,
                         override.aes = list(fill = "#F4C542", colour = "#141D24", size = 1.8, stroke = 0.50))
  )

# --- Panel 4c: Enlarged Five-Center Clinical Severity Inversion --------------
sev_raw      <- nc_read("exp", "ch4_ext1_severity_spectrum_plotdata.csv")
age_sev_lvls <- c("0-2m", "3-6m", "7-11m", "1-2y", "3-5y", "6-10y", "11-17y")
age_sev_lbls <- c("0\u20132\nmonths", "3\u20136\nmonths", "7\u201311\nmonths",
                  "1\u20132\nyears", "3\u20135\nyears", "6\u201310\nyears", "11\u201317\nyears")

y_vals_4c <- c(0, 3, 12, 30, 60)
y_brk_4c  <- sqrt(y_vals_4c)
u_max_4c  <- max(y_brk_4c)

sev_cases <- sev_raw |>
  filter(outcome_key == "case_share") |>
  mutate(
    age_fac = factor(age_group, levels = age_sev_lvls, labels = age_sev_lbls),
    u_bar   = (rate_pct / 60.0) * u_max_4c
  )

sev_lines <- sev_raw |>
  filter(outcome_key %in% c("hospitalization", "pneumonia", "icu_admission")) |>
  mutate(
    age_fac = factor(age_group, levels = age_sev_lvls, labels = age_sev_lbls),
    out_lbl = factor(recode(outcome_key, "hospitalization" = "Hospitalized",
                            "pneumonia" = "Pneumonia", "icu_admission" = "Intensive care"),
                     levels = c("Hospitalized", "Pneumonia", "Intensive care")),
    u_val   = sqrt(pmax(rate_pct, 0)),
    u_lo    = sqrt(pmax(ci_lo_pct, 0)),
    u_hi    = sqrt(pmax(ci_hi_pct, 0))
  )

pd_4c <- position_dodge(width = 0.28)

p4c <- ggplot() +
  annotate("rect", xmin = 0.5, xmax = 1.5, ymin = 0, ymax = u_max_4c, fill = nc_pal[["tint_red"]], alpha = 0.68) +
  geom_col(data = sev_cases, aes(x = age_fac, y = u_bar, fill = "Case share"), width = 0.56, alpha = 0.42) +
  geom_errorbar(data = sev_lines, aes(x = age_fac, ymin = u_lo, ymax = u_hi, colour = out_lbl, group = out_lbl),
                position = pd_4c, width = 0.14, linewidth = 0.38) +
  geom_line(data = sev_lines, aes(x = age_fac, y = u_val, colour = out_lbl, group = out_lbl),
            position = pd_4c, linewidth = 0.86, linetype = "solid") +
  geom_point(data = sev_lines, aes(x = age_fac, y = u_val, colour = out_lbl, shape = out_lbl, group = out_lbl),
             position = pd_4c, size = 1.75, fill = "white", stroke = 0.52) +
  annotate("text", x = 3.80, y = sqrt(49),
           label = "0\u20132 months (unvaccinated):\n2.9% of cases, 53.3% hospitalized\n68.1% of intensive care admissions",
           family = nc_font, fontface = "bold", size = 5.9 / ggplot2::.pt,
           colour = "#9E2A2B", hjust = 0.5, lineheight = 1.02) +
  scale_fill_manual(name = NULL, values = c("Case share" = "#B6C0C9")) +
  scale_colour_manual(name = NULL, values = c("Hospitalized" = "#9E2A2B", "Pneumonia" = "#218380", "Intensive care" = "#4650A8")) +
  scale_shape_manual(name = NULL, values = c("Hospitalized" = 16, "Pneumonia" = 15, "Intensive care" = 17)) +
  scale_y_continuous(
    breaks = y_brk_4c,
    labels = as.character(y_vals_4c),
    limits = range(y_brk_4c),
    expand = c(0, 0),
    name   = "Clinical risk (%, square-root)",
    sec.axis = sec_axis(~ (. / u_max_4c) * 60.0, name = "Case share (%)", breaks = seq(0, 60, 20))
  ) +
  coord_cartesian(clip = "off") +
  labs(x = "Confirmed patient age (5 pediatric centers, N = 14,874)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, sp_x = 1.1, box = "horizontal") +
  theme(axis.text.x = element_text(lineheight = 0.90)) +
  guides(
    colour = guide_legend(order = 1, nrow = 1),
    shape  = guide_legend(order = 1, nrow = 1),
    fill   = guide_legend(order = 2, nrow = 1, override.aes = list(alpha = 0.55))
  )

# --- Panel 4d: Zero-Refit 2024 -> 2025 Collapse Parity -----------------------
age_4d_lvls <- c("0-2m", "3-11m", "1-4y", "5-9y", "10-17y", "18-39y", "40-64y", ">=65y")
age_4d_lbls <- c("0\u20132\nmonths", "3\u201311\nmonths", "1\u20134\nyears", "5\u20139\nyears",
                 "10\u201317\nyears", "18\u201339\nyears", "40\u201364\nyears", "\u226565\nyears")

col_25 <- mrbp_age |>
  filter(regime_id %in% equiv_regs) |>
  mutate(
    age_fac = factor(age_label, levels = age_4d_lvls, labels = age_4d_lbls),
    x_idx   = as.numeric(age_fac),
    reg_lbl = factor(recode(regime_id,
                            "M2_ModerateMRBP_SchoolPCRShift" = "Moderate ptxP3",
                            "M3_StrongMRBP_SchoolPCRShift"   = "Strong ptxP3",
                            "M1_SingleStrain_SchoolPCRShift" = "Single strain"),
                     levels = c("Moderate ptxP3", "Strong ptxP3", "Single strain")),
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

lvls_4d_mod <- c("Moderate ptxP3", "Strong ptxP3", "Single strain")
cols_4d_mod <- setNames(c("#1D4E3E", "#8C5A1B", "#5A67B8"), lvls_4d_mod)
y_brk_4d    <- seq(-100, 0, 25)

p4d <- ggplot() +
  geom_hline(yintercept = 0, linetype = "solid", colour = nc_pal[["rule"]], linewidth = 0.36) +
  geom_rect(
    data = obs_25,
    aes(xmin = x_idx - 0.28, xmax = x_idx + 0.28, ymin = -100.0, ymax = y_bar_hi, fill = "2024 cases"),
    alpha = 0.30
  ) +
  geom_line(data = col_25, aes(x = x_off, y = sym_collapse_2025_vs_2024_pct, group = reg_lbl),
            colour = "white", linewidth = 1.30, alpha = 0.85, show.legend = FALSE) +
  geom_line(data = col_25, aes(x = x_off, y = sym_collapse_2025_vs_2024_pct, colour = reg_lbl, group = reg_lbl),
            linewidth = 0.76, linetype = "solid") +
  geom_point(data = col_25, aes(x = x_off, y = sym_collapse_2025_vs_2024_pct, colour = reg_lbl, shape = reg_lbl),
             size = 1.50, fill = "white", stroke = 0.48) +
  geom_point(data = obs_25, aes(x = x_off, y = obs_collapse_2025_vs_2024_pct, fill = "Observed"),
             shape = 21, colour = "#37474F", size = 1.75, stroke = 0.62) +
  scale_fill_manual(name = NULL, breaks = c("Observed", "2024 cases"),
                    values = c("Observed" = "white", "2024 cases" = "#84929E")) +
  scale_colour_manual(name = NULL, breaks = lvls_4d_mod, values = cols_4d_mod) +
  scale_shape_manual(name = NULL, breaks = lvls_4d_mod, values = setNames(c(16, 17, 15), lvls_4d_mod)) +
  scale_x_continuous(breaks = 1:8, labels = age_4d_lbls, limits = c(0.45, 8.55), expand = c(0, 0)) +
  scale_y_continuous(
    breaks = y_brk_4d,
    labels = c("\u2212100", "\u221275", "\u221250", "\u221225", "0"),
    limits = range(y_brk_4d),
    expand = c(0, 0),
    name   = "2025 versus 2024 change (%)",
    sec.axis = sec_axis(~ (. + 100.0) * 3.0, name = "2024 cases (thousands)", breaks = seq(0, 300, 100))
  ) +
  labs(x = "Age group") +
  nc_theme() +
  nc_bot_leg(key_w = 1.4, txt_sz = 6.0, title_sz = 6.0, sp_x = 0.8, box = "horizontal") +
  theme(axis.text.x = element_text(size = 5.6, lineheight = 0.88)) +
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

# --- Assemble Asymmetric 24-Column Wide Mosaic & Export ----------------------
fig4_full <- nc_mosaic(
  panels = list(a = p4a, b = p4b, c = p4c, d = p4d),
  design = c(
    area(1, 1, 1, 12), area(1, 13, 1, 24),
    area(2, 1, 2, 13), area(2, 14, 2, 24)
  ),
  free_types = c("label", "label", "label", "label"),
  heights    = c(1.00, 1.00)
)

nc_save_figure(fig4_full, "Fig4_China_Surge_Infant_Burden", width_mm = 236, height_mm = 138)
