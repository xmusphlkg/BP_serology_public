#!/usr/bin/env Rscript
# ==============================================================================
# Nature Communications Main Figures 4–5 (Publication-Grade Refactored Suite)
# Built on `src/figures_r/nc_figure_design_system.R`
# ==============================================================================

root <- normalizePath(getwd())
source(file.path(root, "src/figures_r/nc_figure_design_system.R"))

out_dir <- file.path(root, "figures/nc_plan_a")
nc_dir  <- file.path(root, "results/nc_upgrades")
tab_dir <- file.path(root, "results/nc_tables")

qa_log <- list()

# ==============================================================================
# FIGURE 4: China 2010–2025 Age Shift, ptxP3-MRBP x PCR Factorial & 2025 Collapse
# Crisp 2x2 layout (180 x 156 mm) in logical scientific order:
#   a: Observed age-composition shift in statutory pertussis cases (2010–2025)
#   b: Five-regime factorial model selection (Delta-AIC & predicted 5–9 y share)
#   c: Two-factor attribution of the 2021 -> 2024 notification surge by age
#   d: Out-of-sample validation of the 2024 -> 2025 age-specific collapse
# ==============================================================================

mrbp_sum <- read_csv(file.path(nc_dir, "u02_mrbp_surge_sensitivity.csv"), show_col_types = FALSE)
mrbp_age <- read_csv(file.path(nc_dir, "u02_age_surge_decomposition_2021_2025.csv"), show_col_types = FALSE)
g19_nat  <- read_csv(file.path(root, "data/surveillance/unified/china_pertussis_age_year_2004_2025_19groups.csv"), show_col_types = FALSE)

# --- Panel 4a: 2010-2025 Statutory Case Age Composition Shift ---
age4_nat <- g19_nat |>
  filter(year >= 2010, age_group != "unknown") |>
  mutate(
    band4 = factor(
      case_when(
        age_group %in% c("0-1", "2-4") ~ "0\u20134 y",
        age_group == "5-9" ~ "5\u20139 y",
        age_group %in% c("10-14", "15-19") ~ "10\u201319 y",
        TRUE ~ "\u226520 y"
      ),
      levels = c("0\u20134 y", "5\u20139 y", "10\u201319 y", "\u226520 y")
    )
  ) |>
  group_by(year, band4) |>
  summarise(cases = sum(cases), .groups = "drop") |>
  group_by(year) |>
  mutate(share_pct = cases / sum(cases) * 100) |>
  ungroup()

sh_59_2024 <- age4_nat |> filter(year == 2024, band4 == "5\u20139 y") |> pull(share_pct)

p4a <- ggplot(age4_nat, aes(x = year, y = share_pct, fill = band4)) +
  geom_area(alpha = 0.90, colour = "white", linewidth = 0.22) +
  annotate("text", x = 2014.4, y = 52, label = "0\u20134 y dominated\n(>85% pre-2020)",
           size = 5.9 / ggplot2::.pt, colour = nc_pal[["navy"]], fontface = "bold", lineheight = 0.90) +
  annotate("text", x = 2022.7, y = 41, label = sprintf("5\u20139 y\n%.1f%%", sh_59_2024[1]),
           size = 5.9 / ggplot2::.pt, colour = "white", fontface = "bold", lineheight = 0.90) +
  scale_fill_manual(name = NULL, values = c(nc_pal[["sky"]], nc_pal[["orange"]], nc_pal[["amber"]], nc_pal[["navy"]])) +
  scale_x_continuous(breaks = seq(2010, 2025, 3), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 100.1), breaks = seq(0, 100, 20), expand = c(0, 0)) +
  labs(x = "Calendar year", y = "Share of notified cases (%)") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 6.2)
  ) +
  guides(fill = guide_legend(nrow = 1))

# --- Panel 4b: Pure Two-Facet Factorial Model Selection (Simultaneous 3-Stream Joint AIC) ---
min_aic4 <- min(mrbp_sum$aic_total_3stream)
obs_59_share <- unique(mrbp_sum$obs_5_9y_share_2024_pct)[1]
short_map_4b <- c(
  "M4_StrongMRBP_NoAgePCRShift"    = "Strong MRBP, flat PCR",
  "M0_SingleStrain_NoAgePCRShift"  = "Single-strain, flat PCR",
  "M1_SingleStrain_SchoolPCRShift" = "Single-strain + PCR",
  "M2_ModerateMRBP_SchoolPCRShift" = "Mod. MRBP + PCR",
  "M3_StrongMRBP_SchoolPCRShift"   = "Strong MRBP + PCR"
)
f4b_df <- mrbp_sum |>
  mutate(
    delta_aic = aic_total_3stream - min_aic4,
    short_raw = unname(short_map_4b[regime_id])
  ) |>
  arrange(desc(delta_aic)) |>
  mutate(
    short_nm = factor(short_raw, levels = short_raw),
    grp = factor(
      ifelse(allow_school_pcr_shift, "With school PCR shift", "Age-invariant PCR (rejected)"),
      levels = c("With school PCR shift", "Age-invariant PCR (rejected)")
    ),
    y = row_number(),
    is_best = delta_aic < 0.05
  )

max_daic_4b <- max(f4b_df$delta_aic, na.rm = TRUE)
f4b_metric_lvls <- c("3-stream penalty (\u0394AIC)", "2024 5\u20139 y share (%)")

f4b_long <- bind_rows(
  f4b_df |> transmute(
    short_nm, y, grp, is_best,
    metric = f4b_metric_lvls[1],
    val = delta_aic,
    lbl = ifelse(delta_aic < 0.05, "0.0", sprintf("+%.1f", delta_aic)),
    x_txt = delta_aic + max_daic_4b * 0.042,
    y_nudge = 0.0,
    hj = 0.0,
    ref_line = NA_real_
  ),
  f4b_df |> transmute(
    short_nm, y, grp, is_best,
    metric = f4b_metric_lvls[2],
    val = pred_5_9y_share_2024_pct,
    lbl = sprintf("%.1f%%", pred_5_9y_share_2024_pct),
    x_txt = ifelse(pred_5_9y_share_2024_pct > 40, pred_5_9y_share_2024_pct - 2.0, pred_5_9y_share_2024_pct + 3.0),
    y_nudge = ifelse(pred_5_9y_share_2024_pct > 40, 0.30, 0.0),
    hj = ifelse(pred_5_9y_share_2024_pct > 40, 1.0, 0.0),
    ref_line = obs_59_share
  )
) |>
  mutate(metric = factor(metric, levels = f4b_metric_lvls))

f4b_lims <- tibble(
  metric = factor(f4b_metric_lvls, levels = f4b_metric_lvls),
  x_max = c(max_daic_4b * 1.35, 70)
)

f4b_obs_ann <- tibble(
  metric = factor(f4b_metric_lvls[2], levels = f4b_metric_lvls),
  x = obs_59_share + 1.2, y = 1.25, lbl = sprintf("Obs.\n%.1f%%", obs_59_share)
)

p4b <- ggplot(f4b_long, aes(y = y, colour = grp)) +
  geom_blank(data = f4b_lims, aes(x = x_max, y = 5), inherit.aes = FALSE) +
  geom_hline(yintercept = sum(!f4b_df$allow_school_pcr_shift) + 0.5, linetype = "dashed", colour = nc_pal[["rule"]], linewidth = 0.35) +
  geom_vline(aes(xintercept = ref_line), linetype = "dashed", colour = nc_pal[["ink"]], linewidth = 0.38, na.rm = TRUE) +
  geom_segment(aes(x = 0, xend = val, yend = y), linewidth = 0.95) +
  geom_point(aes(x = val), size = 2.15) +
  geom_text(aes(x = x_txt, y = y + y_nudge, label = lbl, hjust = hj), family = nc_font,
            fontface = ifelse(f4b_long$is_best, "bold", "plain"),
            colour = nc_pal[["ink"]], size = 5.5 / ggplot2::.pt) +
  geom_text(data = f4b_obs_ann, aes(x = x, y = y, label = lbl), inherit.aes = FALSE,
            hjust = 0, family = nc_font, fontface = "italic", colour = nc_pal[["slate"]],
            size = 5.3 / ggplot2::.pt, lineheight = 0.88) +
  facet_wrap(~ metric, scales = "free_x") +
  scale_colour_manual(name = NULL, values = c(nc_pal[["teal"]], nc_pal[["orange"]])) +
  scale_x_continuous(expand = expansion(mult = c(0.02, 0.04))) +
  scale_y_continuous(limits = c(0.5, 5.65), breaks = 1:5, labels = levels(f4b_df$short_nm), expand = c(0, 0)) +
  labs(x = NULL, y = NULL) +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 6.0),
    axis.text.y = element_text(size = 6.3),
    panel.spacing = grid::unit(3.5, "mm")
  ) +
  guides(colour = guide_legend(nrow = 1))

# --- Panel 4c: Two-Factor Attribution of 2021 -> 2024 Notification Surge ---
agg_band_fn <- function(df) {
  b6 <- df |>
    mutate(
      band = case_when(
        age_key == "infant_0_2m" ~ "0\u20132 m",
        age_key == "infant_3_11m" ~ "3\u201311 m",
        age_key == "child_1_4y" ~ "1\u20134 y",
        age_key == "child_5_9y" ~ "5\u20139 y",
        age_key == "adolescent_10_17y" ~ "10\u201317 y",
        TRUE ~ "\u226518 y"
      )
    ) |>
    group_by(regime_id, band) |>
    summarise(
      obs21 = sum(obs_cases_2021), obs24 = sum(obs_cases_2024),
      pred21 = sum(pred_cases_2021), pred24 = sum(pred_cases_2024),
      sym21 = sum(sym_true_2021), sym24 = sum(sym_true_2024),
      .groups = "drop"
    )
  tot <- df |>
    group_by(regime_id) |>
    summarise(
      band = "All ages",
      obs21 = sum(obs_cases_2021), obs24 = sum(obs_cases_2024),
      pred21 = sum(pred_cases_2021), pred24 = sum(pred_cases_2024),
      sym21 = sum(sym_true_2021), sym24 = sum(sym_true_2024),
      .groups = "drop"
    )
  bind_rows(b6, tot) |>
    mutate(
      F_obs = obs24 / pmax(obs21, 1e-3),
      F_mod = pred24 / pmax(pred21, 1e-3),
      F_epi = sym24 / pmax(sym21, 1e-3),
      F_det = F_mod / pmax(F_epi, 1e-3),
      log_epi = log(pmax(F_epi, 1.0)),
      log_det = pmax(0.0, log(pmax(F_det, 1.0))),
      log_tot = log_epi + log_det,
      sh_epi = log_epi / pmax(log_tot, 1e-6) * 100
    )
}

dec_all <- agg_band_fn(mrbp_age |> filter(regime_id %in% c("M1_SingleStrain_SchoolPCRShift", "M2_ModerateMRBP_SchoolPCRShift", "M3_StrongMRBP_SchoolPCRShift")))
band_lvls <- rev(c("0\u20132 m", "3\u201311 m", "1\u20134 y", "5\u20139 y", "10\u201317 y", "\u226518 y", "All ages"))

best_reg_id <- mrbp_sum$regime_id[which.min(mrbp_sum$aic_total_3stream)]
dec_m2 <- dec_all |> filter(regime_id == best_reg_id) |>
  mutate(band = factor(band, levels = band_lvls))
x_max_4c <- max(6.4, ceiling(max(dec_m2$log_tot, na.rm = TRUE) * 1.06 * 10) / 10)
dec_rng <- dec_all |>
  group_by(band) |>
  summarise(epi_lo = min(log_epi), epi_hi = max(log_epi), .groups = "drop") |>
  mutate(band = factor(band, levels = band_lvls))

comp_lvls <- c("Epidemiological rebound", "PCR & diagnostic expansion")
bars_4c <- bind_rows(
  dec_m2 |> transmute(
    band, comp = comp_lvls[1], val = log_epi,
    lbl = sprintf("%.0f%%", sh_epi),
    x_mid = log_epi / 2
  ),
  dec_m2 |> transmute(
    band, comp = comp_lvls[2], val = log_det,
    lbl = sprintf("%.0f%%", 100 - sh_epi),
    x_mid = log_epi + log_det / 2
  )
) |> mutate(comp = factor(comp, levels = comp_lvls))

p4c <- ggplot() +
  geom_hline(yintercept = 1.5, linetype = "dashed", colour = nc_pal[["rule"]], linewidth = 0.42) +
  geom_col(data = bars_4c, aes(x = val, y = band, fill = comp),
           position = position_stack(reverse = TRUE), width = 0.60, alpha = 0.92) +
  geom_text(data = bars_4c, aes(x = x_mid, y = band, label = lbl),
            colour = "white", fontface = "bold", family = nc_font, size = 5.8 / ggplot2::.pt) +
  geom_errorbar(data = dec_rng, aes(xmin = epi_lo, xmax = epi_hi, y = band),
                orientation = "y", width = 0.24, colour = "#141D24", linewidth = 0.50) +
  geom_point(data = dec_m2, aes(x = log_epi, y = band),
             shape = 23, colour = "#141D24", fill = "#F4C542", size = 1.85, stroke = 0.60) +
  scale_fill_manual(name = NULL, values = setNames(c(nc_pal[["blue"]], nc_pal[["orange"]]), comp_lvls)) +
  scale_x_continuous(
    limits = c(0, x_max_4c),
    breaks = c(0, log(5), log(20), log(50), log(150), log(400)),
    labels = c("1\u00d7", "5\u00d7", "20\u00d7", "50\u00d7", "150\u00d7", "400\u00d7"),
    expand = c(0, 0)
  ) +
  labs(x = "2021 to 2024 notification surge (fold multiplier, log scale)", y = "Age group") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 6.1)
  ) +
  guides(fill = guide_legend(nrow = 1))

# --- Panel 4d: Out-of-Sample 2024 -> 2025 Age-Specific Collapse Validation ---
col_25 <- mrbp_age |>
  filter(regime_id %in% c("M1_SingleStrain_SchoolPCRShift", "M2_ModerateMRBP_SchoolPCRShift", "M3_StrongMRBP_SchoolPCRShift")) |>
  mutate(
    age_fac = factor(age_label, levels = c("0-2m", "3-11m", "1-4y", "5-9y", "10-17y", "18-39y", "40-64y", ">=65y"),
                     labels = c("0\u20132 m", "3\u201311 m", "1\u20134 y", "5\u20139 y", "10\u201317 y", "18\u201339 y", "40\u201364 y", "\u226565 y")),
    reg_lbl = factor(
      recode(
        regime_id,
        "M2_ModerateMRBP_SchoolPCRShift" = "Mod. MRBP",
        "M3_StrongMRBP_SchoolPCRShift"   = "Strong MRBP",
        "M1_SingleStrain_SchoolPCRShift" = "Single-strain"
      ),
      levels = c("Mod. MRBP", "Strong MRBP", "Single-strain")
    )
  )
obs_25 <- col_25 |> filter(regime_id == "M2_ModerateMRBP_SchoolPCRShift") |> distinct(age_fac, obs_collapse_2025_vs_2024_pct)

p4d <- ggplot() +
  geom_hline(yintercept = 0, linetype = "dotted", colour = nc_pal[["muted"]]) +
  geom_col(data = obs_25, aes(x = age_fac, y = obs_collapse_2025_vs_2024_pct, fill = "Observed statutory drop"),
           width = 0.56, alpha = 0.34) +
  geom_line(data = col_25, aes(x = age_fac, y = sym_collapse_2025_vs_2024_pct, colour = reg_lbl, group = reg_lbl), linewidth = 0.78) +
  geom_point(data = col_25, aes(x = age_fac, y = sym_collapse_2025_vs_2024_pct, colour = reg_lbl, shape = reg_lbl), size = 1.8) +
  scale_fill_manual(name = NULL, values = c("Observed statutory drop" = nc_pal[["slate"]])) +
  scale_colour_manual(name = NULL, values = c(nc_pal[["teal"]], nc_pal[["orange"]], nc_pal[["blue"]])) +
  scale_shape_manual(name = NULL, values = c(16, 17, 15)) +
  scale_y_continuous(limits = c(-100, 4), breaks = seq(-100, 0, 20),
                     labels = c("\u2212100", "\u221280", "\u221260", "\u221240", "\u221220", "0")) +
  labs(x = "Age group", y = "2025 vs 2024 change (%)") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.box = "vertical",
    legend.spacing.y = grid::unit(0.15, "mm"),
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 6.0),
    axis.text.x = element_text(angle = 24, hjust = 1, size = 6.2)
  ) +
  guides(colour = guide_legend(order = 1, nrow = 1), shape = guide_legend(order = 1, nrow = 1),
         fill = guide_legend(order = 2, nrow = 1))

fig4_full <- (nc_tag_panel(p4a, "a") | nc_tag_panel(p4b, "b")) /
             (nc_tag_panel(p4c, "c") | nc_tag_panel(p4d, "d")) +
  plot_layout(heights = c(0.98, 1.02), widths = c(0.96, 1.04))

qa_log[[1]] <- nc_save_figure(fig4_full, "Fig4_MRBP_Age_Surge_Collapse_2021_2025", out_dir, width_mm = 180, height_mm = 156)


# ==============================================================================
# FIGURE 5: 2025 Schedule Switch Paradox & Next-Generation Surveillance Design
# Crisp 2x2 layout (180 x 162 mm) — NO embedded spreadsheet, NO dual-unit y-axis!
#   a: Two-facet 6y-DTaP paradox (true 5–9 y infection down vs raw seropositivity up)
#   b: 2025–2032 epidemiological impact duality (clinical protection vs transmission)
#   c: Blinded annual 5–9 y incidence tracking under the 2025 schedule (N = 1,000)
#   d: Accuracy vs confounding trade-off plane (N = 1,000 -> 5,000 arrows across D1–D5)
# ==============================================================================

u03_fwd <- read_csv(file.path(nc_dir, "u03_forward_2025_2032_trajectories.csv"), show_col_types = FALSE)
u03_yr  <- read_csv(file.path(nc_dir, "u03_osse_yearly_estimates_N1000.csv"), show_col_types = FALSE)
u03_acc <- read_csv(file.path(nc_dir, "u03_osse_incidence_accuracy.csv"), show_col_types = FALSE)
u03_pwr <- read_csv(file.path(nc_dir, "u03_osse_policy_power_table.csv"), show_col_types = FALSE)
u03_sum <- fromJSON(file.path(nc_dir, "u03_summary.json"))

# --- Panel 5a: Two-Facet 2025 Vaccine-Seropositivity Confounding Paradox ---
f5_59 <- u03_fwd |>
  filter(age_key == "child_5_9y", year >= 2025) |>
  mutate(
    arm_lbl = factor(
      ifelse(grepl("S0", schedule_arm), "Pre-2025 schedule", "2025 booster schedule"),
      levels = c("Pre-2025 schedule", "2025 booster schedule")
    )
  )

f5a_panel_lvls <- c("True 5\u20139 y infection (/1,000/yr)", "Raw \u2265100 IU/mL seropositivity (%)")
f5a_long <- bind_rows(
  f5_59 |> transmute(year, arm_lbl, panel = f5a_panel_lvls[1], val = true_inf_rate_100k / 1000),
  f5_59 |> transmute(year, arm_lbl, panel = f5a_panel_lvls[2], val = p100_raw_with_vax_pct)
) |>
  mutate(panel = factor(panel, levels = f5a_panel_lvls))

px5 <- u03_sum$vaccine_serology_confounding_paradox_5_9y_2027_2032_mean
inf_drop_pct <- (px5$true_inf_rate_100k_S1 - px5$true_inf_rate_100k_S0) / px5$true_inf_rate_100k_S0 * 100
raw_rise_pct <- (px5$raw_p100_with_vax_S1_pct - px5$raw_p100_with_vax_S0_pct) / px5$raw_p100_with_vax_S0_pct * 100

f5a_bg <- f5a_long |>
  group_by(panel) |>
  summarise(ymax = max(val, na.rm = TRUE) * 1.20, .groups = "drop") |>
  arrange(panel)

f5a_ann <- tibble(
  panel = factor(f5a_panel_lvls, levels = f5a_panel_lvls),
  x = c(2029.55, 2029.55),
  y = f5a_bg$ymax * 0.91,
  lbl = c(
    sprintf("2027\u20132032 mean: \u2212%.1f%%", abs(inf_drop_pct)),
    sprintf("2027\u20132032 mean: +%.1f%% (%.2f%% \u2192 %.2f%%)", raw_rise_pct, px5$raw_p100_with_vax_S0_pct, px5$raw_p100_with_vax_S1_pct)
  ),
  col = c(nc_pal[["teal"]], nc_pal[["orange"]])
)

p5a <- ggplot(f5a_long, aes(x = year, y = val, colour = arm_lbl)) +
  geom_rect(data = f5a_bg, aes(xmin = 2026.8, xmax = 2032.3, ymin = 0, ymax = ymax),
            inherit.aes = FALSE, fill = nc_pal[["tint_warm"]], alpha = 0.72) +
  geom_line(linewidth = 0.82) +
  geom_point(aes(shape = arm_lbl), size = 1.65, fill = "white", stroke = 0.55) +
  geom_text(data = f5a_ann, aes(x = x, y = y, label = lbl, colour = I(col)),
            inherit.aes = FALSE, family = nc_font, fontface = "bold", size = 5.6 / ggplot2::.pt) +
  facet_wrap(~ panel, ncol = 1, scales = "free_y") +
  scale_colour_manual(name = NULL, values = c(nc_pal[["slate"]], nc_pal[["orange"]])) +
  scale_shape_manual(name = NULL, values = c(16, 24)) +
  scale_x_continuous(breaks = 2025:2032) +
  scale_y_continuous(expand = expansion(mult = c(0.02, 0.08))) +
  labs(x = "Projection year", y = NULL) +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 6.2),
    panel.spacing = grid::unit(2.5, "mm")
  ) +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# --- Panel 5b: 2025–2032 Schedule-Switch Clinical vs Transmission Duality ---
imp_s1 <- u03_sum$china_2025_schedule_switch_epidemiological_impact_2025_2032
imp_df <- tibble(
  endpoint = factor(
    c(
      "All-age community infections",
      "5\u20139 y shedding infections",
      "0\u20132 m infant infections",
      "<1 y infant hospitalizations",
      "0\u20132 m infant hospitalizations",
      "5\u20139 y symptomatic pertussis"
    ),
    levels = c(
      "All-age community infections",
      "5\u20139 y shedding infections",
      "0\u20132 m infant infections",
      "<1 y infant hospitalizations",
      "0\u20132 m infant hospitalizations",
      "5\u20139 y symptomatic pertussis"
    )
  ),
  red_pct = c(
    imp_s1$all_ages_infection_reduction_pct,
    imp_s1$child_5_9y_infection_reduction_pct,
    imp_s1$infant_0_2m_infection_reduction_pct,
    imp_s1$infant_lt1y_hosp_reduction_pct,
    imp_s1$infant_0_2m_hosp_reduction_pct,
    imp_s1$child_5_9y_symptomatic_reduction_pct
  ),
  domain = c(
    "Transmission", "Transmission", "Transmission",
    "Clinical & infant severity", "Clinical & infant severity", "Clinical & infant severity"
  )
) |>
  mutate(lbl = sprintf("\u2212%.1f%%", red_pct))

x_max_5b <- max(22.8, ceiling(max(imp_df$red_pct, na.rm = TRUE) * 1.24))

p5b <- ggplot(imp_df, aes(x = red_pct, y = endpoint, fill = domain)) +
  geom_col(width = 0.56, alpha = 0.90) +
  geom_text(aes(x = red_pct + 0.5, label = lbl), hjust = 0, family = nc_font, fontface = "bold",
            size = 5.9 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  scale_fill_manual(name = NULL, values = c(
    "Clinical & infant severity" = nc_pal[["teal"]],
    "Transmission"               = nc_pal[["blue"]]
  )) +
  scale_x_continuous(limits = c(0, x_max_5b), breaks = seq(0, floor(x_max_5b / 5) * 5, 5), expand = c(0, 0)) +
  labs(x = "Cumulative 2025\u20132032 reduction (%)", y = NULL) +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 6.1),
    axis.text.y = element_text(size = 6.3)
  ) +
  guides(fill = guide_legend(nrow = 1))

# --- Panel 5c: Blinded Annual 5–9 y Incidence Tracking under 2025 Schedule (N = 1,000) ---
yr_59 <- u03_yr |>
  filter(schedule_arm == "S1", target_stratum == "child_5_9y",
         design %in% c("D1_single_cutoff_100_xsec", "D3_repeat_xsec_lagrangian_deconv", "D4_paired_12m_dual_marker")) |>
  mutate(
    des_lbl = factor(
      recode(
        design,
        "D1_single_cutoff_100_xsec" = "Single-cutoff x-sec",
        "D3_repeat_xsec_lagrangian_deconv" = "Volterra x-sec",
        "D4_paired_12m_dual_marker" = "Dual-marker paired"
      ),
      levels = c("Single-cutoff x-sec", "Volterra x-sec", "Dual-marker paired")
    )
  )
truth_5c  <- yr_59 |> filter(design == "D4_paired_12m_dual_marker")
y_raw_5c  <- max(yr_59$est_q975_100k / 1000, yr_59$true_inf_rate_100k / 1000, na.rm = TRUE)
y_step_5c <- ifelse(y_raw_5c > 24, 6, 5)
y_max_5c  <- ceiling((y_raw_5c * 1.05) / y_step_5c) * y_step_5c

p5c <- ggplot() +
  geom_ribbon(data = yr_59, aes(x = year, ymin = est_q025_100k / 1000, ymax = est_q975_100k / 1000, fill = des_lbl),
              alpha = 0.14, show.legend = FALSE) +
  geom_line(data = yr_59, aes(x = year, y = est_mean_100k / 1000, colour = des_lbl), linewidth = 0.85) +
  geom_line(data = truth_5c, aes(x = year, y = true_inf_rate_100k / 1000, linetype = "True incidence"),
            colour = "#141D24", linewidth = 0.90) +
  scale_colour_manual(name = NULL, values = c(nc_pal[["orange"]], nc_pal[["purple"]], nc_pal[["teal"]])) +
  scale_fill_manual(values = c(nc_pal[["orange"]], nc_pal[["purple"]], nc_pal[["teal"]])) +
  scale_linetype_manual(name = NULL, values = c("True incidence" = "dashed")) +
  scale_x_continuous(breaks = 2025:2032) +
  scale_y_continuous(limits = c(0, y_max_5c), breaks = seq(0, y_max_5c, by = y_step_5c), expand = c(0, 0),
                     name = expression("5\u20139 y incidence (/1,000 yr"^{-1}*")")) +
  labs(x = "Surveillance year") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.box = "vertical",
    legend.spacing.y = grid::unit(0.15, "mm"),
    legend.margin = margin(t = 0.5, b = 0),
    legend.key.width = grid::unit(5.5, "mm"),
    legend.text = element_text(size = 6.0)
  ) +
  guides(colour = guide_legend(order = 1, nrow = 1), linetype = guide_legend(order = 2, nrow = 1))

# --- Panel 5d: Accuracy vs Confounding Trajectory Plane (N = 1,000 -> 5,000) ---
des_ord <- c(
  "D1_single_cutoff_100_xsec",
  "D2_multicutoff_4bin_xsec",
  "D3_repeat_xsec_lagrangian_deconv",
  "D4_paired_12m_dual_marker",
  "D4b_paired_12m_equal_assay_cost",
  "D5_paired_6m_equal_annual_assays"
)
acc_5d <- u03_acc |>
  filter(schedule_arm == "S1", eval_window == "full_horizon_2025_2032",
         target_stratum == "child_5_9y", sample_size_N %in% c(1000, 5000)) |>
  select(design, sample_size_N, rel_rmse_pct)
pwr_5d <- u03_pwr |>
  filter(target_stratum == "policy_effect_5_9y_2027_2032", sample_size_N %in% c(1000, 5000)) |>
  select(design, sample_size_N, sign_reversal_rr_gt1_pct)
t5_5d <- acc_5d |>
  left_join(pwr_5d, by = c("design", "sample_size_N")) |>
  mutate(ord = match(design, des_ord))

t5_1k <- t5_5d |> filter(sample_size_N == 1000) |> arrange(ord)
t5_5k <- t5_5d |> filter(sample_size_N == 5000) |> arrange(ord)

plane_5d <- tibble(
  design_id = t5_1k$design,
  short_nm  = c(
    "Single-cutoff x-sec",
    "4-bin x-sec",
    "Volterra x-sec",
    "Paired 12m (N)",
    "Paired 12m (N/2)",
    "Paired 6m (N/3\u00d72)"
  ),
  rrmse_1k = t5_1k$rel_rmse_pct,
  rrmse_5k = t5_5k$rel_rmse_pct,
  rev_1k   = t5_1k$sign_reversal_rr_gt1_pct,
  rev_5k   = t5_5k$sign_reversal_rr_gt1_pct,
  col      = c(nc_pal[["orange"]], nc_pal[["amber"]], nc_pal[["purple"]], nc_pal[["teal"]], nc_pal[["blue"]], nc_pal[["green"]]),
  lx       = c(388, 152, 152,   6,  96,  96),
  ly       = c(87.5, 73.0, 24.0, 18.5, 35.8, 45.4),
  lhj      = c(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
)

leaders_5d <- tibble(
  x    = c(plane_5d$rrmse_5k[4], 93.5, 93.5),
  y    = c(21.5, 36.2, 44.8),
  xend = c(plane_5d$rrmse_5k[4], plane_5d$rrmse_1k[5] + 2.5, plane_5d$rrmse_1k[6] + 2.5),
  yend = c(plane_5d$rev_5k[4] - 2.3, plane_5d$rev_1k[5] - 0.5, plane_5d$rev_1k[6] + 0.5),
  col  = c(nc_pal[["teal"]], nc_pal[["blue"]], nc_pal[["green"]])
)

pts_5d <- bind_rows(
  plane_5d |> transmute(x = rrmse_1k, y = rev_1k, col, N_lbl = "N = 1,000/wave"),
  plane_5d |> transmute(x = rrmse_5k, y = rev_5k, col, N_lbl = "N = 5,000/wave")
) |> mutate(N_lbl = factor(N_lbl, levels = c("N = 1,000/wave", "N = 5,000/wave")))

p5d <- ggplot() +
  annotate("rect", xmin = 0, xmax = 60, ymin = 0, ymax = 36, fill = nc_pal[["tint_grn"]], alpha = 0.72) +
  annotate("text", x = 8, y = 6.0, hjust = 0, label = "Target zone",
           size = 5.4 / ggplot2::.pt, colour = nc_pal[["green"]], fontface = "italic") +
  geom_hline(yintercept = 50, linetype = "dashed", colour = nc_pal[["orange"]], linewidth = 0.38) +
  annotate("text", x = 392, y = 54.5, hjust = 1, label = "50% (worse than chance)",
           size = 5.3 / ggplot2::.pt, colour = nc_pal[["orange"]], fontface = "italic") +
  geom_segment(
    data = leaders_5d,
    aes(x = x, y = y, xend = xend, yend = yend, colour = I(col)),
    linewidth = 0.32, alpha = 0.70
  ) +
  geom_segment(
    data = plane_5d,
    aes(x = rrmse_1k, y = rev_1k, xend = rrmse_5k, yend = rev_5k, colour = I(col)),
    linewidth = 0.78, arrow = arrow(length = grid::unit(1.3, "mm"), type = "closed")
  ) +
  geom_point(
    data = pts_5d,
    aes(x = x, y = y, colour = I(col), shape = N_lbl),
    fill = "white", size = 2.15, stroke = 0.72
  ) +
  geom_text(
    data = plane_5d,
    aes(x = lx, y = ly, label = short_nm, colour = I(col), hjust = lhj),
    family = nc_font, fontface = "bold", size = 5.4 / ggplot2::.pt
  ) +
  scale_shape_manual(name = NULL, values = c("N = 1,000/wave" = 16, "N = 5,000/wave" = 21)) +
  scale_x_continuous(limits = c(0, 400), breaks = seq(0, 400, 100), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 110), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "5\u20139 y incidence rRMSE (%)", y = "Policy sign-reversal rate (%)") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 6.2)
  ) +
  guides(shape = guide_legend(nrow = 1))

fig5_full <- (nc_tag_panel(p5a, "a") | nc_tag_panel(p5b, "b")) /
             (nc_tag_panel(p5c, "c") | nc_tag_panel(p5d, "d")) +
  plot_layout(heights = c(1.04, 0.96), widths = c(0.98, 1.02))

qa_log[[2]] <- nc_save_figure(fig5_full, "Fig5_Schedule_Switch_ZeroOracle_OSSE", out_dir, width_mm = 180, height_mm = 164)

bind_rows(qa_log) |> write_tsv(file.path(root, "results/nc_tables/nc_figs_4to5_qa.tsv"))
cat("[NC-Figs 4-5] Completed rendering and physical-mm QA audit.\n")
