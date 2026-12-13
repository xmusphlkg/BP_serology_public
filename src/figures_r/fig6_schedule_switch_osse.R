#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 6 (File stem: Fig5_Schedule_Switch_ZeroOracle_OSSE):
#   2025 Schedule Switch Paradox, Dual-Metric Impact, Anti-PT IgA Calibration,
#   Blinded Annual Tracking, Two-Deck Log-N Scaling & 66-Regime Operating Matrix
#   (Wide 236 x 136 mm, zero D1–D5 jargon, bottom titled legends)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u03_fwd <- nc_read("nc", "u03_forward_2025_2032_trajectories.csv")
u03_yr  <- nc_read("nc", "u03_osse_yearly_estimates_N1000.csv")
u03_acc <- nc_read("nc", "u03_osse_incidence_accuracy.csv")
u03_pwr <- nc_read("nc", "u03_osse_policy_power_table.csv")
u03_iga <- nc_read("nc", "u03_iga_prior_sensitivity_sweep.csv")
u03_sum <- nc_read_json("nc", "u03_summary.json")
nl_iga  <- nc_read("nc", "fig_ext_gaasbeek_pt_iga_thresholds.csv")

# --- Panel 6a: Two-Deck 2025 Vaccine-Seropositivity Confounding Paradox -------
f6_59 <- u03_fwd |>
  filter(age_key == "child_5_9y", year >= 2025) |>
  mutate(arm_lbl = factor(ifelse(grepl("S0", schedule_arm), "Pre-2025", "2025 booster"),
                          levels = c("Pre-2025", "2025 booster", "Natural-only")))

f6a_lvls <- c("True inf. (/1,000/yr)", "Raw \u2265100 IU/mL (%)")
f6a_long <- bind_rows(
  f6_59 |> transmute(year, arm_lbl, panel = f6a_lvls[1], val = true_inf_rate_100k / 1000),
  f6_59 |> transmute(year, arm_lbl, panel = f6a_lvls[2], val = p100_raw_with_vax_pct),
  f6_59 |> filter(grepl("S1", schedule_arm)) |>
    transmute(year, arm_lbl = factor("Natural-only", levels = levels(arm_lbl)),
              panel = f6a_lvls[2], val = p100_natural_only_pct)
) |> mutate(panel = factor(panel, levels = f6a_lvls))

vax_wedge <- f6_59 |>
  filter(grepl("S1", schedule_arm)) |>
  transmute(year, panel = factor(f6a_lvls[2], levels = f6a_lvls),
            p_nat = p100_natural_only_pct, p_raw = p100_raw_with_vax_pct)

f6a_bg <- f6a_long |> group_by(panel) |> summarise(ymax = max(val) * 1.18, .groups = "drop") |> arrange(panel)

p6a <- ggplot(f6a_long, aes(x = year, y = val, colour = arm_lbl)) +
  geom_rect(data = f6a_bg, aes(xmin = 2026.8, xmax = 2032.3, ymin = 0, ymax = ymax),
            inherit.aes = FALSE, fill = nc_pal[["tint_warm"]], alpha = 0.62) +
  geom_ribbon(data = vax_wedge, aes(x = year, ymin = p_nat, ymax = p_raw),
              inherit.aes = FALSE, fill = nc_pal[["orange"]], alpha = 0.22) +
  geom_line(linewidth = 0.78, linetype = "solid") +
  geom_point(data = f6a_long |> filter(arm_lbl != "Natural-only"),
             aes(shape = arm_lbl), size = 1.35, fill = "white", stroke = 0.46) +
  facet_wrap(~ panel, ncol = 1, scales = "free_y") +
  scale_colour_manual(name = "Schedule:", values = c("Pre-2025" = nc_pal[["slate"]],
                                                     "2025 booster" = nc_pal[["orange"]],
                                                     "Natural-only" = nc_pal[["teal"]])) +
  scale_shape_manual(name = "Schedule:", values = c("Pre-2025" = 16, "2025 booster" = 24, "Natural-only" = NA)) +
  scale_x_continuous(breaks = seq(2025, 2032, 2)) +
  scale_y_continuous(expand = expansion(mult = c(0.02, 0.08))) +
  labs(x = "Projection year", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.2, txt_sz = 4.5, title_sz = 4.6, sp_x = 0.45) +
  theme(strip.text = element_text(size = 5.0, face = "bold", margin = margin(1.2, 2, 1.2, 2)),
        panel.spacing = grid::unit(1.4, "mm")) +
  guides(colour = guide_legend(nrow = 1, title.position = "left",
                               override.aes = list(shape = c(16, 24, NA), linetype = "solid")),
         shape = "none")

# --- Panel 6b: Dual-Metric Clinical vs Transmission Profile (Rel % + Averted Counts) ---
imp_s1 <- u03_sum$china_2025_schedule_switch_epidemiological_impact_2025_2032
imp_df <- tibble(
  endpoint = factor(
    c("All-age inf.", "5\u20139 y inf.", "0\u20132 m inf.", "<1 y hosp.", "0\u20132 m hosp.", "5\u20139 y symp."),
    levels = c("All-age inf.", "5\u20139 y inf.", "0\u20132 m inf.", "<1 y hosp.", "0\u20132 m hosp.", "5\u20139 y symp.")
  ),
  red_pct = c(
    imp_s1$all_ages_infection_reduction_pct,
    imp_s1$child_5_9y_infection_reduction_pct,
    imp_s1$infant_0_2m_infection_reduction_pct,
    imp_s1$infant_lt1y_hosp_reduction_pct,
    imp_s1$infant_0_2m_hosp_reduction_pct,
    imp_s1$child_5_9y_symptomatic_reduction_pct
  ),
  averted_lbl = c(
    sprintf("%.2fM", imp_s1$all_ages_cum_infections_S0_millions - imp_s1$all_ages_cum_infections_S1_millions),
    sprintf("%.2fM", imp_s1$child_5_9y_cum_infections_S0_millions - imp_s1$child_5_9y_cum_infections_S1_millions),
    "",
    sprintf("%.1fk", imp_s1$infant_lt1y_cum_hosp_averted / 1000),
    sprintf("%.1fk", imp_s1$infant_0_2m_cum_hosp_averted / 1000),
    ""
  ),
  domain = factor(c("Transmission", "Transmission", "Transmission", "Clinical", "Clinical", "Clinical"),
                  levels = c("Clinical", "Transmission"))
)

p6b <- ggplot(imp_df, aes(x = red_pct, y = endpoint, colour = domain)) +
  annotate("rect", xmin = 0, xmax = 26.5, ymin = 3.52, ymax = 6.50, fill = nc_pal[["tint_grn"]], alpha = 0.55) +
  geom_vline(xintercept = 0, colour = nc_pal[["slate"]], linewidth = 0.36, linetype = "solid") +
  geom_col(aes(fill = domain), width = 0.44, alpha = 0.24, show.legend = FALSE) +
  geom_segment(aes(x = 0, xend = red_pct, yend = endpoint), linewidth = 0.86) +
  geom_point(size = 2.05) +
  geom_text(data = imp_df |> filter(nzchar(averted_lbl)), aes(x = red_pct + 0.85, label = averted_lbl), hjust = 0,
            family = nc_font, fontface = "bold", size = 4.4 / ggplot2::.pt, show.legend = FALSE) +
  scale_colour_manual(name = "Domain:", values = c("Clinical" = nc_pal[["teal"]], "Transmission" = nc_pal[["blue"]])) +
  scale_fill_manual(values = c("Clinical" = nc_pal[["teal"]], "Transmission" = nc_pal[["blue"]])) +
  scale_x_continuous(limits = c(0, 23.5), breaks = c(0, 5, 10, 15, 20),
                     labels = c("0", "\u22125", "\u221210", "\u221215", "\u221220"), expand = c(0, 0)) +
  labs(x = "2025\u201332 reduction (%)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.5, title_sz = 4.6, sp_x = 0.45) +
  theme(axis.text.y = element_text(size = 5.2)) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 6c: Paired Dumbbell of Community vs Hospital Anti-PT IgA -----------
iga_lvls_6c <- c("Specificity", "Clinical", "Mild 6\u201311 m", "Mild 0\u20135 m")
iga_plot <- nl_iga |>
  mutate(
    grp_fac = factor(recode(cohort_group,
                            "Uninfected specificity"  = iga_lvls_6c[1],
                            "Clinical convalescent"   = iga_lvls_6c[2],
                            "Community 6–11 m (mild)" = iga_lvls_6c[3],
                            "Community 0–5 m (mild)"  = iga_lvls_6c[4]),
                     levels = iga_lvls_6c),
    cut_fac = factor(cutoff_label,
                     levels = c("Community ≥1.6 IU/mL", "Hospital ≥12 IU/mL"),
                     labels = c("\u22651.6 (comm.)", "\u226512 (hosp.)")),
    y_num   = as.numeric(grp_fac)
  )

iga_bridge <- iga_plot |>
  mutate(ck = ifelse(cutoff_iu_ml < 5, "comm", "hosp")) |>
  select(grp_fac, ck, metric_pct) |>
  pivot_wider(names_from = ck, values_from = metric_pct) |>
  mutate(y = as.numeric(grp_fac))

p6c <- ggplot() +
  annotate("rect", xmin = 0, xmax = 104, ymin = 2.52, ymax = 4.50, fill = nc_pal[["tint_grn"]], alpha = 0.55) +
  geom_errorbar(data = iga_plot,
                aes(xmin = ci95_lo_pct, xmax = ci95_hi_pct, y = y_num + ifelse(cutoff_iu_ml < 5, 0.14, -0.14), colour = cut_fac),
                orientation = "y", width = 0.10, linewidth = 0.36, alpha = 0.72) +
  geom_segment(data = iga_bridge, aes(x = hosp, xend = comm, y = y, yend = y), colour = "#9FB0BE", linewidth = 1.05) +
  geom_point(data = iga_plot, aes(x = metric_pct, y = y_num, colour = cut_fac, shape = cut_fac),
             size = 2.15, fill = "white", stroke = 0.62) +
  scale_colour_manual(name = "PT-IgA:", values = c("\u22651.6 (comm.)" = nc_pal[["teal"]], "\u226512 (hosp.)" = nc_pal[["orange"]])) +
  scale_shape_manual(name = "PT-IgA:", values = c("\u22651.6 (comm.)" = 16, "\u226512 (hosp.)" = 21)) +
  scale_x_continuous(limits = c(0, 104), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.45, 4.55), breaks = 1:4, labels = iga_lvls_6c, expand = c(0, 0)) +
  labs(x = "PT-IgA sensitivity / specificity (%)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.5, title_sz = 4.6, sp_x = 0.45) +
  theme(axis.text.y = element_text(size = 5.2)) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"),
         shape  = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 6d: Blinded Annual 5–9 y Incidence Tracking (Plain Names, Bottom Legend) ---
yr_59 <- u03_yr |>
  filter(schedule_arm == "S1", target_stratum == "child_5_9y",
         design %in% c("D1_single_cutoff_100_xsec", "D3_repeat_xsec_lagrangian_deconv", "D4_paired_12m_dual_marker")) |>
  mutate(des_lbl = factor(recode(design,
                                 "D1_single_cutoff_100_xsec"        = "Single-cutoff",
                                 "D3_repeat_xsec_lagrangian_deconv" = "Volterra",
                                 "D4_paired_12m_dual_marker"        = "12-m paired"),
                          levels = c("Single-cutoff", "Volterra", "12-m paired")))

truth_6d  <- yr_59 |> filter(design == "D4_paired_12m_dual_marker")
y_raw_6d  <- max(yr_59$est_q975_100k / 1000, yr_59$true_inf_rate_100k / 1000, na.rm = TRUE)
y_step_6d <- ifelse(y_raw_6d > 24, 6, 5)
y_max_6d  <- ceiling((y_raw_6d * 1.06) / y_step_6d) * y_step_6d

lvls_6d  <- c("Single-cutoff", "Volterra", "12-m paired", "Truth")
lines_6d <- bind_rows(
  yr_59    |> transmute(year, y = est_mean_100k / 1000,     s = as.character(des_lbl)),
  truth_6d |> transmute(year, y = true_inf_rate_100k / 1000, s = "Truth")
) |> mutate(s = factor(s, levels = lvls_6d))

p6d <- ggplot() +
  geom_ribbon(data = yr_59, aes(x = year, ymin = est_q025_100k / 1000, ymax = est_q975_100k / 1000, fill = des_lbl),
              alpha = 0.14, show.legend = FALSE) +
  geom_line(data = lines_6d, aes(x = year, y = y, colour = s, linewidth = s), linetype = "solid") +
  geom_point(data = truth_6d |> transmute(year, y = true_inf_rate_100k / 1000, s = factor("Truth", levels = lvls_6d)),
             aes(x = year, y = y, colour = s), shape = 16, size = 1.30) +
  scale_colour_manual(name = "Design:", breaks = lvls_6d,
                      values = setNames(c(nc_pal[["orange"]], nc_pal[["purple"]], nc_pal[["teal"]], "#141D24"), lvls_6d)) +
  scale_fill_manual(values = c(nc_pal[["orange"]], nc_pal[["purple"]], nc_pal[["teal"]])) +
  scale_linewidth_manual(values = setNames(c(0.82, 0.82, 0.86, 0.78), lvls_6d), guide = "none") +
  scale_x_continuous(breaks = seq(2025, 2032, 2)) +
  scale_y_continuous(limits = c(0, y_max_6d), breaks = seq(0, y_max_6d, by = y_step_6d), expand = c(0, 0),
                     name = expression("5\u20139 y inf. (/1,000 yr"^{-1}*")")) +
  labs(x = "Surveillance year") +
  nc_theme() +
  nc_bot_leg(key_w = 2.2, txt_sz = 4.4, title_sz = 4.5, sp_x = 0.5) +
  guides(colour = guide_legend(
    nrow = 2, byrow = TRUE, title.position = "left",
    override.aes = list(linetype = "solid", linewidth = c(0.82, 0.82, 0.86, 0.78),
                        shape = c(NA, NA, NA, 16), size = c(0, 0, 0, 1.25))
  ))

# --- Panel 6e: Upgraded Two-Deck Log-N Scaling (Error Floor vs False-Alarm Escalation) ---
des_meta_6e <- tibble(
  design  = c("D1_single_cutoff_100_xsec", "D2_multicutoff_4bin_xsec", "D3_repeat_xsec_lagrangian_deconv",
              "D4_paired_12m_dual_marker", "D4b_paired_12m_equal_assay_cost", "D5_paired_6m_equal_annual_assays"),
  des_lbl = c("Single-cutoff", "Four-bin", "Volterra", "12-m paired", "12-m equal-N", "6-m paired"),
  col     = c(nc_pal[["orange"]], nc_pal[["amber"]], nc_pal[["purple"]], nc_pal[["teal"]], nc_pal[["blue"]], nc_pal[["green"]]),
  shp     = c(17, 15, 18, 16, 21, 24)
)

scale_6e <- u03_acc |>
  filter(schedule_arm == "S1", eval_window == "full_horizon_2025_2032", target_stratum == "child_5_9y") |>
  select(design, sample_size_N, rel_rmse_pct) |>
  inner_join(
    u03_pwr |> filter(target_stratum == "policy_effect_5_9y_2027_2032") |>
      select(design, sample_size_N, false_alarm_significant_increase_pct),
    by = c("design", "sample_size_N")
  ) |>
  inner_join(des_meta_6e, by = "design") |>
  mutate(des_fac = factor(des_lbl, levels = des_meta_6e$des_lbl))

p6e_top <- ggplot(scale_6e, aes(x = sample_size_N, y = rel_rmse_pct, colour = des_fac, shape = des_fac)) +
  annotate("rect", xmin = 420, xmax = 6000, ymin = 115, ymax = 420, fill = nc_pal[["tint_red"]], alpha = 0.40) +
  annotate("rect", xmin = 420, xmax = 6000, ymin = 24,  ymax = 65,  fill = nc_pal[["tint_grn"]], alpha = 0.50) +
  geom_line(linewidth = 0.74, linetype = "solid") +
  geom_point(size = 1.65, fill = "white", stroke = 0.56) +
  scale_colour_manual(name = "Design:", values = setNames(des_meta_6e$col, des_meta_6e$des_lbl)) +
  scale_shape_manual(name = "Design:", values = setNames(des_meta_6e$shp, des_meta_6e$des_lbl)) +
  scale_x_log10(limits = c(420, 6000), breaks = c(500, 1000, 2000, 5000), labels = c("0.5k", "1k", "2k", "5k"), expand = c(0, 0)) +
  scale_y_log10(limits = c(24, 420), breaks = c(30, 100, 300), labels = c("30", "100", "300"), expand = c(0, 0)) +
  labs(x = NULL, y = "rRMSE (%, log)") +
  nc_theme() +
  theme(legend.position = "none", axis.text.x = element_blank(), axis.ticks.x = element_blank(),
        plot.margin = margin(2.2, 2.8, 0.5, 2.4, unit = "mm"))

p6e_bot <- ggplot(scale_6e, aes(x = sample_size_N, y = false_alarm_significant_increase_pct, colour = des_fac, shape = des_fac)) +
  geom_hline(yintercept = 5, linetype = "solid", colour = "#C8D1D9", linewidth = 0.36) +
  geom_line(linewidth = 0.74, linetype = "solid") +
  geom_point(size = 1.65, fill = "white", stroke = 0.56) +
  scale_colour_manual(name = "Design:", values = setNames(des_meta_6e$col, des_meta_6e$des_lbl)) +
  scale_shape_manual(name = "Design:", values = setNames(des_meta_6e$shp, des_meta_6e$des_lbl)) +
  scale_x_log10(limits = c(420, 6000), breaks = c(500, 1000, 2000, 5000), labels = c("0.5k", "1k", "2k", "5k"), expand = c(0, 0)) +
  scale_y_continuous(limits = c(-3, 82), breaks = c(0, 25, 50, 75), expand = c(0, 0)) +
  labs(x = "Annual sample size N (log)", y = "False alarm (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.9, txt_sz = 4.1, title_sz = 4.3, sp_x = 0.45) +
  theme(plot.margin = margin(0.5, 2.8, 1.6, 2.4, unit = "mm")) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"),
         shape  = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"))

p6e <- (p6e_top / p6e_bot) + plot_layout(heights = c(1.05, 0.95))

# --- Panel 6f: Two-Block Operating Boundary (IgA x Prior Matrix + EPI/Ttx Strip) ---
pal_fn_6f <- scales::gradient_n_pal(
  colours = c("#2A8277", "#6FB1A5", "#E9F0EC", "#E8B19D", "#C44E3A"),
  values  = scales::rescale(c(0, 12, 24, 50, 90))
)

iga_mat <- u03_iga |>
  filter(design == "D4_paired_12m_dual_marker", sample_size_N == 5000,
         sweep_block == "iga_separation_x_prior_misspec") |>
  mutate(
    x_fac    = factor(sprintf("%.0f%%", true_iga_bst0 * 100), levels = c("15%", "30%", "45%", "60%")),
    y_fac    = factor(recode(prior_misspec_regime,
                             "prior_overest_40pct"  = "+40% prior",
                             "well_calibrated"      = "Calibrated",
                             "prior_underest_40pct" = "\u221240% prior"),
                      levels = c("+40% prior", "Calibrated", "\u221240% prior")),
    abs_bias = pmin(abs(s1_5_9y_rel_bias_pct), 90.0),
    is_safe  = abs(s1_5_9y_rel_bias_pct) <= 20.0,
    cell_lbl = nc_signed(s1_5_9y_rel_bias_pct, 0, "%"),
    t_col    = nc_contrast_ink(pal_fn_6f(abs_bias / 90.0))
  )

ttx_strip <- u03_iga |>
  filter(design == "D4_paired_12m_dual_marker", sample_size_N == 5000,
         sweep_block == "ttx_vaccine_screening_sensitivity") |>
  mutate(
    x_fac = factor(case_when(
      vax_screen_protocol == "epi_plus_ttx" & ttx_screen_sens > 0.90 ~ "EPI+93%",
      vax_screen_protocol == "epi_plus_ttx"                          ~ "EPI+80%",
      ttx_screen_sens > 0.90                                         ~ "Ttx 93%",
      TRUE                                                           ~ "Ttx 80%"
    ), levels = c("EPI+93%", "EPI+80%", "Ttx 93%", "Ttx 80%")),
    y_fac    = factor("Vaccine screen"),
    abs_bias = pmin(abs(s1_5_9y_rel_bias_pct), 90.0),
    is_safe  = abs(s1_5_9y_rel_bias_pct) <= 20.0,
    cell_lbl = nc_signed(s1_5_9y_rel_bias_pct, 0, "%"),
    t_col    = nc_contrast_ink(pal_fn_6f(abs_bias / 90.0))
  )

fill_scale_6f <- scale_fill_gradientn(
  colours = c("#2A8277", "#6FB1A5", "#E9F0EC", "#E8B19D", "#C44E3A"),
  values  = scales::rescale(c(0, 12, 24, 50, 90)),
  limits  = c(0, 90), breaks = c(0, 20, 45, 90), labels = c("0", "20", "45", "\u226590"),
  name    = "|Bias| (%):"
)

p6f_top <- ggplot(iga_mat, aes(x = x_fac, y = y_fac)) +
  geom_tile(aes(fill = abs_bias), colour = "white", linewidth = 0.48) +
  geom_text(aes(label = cell_lbl, colour = I(t_col)),
            family = nc_font, fontface = ifelse(iga_mat$is_safe, "bold", "plain"), size = 4.9 / ggplot2::.pt) +
  fill_scale_6f +
  labs(x = "Boost PT-IgA reactivity", y = NULL) +
  nc_theme() +
  theme(legend.position = "none", axis.text.y = element_text(size = 5.1),
        axis.title.x = element_text(size = 5.8, margin = margin(t = 1.4)),
        plot.margin = margin(2.2, 2.8, 1.0, 2.2, unit = "mm"))

p6f_bot <- ggplot(ttx_strip, aes(x = x_fac, y = y_fac)) +
  geom_tile(aes(fill = abs_bias), colour = "white", linewidth = 0.48) +
  geom_text(aes(label = cell_lbl, colour = I(t_col)),
            family = nc_font, fontface = ifelse(ttx_strip$is_safe, "bold", "plain"), size = 4.9 / ggplot2::.pt) +
  fill_scale_6f +
  labs(x = "Vaccine-screening protocol", y = NULL) +
  nc_theme() +
  nc_bot_bar(bar_w = 24.0, bar_h = 1.8, txt_sz = 4.7, title_sz = 4.9) +
  theme(axis.text.x = element_text(size = 4.8), axis.text.y = element_text(size = 5.1),
        axis.title.x = element_text(size = 5.8, margin = margin(t = 1.4)),
        plot.margin = margin(0.6, 2.8, 1.6, 2.2, unit = "mm")) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

p6f <- (p6f_top / p6f_bot) + plot_layout(heights = c(1.55, 0.55))

# --- Assemble Asymmetric 12-Column Wide Mosaic & Export -----------------------
fig6_full <- nc_mosaic(
  panels = list(a = p6a, b = p6b, c = p6c, d = p6d, e = p6e, f = p6f),
  design = c(
    area(1, 1, 1, 5), area(1, 6, 1, 8), area(1, 9,  1, 12),
    area(2, 1, 2, 4), area(2, 5, 2, 8), area(2, 9,  2, 12)
  ),
  free_types = c("label", "label", "label", "label", "label", "label"),
  heights    = c(0.98, 1.02)
)

nc_save_figure(fig6_full, "Fig5_Schedule_Switch_ZeroOracle_OSSE", width_mm = 236, height_mm = 136)
