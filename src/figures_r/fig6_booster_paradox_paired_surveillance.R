#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 6: Infant Sentinels and Screened Paired Sera Restore Reliable
#                Booster Evaluation (236 x 156 mm; 5 panels a–e)
#   a  Post-booster anti-PT IgG kinetics in human cohorts (ex-Supp Fig 4c)
#   b  Blinded annual 5–9-year incidence tracking by design
#   c  Sample-size scaling of rRMSE and false-surge alarms
#   d  Vaccine-screening protocol x cohort-size robustness (ex-ED Fig 8b)
#   e  Serum anti-PT IgA sensitivity and specificity (Dutch sera)
# (Booster-paradox panels ex-6a–c now live in Fig 1b,c and ED Fig 8a.)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u07e_yr      <- nc_read("nc", "u07e_rank1_yearly_estimates_N1000.csv")
u07d_acc_cop <- nc_read("nc", "u07d_copurified_osse_accuracy.csv")
u07d_pwr_cop <- nc_read("nc", "u07d_copurified_osse_power.csv")
u07d_acc     <- nc_read("nc", "u07d_rank1_component_osse_accuracy.csv")
u07d_pwr     <- nc_read("nc", "u07d_rank1_component_osse_power.csv")
nl_iga       <- nc_read("nc", "fig_ext_gaasbeek_pt_iga_thresholds.csv")
gmc_df       <- nc_read("nc", "fig_ext_booster_gmc_calibration.csv")
u07e_iga     <- nc_read("nc", "u07e_rank1_iga_prior_sensitivity_sweep.csv")

# --- Panel 6a (new): Post-Booster Anti-PT IgG Kinetics in Human Cohorts (ex-Supp Fig 4c)
gmc_curve_6 <- gmc_df |> filter(record_type == "model_curve", lag_years <= 4.0)
gmc_copur_6 <- gmc_df |> filter(record_type == "model_curve_copurified", lag_years <= 4.0)
gmc_emp_6   <- gmc_df |> filter(record_type == "empirical_benchmark") |>
  mutate(src_grp = factor(case_when(
    grepl("BERT", cohort_label)       ~ "BERT (7\u201310 years)",
    grepl("CanSino", cohort_label)    ~ "China Tdcp (6\u201311 years)",
    grepl("Quadracel", cohort_label)  ~ "Quadracel (4\u20136 years)",
    grepl("Zhejiang", cohort_label)   ~ "China co-purified (6 years)",
    grepl("Beijing", cohort_label)    ~ "Beijing DTaP4",
    TRUE                              ~ "Sweden follow-up"
  ), levels = c("BERT (7\u201310 years)", "China Tdcp (6\u201311 years)", "Quadracel (4\u20136 years)",
                "China co-purified (6 years)", "Beijing DTaP4", "Sweden follow-up")))

p6kin <- ggplot() +
  geom_hline(yintercept = c(40, 100), linetype = "solid", colour = "#E6ECF0", linewidth = 0.40) +
  geom_ribbon(data = gmc_copur_6,
              aes(x = lag_years, ymin = iqr_lo_iu_ml, ymax = iqr_hi_iu_ml),
              fill = "#8C5A1B", alpha = 0.13) +
  geom_ribbon(data = gmc_curve_6,
              aes(x = lag_years, ymin = iqr_lo_iu_ml, ymax = iqr_hi_iu_ml),
              fill = "#C84B31", alpha = 0.15) +
  geom_line(data = gmc_copur_6,
            aes(x = lag_years, y = gmc_iu_ml, linetype = factor("China co-purified", levels = c("Component-purified", "China co-purified"))),
            colour = "#8C5A1B", linewidth = 0.78) +
  geom_line(data = gmc_curve_6,
            aes(x = lag_years, y = gmc_iu_ml, linetype = factor("Component-purified", levels = c("Component-purified", "China co-purified"))),
            colour = "#C84B31", linewidth = 0.86) +
  geom_errorbar(data = gmc_emp_6, aes(x = lag_years, ymin = iqr_lo_iu_ml, ymax = iqr_hi_iu_ml, colour = src_grp),
                width = 0.08, linewidth = 0.40) +
  geom_point(data = gmc_emp_6, aes(x = lag_years, y = gmc_iu_ml, colour = src_grp, shape = src_grp),
             size = 1.85, fill = "white", stroke = 0.54) +
  scale_linetype_manual(
    name   = "Kernel:",
    breaks = c("Component-purified", "China co-purified"),
    limits = c("Component-purified", "China co-purified"),
    values = c("Component-purified" = "solid", "China co-purified" = "22")
  ) +
  scale_colour_manual(name = "Cohort:", values = c("#143D66", "#D96B27", "#3A7CA5",
                                                    "#658B38", "#1B7F6E", "#A63A6E")) +
  scale_shape_manual(name = "Cohort:", values = c(16, 23, 17, 18, 21, 15)) +
  scale_x_continuous(limits = c(0, 4.05), breaks = 0:4, expand = c(0.01, 0.01)) +
  scale_y_log10(limits = c(0.8, 420), breaks = c(1, 2.5, 5, 10, 25, 50, 100, 250),
                labels = c("1", "2.5", "5", "10", "25", "50", "100", "250"), expand = c(0, 0)) +
  labs(x = "Time since DTaP booster (years)", y = "Anti-PT IgG geometric mean (IU/mL, log)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.6, txt_sz = 5.3, title_sz = 5.5, sp_x = 0.75, box = "vertical") +
  theme(legend.spacing.y = grid::unit(0.25, "mm")) +
  guides(
    linetype = guide_legend(order = 1, nrow = 1, title.position = "left",
                            override.aes = list(colour = c("#C84B31", "#8C5A1B"), linewidth = 0.85)),
    colour   = guide_legend(order = 2, nrow = 3, byrow = TRUE, title.position = "left"),
    shape    = guide_legend(order = 2, nrow = 3, byrow = TRUE, title.position = "left")
  )

pal_fn_6 <- scales::gradient_n_pal(
  colours = c("#2A8277", "#6FB1A5", "#E9F0EC", "#E8B19D", "#C44E3A"),
  values  = scales::rescale(c(0, 12, 24, 50, 90))
)

fill_scale_6 <- scale_fill_gradientn(
  colours = c("#2A8277", "#6FB1A5", "#E9F0EC", "#E8B19D", "#C44E3A"),
  values  = scales::rescale(c(0, 12, 24, 50, 90)),
  limits  = c(0, 90), breaks = c(0, 20, 45, 90), labels = c("0", "20", "45", "\u226590"),
  name    = "|Relative bias| (%):"
)

# --- Panel 6d (new): Vaccine-Screening Protocol x Cohort Size Robustness (ex-ED Fig 8b)
ttx_6 <- u07e_iga |>
  filter(design %in% c("D4_paired_12m_dual_marker", "D4b_paired_12m_equal_assay_cost"),
         sweep_block == "ttx_vaccine_screening_sensitivity") |>
  mutate(
    proto_fac = factor(case_when(
      vax_screen_protocol == "epi_plus_ttx" & ttx_screen_sens > 0.90 ~ "Registry +\ntetanus IgG\n(93%)",
      vax_screen_protocol == "epi_plus_ttx"                          ~ "Registry +\ntetanus IgG\n(80%)",
      ttx_screen_sens > 0.90                                         ~ "Tetanus IgG\nonly\n(93%)",
      TRUE                                                           ~ "Tetanus IgG\nonly\n(80%)"
    ), levels = c("Registry +\ntetanus IgG\n(93%)", "Registry +\ntetanus IgG\n(80%)",
                  "Tetanus IgG\nonly\n(93%)", "Tetanus IgG\nonly\n(80%)")),
    tier_fac = factor(case_when(
      design == "D4_paired_12m_dual_marker"       & sample_size_N == 5000 ~ "Full (5,000 pairs)",
      design == "D4b_paired_12m_equal_assay_cost" & sample_size_N == 5000 ~ "Equal-draw (2,500 pairs)",
      design == "D4_paired_12m_dual_marker"       & sample_size_N == 1000 ~ "Full (1,000 pairs)",
      TRUE                                                                ~ "Equal-draw (500 pairs)"
    ), levels = c("Equal-draw (500 pairs)", "Full (1,000 pairs)", "Equal-draw (2,500 pairs)", "Full (5,000 pairs)")),
    abs_bias = pmin(abs(s1_5_9y_rel_bias_pct), 90.0),
    is_safe  = abs(s1_5_9y_rel_bias_pct) <= 20.0,
    cell_lbl = sprintf("%s\n(%.0f%% CI)", nc_signed(s1_5_9y_rel_bias_pct, 0, "%"), s1_5_9y_ci95_cov_pct),
    t_col    = nc_contrast_ink(pal_fn_6(abs_bias / 90.0))
  )

p6scr <- ggplot(ttx_6, aes(x = proto_fac, y = tier_fac)) +
  geom_tile(aes(fill = abs_bias), colour = "white", linewidth = 0.55) +
  geom_text(aes(label = cell_lbl, colour = I(t_col)),
            family = nc_font, fontface = ifelse(ttx_6$is_safe, "bold", "plain"),
            size = 5.5 / ggplot2::.pt, lineheight = 0.92) +
  fill_scale_6 +
  labs(x = "Vaccine-screening protocol (bias and 95% CI coverage)", y = "Cohort size tier") +
  nc_theme() +
  nc_bot_bar(bar_w = 24.0, bar_h = 2.2) +
  theme(axis.text.x = element_text(size = 6.5, lineheight = 0.88)) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

# --- Panel 6d: Blinded Annual 5–9 y Tracking (Co-purified DTaP, N = 1,000) ---
yr_59 <- u07e_yr |>
  filter(booster_formulation == "copurified_DTaP_Tang2025",
         schedule_arm == "S1", target_stratum == "child_5_9y",
         design %in% c("D1_single_cutoff_100_xsec", "D3_repeat_xsec_lagrangian_deconv", "D4_paired_12m_dual_marker")) |>
  mutate(des_lbl = factor(recode(design,
                                 "D1_single_cutoff_100_xsec"        = "Single-cutoff",
                                 "D3_repeat_xsec_lagrangian_deconv" = "Volterra",
                                 "D4_paired_12m_dual_marker"        = "12-month paired"),
                          levels = c("Single-cutoff", "Volterra", "12-month paired")))

truth_6d  <- yr_59 |> filter(design == "D4_paired_12m_dual_marker")
y_raw_6d  <- max(yr_59$est_q975_100k / 100.0, yr_59$true_inf_rate_100k / 100.0, na.rm = TRUE)
y_step_6d <- ifelse(y_raw_6d > 240, 60, 50)
y_max_6d  <- ceiling((y_raw_6d * 1.06) / y_step_6d) * y_step_6d
x_brk_6d  <- 2025:2032
y_brk_6d  <- seq(0, y_max_6d, by = y_step_6d)

lvls_6d  <- c("Single-cutoff", "Volterra", "12-month paired", "Truth")
lines_6d <- bind_rows(
  yr_59    |> transmute(year, y = est_mean_100k / 100.0,     s = as.character(des_lbl)),
  truth_6d |> transmute(year, y = true_inf_rate_100k / 100.0, s = "Truth")
) |> mutate(s = factor(s, levels = lvls_6d))

p6d <- ggplot() +
  geom_ribbon(data = yr_59, aes(x = year, ymin = est_q025_100k / 100.0, ymax = est_q975_100k / 100.0, fill = des_lbl),
              alpha = 0.14, show.legend = FALSE) +
  geom_line(data = lines_6d, aes(x = year, y = y, colour = s, linewidth = s), linetype = "solid") +
  geom_point(data = truth_6d |> transmute(year, y = true_inf_rate_100k / 100.0, s = factor("Truth", levels = lvls_6d)),
             aes(x = year, y = y, colour = s), shape = 16, size = 1.30) +
  scale_colour_manual(name = "Design:", breaks = lvls_6d,
                      values = setNames(c(nc_sem[["est_static"]], "#76549A", "#1B7F6E", "#141D24"), lvls_6d)) +
  scale_fill_manual(values = c(nc_sem[["est_static"]], "#76549A", "#1B7F6E")) +
  scale_linewidth_manual(values = setNames(c(0.82, 0.82, 0.86, 0.78), lvls_6d), guide = "none") +
  scale_x_continuous(breaks = x_brk_6d, limits = range(x_brk_6d), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_6d, limits = range(y_brk_6d), expand = c(0, 0),
                     name = "5\u20139-year annual infections (per 1,000)") +
  coord_cartesian(clip = "off") +
  labs(x = "Surveillance year") +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, txt_sz = 6.0, title_sz = 6.1, sp_x = 1.0) +
  guides(colour = guide_legend(
    nrow = 2, byrow = TRUE, title.position = "left",
    override.aes = list(linetype = "solid", linewidth = c(0.82, 0.82, 0.86, 0.78),
                        shape = c(NA, NA, NA, 16), size = c(0, 0, 0, 1.2))
  ))

# --- Panel 6e: Two-Deck Sample-Size Scaling (rRMSE & False Alarms) -----------
des_meta_6e <- tibble(
  des_key = c("comp_D1", "copur_D1", "copur_D2", "copur_D3", "copur_D4", "copur_D4b"),
  des_lbl = c("Single (component)", "Single (co-purified)", "Four-bin", "Volterra", "12-month paired", "Equal-draw paired"),
  col     = c(nc_sem[["est_static"]], "#D96B27", "#B58122", "#76549A", "#1B7F6E", "#246B96"),
  lty     = c("solid", "dashed", "solid", "solid", "solid", "solid"),
  shp     = c(17, 17, 15, 18, 16, 21)
)

z95_6e <- 1.959964
m_trials_6e <- 300
cop_6e <- u07d_acc_cop |>
  filter(param_set == "Rank1_Global_MLE_dr80_eta0.95_psi1.00",
         schedule_arm == "S1", eval_window == "full_horizon_2025_2032", target_stratum == "child_5_9y",
         design %in% c("D1_single_cutoff_100_xsec", "D2_multicutoff_4bin_xsec",
                       "D3_repeat_xsec_lagrangian_deconv", "D4_paired_12m_dual_marker",
                       "D4b_paired_12m_equal_assay_cost")) |>
  select(design, sample_size_N, rel_rmse_pct) |>
  inner_join(
    u07d_pwr_cop |> filter(param_set == "Rank1_Global_MLE_dr80_eta0.95_psi1.00",
                           target_stratum == "policy_effect_5_9y_2027_2032") |>
      select(design, sample_size_N, false_alarm_significant_increase_pct),
    by = c("design", "sample_size_N")
  ) |>
  mutate(des_key = recode(design,
                          "D1_single_cutoff_100_xsec"        = "copur_D1",
                          "D2_multicutoff_4bin_xsec"         = "copur_D2",
                          "D3_repeat_xsec_lagrangian_deconv" = "copur_D3",
                          "D4_paired_12m_dual_marker"        = "copur_D4",
                          "D4b_paired_12m_equal_assay_cost"  = "copur_D4b"))

cmp_6e <- u07d_acc |>
  filter(param_set == "Rank1_Global_MLE_dr80_eta0.95_psi1.00",
         schedule_arm == "S1", eval_window == "full_horizon_2025_2032", target_stratum == "child_5_9y",
         design == "D1_single_cutoff_100_xsec") |>
  select(design, sample_size_N, rel_rmse_pct) |>
  inner_join(
    u07d_pwr |> filter(param_set == "Rank1_Global_MLE_dr80_eta0.95_psi1.00",
                       target_stratum == "policy_effect_5_9y_2027_2032",
                       design == "D1_single_cutoff_100_xsec") |>
      select(design, sample_size_N, false_alarm_significant_increase_pct),
    by = c("design", "sample_size_N")
  ) |>
  mutate(des_key = "comp_D1")

scale_6e <- bind_rows(cmp_6e, cop_6e) |>
  inner_join(des_meta_6e, by = "des_key") |>
  mutate(
    des_fac = factor(des_lbl, levels = des_meta_6e$des_lbl),
    p_fa    = pmin(pmax(false_alarm_significant_increase_pct / 100, 0), 1),
    den_fa  = 1 + z95_6e^2 / m_trials_6e,
    cen_fa  = (p_fa + z95_6e^2 / (2 * m_trials_6e)) / den_fa,
    hlf_fa  = (z95_6e * sqrt((p_fa * (1 - p_fa) + z95_6e^2 / (4 * m_trials_6e)) / m_trials_6e)) / den_fa,
    fa_lo   = pmax(0, (cen_fa - hlf_fa) * 100),
    fa_hi   = pmin(100, (cen_fa + hlf_fa) * 100)
  )

x_brk_6e     <- c(500, 1000, 2000, 5000)
y_brk_6e_top <- c(25, 50, 100, 200, 500)
y_brk_6e_bot <- seq(0, 100, 25)

p6e_top <- ggplot(scale_6e, aes(x = sample_size_N, y = rel_rmse_pct, colour = des_fac, linetype = des_fac)) +
  annotate("rect", xmin = min(x_brk_6e), xmax = max(x_brk_6e), ymin = 115, ymax = max(y_brk_6e_top),
           fill = nc_pal[["tint_red"]], alpha = 0.40) +
  annotate("rect", xmin = min(x_brk_6e), xmax = max(x_brk_6e), ymin = min(y_brk_6e_top), ymax = 65,
           fill = nc_pal[["tint_grn"]], alpha = 0.50) +
  geom_line(linewidth = 0.74) +
  geom_point(shape = 18, size = 2.05) +
  scale_colour_manual(name = "Design:", values = setNames(des_meta_6e$col, des_meta_6e$des_lbl)) +
  scale_linetype_manual(name = "Design:", values = setNames(des_meta_6e$lty, des_meta_6e$des_lbl)) +
  scale_x_log10(breaks = x_brk_6e, labels = c("500", "1,000", "2,000", "5,000"),
                limits = range(x_brk_6e), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_6e_top, labels = as.character(y_brk_6e_top),
                limits = range(y_brk_6e_top), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = NULL, y = "Relative RMSE (%, log)") +
  nc_theme() +
  theme(legend.position = "none", axis.text.x = element_blank(), axis.ticks.x = element_blank(),
        plot.margin = margin(2.2, 2.8, 1.2, 2.4, unit = "mm"))

p6e_bot <- ggplot(scale_6e, aes(x = sample_size_N, y = false_alarm_significant_increase_pct, colour = des_fac, linetype = des_fac)) +
  geom_hline(yintercept = 2.5, linetype = "solid", colour = "#C8D1D9", linewidth = 0.36) +
  geom_ribbon(aes(ymin = fa_lo, ymax = fa_hi, fill = des_fac), alpha = 0.13, colour = NA, show.legend = FALSE) +
  geom_line(linewidth = 0.74) +
  geom_point(shape = 18, size = 2.05) +
  scale_colour_manual(name = "Design:", values = setNames(des_meta_6e$col, des_meta_6e$des_lbl)) +
  scale_linetype_manual(name = "Design:", values = setNames(des_meta_6e$lty, des_meta_6e$des_lbl)) +
  scale_fill_manual(values = setNames(des_meta_6e$col, des_meta_6e$des_lbl)) +
  scale_x_log10(breaks = x_brk_6e, labels = c("500", "1,000", "2,000", "5,000"),
                limits = range(x_brk_6e), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_6e_bot, limits = range(y_brk_6e_bot), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Annual sample size (log)", y = "False alarm (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, txt_sz = 5.7, title_sz = 5.8, sp_x = 0.7) +
  theme(plot.margin = margin(1.2, 2.8, 1.6, 2.4, unit = "mm")) +
  guides(colour = guide_legend(nrow = 3, byrow = TRUE, title.position = "left",
                               override.aes = list(shape = 18, size = 1.8, linetype = des_meta_6e$lty)),
         linetype = "none")

p6e <- (p6e_top / p6e_bot) + plot_layout(heights = c(1.05, 0.95))

# --- Panel 6f: Serum Anti-PT IgA Sensitivity & Specificity (Dutch Sera) ------
iga_lvls_6f <- c("Specificity", "Clinical", "Mild 6\u201311 months", "Mild 0\u20135 months")
iga_plot <- nl_iga |>
  mutate(
    grp_fac = factor(recode(cohort_group,
                            "Uninfected specificity"  = iga_lvls_6f[1],
                            "Clinical convalescent"   = iga_lvls_6f[2],
                            "Community 6–11 m (mild)" = iga_lvls_6f[3],
                            "Community 0–5 m (mild)"  = iga_lvls_6f[4]),
                     levels = iga_lvls_6f),
    cut_fac = factor(cutoff_label,
                     levels = c("Community ≥1.6 IU/mL", "Hospital ≥12 IU/mL"),
                     labels = c("\u22651.6 IU/mL (community)", "\u226512 IU/mL (hospital)")),
    y_num   = as.numeric(grp_fac)
  )

iga_bridge <- iga_plot |>
  mutate(ck = ifelse(cutoff_iu_ml < 5, "comm", "hosp")) |>
  select(grp_fac, ck, metric_pct) |>
  pivot_wider(names_from = ck, values_from = metric_pct) |>
  mutate(y = as.numeric(grp_fac))

x_brk_6f <- seq(0, 100, 25)

p6f <- ggplot() +
  annotate("rect", xmin = 0, xmax = max(x_brk_6f), ymin = 2.52, ymax = 4.50, fill = nc_pal[["tint_grn"]], alpha = 0.55) +
  geom_errorbar(data = iga_plot,
                aes(xmin = ci95_lo_pct, xmax = ci95_hi_pct, y = y_num + ifelse(cutoff_iu_ml < 5, 0.14, -0.14), colour = cut_fac),
                orientation = "y", width = 0.10, linewidth = 0.36, alpha = 0.72) +
  geom_segment(data = iga_bridge, aes(x = hosp, xend = comm, y = y, yend = y), colour = "#9FB0BE", linewidth = 1.05) +
  geom_point(data = iga_plot, aes(x = metric_pct, y = y_num, colour = cut_fac, shape = cut_fac),
             size = 2.15, fill = "white", stroke = 0.62) +
  scale_colour_manual(name = "IgA:", values = c("\u22651.6 IU/mL (community)" = "#7E8F1E", "\u226512 IU/mL (hospital)" = "#A63A50")) +
  scale_shape_manual(name = "IgA:", values = c("\u22651.6 IU/mL (community)" = 16, "\u226512 IU/mL (hospital)" = 21)) +
  scale_x_continuous(breaks = x_brk_6f, limits = range(x_brk_6f), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.45, 4.55), breaks = 1:4, labels = iga_lvls_6f, expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Anti-PT IgA performance (%)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 1.4, txt_sz = 5.9, title_sz = 6.0, sp_x = 0.8) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"),
         shape  = guide_legend(nrow = 1, title.position = "left"))

# --- Assemble Asymmetric 24-Column Wide Mosaic & Export ----------------------
fig6_full <- nc_mosaic(
  panels = list(a = p6kin, b = p6d, c = p6e, d = p6scr, e = p6f),
  design = c(
    area(1, 1, 1, 8),  area(1, 9,  1, 15), area(1, 16, 1, 24),
    area(2, 1, 2, 13), area(2, 14, 2, 24)
  ),
  free_types = c("label", "label", "panel", "panel", "label"),
  heights    = c(1.00, 0.92)
)

nc_save_figure(fig6_full, "Fig6_Infant_Sentinel_Paired_Sera_Solutions", width_mm = 236, height_mm = 156)
