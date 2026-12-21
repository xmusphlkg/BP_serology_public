#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 6 (File stem: Fig6_Schedule_Switch_ZeroOracle_OSSE):
#   2025 Schedule Switch Paradox, Dual-Metric Impact, Anti-PT IgA Calibration,
#   Blinded Annual Tracking, Two-Deck Log-N Scaling & 66-Regime Operating Matrix
#   (Wide 236 x 150 mm, zero D1–D5 jargon, bottom titled legends)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u07e_fwd <- nc_read("nc", "u07e_rank1_forward_2025_2032_trajectories.csv")
u07e_yr  <- nc_read("nc", "u07e_rank1_yearly_estimates_N1000.csv")
u07d_acc_cop <- nc_read("nc", "u07d_copurified_osse_accuracy.csv")
u07d_pwr_cop <- nc_read("nc", "u07d_copurified_osse_power.csv")
u07d_acc <- nc_read("nc", "u07d_rank1_component_osse_accuracy.csv")
u07d_pwr <- nc_read("nc", "u07d_rank1_component_osse_power.csv")
u07e_iga <- nc_read("nc", "u07e_rank1_iga_prior_sensitivity_sweep.csv")
r9_all   <- nc_read("nc", "u07d_ridge9_schedule_and_inversion.csv")
r9_r1    <- r9_all |> filter(rank_profiled == 1)
stopifnot(nrow(r9_all) == 9L, nrow(r9_r1) == 1L)
nl_iga   <- nc_read("nc", "fig_ext_gaasbeek_pt_iga_thresholds.csv")

# --- Panel 6a: Two-Deck 2025 Vaccine-Seropositivity Confounding Paradox (Rank 1 Global MLE) ---
lvls_6a <- c("Pre-2025", "2025 (comp.)", "2025 (co-pur.)", "Natural-only")
f6_59 <- u07e_fwd |>
  filter(age_key == "child_5_9y", year >= 2025) |>
  mutate(arm_lbl = factor(ifelse(grepl("S0", schedule_arm), "Pre-2025", "2025 (comp.)"),
                          levels = lvls_6a))

f6a_lvls <- c("True infections (per 1,000/year)", "Raw \u2265100 IU/mL (%)")

# Exact internal check against Rank 1 Global MLE row in u07d_ridge9_schedule_and_inversion.csv
s0_copur_27_32 <- mean((f6_59 |> filter(grepl("S0", schedule_arm), year >= 2027, year <= 2032))$p100_copurified_raw_pct)
s1_copur_27_32 <- mean((f6_59 |> filter(grepl("S1", schedule_arm), year >= 2027, year <= 2032))$p100_copurified_raw_pct)
s1_comp_27_32  <- mean((f6_59 |> filter(grepl("S1", schedule_arm), year >= 2027, year <= 2032))$p100_raw_with_vax_pct)
stopifnot(abs(s0_copur_27_32 - r9_r1$copur_p100_s0_raw_pct[1]) < 1e-6)
stopifnot(abs(s1_copur_27_32 - r9_r1$copur_p100_s1_raw_pct[1]) < 1e-6)
stopifnot(abs(s1_comp_27_32  - r9_r1$comp_p100_s1_raw_pct[1])  < 1e-6)

f6a_long <- bind_rows(
  f6_59 |> transmute(year, arm_lbl, panel = f6a_lvls[1], val = true_inf_rate_100k / 100.0),
  f6_59 |> filter(grepl("S0", schedule_arm)) |>
    transmute(year, arm_lbl = factor("Pre-2025", levels = lvls_6a),
              panel = f6a_lvls[2], val = p100_copurified_raw_pct),
  f6_59 |> filter(grepl("S1", schedule_arm)) |>
    transmute(year, arm_lbl = factor("2025 (comp.)", levels = lvls_6a),
              panel = f6a_lvls[2], val = p100_raw_with_vax_pct),
  f6_59 |> filter(grepl("S1", schedule_arm)) |>
    transmute(year, arm_lbl = factor("2025 (co-pur.)", levels = lvls_6a),
              panel = f6a_lvls[2], val = p100_copurified_raw_pct),
  f6_59 |> filter(grepl("S1", schedule_arm)) |>
    transmute(year, arm_lbl = factor("Natural-only", levels = lvls_6a),
              panel = f6a_lvls[2], val = p100_natural_only_pct)
) |> mutate(panel = factor(panel, levels = f6a_lvls))

vax_wedge <- f6_59 |>
  filter(grepl("S1", schedule_arm)) |>
  transmute(year, panel = factor(f6a_lvls[2], levels = f6a_lvls),
            p_nat = p100_natural_only_pct, p_raw = p100_raw_with_vax_pct)

x_brk_6a <- 2025:2032
f6a_bg   <- tibble(panel = factor(f6a_lvls, levels = f6a_lvls), ymax = c(80, 10))

p6a <- ggplot(f6a_long, aes(x = year, y = val, colour = arm_lbl, linetype = arm_lbl)) +
  geom_rect(data = f6a_bg, aes(xmin = 2026.8, xmax = max(x_brk_6a), ymin = 0, ymax = ymax),
            inherit.aes = FALSE, fill = nc_pal[["tint_warm"]], alpha = 0.62) +
  geom_ribbon(data = vax_wedge, aes(x = year, ymin = p_nat, ymax = p_raw),
              inherit.aes = FALSE, fill = "#D96B27", alpha = 0.20) +
  geom_line(linewidth = 0.78) +
  geom_point(data = f6a_long |> filter(arm_lbl %in% c("Pre-2025", "2025 (comp.)", "2025 (co-pur.)")),
             aes(shape = arm_lbl), size = 1.30, fill = "white", stroke = 0.46) +
  facet_wrap(~ panel, ncol = 1, scales = "free_y") +
  scale_colour_manual(name = "Schedule:", values = c("Pre-2025"       = "#5A6570",
                                                     "2025 (comp.)"   = "#D96B27",
                                                     "2025 (co-pur.)" = "#246B96",
                                                     "Natural-only"   = "#265C42")) +
  scale_linetype_manual(name = "Schedule:", values = c("Pre-2025"       = "solid",
                                                       "2025 (comp.)"   = "solid",
                                                       "2025 (co-pur.)" = "dashed",
                                                       "Natural-only"   = "solid")) +
  scale_shape_manual(name = "Schedule:", values = c("Pre-2025"       = 16,
                                                    "2025 (comp.)"   = 24,
                                                    "2025 (co-pur.)" = 22,
                                                    "Natural-only"   = NA)) +
  scale_x_continuous(breaks = x_brk_6a, limits = range(x_brk_6a), expand = c(0, 0)) +
  scale_y_continuous(breaks = function(lims) if (max(lims, na.rm = TRUE) > 20) seq(0, 80, 20) else seq(0, 10, 2),
                     expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Projection year", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.4, sp_x = 1.2) +
  theme(strip.text = element_text(face = "bold", margin = margin(1.2, 2, 1.2, 2)),
        panel.spacing = grid::unit(1.4, "mm"),
        legend.spacing.y = grid::unit(0.15, "mm")) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE, title.position = "left",
                               override.aes = list(shape    = c(16, 24, 22, NA),
                                                   linetype = c("solid", "solid", "dashed", "solid"),
                                                   fill     = "white")),
         linetype = "none",
         shape    = "none")

# --- Panel 6b: Dual-Metric Clinical vs Transmission Profile (Rank 1 MLE + 9-Set 95% CR Ranges) ---
imp_df <- tibble(
  endpoint = factor(
    c("All-age infections", "5\u20139 years infections", "0\u20132 months infections",
      "<1 year hospitalized", "0\u20132 months hospitalized", "5\u20139 years symptomatic"),
    levels = c("All-age infections", "5\u20139 years infections", "0\u20132 months infections",
               "<1 year hospitalized", "0\u20132 months hospitalized", "5\u20139 years symptomatic")
  ),
  red_pct = c(
    r9_r1$inf_all_red_pct[1],
    r9_r1$inf_5_9y_red_pct[1],
    r9_r1$inf_0_2m_red_pct[1],
    r9_r1$hosp_lt1y_red_pct[1],
    r9_r1$hosp_0_2m_red_pct[1],
    r9_r1$sym_5_9y_red_pct[1]
  ),
  red_lo = c(
    min(r9_all$inf_all_red_pct),
    min(r9_all$inf_5_9y_red_pct),
    min(r9_all$inf_0_2m_red_pct),
    min(r9_all$hosp_lt1y_red_pct),
    min(r9_all$hosp_0_2m_red_pct),
    min(r9_all$sym_5_9y_red_pct)
  ),
  red_hi = c(
    max(r9_all$inf_all_red_pct),
    max(r9_all$inf_5_9y_red_pct),
    max(r9_all$inf_0_2m_red_pct),
    max(r9_all$hosp_lt1y_red_pct),
    max(r9_all$hosp_0_2m_red_pct),
    max(r9_all$sym_5_9y_red_pct)
  ),
  averted_lbl = c(
    sprintf("%.2f million", r9_r1$inf_all_averted[1] / 1e6),
    sprintf("%.2f million", r9_r1$inf_5_9y_averted[1] / 1e6),
    "",
    scales::comma(round(r9_r1$hosp_lt1y_averted[1])),
    scales::comma(round(r9_r1$hosp_0_2m_averted[1])),
    ""
  ),
  domain = factor(c("Transmission", "Transmission", "Transmission", "Clinical", "Clinical", "Clinical"),
                  levels = c("Clinical", "Transmission"))
)

x_brk_6b <- seq(0, 20, 5)

p6b <- ggplot(imp_df, aes(x = red_pct, y = endpoint, colour = domain)) +
  annotate("rect", xmin = 0, xmax = max(x_brk_6b), ymin = 3.52, ymax = 6.50, fill = nc_pal[["tint_grn"]], alpha = 0.55) +
  geom_vline(xintercept = 0, colour = nc_pal[["slate"]], linewidth = 0.36, linetype = "solid") +
  geom_col(aes(fill = domain), width = 0.44, alpha = 0.24, show.legend = FALSE) +
  geom_segment(aes(x = 0, xend = red_pct, yend = endpoint), linewidth = 0.86) +
  geom_errorbar(aes(xmin = red_lo, xmax = red_hi, y = endpoint),
                orientation = "y", width = 0.20, linewidth = 0.48, alpha = 0.85, show.legend = FALSE) +
  geom_point(size = 2.05) +
  geom_text(data = imp_df |> filter(nzchar(averted_lbl)), aes(x = pmax(red_pct, red_hi) + 0.65, label = averted_lbl), hjust = 0,
            family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, show.legend = FALSE) +
  scale_colour_manual(name = "Domain:", values = c("Clinical" = "#197B8D", "Transmission" = "#2C3E6B")) +
  scale_fill_manual(values = c("Clinical" = "#197B8D", "Transmission" = "#2C3E6B")) +
  scale_x_continuous(breaks = x_brk_6b,
                     labels = c("0", "\u22125", "\u221210", "\u221215", "\u221220"),
                     limits = range(x_brk_6b), expand = c(0, 0)) +
  labs(x = "2025\u20132032 reduction (%)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, sp_x = 1.1) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 6c: Paired Dumbbell of Community vs Hospital Anti-PT IgA -----------
iga_lvls_6c <- c("Specificity", "Clinical", "Mild 6\u201311 months", "Mild 0\u20135 months")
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
                     labels = c("\u22651.6 (community)", "\u226512 (hospital)")),
    y_num   = as.numeric(grp_fac)
  )

iga_bridge <- iga_plot |>
  mutate(ck = ifelse(cutoff_iu_ml < 5, "comm", "hosp")) |>
  select(grp_fac, ck, metric_pct) |>
  pivot_wider(names_from = ck, values_from = metric_pct) |>
  mutate(y = as.numeric(grp_fac))

x_brk_6c <- seq(0, 100, 25)

p6c <- ggplot() +
  annotate("rect", xmin = 0, xmax = max(x_brk_6c), ymin = 2.52, ymax = 4.50, fill = nc_pal[["tint_grn"]], alpha = 0.55) +
  geom_errorbar(data = iga_plot,
                aes(xmin = ci95_lo_pct, xmax = ci95_hi_pct, y = y_num + ifelse(cutoff_iu_ml < 5, 0.14, -0.14), colour = cut_fac),
                orientation = "y", width = 0.10, linewidth = 0.36, alpha = 0.72) +
  geom_segment(data = iga_bridge, aes(x = hosp, xend = comm, y = y, yend = y), colour = "#9FB0BE", linewidth = 1.05) +
  geom_point(data = iga_plot, aes(x = metric_pct, y = y_num, colour = cut_fac, shape = cut_fac),
             size = 2.15, fill = "white", stroke = 0.62) +
  scale_colour_manual(name = "Anti-PT IgA:", values = c("\u22651.6 (community)" = "#7E8F1E", "\u226512 (hospital)" = "#A63A50")) +
  scale_shape_manual(name = "Anti-PT IgA:", values = c("\u22651.6 (community)" = 16, "\u226512 (hospital)" = 21)) +
  scale_x_continuous(breaks = x_brk_6c, limits = range(x_brk_6c), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.45, 4.55), breaks = 1:4, labels = iga_lvls_6c, expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Anti-PT IgA sensitivity / specificity (%)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 1.4, sp_x = 1.0) +
  theme(legend.justification = c(1, 0.5)) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"),
         shape  = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 6d: Blinded Annual 5–9 y Incidence Tracking (China deployed co-purified DTaP, N = 1,000) ---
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
                     name = "5\u20139 years infections (per 1,000/year)") +
  coord_cartesian(clip = "off") +
  labs(x = "Surveillance year") +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, txt_sz = 6.3, title_sz = 6.4, sp_x = 1.1) +
  theme(legend.margin = margin(t = 0.4, r = 0, b = 0, l = 0)) +
  guides(colour = guide_legend(
    nrow = 2, byrow = TRUE, title.position = "left",
    override.aes = list(linetype = "solid", linewidth = c(0.82, 0.82, 0.86, 0.78),
                        shape = c(NA, NA, NA, 16), size = c(0, 0, 0, 1.2))
  ))

# --- Panel 6e: Upgraded Two-Deck Log-N Scaling (Co-purified primary + Component-purified Single-cutoff overlay) ---
des_meta_6e <- tibble(
  des_key = c("comp_D1", "copur_D1", "copur_D2", "copur_D3", "copur_D4", "copur_D4b"),
  des_lbl = c("Single (comp.)", "Single (co-pur.)", "Four-bin", "Volterra", "12-mo paired", "12-mo equal-N"),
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
  geom_point(shape = 18, size = 2.15) +
  scale_colour_manual(name = "Design:", values = setNames(des_meta_6e$col, des_meta_6e$des_lbl)) +
  scale_linetype_manual(name = "Design:", values = setNames(des_meta_6e$lty, des_meta_6e$des_lbl)) +
  scale_x_log10(breaks = x_brk_6e, labels = c("500", "1,000", "2,000", "5,000"),
                limits = range(x_brk_6e), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_6e_top, labels = as.character(y_brk_6e_top),
                limits = range(y_brk_6e_top), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = NULL, y = "rRMSE (%, log)") +
  nc_theme() +
  theme(legend.position = "none", axis.text.x = element_blank(), axis.ticks.x = element_blank(),
        plot.margin = margin(2.2, 2.8, 1.5, 2.4, unit = "mm"))

p6e_bot <- ggplot(scale_6e, aes(x = sample_size_N, y = false_alarm_significant_increase_pct, colour = des_fac, linetype = des_fac)) +
  geom_hline(yintercept = 2.5, linetype = "solid", colour = "#C8D1D9", linewidth = 0.36) +
  geom_ribbon(aes(ymin = fa_lo, ymax = fa_hi, fill = des_fac), alpha = 0.13, colour = NA, show.legend = FALSE) +
  geom_line(linewidth = 0.74) +
  geom_point(shape = 18, size = 2.15) +
  scale_colour_manual(name = "Design:", values = setNames(des_meta_6e$col, des_meta_6e$des_lbl)) +
  scale_linetype_manual(name = "Design:", values = setNames(des_meta_6e$lty, des_meta_6e$des_lbl)) +
  scale_fill_manual(values = setNames(des_meta_6e$col, des_meta_6e$des_lbl)) +
  scale_x_log10(breaks = x_brk_6e, labels = c("500", "1,000", "2,000", "5,000"),
                limits = range(x_brk_6e), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_6e_bot, limits = range(y_brk_6e_bot), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Annual sample size N (log)", y = "False alarm (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, txt_sz = 6.1, title_sz = 6.3, sp_x = 0.9) +
  theme(plot.margin = margin(1.5, 2.8, 1.6, 2.4, unit = "mm")) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE, title.position = "left",
                               override.aes = list(shape = 18, size = 2.0, linetype = des_meta_6e$lty)),
         linetype = "none")

p6e <- (p6e_top / p6e_bot) + plot_layout(heights = c(1.05, 0.95))

# --- Panel 6f: Two-Block Operating Boundary (IgA x Prior Matrix + EPI/Ttx Strip) ---
pal_fn_6f <- scales::gradient_n_pal(
  colours = c("#2A8277", "#6FB1A5", "#E9F0EC", "#E8B19D", "#C44E3A"),
  values  = scales::rescale(c(0, 12, 24, 50, 90))
)

iga_mat <- u07e_iga |>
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

ttx_strip <- u07e_iga |>
  filter(design == "D4_paired_12m_dual_marker", sample_size_N == 5000,
         sweep_block == "ttx_vaccine_screening_sensitivity") |>
  mutate(
    x_fac = factor(case_when(
      vax_screen_protocol == "epi_plus_ttx" & ttx_screen_sens > 0.90 ~ "Registry\n+ Ttx 93%",
      vax_screen_protocol == "epi_plus_ttx"                          ~ "Registry\n+ Ttx 80%",
      ttx_screen_sens > 0.90                                         ~ "Ttx only\n93%",
      TRUE                                                           ~ "Ttx only\n80%"
    ), levels = c("Registry\n+ Ttx 93%", "Registry\n+ Ttx 80%", "Ttx only\n93%", "Ttx only\n80%")),
    y_fac    = factor("Vaccine\nscreen"),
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
            family = nc_font, fontface = ifelse(iga_mat$is_safe, "bold", "plain"), size = nc_sizes[["annot"]] / ggplot2::.pt) +
  fill_scale_6f +
  labs(x = "Boost anti-PT IgA reactivity", y = NULL) +
  nc_theme() +
  theme(legend.position = "none",
        axis.title.x = element_text(margin = margin(t = 1.6)),
        plot.margin = margin(2.2, 2.8, 1.0, 2.2, unit = "mm"))

p6f_bot <- ggplot(ttx_strip, aes(x = x_fac, y = y_fac)) +
  geom_tile(aes(fill = abs_bias), colour = "white", linewidth = 0.48) +
  geom_text(aes(label = cell_lbl, colour = I(t_col)),
            family = nc_font, fontface = ifelse(ttx_strip$is_safe, "bold", "plain"), size = nc_sizes[["annot"]] / ggplot2::.pt) +
  fill_scale_6f +
  labs(x = "Vaccine-screening protocol", y = NULL) +
  nc_theme() +
  nc_bot_bar(bar_w = 24.0, bar_h = 2.0) +
  theme(axis.text.x = element_text(lineheight = 0.90),
        axis.title.x = element_text(margin = margin(t = 1.6)),
        plot.margin = margin(0.6, 2.8, 1.6, 2.2, unit = "mm")) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

p6f <- (p6f_top / p6f_bot) + plot_layout(heights = c(1.50, 0.60))

# --- Assemble Asymmetric 12-Column Wide Mosaic & Export -----------------------
fig6_full <- nc_mosaic(
  panels = list(a = p6a, b = p6b, c = p6c, d = p6d, e = p6e, f = p6f),
  design = c(
    area(1, 1, 1, 5), area(1, 6, 1, 8), area(1, 9,  1, 12),
    area(2, 1, 2, 4), area(2, 5, 2, 8), area(2, 9,  2, 12)
  ),
  free_types = c("label", "label", "label", "label", "panel", "panel"),
  heights    = c(0.98, 1.02)
)

nc_save_figure(fig6_full, "Fig6_Schedule_Switch_ZeroOracle_OSSE", width_mm = 236, height_mm = 150)
