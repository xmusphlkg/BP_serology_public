#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S9: Robustness, Empirical Longitudinal PPV, Dynamic
# Serology Comparators & Co-Purified DTaP Prospective OSSE
# (Wide 228 x 140 mm, 4-panel mosaic, aspect ratio 1.63:1)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

# --- Load upstream u07a / u07b / u07c / u07d + u01 artifacts -----------------
u07a_prof <- nc_read("nc", "u07a_continuous_profiles.csv")
u07a_sens <- nc_read("nc", "u07a_global_fixed_param_sensitivity.csv")
u07a_sum  <- nc_read_json("nc", "u07a_summary.json")

u07b_base <- nc_read("nc", "u07b_dynamic_comparator_benchmark.csv")
u07b_e78  <- nc_read("nc", "u07b_expanded_misspec_e7_e8.csv")
u01_e6    <- nc_read("nc", "u01_structural_misspecification_benchmark.csv")

u07c_ppv  <- nc_read("nc", "u07c_pienter_empirical_ppv.csv")

u07d_cop  <- nc_read("nc", "u07d_copurified_osse_power.csv")
u07d_cmp  <- nc_read("nc", "u07d_rank1_component_osse_power.csv")

# ==============================================================================
# Panel S9a: Prospective 300-Trial OSSE (Rank 1 Global MLE, 5-9y, 2027-2032)
# Co-purified vs Component-purified DTaP & 12-month Paired Dual-Marker (D4)
# ==============================================================================
osse_all <- bind_rows(
  u07d_cmp |>
    filter(
      param_set == "Rank1_Global_MLE_dr80_eta0.95_psi1.00",
      target_stratum == "policy_effect_5_9y_2027_2032",
      design %in% c("D1_single_cutoff_100_xsec", "D4_paired_12m_dual_marker")
    ),
  u07d_cop |>
    filter(
      param_set == "Rank1_Global_MLE_dr80_eta0.95_psi1.00",
      target_stratum == "policy_effect_5_9y_2027_2032",
      design %in% c("D1_single_cutoff_100_xsec", "D1_ge40_single_cutoff_40_xsec", "D4_paired_12m_dual_marker")
    )
) |>
  mutate(
    series = case_when(
      booster_formulation == "component_purified_DTaP"  & design == "D1_single_cutoff_100_xsec"     ~ "Comp. \u2265100",
      booster_formulation == "copurified_DTaP_Tang2025" & design == "D1_ge40_single_cutoff_40_xsec" ~ "Co-pur. \u226540",
      booster_formulation == "copurified_DTaP_Tang2025" & design == "D1_single_cutoff_100_xsec"     ~ "Co-pur. \u2265100",
      booster_formulation == "copurified_DTaP_Tang2025" & design == "D4_paired_12m_dual_marker"     ~ "Paired D4 (co-pur.)",
      TRUE                                                                                          ~ "Paired D4 (comp.)"
    ),
    series = factor(series, levels = c(
      "Comp. \u2265100", "Co-pur. \u226540", "Co-pur. \u2265100",
      "Paired D4 (co-pur.)", "Paired D4 (comp.)"
    ))
  ) |>
  select(sample_size_N, series,
         `Direction error (%)`   = sign_reversal_rr_gt1_pct,
         `False surge alarm (%)` = false_alarm_significant_increase_pct) |>
  pivot_longer(cols = c(`Direction error (%)`, `False surge alarm (%)`),
               names_to = "metric", values_to = "pct") |>
  mutate(metric = factor(metric, levels = c("Direction error (%)", "False surge alarm (%)")))

osse_ref <- tibble(
  metric = factor(c("Direction error (%)", "False surge alarm (%)"),
                  levels = c("Direction error (%)", "False surge alarm (%)")),
  yref   = c(50.0, 2.5)
)

osse_cols <- c(
  "Comp. \u2265100"       = nc_pal[["orange"]],
  "Co-pur. \u226540"      = nc_pal[["rose"]],
  "Co-pur. \u2265100"     = nc_pal[["amber"]],
  "Paired D4 (co-pur.)"   = nc_pal[["teal"]],
  "Paired D4 (comp.)"     = nc_pal[["navy"]]
)
osse_ltys <- c(
  "Comp. \u2265100"       = "solid",
  "Co-pur. \u226540"      = "solid",
  "Co-pur. \u2265100"     = "22",
  "Paired D4 (co-pur.)"   = "solid",
  "Paired D4 (comp.)"     = "11"
)
osse_shps <- c(
  "Comp. \u2265100"       = 16,
  "Co-pur. \u226540"      = 17,
  "Co-pur. \u2265100"     = 15,
  "Paired D4 (co-pur.)"   = 21,
  "Paired D4 (comp.)"     = 24
)

ps9a <- ggplot(osse_all, aes(x = sample_size_N, y = pct, colour = series, linetype = series, shape = series)) +
  geom_hline(data = osse_ref, aes(yintercept = yref),
             linetype = "dashed", colour = nc_pal[["muted"]], linewidth = 0.36) +
  geom_line(linewidth = 0.72) +
  geom_point(size = 1.65, fill = "white", stroke = 0.50) +
  facet_wrap(~ metric, ncol = 2) +
  scale_colour_manual(name = NULL, values = osse_cols) +
  scale_linetype_manual(name = NULL, values = osse_ltys) +
  scale_shape_manual(name = NULL, values = osse_shps) +
  scale_x_log10(breaks = c(500, 1000, 2000, 5000),
                labels = c("500", "1k", "2k", "5k"),
                limits = c(430, 5800), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 104), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Annual serosurvey sample size N (5\u20139y, log)", y = "Trial proportion (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 3.2, txt_sz = 5.7, title_sz = 5.8, sp_x = 0.60) +
  theme(strip.text = element_text(size = 6.5, face = "bold", margin = margin(1.2, 2, 1.2, 2))) +
  guides(colour   = guide_legend(nrow = 2, byrow = TRUE),
         linetype = guide_legend(nrow = 2, byrow = TRUE),
         shape    = guide_legend(nrow = 2, byrow = TRUE))

# ==============================================================================
# Panel S9b: Continuous 1D D_R Profile Likelihood + 20-Scenario Global Sensitivity
# ==============================================================================
mle_12 <- u07a_sum$analysis_1_continuous_profiles$continuous_global_mle_psi_le_1p2
mle_10 <- u07a_sum$analysis_1_continuous_profiles$continuous_global_mle_psi_le_1p0
ci_12  <- u07a_sum$analysis_1_continuous_profiles$D_R_profile_psi_le_1p2_bounds$ci95_1d_delta192
ci_10  <- u07a_sum$analysis_1_continuous_profiles$D_R_profile_psi_le_1p0_bounds$ci95_1d_delta192

prof_dr <- u07a_prof |>
  filter(profile_axis %in% c("D_R", "D_R_psi_le_1")) |>
  select(profile_axis, dr_yr, delta_ll) |>
  bind_rows(tibble(
    profile_axis = c("D_R", "D_R_psi_le_1"),
    dr_yr        = c(mle_12$dr_yr, mle_10$dr_yr),
    delta_ll     = c(0.0, 0.0)
  )) |>
  arrange(profile_axis, dr_yr) |>
  mutate(
    regime = factor(
      ifelse(profile_axis == "D_R_psi_le_1", "\u03c8 \u2264 1.0 (44.4\u201388.8 yr)", "\u03c8 \u2264 1.2 (49.0\u2013102.9 yr)"),
      levels = c("\u03c8 \u2264 1.0 (44.4\u201388.8 yr)", "\u03c8 \u2264 1.2 (49.0\u2013102.9 yr)")
    )
  )

prof_pts <- u07a_prof |>
  filter(profile_axis %in% c("D_R", "D_R_psi_le_1")) |>
  mutate(
    regime = factor(
      ifelse(profile_axis == "D_R_psi_le_1", "\u03c8 \u2264 1.0 (44.4\u201388.8 yr)", "\u03c8 \u2264 1.2 (49.0\u2013102.9 yr)"),
      levels = c("\u03c8 \u2264 1.0 (44.4\u201388.8 yr)", "\u03c8 \u2264 1.2 (49.0\u2013102.9 yr)")
    )
  )

prof_cols <- c(
  "\u03c8 \u2264 1.0 (44.4\u201388.8 yr)"  = nc_pal[["navy"]],
  "\u03c8 \u2264 1.2 (49.0\u2013102.9 yr)" = nc_pal[["teal"]]
)

ps9b_top <- ggplot(prof_dr, aes(x = dr_yr, y = delta_ll, colour = regime, linetype = regime)) +
  annotate("rect", xmin = ci_10$lower, xmax = ci_10$upper, ymin = -12.5, ymax = 0.85,
           fill = nc_pal[["tint_blue"]], alpha = 0.72) +
  geom_hline(yintercept = -1.9207, linetype = "dashed", colour = nc_pal[["orange"]], linewidth = 0.40) +
  geom_hline(yintercept = -3.0000, linetype = "dotted", colour = nc_pal[["slate"]],  linewidth = 0.40) +
  geom_line(linewidth = 0.78) +
  geom_point(data = prof_pts, size = 1.35, fill = "white", shape = 21, stroke = 0.48) +
  annotate("segment", x = ci_10$lower, xend = ci_10$upper, y = -1.9207, yend = -1.9207,
           colour = nc_pal[["navy"]], linewidth = 0.90) +
  annotate("text", x = 221, y = -1.35, label = "\u22121.92 (95% CI)",
           colour = nc_pal[["orange"]], family = nc_font, fontface = "bold",
           size = 5.6 / ggplot2::.pt, hjust = 1) +
  annotate("text", x = 221, y = -3.65, label = "\u22123.00 (ridge)",
           colour = nc_pal[["slate"]], family = nc_font, fontface = "bold",
           size = 5.4 / ggplot2::.pt, hjust = 1) +
  scale_colour_manual(name = NULL, values = prof_cols) +
  scale_linetype_manual(name = NULL, values = c("solid", "22")) +
  scale_x_continuous(breaks = c(25, 50, 80, 110, 150, 200), expand = c(0.02, 0)) +
  scale_y_continuous(breaks = c(-12, -9, -6, -3, 0), expand = c(0, 0)) +
  coord_cartesian(xlim = c(22, 224), ylim = c(-12.2, 0.85)) +
  labs(x = expression("Total natural immunity duration " * D[R] * " (yr)"),
       y = expression(Delta * "log " * italic(L))) +
  nc_theme() +
  nc_bot_leg(key_w = 3.0, txt_sz = 5.7, title_sz = 5.8, sp_x = 0.60) +
  theme(plot.margin = margin(2.0, 2.8, 0.8, 2.2, unit = "mm")) +
  guides(colour   = guide_legend(nrow = 1),
         linetype = guide_legend(nrow = 1))

# Bottom companion strip: 20-scenario global fixed-parameter sensitivity of D_t
sens_long <- u07a_sens |>
  select(scenario_id, D_2024 = hysteresis_D_2024, D_2021 = hysteresis_D_2021, D_2025 = hysteresis_D_2025) |>
  pivot_longer(cols = c(D_2024, D_2021, D_2025), names_to = "metric", values_to = "val") |>
  mutate(
    is_base = (scenario_id == "baseline_rank1_mle"),
    metric  = factor(metric, levels = c("D_2025", "D_2021", "D_2024"),
                     labels = c("D_2025", "D_2021", "D_2024"))
  )

sens_rng <- sens_long |>
  group_by(metric) |>
  summarise(lo = min(val), hi = max(val), base = val[is_base][1], .groups = "drop") |>
  mutate(
    lbl = sprintf("%.2f\u2013%.2f", lo, hi),
    x_lbl = ifelse(metric == "D_2024", hi * 1.15,
                   ifelse(metric == "D_2021", hi * 1.12, lo * 0.88)),
    hj = ifelse(metric == "D_2025", 1, 0)
  )

sens_cols <- c("D_2024" = nc_pal[["teal"]], "D_2021" = nc_pal[["amber"]], "D_2025" = nc_pal[["orange"]])

ps9b_bot <- ggplot(sens_long, aes(x = val, y = metric, colour = metric)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", colour = nc_pal[["ink"]], linewidth = 0.38) +
  geom_segment(data = sens_rng, aes(x = lo, xend = hi, y = metric, yend = metric, colour = metric),
               linewidth = 1.9, alpha = 0.30) +
  geom_point(data = filter(sens_long, !is_base), size = 1.15, alpha = 0.72) +
  geom_point(data = filter(sens_long, is_base), shape = 23, size = 2.0, fill = "white", stroke = 0.65) +
  geom_text(data = sens_rng, aes(x = x_lbl, y = metric, label = lbl, hjust = hj),
            family = nc_font, fontface = "bold", size = 5.4 / ggplot2::.pt, show.legend = FALSE) +
  scale_colour_manual(values = sens_cols, guide = "none") +
  scale_y_discrete(labels = c(
    "D_2025" = expression(italic(D)[2025]),
    "D_2021" = expression(italic(D)[2021]),
    "D_2024" = expression(italic(D)[2024])
  )) +
  scale_x_log10(limits = c(0.34, 14.5), breaks = c(0.5, 1, 2, 4, 8),
                labels = c("0.5", "1", "2", "4", "8"), expand = c(0, 0)) +
  labs(x = expression("20-scenario fixed-parameter range of distortion " * italic(D)(italic(t))), y = NULL) +
  nc_theme() +
  theme(
    axis.text.y = element_text(size = 6.2, face = "bold"),
    plot.margin = margin(0.8, 2.8, 1.8, 2.2, unit = "mm")
  )

ps9b <- (ps9b_top / ps9b_bot) + plot_layout(heights = c(1.65, 1.0))

# ==============================================================================
# Panel S9c: Empirical Longitudinal PPV in Dutch PIENTER-Corona (>=6y, 6m)
# ==============================================================================
wave_lvls <- c("April 2023", "November 2023", "April 2024", "October 2024")
wave_lbls <- c("Apr\n2023", "Nov\n2023", "Apr\n2024", "Oct\n2024")

pienter_df <- u07c_ppv |>
  filter(
    age_stratum == "Excl_2_5y_ge6y",
    lookback_window == "6m_prev_wave",
    fold_criterion == ">=4x",
    cutoff_iu_ml %in% c(50, 100)
  ) |>
  mutate(
    wave_idx = match(wave, wave_lvls),
    cut_fac  = factor(ifelse(cutoff_iu_ml == 50, "\u226550 IU/mL", "\u2265100 IU/mL"),
                      levels = c("\u226550 IU/mL", "\u2265100 IU/mL"))
  )

pienter_p <- pienter_df |>
  filter(wave == "April 2024") |>
  mutate(
    p_lbl = sprintf("italic(P) == \"%.4f\"", fisher_p_vs_ref),
    y_lbl = 101.0
  )

ps9c <- ggplot(pienter_df, aes(x = wave_idx)) +
  geom_ribbon(aes(ymin = model_ridge_lo_ppv_total_seroconv_pct,
                  ymax = model_ridge_hi_ppv_total_seroconv_pct),
              fill = nc_pal[["tint_blue"]], alpha = 0.90) +
  geom_line(aes(y = model_r1_ppv_total_seroconv_pct, colour = "Frozen NL transfer", linetype = "Frozen NL transfer"),
            linewidth = 0.78) +
  geom_point(aes(y = model_r1_ppv_total_seroconv_pct, colour = "Frozen NL transfer", shape = "Frozen NL transfer"),
             size = 1.75, fill = "white", stroke = 0.52) +
  geom_errorbar(aes(ymin = emp_ppv_wilson_lo_pct, ymax = emp_ppv_wilson_hi_pct, colour = "Empirical (Wilson 95% CI)"),
                width = 0.16, linewidth = 0.48) +
  geom_line(aes(y = emp_ppv_pct, colour = "Empirical (Wilson 95% CI)", linetype = "Empirical (Wilson 95% CI)"),
            linewidth = 0.72) +
  geom_point(aes(y = emp_ppv_pct, colour = "Empirical (Wilson 95% CI)", shape = "Empirical (Wilson 95% CI)"),
             size = 1.85, fill = nc_pal[["orange"]], stroke = 0.45) +
  geom_text(data = pienter_p, aes(x = wave_idx, y = y_lbl, label = p_lbl),
            parse = TRUE, colour = nc_pal[["orange"]], family = nc_font, fontface = "bold",
            size = 5.7 / ggplot2::.pt, hjust = 0.5) +
  facet_wrap(~ cut_fac, ncol = 2) +
  scale_colour_manual(name = NULL,
                      values = c("Empirical (Wilson 95% CI)" = nc_pal[["orange"]],
                                 "Frozen NL transfer"        = nc_pal[["navy"]])) +
  scale_linetype_manual(name = NULL,
                        values = c("Empirical (Wilson 95% CI)" = "solid",
                                   "Frozen NL transfer"        = "22")) +
  scale_shape_manual(name = NULL,
                     values = c("Empirical (Wilson 95% CI)" = 16,
                                "Frozen NL transfer"        = 23)) +
  scale_x_continuous(breaks = 1:4, labels = wave_lbls, limits = c(0.65, 4.35), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 108), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "PIENTER-Corona wave (\u22656y, 6-month lookback)", y = "Empirical / model PPV (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 3.2, txt_sz = 5.7, title_sz = 5.8, sp_x = 0.75) +
  theme(strip.text = element_text(size = 6.5, face = "bold", margin = margin(1.2, 2, 1.2, 2))) +
  guides(colour   = guide_legend(nrow = 1),
         linetype = guide_legend(nrow = 1),
         shape    = guide_legend(nrow = 1))

# ==============================================================================
# Panel S9d: Expanded Blinded Simulation-Recovery & Misspecification rRMSE
# ==============================================================================
base_rrmse <- u07b_base |>
  filter(stratum == "all_ages",
         estimator %in% c("E1_static_serocatalytic", "E2_steady_state_ppv_domenech2025",
                          "E_tvFoI_100", "E_tvFoI_100_ppv", "E_tvFoI_multi",
                          "E_tvFoI_multi_ppv", "E5_lagrangian_blind_epistemic")) |>
  group_by(estimator) |>
  summarise(rrmse = mean(rel_rmse_pct), .groups = "drop") |>
  mutate(scen = "Baseline")

e6_rrmse <- u01_e6 |>
  filter(stratum == "all_ages") |>
  group_by(estimator) |>
  summarise(rrmse = mean(rel_rmse_pct), .groups = "drop") |>
  mutate(
    estimator = case_when(
      estimator == "E1_struct_misspec_static"          ~ "E1_static_serocatalytic",
      estimator == "E2_struct_misspec_const_ppv"       ~ "E2_steady_state_ppv_domenech2025",
      estimator == "E6_lagrangian_structural_misspec"  ~ "E5_lagrangian_blind_epistemic",
      TRUE                                             ~ estimator
    ),
    scen = "E6 triple"
  )

e78_rrmse <- u07b_e78 |>
  filter(stratum == "all_ages") |>
  group_by(scenario, estimator) |>
  summarise(rrmse = mean(rel_rmse_pct), .groups = "drop") |>
  mutate(
    scen = ifelse(scenario == "E7_breakthrough_fast_decay", "E7 fast decay", "E8 12-prov")
  ) |>
  select(estimator, rrmse, scen)

est_lvls <- c(
  "E5_lagrangian_blind_epistemic",
  "E_tvFoI_multi_ppv",
  "E_tvFoI_100_ppv",
  "E2_steady_state_ppv_domenech2025",
  "E_tvFoI_multi",
  "E_tvFoI_100",
  "E1_static_serocatalytic"
)
est_lbls <- c(
  "Blind coupled (E5)",
  "tv-FoI (multi, PPV)",
  "tv-FoI (\u2265100, PPV)",
  "Fixed PPV (E2)",
  "tv-FoI (multi, raw)",
  "tv-FoI (\u2265100, raw)",
  "Static (E1)"
)

d_df <- bind_rows(base_rrmse, e6_rrmse, e78_rrmse) |>
  mutate(
    est_fac  = factor(estimator, levels = est_lvls, labels = est_lbls),
    scen_fac = factor(scen, levels = c("Baseline", "E6 triple", "E7 fast decay", "E8 12-prov"))
  )

d_lbl <- d_df |>
  group_by(est_fac) |>
  summarise(lo = min(rrmse), hi = max(rrmse), n_sc = n(), .groups = "drop") |>
  mutate(
    txt = case_when(
      n_sc == 1L ~ sprintf("%.1f%%", hi),
      hi < 40    ~ sprintf("%.1f\u2013%.1f%%", lo, hi),
      TRUE       ~ sprintf("%.0f\u2013%.0f%%", lo, hi)
    ),
    x_pos = hi * 1.13
  )

scen_cols <- c(
  "Baseline"        = nc_pal[["navy"]],
  "E6 triple"       = nc_pal[["green"]],
  "E7 fast decay"   = nc_pal[["amber"]],
  "E8 12-prov"      = nc_pal[["rose"]]
)
scen_shps <- c(
  "Baseline"        = 16,
  "E6 triple"       = 17,
  "E7 fast decay"   = 15,
  "E8 12-prov"      = 23
)

pd_d <- position_dodge(width = 0.56)

ps9d <- ggplot(d_df, aes(x = rrmse, y = est_fac, colour = scen_fac, shape = scen_fac)) +
  annotate("rect", xmin = 10, xmax = 560, ymin = 0.55, ymax = 1.45,
           fill = nc_pal[["tint_grn"]], alpha = 0.85) +
  geom_vline(xintercept = 100, linetype = "dashed", colour = nc_pal[["orange"]], linewidth = 0.40) +
  geom_linerange(aes(xmin = 10, xmax = rrmse), position = pd_d, linewidth = 0.45, alpha = 0.50) +
  geom_point(position = pd_d, size = 1.85, fill = "white", stroke = 0.52) +
  geom_text(data = d_lbl, aes(x = x_pos, y = est_fac, label = txt),
            inherit.aes = FALSE, colour = nc_pal[["ink"]], family = nc_font,
            fontface = "bold", size = 5.5 / ggplot2::.pt, hjust = 0) +
  scale_colour_manual(name = NULL, values = scen_cols) +
  scale_shape_manual(name = NULL, values = scen_shps) +
  scale_x_log10(limits = c(10, 560), breaks = c(15, 30, 60, 100, 200, 400),
                labels = c("15%", "30%", "60%", "100%", "200%", "400%"), expand = c(0, 0)) +
  labs(x = "All-age 5-epoch mean rRMSE (%, log)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.6, txt_sz = 5.7, title_sz = 5.8, sp_x = 0.65) +
  theme(axis.text.y = element_text(size = 6.2)) +
  guides(colour = guide_legend(nrow = 1),
         shape  = guide_legend(nrow = 1))

# ==============================================================================
# Assemble 2x2 Wide Mosaic (228 x 140 mm, ratio 1.63:1)
# ==============================================================================
supp9_full <- nc_mosaic(
  panels = list(a = ps9a, b = ps9b, c = ps9c, d = ps9d),
  design = c(
    area(1, 1, 1, 6),
    area(1, 7, 1, 12),
    area(2, 1, 2, 6),
    area(2, 7, 2, 12)
  ),
  free_types = c("label", "panel", "label", "label"),
  heights    = c(1.06, 1.00)
)

nc_save_figure(supp9_full, "SuppFig_S9_Robustness_EmpiricalPPV_CoPurifiedOSSE", width_mm = 228, height_mm = 140)
