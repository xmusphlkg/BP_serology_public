#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S5: Continuous 1D Natural Immunity Duration Profile &
#                          20-Scenario Global Fixed-Parameter Sensitivity of D(t)
#                          (Wide 228 x 96 mm; 2 panels a–b)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u07a_prof <- nc_read("nc", "u07a_continuous_profiles.csv")
u07a_sens <- nc_read("nc", "u07a_global_fixed_param_sensitivity.csv")
u07a_sum  <- nc_read_json("nc", "u07a_summary.json")

# ==============================================================================
# Panel a: Continuous 1D D_R Profile Likelihood (psi <= 1.0 vs psi <= 1.2)
# ==============================================================================
mle_12 <- u07a_sum$analysis_1_continuous_profiles$continuous_global_mle_psi_le_1p2
mle_10 <- u07a_sum$analysis_1_continuous_profiles$continuous_global_mle_psi_le_1p0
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
      ifelse(profile_axis == "D_R_psi_le_1", "\u03c8 \u2264 1.0 (44.4\u201388.8 years)", "\u03c8 \u2264 1.2 (49.0\u2013102.9 years)"),
      levels = c("\u03c8 \u2264 1.0 (44.4\u201388.8 years)", "\u03c8 \u2264 1.2 (49.0\u2013102.9 years)")
    )
  )

prof_pts <- u07a_prof |>
  filter(profile_axis %in% c("D_R", "D_R_psi_le_1")) |>
  mutate(
    regime = factor(
      ifelse(profile_axis == "D_R_psi_le_1", "\u03c8 \u2264 1.0 (44.4\u201388.8 years)", "\u03c8 \u2264 1.2 (49.0\u2013102.9 years)"),
      levels = c("\u03c8 \u2264 1.0 (44.4\u201388.8 years)", "\u03c8 \u2264 1.2 (49.0\u2013102.9 years)")
    )
  )

prof_cols <- c(
  "\u03c8 \u2264 1.0 (44.4\u201388.8 years)"  = nc_pal[["navy"]],
  "\u03c8 \u2264 1.2 (49.0\u2013102.9 years)" = nc_pal[["teal"]]
)

pa <- ggplot(prof_dr, aes(x = dr_yr, y = delta_ll, colour = regime, linetype = regime)) +
  annotate("rect", xmin = ci_10$lower, xmax = ci_10$upper, ymin = -12.5, ymax = 0.85,
           fill = nc_pal[["tint_blue"]], alpha = 0.72) +
  geom_hline(yintercept = -1.9207, linetype = "dashed", colour = nc_pal[["orange"]], linewidth = 0.42) +
  geom_hline(yintercept = -3.0000, linetype = "dotted", colour = nc_pal[["slate"]],  linewidth = 0.42) +
  geom_line(linewidth = 0.82) +
  geom_point(data = prof_pts, size = 1.55, fill = "white", shape = 21, stroke = 0.50) +
  annotate("segment", x = ci_10$lower, xend = ci_10$upper, y = -1.9207, yend = -1.9207,
           colour = nc_pal[["navy"]], linewidth = 0.95) +
  annotate("text", x = 221, y = -1.25, label = "\u22121.92 (95% confidence interval)",
           colour = nc_pal[["orange"]], family = nc_font, fontface = "bold",
           size = 5.6 / ggplot2::.pt, hjust = 1) +
  annotate("text", x = 221, y = -3.70, label = "\u22123.00 (confidence ridge)",
           colour = nc_pal[["slate"]], family = nc_font, fontface = "bold",
           size = 5.5 / ggplot2::.pt, hjust = 1) +
  scale_colour_manual(name = NULL, values = prof_cols) +
  scale_linetype_manual(name = NULL, values = c("solid", "22")) +
  scale_x_continuous(breaks = c(25, 50, 80, 110, 150, 200), expand = c(0.02, 0)) +
  scale_y_continuous(breaks = c(-12, -9, -6, -3, 0), expand = c(0, 0)) +
  coord_cartesian(xlim = c(22, 224), ylim = c(-12.2, 0.85)) +
  labs(x = expression("Total natural immunity duration " * italic(D)[R] * " (years)"),
       y = expression(Delta * "log " * italic(L))) +
  nc_theme() +
  nc_bot_leg(key_w = 2.8, txt_sz = 5.8, title_sz = 5.8, sp_x = 0.80) +
  guides(colour   = guide_legend(nrow = 1),
         linetype = guide_legend(nrow = 1))

# ==============================================================================
# Panel b: 20-Scenario Global Fixed-Parameter Sensitivity of Distortion D(t)
# ==============================================================================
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
    x_lbl = ifelse(metric == "D_2024", hi * 1.14,
                   ifelse(metric == "D_2021", hi * 1.12, lo * 0.88)),
    hj = ifelse(metric == "D_2025", 1, 0)
  )

sens_cols <- c("D_2024" = nc_pal[["teal"]], "D_2021" = nc_pal[["amber"]], "D_2025" = nc_pal[["orange"]])

pb <- ggplot(sens_long, aes(x = val, y = metric, colour = metric)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", colour = nc_pal[["ink"]], linewidth = 0.42) +
  geom_segment(data = sens_rng, aes(x = lo, xend = hi, y = metric, yend = metric, colour = metric),
               linewidth = 2.4, alpha = 0.30) +
  geom_point(data = filter(sens_long, !is_base), size = 1.65, alpha = 0.72) +
  geom_point(data = filter(sens_long, is_base), shape = 23, size = 2.6, fill = "white", stroke = 0.72) +
  geom_text(data = sens_rng, aes(x = x_lbl, y = metric, label = lbl, hjust = hj),
            family = nc_font, fontface = "bold", size = 5.8 / ggplot2::.pt, show.legend = FALSE) +
  annotate("text", x = 1.08, y = 3.38, label = "Unbiased (D = 1)",
           family = nc_font, fontface = "italic", size = 5.4 / ggplot2::.pt,
           colour = nc_pal[["slate"]], hjust = 0) +
  annotate("text", x = 1.08, y = 0.62, label = "Diamonds: Rank 1 baseline; circles: 19 perturbations",
           family = nc_font, size = 5.3 / ggplot2::.pt, colour = nc_pal[["slate"]], hjust = 0) +
  scale_colour_manual(values = sens_cols, guide = "none") +
  scale_y_discrete(
    labels = c(
      "D_2025" = "2025 post-surge\n(recession)",
      "D_2021" = "2021 pandemic\n(trough)",
      "D_2024" = "2024 resurgence\n(peak)"
    ),
    expand = expansion(add = c(0.60, 0.58))
  ) +
  scale_x_log10(limits = c(0.34, 15.5), breaks = c(0.5, 1, 2, 4, 8),
                labels = c("0.5", "1", "2", "4", "8"), expand = c(0, 0)) +
  labs(x = expression("Distortion index " * italic(D)(italic(t)) * " (log scale)"), y = NULL) +
  nc_theme() +
  theme(axis.text.y = element_text(size = 6.3, face = "bold", lineheight = 0.92))

supp5_full <- nc_mosaic(
  panels = list(a = pa, b = pb),
  design = c(
    area(1, 1, 1, 13),
    area(1, 14, 1, 24)
  ),
  free_types = c("label", "label")
)

nc_save_figure(supp5_full, "SuppFig_S5_Continuous_Profile_Sensitivity", width_mm = 228, height_mm = 96)
