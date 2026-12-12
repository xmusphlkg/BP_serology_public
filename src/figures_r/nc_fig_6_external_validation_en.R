#!/usr/bin/env Rscript
# ==============================================================================
# Nature Communications Main Figure 6: Independent Out-of-Country & Multi-Cohort
# External Validation Suite (180 x 162 mm crisp 2x2 double-column layout)
#   a: Zero-serology-refit frozen-immunology transfer to the Netherlands (2010–2025)
#   b: Dutch 5-wave longitudinal ground truth vs static cross-sectional breakdown
#   c: Held-out Yiwu population-based active surveillance (N = 1.86M) & boosting test
#   d: Global 15-country WHO JRF post-resurgence collapse vs delayed surge (2019–2025)
# ==============================================================================

root <- normalizePath(getwd())
source(file.path(root, "src/figures_r/nc_figure_design_system.R"))

out_dir <- file.path(root, "figures/nc_plan_a")
nc_dir  <- file.path(root, "results/nc_upgrades")
tab_dir <- file.path(root, "data/tables")

nld_mo   <- read_csv(file.path(nc_dir, "u05_netherlands_monthly_fit_2010_2025.csv"), show_col_types = FALSE)
nld_sum  <- read_csv(file.path(nc_dir, "u05_netherlands_ridge_transfer_summary.csv"), show_col_types = FALSE)
nld_long <- read_csv(file.path(nc_dir, "u05_netherlands_longitudinal_5wave_validation.csv"), show_col_types = FALSE)
nld_est  <- read_csv(file.path(nc_dir, "u05_netherlands_estimator_vs_longitudinal_truth.csv"), show_col_types = FALSE)
yiwu_df  <- read_csv(file.path(nc_dir, "u05_yiwu_active_surveillance_validation.csv"), show_col_types = FALSE)
who_df   <- read_csv(file.path(tab_dir, "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv"), show_col_types = FALSE)

# --- Panel 6a: Out-of-Country Frozen-Immunology Transfer to The Netherlands (2010–2025) ---
nld_pop_2024 <- 17941100
mo_agg <- nld_mo |>
  group_by(year, month, cal_yr_mid) |>
  summarise(
    obs_rate  = pmax(first(obs_rivm_cases) * 12 / nld_pop_2024 * 1e5, 0.08),
    pred_mean = mean(pred_nb2_cases) * 12 / nld_pop_2024 * 1e5,
    pred_lo   = min(pred_nb2_cases) * 12 / nld_pop_2024 * 1e5,
    pred_hi   = max(pred_nb2_cases) * 12 / nld_pop_2024 * 1e5,
    inf_mean  = mean(inferred_true_inf_rate_100k_yr),
    inf_lo    = min(inferred_true_inf_rate_100k_yr),
    inf_hi    = max(inferred_true_inf_rate_100k_yr),
    .groups   = "drop"
  )

# Add held-out 2025 annual WHO JRF point & predicted 2025 out-of-sample rate
nld_2025_obs_cases <- who_df |> filter(iso3 == "NLD") |> pull(cases_2025)
pt_2025 <- tibble(
  cal_yr_mid = 2025.45,
  obs_25     = nld_2025_obs_cases[1] / nld_pop_2024 * 1e5,
  pred_25    = mean(nld_sum$pred_cases_2025_out_of_sample) / nld_pop_2024 * 1e5,
  pred_25_lo = min(nld_sum$pred_cases_2025_out_of_sample) / nld_pop_2024 * 1e5,
  pred_25_hi = max(nld_sum$pred_cases_2025_out_of_sample) / nld_pop_2024 * 1e5
)

# Overlay PIENTER-Corona 5-wave longitudinal all-age (2-87y) annualized infection rates
waves_6a <- nld_long |>
  filter(record_type == "longitudinal_wave_all_ages", ridge_rank == 1) |>
  mutate(
    dur_yr   = c(0.42, 0.58, 0.42, 0.50),
    ann_rate = (obs_weighted_pct / 100) / dur_yr * 1e5,
    ann_lo   = pmax((obs_ci95_lo_pct / 100) / dur_yr * 1e5, 80),
    ann_hi   = (obs_ci95_hi_pct / 100) / dur_yr * 1e5
  )

ymax_6a <- max(42000, max(c(mo_agg$inf_hi, waves_6a$ann_hi), na.rm = TRUE) * 2.5)
lbl_6a_drop <- sprintf(
  "2025 held-out:\n\u2212%.1f%% obs. (\u2212%.1f%% pred.)",
  abs(nld_sum$obs_collapse_2025_vs_2024_pct[1]),
  abs(mean(nld_sum$pred_collapse_2025_vs_2024_pct))
)

p6a <- ggplot() +
  annotate("rect", xmin = 2020.18, xmax = 2022.50, ymin = 0.06, ymax = ymax_6a,
           fill = nc_pal[["tint_blue"]], alpha = 0.55) +
  annotate("text", x = 2021.34, y = ymax_6a * 0.62, label = "Dutch\nPHSMs",
           family = nc_font, fontface = "italic", size = 5.3 / ggplot2::.pt,
           colour = nc_pal[["navy"]], lineheight = 0.88) +
  geom_ribbon(data = mo_agg, aes(x = cal_yr_mid, ymin = inf_lo, ymax = inf_hi),
              fill = nc_pal[["blue"]], alpha = 0.18) +
  geom_line(data = mo_agg, aes(x = cal_yr_mid, y = inf_mean, colour = "Frozen-ridge true infection"),
            linewidth = 0.82) +
  geom_point(data = mo_agg, aes(x = cal_yr_mid, y = obs_rate),
             shape = 21, size = 1.10, stroke = 0.35, colour = nc_pal[["slate"]], fill = "white", alpha = 0.78) +
  geom_line(data = mo_agg, aes(x = cal_yr_mid, y = pred_mean, colour = "NB2 fit (2010\u201324)"),
            linewidth = 0.78) +
  geom_errorbar(data = waves_6a, aes(x = mid_year, ymin = ann_lo, ymax = ann_hi),
                width = 0.14, colour = nc_pal[["teal"]], linewidth = 0.45) +
  geom_point(data = waves_6a, aes(x = mid_year, y = ann_rate, colour = "PIENTER 5-wave"),
             shape = 17, size = 1.85) +
  geom_segment(data = pt_2025,
               aes(x = 2024.95, xend = cal_yr_mid, y = tail(mo_agg$pred_mean, 1), yend = pred_25),
               linetype = "dashed", colour = nc_pal[["orange"]], linewidth = 0.72) +
  geom_point(data = pt_2025, aes(x = cal_yr_mid, y = pred_25),
             shape = 21, size = 1.8, fill = nc_pal[["orange"]], colour = "white", stroke = 0.4) +
  geom_point(data = pt_2025, aes(x = cal_yr_mid, y = obs_25),
             shape = 23, size = 2.2, fill = "#F4C542", colour = "#141D24", stroke = 0.6) +
  annotate("text", x = 2010.3, y = 0.42, hjust = 0,
           label = lbl_6a_drop, lineheight = 0.88,
           family = nc_font, fontface = "bold", size = 4.7 / ggplot2::.pt,
           colour = nc_pal[["orange"]]) +
  scale_colour_manual(
    name = NULL,
    values = c(
      "Frozen-ridge true infection" = nc_pal[["blue"]],
      "NB2 fit (2010\u201324)" = nc_pal[["orange"]],
      "PIENTER 5-wave" = nc_pal[["teal"]]
    )
  ) +
  scale_x_continuous(limits = c(2010, 2026.0), breaks = seq(2010, 2025, 3), expand = c(0.01, 0.01)) +
  scale_y_log10(
    limits = c(0.06, ymax_6a),
    breaks = c(0.1, 1, 10, 100, 1000, 10000),
    labels = c("0.1", "1", "10", "100", "1,000", "10,000"),
    expand = c(0, 0)
  ) +
  labs(x = "Calendar year (Netherlands)", y = "Annualized rate (/100,000/yr, log)") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.key.width = grid::unit(4.2, "mm"),
    legend.text = element_text(size = 5.6)
  ) +
  guides(colour = guide_legend(nrow = 2))

# --- Panel 6b: Dutch Longitudinal Ground Truth vs Static Cross-Sectional Breakdown ---
wave_order <- c(
  "Wave 1->2 (Nov 2022 - Apr 2023)",
  "Wave 2->3 (Apr 2023 - Nov 2023)",
  "Wave 3->4 (Nov 2023 - Apr 2024)",
  "Wave 4->5 (Apr 2024 - Oct 2024)",
  "Cumulative 2-yr (Nov 2022 - Oct 2024)"
)
w_all <- nld_long |>
  filter(record_type %in% c("longitudinal_wave_all_ages", "longitudinal_2yr_cumulative")) |>
  group_by(survey_label, obs_weighted_pct, obs_ci95_lo_pct, obs_ci95_hi_pct) |>
  summarise(
    pred_mean = mean(pred_shedding_inf_pct),
    pred_lo   = min(pred_shedding_inf_pct),
    pred_hi   = max(pred_shedding_inf_pct),
    .groups   = "drop"
  ) |>
  mutate(ord = match(survey_label, wave_order)) |>
  arrange(ord) |>
  mutate(
    short_lbl = factor(
      c("W1\u20132\nApr23", "W2\u20133\nNov23", "W3\u20134\nApr24", "W4\u20135\nOct24", "2-yr\ncum."),
      levels = c("W1\u20132\nApr23", "W2\u20133\nNov23", "W3\u20134\nApr24", "W4\u20135\nOct24", "2-yr\ncum.")
    )
  )

est_6_18 <- bind_rows(
  nld_est |> filter(grepl("Constant steady-state PPV", estimator)) |> mutate(short_base = "Constant-PPV x-sec", col = nc_pal[["purple"]]),
  nld_est |> filter(grepl("Classical static serocatalytic", estimator)) |> mutate(short_base = "Static \u2265100 x-sec", col = nc_pal[["orange"]]),
  nld_est |> filter(grepl("Frozen-immunology Lagrangian", estimator)) |> mutate(short_base = "Frozen-ridge transfer", col = nc_pal[["blue"]]),
  nld_est |> filter(grepl("Direct 5-wave longitudinal", estimator)) |> mutate(short_base = "Longitudinal truth", col = nc_pal[["teal"]])
) |>
  mutate(
    method_chr = sprintf("%s (%.2f\u00d7)", short_base, ratio_vs_12m_resurgence_truth),
    method = factor(method_chr, levels = method_chr),
    rate_12m = est_resurgence_12m_pct,
    lbl = sprintf("%.1f%%", est_resurgence_12m_pct)
  )

ymax_6b_top <- max(9.8, ceiling(max(c(w_all$obs_ci95_hi_pct, w_all$pred_hi), na.rm = TRUE) * 1.16))
x_max_6b_bot <- max(35.5, ceiling(max(est_6_18$rate_12m, na.rm = TRUE) * 1.25))

p6b_top <- ggplot(w_all, aes(x = short_lbl)) +
  geom_col(aes(y = obs_weighted_pct, fill = "Observed PIENTER (N = 418)"), width = 0.54, alpha = 0.36) +
  geom_errorbar(aes(ymin = obs_ci95_lo_pct, ymax = obs_ci95_hi_pct),
                width = 0.16, colour = nc_pal[["slate"]], linewidth = 0.42) +
  geom_errorbar(aes(ymin = pred_lo, ymax = pred_hi),
                width = 0.14, colour = nc_pal[["blue"]], linewidth = 0.55) +
  geom_point(aes(y = pred_mean, colour = "Zero-sero-fit transfer"), size = 1.95) +
  scale_fill_manual(name = NULL, values = c("Observed PIENTER (N = 418)" = nc_pal[["slate"]])) +
  scale_colour_manual(name = NULL, values = c("Zero-sero-fit transfer" = nc_pal[["blue"]])) +
  scale_y_continuous(limits = c(0, ymax_6b_top), breaks = c(0, 3, 6, 9), expand = c(0, 0)) +
  labs(x = NULL, y = "2\u201387 y inf. (%)") +
  nc_theme() +
  theme(
    legend.position = "top",
    legend.margin = margin(t = 0, b = -1.5),
    legend.text = element_text(size = 5.6),
    axis.text.x = element_text(size = 5.6, lineheight = 0.88),
    plot.margin = margin(2.5, 4.0, 1.0, 3.0, unit = "mm")
  )

p6b_bot <- ggplot(est_6_18, aes(x = rate_12m, y = method)) +
  geom_col(aes(fill = I(col)), width = 0.56, alpha = 0.88) +
  geom_text(aes(x = rate_12m + 0.8, label = lbl), hjust = 0,
            family = nc_font, fontface = "bold", size = 5.5 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  scale_x_continuous(limits = c(0, x_max_6b_bot), breaks = seq(0, 30, 10), expand = c(0, 0)) +
  labs(x = "6\u201318 y resurgence incidence (%/yr)", y = NULL) +
  nc_theme() +
  theme(
    axis.text.y = element_text(size = 5.8),
    plot.margin = margin(1.5, 4.0, 2.5, 3.0, unit = "mm")
  )

p6b <- (p6b_top / p6b_bot) + plot_layout(heights = c(1.02, 0.98))

# --- Panel 6c: Held-Out Yiwu Active Community Surveillance (Jun 2021 – May 2022, N = 1.86M) ---
yw_ridge <- yiwu_df |> filter(regime_group == "confidence_ridge") |> arrange(grid_rank)
yw_eta0  <- yiwu_df |> filter(regime_group == "rejected_zero_boosting")

yw_comp <- tibble(
  stratum = factor(
    c("Adults (20\u201359 y)", "School/adol. (6\u201319 y)", "All ages (N = 1.86M)", "Young children (1\u20135 y)"),
    levels = c("Adults (20\u201359 y)", "School/adol. (6\u201319 y)", "All ages (N = 1.86M)", "Young children (1\u20135 y)")
  ),
  obs_val = c(
    yw_ridge$obs_yiwu_20_59y_per_100k[1],
    yw_ridge$obs_yiwu_6_19y_per_100k[1],
    yw_ridge$obs_yiwu_all_age_per_100k[1],
    yw_ridge$obs_yiwu_1_5y_per_100k[1]
  ),
  obs_lo  = c(6.3, 331.2, 91.7, 640.0),
  obs_hi  = c(17.7, 828.6, 126.4, 1140.0),
  mle_val = c(
    yw_ridge$pred_adult_18_64y_sym_per_100k[1],
    yw_ridge$pred_school_adol_5_17y_sym_per_100k[1],
    yw_ridge$pred_all_age_sym_per_100k[1],
    yw_ridge$pred_child_1_4y_sym_per_100k[1]
  ),
  rdg_lo = c(
    min(yw_ridge$pred_adult_18_64y_sym_per_100k),
    min(yw_ridge$pred_school_adol_5_17y_sym_per_100k),
    min(yw_ridge$pred_all_age_sym_per_100k),
    min(yw_ridge$pred_child_1_4y_sym_per_100k)
  ),
  rdg_hi = c(
    max(yw_ridge$pred_adult_18_64y_sym_per_100k),
    max(yw_ridge$pred_school_adol_5_17y_sym_per_100k),
    max(yw_ridge$pred_all_age_sym_per_100k),
    max(yw_ridge$pred_child_1_4y_sym_per_100k)
  ),
  eta0_val = c(
    yw_eta0$pred_adult_18_64y_sym_per_100k[1],
    yw_eta0$pred_school_adol_5_17y_sym_per_100k[1],
    yw_eta0$pred_all_age_sym_per_100k[1],
    yw_eta0$pred_child_1_4y_sym_per_100k[1]
  ),
  y = 1:4
)

adult_eta0_ratio <- yw_eta0$pred_adult_18_64y_sym_per_100k[1] / yw_ridge$obs_yiwu_20_59y_per_100k[1]
lbl_6c_eta0 <- sprintf("%.1f\u00d7 adult overestimate if \u03b7b = 0", adult_eta0_ratio)
lbl_6c_mle  <- sprintf("%.1f pred. vs %.1f obs.", yw_ridge$pred_all_age_sym_per_100k[1], yw_ridge$obs_yiwu_all_age_per_100k[1])

p6c <- ggplot(yw_comp) +
  geom_errorbar(aes(xmin = obs_lo, xmax = obs_hi, y = y + 0.16, colour = "Active surveillance (obs.)"),
                orientation = "y", width = 0.14, linewidth = 0.52) +
  geom_point(aes(x = obs_val, y = y + 0.16, colour = "Active surveillance (obs.)", shape = "Active surveillance (obs.)"),
             size = 2.15) +
  geom_errorbar(aes(xmin = rdg_lo, xmax = rdg_hi, y = y - 0.02, colour = "95% ridge (out-of-sample)"),
                orientation = "y", width = 0.14, linewidth = 0.55) +
  geom_point(aes(x = mle_val, y = y - 0.02, colour = "95% ridge (out-of-sample)", shape = "95% ridge (out-of-sample)"),
             size = 2.10) +
  geom_point(aes(x = eta0_val, y = y - 0.20, colour = "Zero boosting (\u03b7b = 0, rej.)", shape = "Zero boosting (\u03b7b = 0, rej.)"),
             size = 2.10) +
  annotate("text", x = 5.4, y = 0.62, hjust = 0,
           label = lbl_6c_eta0,
           family = nc_font, fontface = "italic", size = 5.2 / ggplot2::.pt, colour = nc_pal[["orange"]]) +
  annotate("text", x = 108, y = 3.38, hjust = 0.5,
           label = lbl_6c_mle,
           family = nc_font, fontface = "bold", size = 5.3 / ggplot2::.pt, colour = nc_pal[["teal"]]) +
  scale_colour_manual(
    name = NULL,
    values = c(
      "Active surveillance (obs.)" = nc_pal[["ink"]],
      "95% ridge (out-of-sample)"  = nc_pal[["teal"]],
      "Zero boosting (\u03b7b = 0, rej.)" = nc_pal[["orange"]]
    )
  ) +
  scale_shape_manual(
    name = NULL,
    values = c(
      "Active surveillance (obs.)" = 16,
      "95% ridge (out-of-sample)"  = 17,
      "Zero boosting (\u03b7b = 0, rej.)" = 4
    )
  ) +
  scale_x_log10(
    limits = c(4.5, 1900),
    breaks = c(5, 10, 25, 100, 300, 1000),
    labels = c("5", "10", "25", "100", "300", "1,000"),
    expand = c(0, 0)
  ) +
  scale_y_continuous(limits = c(0.50, 4.45), breaks = 1:4, labels = levels(yw_comp$stratum), expand = c(0, 0)) +
  labs(x = "Symptomatic incidence (/100,000/yr, log scale)", y = NULL) +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 5.5),
    axis.text.y = element_text(size = 6.0)
  ) +
  guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

# --- Panel 6d: Synchronized Post-Resurgence Collapse Across WHO JRF Countries (2025 vs Peak) ---
chn_drop_pct <- abs(who_df$change_2025_vs_23_24_peak_pct[who_df$iso3 == "CHN"][1])
chn_grp_lbl  <- sprintf("China (\u2212%.1f%%)", chn_drop_pct)
jpn_row      <- who_df |> filter(iso3 == "JPN")
jpn_ann_lbl  <- sprintf(
  "Delayed reopening: Japan +%s%% in 2025 (%s \u2192 %s)",
  scales::comma(round(jpn_row$change_2025_vs_23_24_peak_pct[1])),
  scales::comma(round(jpn_row$cases_2024[1])),
  scales::comma(round(jpn_row$cases_2025[1]))
)

who_col <- who_df |>
  filter(iso3 %in% c("NLD", "ESP", "GBR", "ITA", "CHN", "DNK", "CAN", "CZE", "KOR", "AUT", "FIN", "DEU")) |>
  arrange(desc(change_2025_vs_23_24_peak_pct)) |>
  mutate(
    country_lbl = ifelse(iso3 == "DNK", "Denmark (vs '23)", country),
    country_fac = factor(country_lbl, levels = country_lbl),
    grp = factor(
      case_when(
        iso3 == "CHN" ~ chn_grp_lbl,
        iso3 %in% c("NLD", "CAN", "KOR") ~ "External serology cohorts",
        TRUE ~ "Other 2023/24-peak countries"
      ),
      levels = c(chn_grp_lbl, "External serology cohorts", "Other 2023/24-peak countries")
    ),
    lbl = sprintf("\u2212%.1f%%", abs(change_2025_vs_23_24_peak_pct))
  )

p6d <- ggplot(who_col, aes(x = abs(change_2025_vs_23_24_peak_pct), y = as.numeric(country_fac), fill = grp)) +
  geom_col(width = 0.62, alpha = 0.90, orientation = "y") +
  geom_text(aes(x = abs(change_2025_vs_23_24_peak_pct) + 1.2, label = lbl),
            hjust = 0, family = nc_font,
            fontface = ifelse(who_col$iso3 %in% c("CHN", "NLD", "CAN", "KOR"), "bold", "plain"),
            size = 5.2 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  geom_hline(yintercept = 0.36, linetype = "dotted", colour = nc_pal[["rule"]], linewidth = 0.35) +
  annotate("text", x = 2.0, y = -0.22, hjust = 0,
           label = jpn_ann_lbl,
           family = nc_font, fontface = "italic", size = 4.9 / ggplot2::.pt,
           colour = nc_pal[["navy"]]) +
  scale_fill_manual(
    name = NULL,
    values = setNames(
      c(nc_pal[["orange"]], nc_pal[["teal"]], nc_pal[["blue"]]),
      c(chn_grp_lbl, "External serology cohorts", "Other 2023/24-peak countries")
    )
  ) +
  scale_x_continuous(
    limits = c(0, 114),
    breaks = seq(0, 100, 25),
    labels = c("0%", "\u221225%", "\u221250%", "\u221275%", "\u2212100%"),
    expand = c(0, 0)
  ) +
  scale_y_continuous(
    limits = c(-0.95, 12.6),
    breaks = 1:12,
    labels = levels(who_col$country_fac),
    expand = c(0, 0)
  ) +
  labs(x = "2025 statutory reduction from resurgence peak", y = NULL) +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 5.5),
    axis.text.y = element_text(size = 5.9)
  ) +
  guides(fill = guide_legend(nrow = 2))

fig6_full <- (nc_tag_panel(p6a, "a") | nc_tag_panel(p6b, "b")) /
             (nc_tag_panel(p6c, "c") | nc_tag_panel(p6d, "d")) +
  plot_layout(heights = c(1.02, 0.98), widths = c(0.98, 1.02))

qa_fig6 <- nc_save_figure(fig6_full, "Fig6_Independent_External_Validation", out_dir, width_mm = 180, height_mm = 164)
write_tsv(qa_fig6, file.path(root, "results/nc_tables/nc_fig_6_qa.tsv"))
cat("[NC-Fig 6] Completed rendering and physical-mm QA audit.\n")
