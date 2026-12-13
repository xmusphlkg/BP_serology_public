#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 5 (File stem: Fig6_Independent_External_Validation):
#   Cross-National Cohorts, Yiwu Active Surveillance, Japan 5-Wave NESVPD
#   & 15-Country Global Surge–Collapse Phase Portrait (7 Panels a–g, 236 x 138 mm)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

nld_mo   <- nc_read("nc",  "u05_netherlands_monthly_fit_2010_2025.csv")
nld_sum  <- nc_read("nc",  "u05_netherlands_ridge_transfer_summary.csv")
nld_long <- nc_read("nc",  "u05_netherlands_longitudinal_5wave_validation.csv")
nld_est  <- nc_read("nc",  "u05_netherlands_estimator_vs_longitudinal_truth.csv")
yiwu_df  <- nc_read("nc",  "u05_yiwu_active_surveillance_validation.csv")
who_df   <- nc_read("tab", "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv")
jpn_sero <- nc_read("tab", "nc_extval_japan_nesvpd_2008_2025.csv")
intl_df  <- nc_read("nc",  "fig_ext_vancouver_korea_cohorts.csv")

# --- Panel 5a: Netherlands 2010–2025 Frozen-Ridge Transfer & 2025 Collapse ----
nld_pop_2024 <- 17941100
mo_agg <- nld_mo |>
  group_by(year, month, cal_yr_mid) |>
  summarise(
    obs_rate  = pmax(first(obs_rivm_cases) * 12 / nld_pop_2024 * 1e5, 0.08),
    pred_mean = mean(pred_nb2_cases) * 12 / nld_pop_2024 * 1e5,
    inf_mean  = mean(inferred_true_inf_rate_100k_yr),
    inf_lo    = min(inferred_true_inf_rate_100k_yr),
    inf_hi    = max(inferred_true_inf_rate_100k_yr),
    .groups   = "drop"
  )

nld_2025_obs <- who_df |> filter(iso3 == "NLD") |> pull(cases_2025)
pt_2025 <- tibble(
  cal_yr_mid = 2025.45,
  obs_25     = nld_2025_obs[1] / nld_pop_2024 * 1e5,
  pred_25    = mean(nld_sum$pred_cases_2025_out_of_sample) / nld_pop_2024 * 1e5
)

waves_5a <- nld_long |>
  filter(record_type == "longitudinal_wave_all_ages", ridge_rank == 1) |>
  mutate(
    dur_yr   = c(0.42, 0.58, 0.42, 0.50),
    ann_rate = (obs_weighted_pct / 100) / dur_yr * 1e5,
    ann_lo   = pmax((obs_ci95_lo_pct / 100) / dur_yr * 1e5, 80),
    ann_hi   = (obs_ci95_hi_pct / 100) / dur_yr * 1e5
  )

ymax_5a <- max(42000, max(c(mo_agg$inf_hi, waves_5a$ann_hi), na.rm = TRUE) * 2.5)
lvls_5a <- c("Ridge inf.", "PIENTER", "NB2 fit", "Obs.")

p5a <- ggplot() +
  annotate("rect", xmin = 2020.18, xmax = 2022.50, ymin = 0.06, ymax = ymax_5a, fill = nc_pal[["tint_blue"]], alpha = 0.55) +
  annotate("rect", xmin = 2024.96, xmax = 2026.00, ymin = 0.06, ymax = ymax_5a, fill = nc_pal[["tint_grn"]],  alpha = 0.60) +
  geom_ribbon(data = mo_agg, aes(x = cal_yr_mid, ymin = inf_lo, ymax = inf_hi), fill = nc_pal[["blue"]], alpha = 0.18) +
  geom_line(data = mo_agg, aes(x = cal_yr_mid, y = inf_mean, colour = lvls_5a[1]), linewidth = 0.80, linetype = "solid") +
  geom_point(data = mo_agg, aes(x = cal_yr_mid, y = obs_rate, colour = lvls_5a[4]),
             shape = 21, size = 0.88, stroke = 0.32, fill = "white", alpha = 0.80) +
  geom_line(data = mo_agg, aes(x = cal_yr_mid, y = pred_mean, colour = lvls_5a[3]), linewidth = 0.76, linetype = "solid") +
  geom_errorbar(data = waves_5a, aes(x = mid_year, ymin = ann_lo, ymax = ann_hi),
                width = 0.14, colour = nc_pal[["teal"]], linewidth = 0.40) +
  geom_point(data = waves_5a, aes(x = mid_year, y = ann_rate, colour = lvls_5a[2]), shape = 17, size = 1.65) +
  geom_segment(data = pt_2025, aes(x = 2024.95, xend = cal_yr_mid, y = tail(mo_agg$pred_mean, 1), yend = pred_25),
               linetype = "solid", colour = nc_pal[["orange"]], linewidth = 0.68, alpha = 0.85) +
  geom_point(data = pt_2025, aes(x = cal_yr_mid, y = pred_25),
             shape = 21, size = 1.6, fill = nc_pal[["orange"]], colour = "white", stroke = 0.36) +
  geom_point(data = pt_2025, aes(x = cal_yr_mid, y = obs_25),
             shape = 23, size = 1.9, fill = "#F4C542", colour = "#141D24", stroke = 0.52) +
  scale_colour_manual(name = "Series:", breaks = lvls_5a,
                      values = setNames(c(nc_pal[["blue"]], nc_pal[["teal"]], nc_pal[["orange"]], nc_pal[["slate"]]), lvls_5a)) +
  scale_x_continuous(limits = c(2010, 2026.0), breaks = seq(2010, 2025, 3), expand = c(0.01, 0.01)) +
  scale_y_log10(limits = c(0.06, ymax_5a), breaks = c(0.1, 1, 10, 100, 1000, 10000),
                labels = c("0.1", "1", "10", "100", "1k", "10k"), expand = c(0, 0)) +
  labs(x = "Calendar year (Netherlands)", y = "Rate (/100k/yr, log)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.2, txt_sz = 4.5, title_sz = 4.6, sp_x = 0.72) +
  guides(colour = guide_legend(
    nrow = 1, title.position = "left",
    override.aes = list(linetype = c("solid", "blank", "solid", "blank"),
                        shape = c(NA, 17, NA, 21), size = c(0, 1.5, 0, 1.2), fill = "white")
  ))

# --- Panel 5b: Dutch 5-Wave Longitudinal Truth vs Transfer (Dodged, Zero Interval Overlap) ---
wave_order <- c(
  "Wave 1->2 (Nov 2022 - Apr 2023)", "Wave 2->3 (Apr 2023 - Nov 2023)",
  "Wave 3->4 (Nov 2023 - Apr 2024)", "Wave 4->5 (Apr 2024 - Oct 2024)",
  "Cumulative 2-yr (Nov 2022 - Oct 2024)"
)
w_all <- nld_long |>
  filter(record_type %in% c("longitudinal_wave_all_ages", "longitudinal_2yr_cumulative")) |>
  group_by(survey_label, obs_weighted_pct, obs_ci95_lo_pct, obs_ci95_hi_pct) |>
  summarise(pred_mean = mean(pred_shedding_inf_pct), pred_lo = min(pred_shedding_inf_pct),
            pred_hi = max(pred_shedding_inf_pct), .groups = "drop") |>
  mutate(ord = match(survey_label, wave_order)) |>
  arrange(ord) |>
  mutate(short_lbl = factor(c("W1\u20132", "W2\u20133", "W3\u20134", "W4\u20135", "2-yr"),
                            levels = c("W1\u20132", "W2\u20133", "W3\u20134", "W4\u20135", "2-yr")))

w_long_5b <- bind_rows(
  w_all |> transmute(short_lbl, src = "Observed", val = obs_weighted_pct, lo = obs_ci95_lo_pct, hi = obs_ci95_hi_pct),
  w_all |> transmute(short_lbl, src = "Transfer", val = pred_mean,        lo = pred_lo,         hi = pred_hi)
) |> mutate(src = factor(src, levels = c("Observed", "Transfer")))

y_brk_5b <- pretty(c(0, max(w_long_5b$hi, na.rm = TRUE)), n = 4)

p5b <- ggplot(w_long_5b, aes(x = short_lbl, y = val, fill = src)) +
  geom_vline(xintercept = 4.5, linetype = "solid", colour = nc_pal[["grid_soft"]], linewidth = 0.36) +
  geom_col(position = position_dodge(width = 0.72), width = 0.62, alpha = 0.82) +
  geom_errorbar(aes(ymin = lo, ymax = hi, colour = src),
                position = position_dodge(width = 0.72), width = 0.18, linewidth = 0.40, show.legend = FALSE) +
  scale_fill_manual(name = "Dutch cohort:", values = c("Observed" = "#9AA8B4", "Transfer" = nc_pal[["blue"]])) +
  scale_colour_manual(values = c("Observed" = nc_pal[["ink"]], "Transfer" = nc_pal[["navy"]])) +
  scale_y_continuous(breaks = y_brk_5b, limits = range(y_brk_5b), expand = c(0, 0)) +
  labs(x = NULL, y = "All-age (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.5, title_sz = 4.6, sp_x = 0.5) +
  theme(axis.text.x = element_text(size = 4.9), plot.margin = margin(2.0, 2.6, 0.8, 2.2, unit = "mm")) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 5c: Dutch 6–18 y Resurgence Estimator Comparison (Separate Tag c) ---
est_6_18 <- bind_rows(
  nld_est |> filter(grepl("Constant steady-state PPV", estimator))     |> mutate(short_base = "Constant PPV",  col = nc_pal[["purple"]]),
  nld_est |> filter(grepl("Classical static serocatalytic", estimator)) |> mutate(short_base = "Static cutoff", col = nc_pal[["orange"]]),
  nld_est |> filter(grepl("Frozen-immunology Lagrangian", estimator))  |> mutate(short_base = "Transfer",      col = nc_pal[["blue"]]),
  nld_est |> filter(grepl("Direct 5-wave longitudinal", estimator))    |> mutate(short_base = "Longitudinal",  col = nc_pal[["teal"]])
) |> mutate(method = factor(short_base, levels = short_base), rate_12m = est_resurgence_12m_pct)

x_brk_5c <- pretty(c(0, max(est_6_18$rate_12m, na.rm = TRUE)), n = 4)

p5c <- ggplot(est_6_18, aes(x = rate_12m, y = method)) +
  geom_col(aes(fill = I(col)), width = 0.58, alpha = 0.88) +
  scale_x_continuous(breaks = x_brk_5c, limits = range(x_brk_5c), expand = c(0, 0)) +
  labs(x = "6\u201318 y resurgence (%/yr)", y = NULL) +
  nc_theme() +
  theme(axis.text.y = element_text(size = 5.1), plot.margin = margin(1.0, 2.6, 2.0, 2.2, unit = "mm"))

# --- Panel 5d: Held-Out Yiwu Active Community Surveillance (N = 1.86M) --------
yw_ridge <- yiwu_df |> filter(regime_group == "confidence_ridge") |> arrange(grid_rank)
yw_eta0  <- yiwu_df |> filter(regime_group == "rejected_zero_boosting")

yw_comp <- tibble(
  stratum  = factor(c("20\u201359 y", "6\u201319 y", "All ages", "1\u20135 y"),
                    levels = c("20\u201359 y", "6\u201319 y", "All ages", "1\u20135 y")),
  obs_val  = c(yw_ridge$obs_yiwu_20_59y_per_100k[1], yw_ridge$obs_yiwu_6_19y_per_100k[1],
               yw_ridge$obs_yiwu_all_age_per_100k[1], yw_ridge$obs_yiwu_1_5y_per_100k[1]),
  obs_lo   = c(6.3, 331.2, 91.7, 640.0),
  obs_hi   = c(17.7, 828.6, 126.4, 1140.0),
  mle_val  = c(yw_ridge$pred_adult_18_64y_sym_per_100k[1], yw_ridge$pred_school_adol_5_17y_sym_per_100k[1],
               yw_ridge$pred_all_age_sym_per_100k[1], yw_ridge$pred_child_1_4y_sym_per_100k[1]),
  rdg_lo   = c(min(yw_ridge$pred_adult_18_64y_sym_per_100k), min(yw_ridge$pred_school_adol_5_17y_sym_per_100k),
               min(yw_ridge$pred_all_age_sym_per_100k), min(yw_ridge$pred_child_1_4y_sym_per_100k)),
  rdg_hi   = c(max(yw_ridge$pred_adult_18_64y_sym_per_100k), max(yw_ridge$pred_school_adol_5_17y_sym_per_100k),
               max(yw_ridge$pred_all_age_sym_per_100k), max(yw_ridge$pred_child_1_4y_sym_per_100k)),
  eta0_val = c(yw_eta0$pred_adult_18_64y_sym_per_100k[1], yw_eta0$pred_school_adol_5_17y_sym_per_100k[1],
               yw_eta0$pred_all_age_sym_per_100k[1], yw_eta0$pred_child_1_4y_sym_per_100k[1]),
  y = 1:4
)

lvls_5d <- c("Active", "Ridge", "No boost")
p5d <- ggplot(yw_comp) +
  geom_errorbar(aes(xmin = obs_lo, xmax = obs_hi, y = y + 0.16, colour = lvls_5d[1]),
                orientation = "y", width = 0.12, linewidth = 0.44) +
  geom_point(aes(x = obs_val, y = y + 0.16, colour = lvls_5d[1], shape = lvls_5d[1]), size = 1.75) +
  geom_errorbar(aes(xmin = rdg_lo, xmax = rdg_hi, y = y - 0.02, colour = lvls_5d[2]),
                orientation = "y", width = 0.12, linewidth = 0.46) +
  geom_point(aes(x = mle_val, y = y - 0.02, colour = lvls_5d[2], shape = lvls_5d[2]), size = 1.75) +
  geom_point(aes(x = eta0_val, y = y - 0.20, colour = lvls_5d[3], shape = lvls_5d[3]), size = 1.75) +
  scale_colour_manual(name = "Yiwu:", breaks = lvls_5d, values = setNames(c(nc_pal[["ink"]], nc_pal[["teal"]], nc_pal[["orange"]]), lvls_5d)) +
  scale_shape_manual(name = "Yiwu:", breaks = lvls_5d, values = setNames(c(16, 17, 4), lvls_5d)) +
  scale_x_log10(limits = c(4.5, 1900), breaks = c(10, 100, 1000), labels = c("10", "100", "1,000"), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.45, 4.48), breaks = 1:4, labels = levels(yw_comp$stratum), expand = c(0, 0)) +
  labs(x = "Yiwu (/100k/yr, log)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, txt_sz = 4.4, title_sz = 4.5, sp_x = 0.4) +
  theme(axis.text.y = element_text(size = 5.2)) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"),
         shape  = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 5e: Japan 17-Yr 5-Wave NESVPD Serosurveys & 2026 Collapse ----------
jpn_lvls_5e <- c("5\u20139 y", "10\u201317 y", "\u22655 y")
jpn_lines <- bind_rows(
  jpn_sero |> filter(age_group %in% c("5-9y", "10-17y")) |>
    transmute(year, pos_pct = ge100_pct, grp = ifelse(age_group == "5-9y", jpn_lvls_5e[1], jpn_lvls_5e[2])),
  jpn_sero |> filter(!age_group %in% c("0y", "1-4y")) |>
    group_by(year) |> summarise(pos_pct = sum(ge100) / sum(n_tot) * 100, .groups = "drop") |>
    mutate(grp = jpn_lvls_5e[3])
) |> mutate(grp = factor(grp, levels = jpn_lvls_5e))

jpn_cases <- tibble(
  year  = c(2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026),
  cases = c(11190, 16845, 2938, 752, 505, 860, 4095, 89387, 5206)
)
scale_jpn <- 90000 / 10.2

p5e <- ggplot() +
  annotate("rect", xmin = 2020.2,  xmax = 2024.3,  ymin = 0, ymax = 11.0, fill = nc_pal[["tint_blue"]], alpha = 0.55) +
  annotate("rect", xmin = 2025.45, xmax = 2026.55, ymin = 0, ymax = 11.0, fill = nc_pal[["tint_grn"]],  alpha = 0.65) +
  geom_col(data = jpn_cases, aes(x = year, y = cases / scale_jpn), fill = nc_pal[["slate"]], width = 0.62, alpha = 0.28) +
  geom_line(data = jpn_lines, aes(x = year, y = pos_pct, colour = grp), linewidth = 0.80, linetype = "solid") +
  geom_point(data = jpn_lines, aes(x = year, y = pos_pct, colour = grp, shape = grp), size = 1.60, fill = "white", stroke = 0.50) +
  scale_colour_manual(name = "Age:", values = setNames(c(nc_pal[["orange"]], nc_pal[["teal"]], nc_pal[["blue"]]), jpn_lvls_5e)) +
  scale_shape_manual(name = "Age:", values = setNames(c(16, 17, 21), jpn_lvls_5e)) +
  scale_x_continuous(breaks = c(2008, 2013, 2018, 2023, 2026), labels = c("'08", "'13", "'18", "'23", "'26"),
                     limits = c(2007.2, 2026.7), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 11.0), breaks = seq(0, 10, 5), expand = c(0, 0),
                     name = "Japan \u2265100 (%)",
                     sec.axis = sec_axis(~ . * scale_jpn / 1000, name = "Cases (\u00d71k)", breaks = c(0, 45, 90))) +
  labs(x = "Year (Japan)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.5, title_sz = 4.6, sp_x = 0.45) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"),
         shape  = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 5f: Cross-Regional Replication (Non-Overlapping Dodged Canada Bar/GMC + pretty() Y) ---
f5f_lvls  <- c("Canada", "S. Korea")
x_lvls_5f <- c("'21", "'22", "'23", "1\u20135", "6\u201310", "11\u201320", "\u226521")

can_bars <- intl_df |> filter(metric_type == "paired_seroconv_100py") |>
  transmute(sub = factor(f5f_lvls[1], levels = f5f_lvls), x_fac = factor(c("'22", "'23"), levels = x_lvls_5f),
            y = value, lo = ci95_lo, hi = ci95_hi, ser = "Paired (/100 py)")

kor_bars <- intl_df |> filter(metric_type == "euroimmun_age_pos_pct") |>
  transmute(sub = factor(f5f_lvls[2], levels = f5f_lvls), x_fac = factor(c("1\u20135", "6\u201310", "11\u201320", "\u226521"), levels = x_lvls_5f),
            y = value, lo = ci95_lo, hi = ci95_hi, ser = "Euroimmun (%)")

van_line <- intl_df |> filter(metric_type == "xsec_gmc_iu_ml") |>
  transmute(sub = factor(f5f_lvls[1], levels = f5f_lvls), x_fac = factor(c("'21", "'22", "'23"), levels = x_lvls_5f),
            y = value, lo = ci95_lo, hi = ci95_hi, ser = "GMC (IU/mL)")

x_anchor_5f <- tibble(sub = factor(c(rep(f5f_lvls[1], 3), rep(f5f_lvls[2], 4)), levels = f5f_lvls),
                      x_fac = factor(x_lvls_5f, levels = x_lvls_5f), y = 0)

y_brk_5f <- pretty(c(0, max(c(can_bars$hi, kor_bars$hi, van_line$hi, 19.6), na.rm = TRUE)), n = 4)

p5f <- ggplot() +
  geom_blank(data = x_anchor_5f, aes(x = x_fac, y = y)) +
  geom_hline(data = tibble(sub = factor(f5f_lvls[2], levels = f5f_lvls), yint = 19.6),
             aes(yintercept = yint), linetype = "solid", colour = nc_pal[["purple"]], linewidth = 0.52) +
  # Canada Paired bars & CIs nudged left (-0.17); GMC line, CIs & points nudged right (+0.17) -> ZERO overlap!
  geom_col(data = can_bars, aes(x = x_fac, y = y, fill = ser),
           position = position_nudge(x = -0.17), width = 0.30, alpha = 0.84) +
  geom_errorbar(data = can_bars, aes(x = x_fac, ymin = lo, ymax = hi),
                position = position_nudge(x = -0.17), width = 0.11, colour = "#8F2D1E", linewidth = 0.36) +
  geom_errorbar(data = van_line, aes(x = x_fac, ymin = lo, ymax = hi),
                position = position_nudge(x = 0.17), width = 0.11, colour = nc_pal[["navy"]], linewidth = 0.36) +
  geom_line(data = van_line, aes(x = x_fac, y = y, colour = ser, group = 1),
            position = position_nudge(x = 0.17), linewidth = 0.82, linetype = "solid") +
  geom_point(data = van_line, aes(x = x_fac, y = y, colour = ser),
             position = position_nudge(x = 0.17), shape = 21, fill = "white", size = 1.55, stroke = 0.52) +
  # S. Korea centered bars & CIs
  geom_col(data = kor_bars, aes(x = x_fac, y = y, fill = ser), width = 0.54, alpha = 0.86) +
  geom_errorbar(data = kor_bars, aes(x = x_fac, ymin = lo, ymax = hi),
                width = 0.14, colour = nc_pal[["ink"]], linewidth = 0.34) +
  facet_wrap(~ sub, scales = "free_x") +
  scale_fill_manual(name = "Metric:", values = c("Paired (/100 py)" = nc_pal[["orange"]], "Euroimmun (%)" = nc_pal[["teal"]])) +
  scale_colour_manual(name = NULL, values = c("GMC (IU/mL)" = nc_pal[["blue"]])) +
  scale_y_continuous(breaks = y_brk_5f, limits = range(y_brk_5f), expand = c(0, 0)) +
  labs(x = "Wave or age (y)", y = "Rate / GMC / %") +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, txt_sz = 4.3, title_sz = 4.4, sp_x = 0.4) +
  theme(axis.text.x = element_text(size = 4.6, angle = 20, hjust = 1),
        strip.text = element_text(size = 5.0, face = "bold", margin = margin(1.2, 1.5, 1.2, 1.5)),
        panel.spacing = grid::unit(1.8, "mm")) +
  guides(fill = guide_legend(order = 1, nrow = 1, title.position = "left"),
         colour = guide_legend(order = 2, nrow = 1))

# --- Panel 5g: 2D 15-Country Global Surge-Collapse Phase Portrait -------------
sync_14 <- who_df |>
  filter(iso3 != "JPN") |>
  transmute(
    iso3,
    lbl        = recode(iso3, "GBR" = "UK", "KOR" = "KOR", "CHN" = "CHN", "NLD" = "NLD",
                        "ESP" = "ESP", "ITA" = "ITA", "DNK" = "DNK", "CAN" = "CAN",
                        "CZE" = "CZE", "AUT" = "AUT", "FIN" = "FIN", "DEU" = "DEU",
                        "NOR" = "NOR", "AUS" = "AUS"),
    surge_x    = peak_over_2019_ratio,
    post_y     = pmax(1 + change_2025_vs_23_24_peak_pct / 100, 0.015),
    peak_cases = peak_23_24_cases,
    grp = factor(case_when(
      iso3 == "CHN" ~ "China",
      iso3 %in% c("NLD", "CAN", "KOR", "NOR") ~ "Cohort",
      TRUE ~ "WHO JRF"
    ), levels = c("China", "Cohort", "WHO JRF", "Japan"))
  )

jpn_row <- who_df |> filter(iso3 == "JPN")
jpn_pts <- tibble(
  iso3       = c("JPN25", "JPN26"),
  lbl        = c("JPN '25", "JPN '26"),
  surge_x    = c(jpn_row$peak_over_2019_ratio[1], jpn_row$cases_2025[1] / jpn_row$cases_2019[1]),
  post_y     = c(jpn_row$cases_2025[1] / jpn_row$cases_2024[1], 5206 / 89387),
  peak_cases = c(jpn_row$cases_2024[1], jpn_row$cases_2025[1]),
  grp        = factor("Japan", levels = c("China", "Cohort", "WHO JRF", "Japan"))
)

phase_15 <- bind_rows(sync_14, jpn_pts)

lbl_spec_5g <- tibble(
  iso3 = c("CHN", "NLD", "KOR", "GBR", "DNK", "CZE", "AUS", "DEU", "JPN25", "JPN26"),
  dx   = c(1.25,  0.80,  0.76,  1.26,  0.78,  1.25,  1.26,  0.76,  1.28,    0.72),
  dy   = c(0.84,  0.76,  1.38,  0.68,  1.25,  1.28,  1.22,  1.26,  0.82,    0.74),
  hj   = c(0,     1,     1,     0,     1,     0,     0,     1,     0,       1)
) |> inner_join(phase_15, by = "iso3")

med_collapse_y <- median(sync_14$post_y)

p5g <- ggplot(phase_15, aes(x = surge_x, y = post_y)) +
  annotate("rect", xmin = 0.16, xmax = 145, ymin = 1.0,   ymax = 42,   fill = nc_pal[["tint_red"]], alpha = 0.42) +
  annotate("rect", xmin = 1.0,  xmax = 145, ymin = 0.012, ymax = 0.55, fill = nc_pal[["tint_grn"]], alpha = 0.65) +
  geom_hline(yintercept = 1.0, linetype = "solid", colour = "#BFC9D1", linewidth = 0.44) +
  geom_vline(xintercept = 1.0, linetype = "solid", colour = "#BFC9D1", linewidth = 0.44) +
  geom_hline(yintercept = med_collapse_y, linetype = "solid", colour = "#98C4AE", linewidth = 0.38) +
  annotate(
    "segment",
    x = jpn_pts$surge_x[1] * 1.15, y = jpn_pts$post_y[1] * 0.74,
    xend = jpn_pts$surge_x[2] * 0.86, yend = jpn_pts$post_y[2] * 1.38,
    colour = nc_pal[["purple"]], linewidth = 0.74,
    arrow = arrow(length = grid::unit(1.5, "mm"), type = "closed")
  ) +
  geom_point(aes(fill = grp, size = log10(pmax(peak_cases, 1000))),
             shape = 21, colour = "#141D24", stroke = 0.46, alpha = 0.92) +
  geom_text(
    data = lbl_spec_5g,
    aes(x = surge_x * dx, y = post_y * dy, label = lbl, hjust = hj, colour = grp),
    family = nc_font, fontface = ifelse(lbl_spec_5g$iso3 %in% c("CHN", "JPN25", "JPN26"), "bold", "plain"),
    size = 4.3 / ggplot2::.pt, show.legend = FALSE
  ) +
  scale_fill_manual(name = "Group:", values = c("China" = nc_pal[["orange"]], "Cohort" = nc_pal[["teal"]],
                                                "WHO JRF" = nc_pal[["blue"]], "Japan" = nc_pal[["purple"]])) +
  scale_colour_manual(values = c("China" = nc_pal[["orange"]], "Cohort" = nc_pal[["teal"]],
                                 "WHO JRF" = nc_pal[["navy"]], "Japan" = nc_pal[["purple"]]), guide = "none") +
  scale_size_continuous(range = c(1.5, 3.0), guide = "none") +
  scale_x_log10(limits = c(0.16, 145), breaks = c(0.25, 1, 4, 16, 64),
                labels = c("0.25\u00d7", "1\u00d7", "4\u00d7", "16\u00d7", "64\u00d7"), expand = c(0, 0)) +
  scale_y_log10(limits = c(0.012, 42), breaks = c(0.02, 0.1, 0.5, 1, 10),
                labels = c("\u221298%", "\u221290%", "\u221250%", "0%", "+900%"), expand = c(0, 0)) +
  labs(x = "Peak / 2019 surge ratio (log)", y = "Next-year change (log)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, txt_sz = 4.4, title_sz = 4.5, sp_x = 0.4) +
  guides(fill = guide_legend(nrow = 1, title.position = "left", override.aes = list(size = 1.9)))

# --- Assemble Asymmetric 12-Col x 4-Row Wide Mosaic (7 Panels a–g) ------------
fig5_full <- nc_mosaic(
  panels = list(a = p5a, b = p5b, c = p5c, d = p5d, e = p5e, f = p5f, g = p5g),
  design = c(
    area(1, 1, 2, 5),
    area(1, 6, 1, 9),
    area(2, 6, 2, 9),
    area(1, 10, 2, 12),
    area(3, 1, 4, 4),
    area(3, 5, 4, 8),
    area(3, 9, 4, 12)
  ),
  free_types = rep("label", 7),
  heights    = c(1.06, 0.94, 1.00, 1.00)
)

nc_save_figure(fig5_full, "Fig6_Independent_External_Validation", width_mm = 236, height_mm = 138)
