#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 5 (File stem: Fig5_Independent_External_Validation):
#   Cross-National Cohorts, Yiwu Active Surveillance, Japan 5-Wave NESVPD
#   & 15-Country Global Surge–Collapse Phase Portrait (7 Panels a–g, 236 x 154 mm)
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

col_pienter  <- "#0E8388"
col_transfer <- "#2B6CB0"

# --- Panel 5a: Netherlands 2010–2025 Frozen-Ridge Transfer & 2025 Collapse ----
nld_pop_2024 <- 17941100
nld_r1 <- nld_mo |> filter(ridge_rank == 1)
kap_nld <- exp(stats::optimize(
  function(lk) sum(stats::dnbinom(nld_r1$obs_rivm_cases, mu = pmax(nld_r1$pred_nb2_cases, 1e-6), size = exp(lk), log = TRUE)),
  interval = c(-3, 5), maximum = TRUE
)$maximum)

mo_agg <- nld_mo |>
  group_by(year, month, cal_yr_mid) |>
  summarise(
    obs_rate   = first(obs_rivm_cases) * 12 / nld_pop_2024 * 1e5,
    pred_cases = mean(pred_nb2_cases),
    pred_min_c = min(pred_nb2_cases),
    pred_max_c = max(pred_nb2_cases),
    pred_mean  = pred_cases * 12 / nld_pop_2024 * 1e5,
    cv_nb      = sqrt(1.0 / pmax(pred_cases, 1.0) + 1.0 / kap_nld),
    pred_lo    = (pred_min_c * 12 / nld_pop_2024 * 1e5) * exp(-1.96 * cv_nb),
    pred_hi    = (pred_max_c * 12 / nld_pop_2024 * 1e5) * exp( 1.96 * cv_nb),
    inf_mean   = mean(inferred_true_inf_rate_100k_yr),
    inf_lo     = min(inferred_true_inf_rate_100k_yr),
    inf_hi     = max(inferred_true_inf_rate_100k_yr),
    .groups    = "drop"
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
    dur_yr     = c(0.42, 0.58, 0.42, 0.50),
    p_w        = obs_weighted_pct / 100,
    se_w       = ((obs_ci95_hi_pct - obs_weighted_pct) / 100) / 1.959964,
    lo_eff_pct = ifelse(obs_ci95_lo_pct > 0, obs_ci95_lo_pct,
                        stats::plogis(stats::qlogis(p_w) - 1.959964 * se_w / (p_w * (1 - p_w))) * 100),
    ann_rate   = (obs_weighted_pct / 100) / dur_yr * 1e5,
    ann_lo     = (lo_eff_pct / 100) / dur_yr * 1e5,
    ann_hi     = (obs_ci95_hi_pct / 100) / dur_yr * 1e5
  )

lvls_5a  <- c("Inferred infections", "PIENTER", "NB2 fit", "Observed")
x_brk_5a <- seq(2010, 2026, 2)
y_brk_5a <- c(0.01, 0.1, 1, 10, 100, 1000, 10000, 100000)

p5a <- ggplot() +
  annotate("rect", xmin = 2020.18, xmax = 2022.50, ymin = min(y_brk_5a), ymax = max(y_brk_5a), fill = nc_pal[["tint_blue"]], alpha = 0.55) +
  annotate("rect", xmin = 2024.96, xmax = 2026.00, ymin = min(y_brk_5a), ymax = max(y_brk_5a), fill = nc_pal[["tint_grn"]],  alpha = 0.60) +
  geom_ribbon(data = mo_agg, aes(x = cal_yr_mid, ymin = inf_lo, ymax = inf_hi), fill = nc_sem[["true_inf"]], alpha = 0.18) +
  geom_ribbon(data = mo_agg, aes(x = cal_yr_mid, ymin = pred_lo, ymax = pred_hi), fill = nc_sem[["nb2_fit"]], alpha = 0.16) +
  geom_line(data = mo_agg, aes(x = cal_yr_mid, y = inf_mean, colour = lvls_5a[1]), linewidth = 0.80, linetype = "solid") +
  geom_point(data = mo_agg, aes(x = cal_yr_mid, y = obs_rate, colour = lvls_5a[4]),
             shape = 21, size = 0.88, stroke = 0.32, fill = "white", alpha = 0.80) +
  geom_line(data = mo_agg, aes(x = cal_yr_mid, y = pred_mean, colour = lvls_5a[3]), linewidth = 0.76, linetype = "solid") +
  geom_errorbar(data = waves_5a, aes(x = mid_year, ymin = ann_lo, ymax = ann_hi),
                width = 0.14, colour = col_pienter, linewidth = 0.40) +
  geom_point(data = waves_5a, aes(x = mid_year, y = ann_rate, colour = lvls_5a[2]), shape = 17, size = 1.65) +
  geom_segment(data = pt_2025, aes(x = 2024.95, xend = cal_yr_mid, y = tail(mo_agg$pred_mean, 1), yend = pred_25),
               linetype = "solid", colour = nc_sem[["nb2_fit"]], linewidth = 0.68, alpha = 0.85) +
  geom_point(data = pt_2025, aes(x = cal_yr_mid, y = pred_25),
             shape = 21, size = 1.6, fill = nc_sem[["nb2_fit"]], colour = "white", stroke = 0.36) +
  geom_point(data = pt_2025, aes(x = cal_yr_mid, y = obs_25),
             shape = 23, size = 1.85, fill = "#F4C542", colour = "#141D24", stroke = 0.45) +
  scale_colour_manual(name = "Series:", breaks = lvls_5a,
                      values = setNames(c(nc_sem[["true_inf"]], col_pienter, nc_sem[["nb2_fit"]], "#4A5568"), lvls_5a)) +
  scale_x_continuous(breaks = x_brk_5a, limits = range(x_brk_5a), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_5a,
                labels = c("0.01", "0.1", "1", "10", "100", "1,000", "10,000", "100,000"),
                limits = range(y_brk_5a), expand = c(0, 0)) +
  labs(x = "Calendar year (Netherlands)", y = "Rate (per 100,000/year, log)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, sp_x = 1.2) +
  guides(colour = guide_legend(
    nrow = 1, byrow = TRUE, title.position = "left",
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
  mutate(short_lbl = factor(c("Waves\n1\u20132", "Waves\n2\u20133", "Waves\n3\u20134", "Waves\n4\u20135", "2-year"),
                            levels = c("Waves\n1\u20132", "Waves\n2\u20133", "Waves\n3\u20134", "Waves\n4\u20135", "2-year")))

w_long_5b <- bind_rows(
  w_all |> transmute(short_lbl, src = "PIENTER",  val = obs_weighted_pct, lo = obs_ci95_lo_pct, hi = obs_ci95_hi_pct),
  w_all |> transmute(short_lbl, src = "Transfer", val = pred_mean,        lo = pred_lo,         hi = pred_hi)
) |> mutate(src = factor(src, levels = c("PIENTER", "Transfer")))

y_brk_5b <- pretty(c(0, max(w_long_5b$hi, na.rm = TRUE)), n = 4)

p5b <- ggplot(w_long_5b, aes(x = short_lbl, y = val, fill = src)) +
  geom_vline(xintercept = 4.5, linetype = "solid", colour = nc_pal[["grid_soft"]], linewidth = 0.36) +
  geom_col(position = position_dodge(width = 0.72), width = 0.62, alpha = 0.84) +
  geom_errorbar(aes(ymin = lo, ymax = hi, colour = src),
                position = position_dodge(width = 0.72), width = 0.18, linewidth = 0.40, show.legend = FALSE) +
  scale_fill_manual(name = "Dutch cohort:", values = c("PIENTER" = col_pienter, "Transfer" = col_transfer)) +
  scale_colour_manual(values = c("PIENTER" = "#085457", "Transfer" = "#173F6B")) +
  scale_y_continuous(breaks = y_brk_5b, limits = range(y_brk_5b), expand = c(0, 0)) +
  labs(x = NULL, y = "All-age incidence (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, sp_x = 1.2) +
  theme(axis.text.x = element_text(lineheight = 0.90),
        plot.margin = margin(2.0, 2.6, 0.8, 2.2, unit = "mm")) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 5c: Dutch 6–18 y Resurgence Estimator Comparison (patchwork::free) --
est_6_18 <- bind_rows(
  nld_est |> filter(grepl("Constant steady-state PPV", estimator))     |> mutate(short_base = "Fixed PPV",      col = nc_sem[["est_fppv"]]),
  nld_est |> filter(grepl("Classical static serocatalytic", estimator)) |> mutate(short_base = "Static formula", col = nc_sem[["est_static"]]),
  nld_est |> filter(grepl("Frozen-immunology Lagrangian", estimator))  |> mutate(short_base = "Transfer",       col = col_transfer),
  nld_est |> filter(grepl("Direct 5-wave longitudinal", estimator))    |> mutate(short_base = "Longitudinal",   col = col_pienter)
) |> mutate(method = factor(short_base, levels = short_base), rate_12m = est_resurgence_12m_pct)

x_brk_5c <- pretty(c(0, max(est_6_18$rate_12m, na.rm = TRUE)), n = 4)

p5c <- ggplot(est_6_18, aes(x = rate_12m, y = method)) +
  geom_col(aes(fill = I(col)), width = 0.58, alpha = 0.88) +
  scale_x_continuous(breaks = x_brk_5c, limits = range(x_brk_5c), expand = c(0, 0)) +
  labs(x = "6\u201318 years resurgence (%/year)", y = NULL) +
  nc_theme() +
  theme(plot.margin = margin(1.0, 2.6, 2.0, 2.2, unit = "mm"))

# --- Panel 5d: Held-Out Yiwu Active Community Surveillance (1-Row Legend) -----
yw_ridge <- yiwu_df |> filter(regime_group == "confidence_ridge") |> arrange(grid_rank)
yw_eta0  <- yiwu_df |> filter(regime_group == "rejected_zero_boosting")

yw_comp <- tibble(
  stratum  = factor(c("20\u201359 y\n(18\u201364 y)", "6\u201319 y\n(5\u201317 y)", "1\u20135 y\n(1\u20134 y)", "All ages"),
                    levels = c("20\u201359 y\n(18\u201364 y)", "6\u201319 y\n(5\u201317 y)", "1\u20135 y\n(1\u20134 y)", "All ages")),
  obs_val  = c(yw_ridge$obs_yiwu_20_59y_per_100k[1], yw_ridge$obs_yiwu_6_19y_per_100k[1],
               yw_ridge$obs_yiwu_1_5y_per_100k[1], yw_ridge$obs_yiwu_all_age_per_100k[1]),
  obs_lo   = c(6.3, 331.2, NA_real_, 91.7),
  obs_hi   = c(17.7, 828.6, NA_real_, 126.4),
  mle_val  = c(yw_ridge$pred_adult_18_64y_sym_per_100k[1], yw_ridge$pred_school_adol_5_17y_sym_per_100k[1],
               yw_ridge$pred_child_1_4y_sym_per_100k[1], yw_ridge$pred_all_age_sym_per_100k[1]),
  rdg_lo   = c(min(yw_ridge$pred_adult_18_64y_sym_per_100k), min(yw_ridge$pred_school_adol_5_17y_sym_per_100k),
               min(yw_ridge$pred_child_1_4y_sym_per_100k), min(yw_ridge$pred_all_age_sym_per_100k)),
  rdg_hi   = c(max(yw_ridge$pred_adult_18_64y_sym_per_100k), max(yw_ridge$pred_school_adol_5_17y_sym_per_100k),
               max(yw_ridge$pred_child_1_4y_sym_per_100k), max(yw_ridge$pred_all_age_sym_per_100k)),
  eta0_val = c(yw_eta0$pred_adult_18_64y_sym_per_100k[1], yw_eta0$pred_school_adol_5_17y_sym_per_100k[1],
               yw_eta0$pred_child_1_4y_sym_per_100k[1], yw_eta0$pred_all_age_sym_per_100k[1]),
  y = 1:4
)

lvls_5d  <- c("Active", "Model", "No boosting")
x_brk_5d <- c(3, 30, 300, 3000)

p5d <- ggplot(yw_comp) +
  geom_errorbar(aes(xmin = obs_lo, xmax = obs_hi, y = y + 0.16, colour = lvls_5d[1]),
                orientation = "y", width = 0.12, linewidth = 0.44) +
  geom_point(aes(x = obs_val, y = y + 0.16, colour = lvls_5d[1], shape = lvls_5d[1]), size = 1.75) +
  geom_errorbar(aes(xmin = rdg_lo, xmax = rdg_hi, y = y - 0.02, colour = lvls_5d[2]),
                orientation = "y", width = 0.12, linewidth = 0.46) +
  geom_point(aes(x = mle_val, y = y - 0.02, colour = lvls_5d[2], shape = lvls_5d[2]), size = 1.75) +
  geom_point(aes(x = eta0_val, y = y - 0.20, colour = lvls_5d[3], shape = lvls_5d[3]), size = 1.75) +
  scale_colour_manual(name = NULL, breaks = lvls_5d, values = setNames(c("#141D24", col_transfer, "#7F1D1D"), lvls_5d)) +
  scale_shape_manual(name = NULL, breaks = lvls_5d, values = setNames(c(16, 17, 4), lvls_5d)) +
  scale_x_log10(breaks = x_brk_5d, labels = c("3", "30", "300", "3,000"),
                limits = range(x_brk_5d), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.45, 4.48), breaks = 1:4, labels = levels(yw_comp$stratum), expand = c(0, 0)) +
  labs(x = "Yiwu (per 100,000/year, log)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 1.3, sp_x = 1.1) +
  theme(legend.justification = c(1, 0.5),
        axis.text.y = element_text(lineheight = 0.88)) +
  guides(colour = guide_legend(nrow = 1, byrow = TRUE),
         shape  = guide_legend(nrow = 1, byrow = TRUE))

# --- Panel 5e: Japan 17-Yr 5-Wave NESVPD Serosurveys (Horizontally Dodged + 1-Row Legend) ---
jpn_lvls_5e <- c("5\u20139 y", "10\u201317 y", "\u22655 y")
z95_5e <- 1.959964
jpn_lines <- bind_rows(
  jpn_sero |> filter(age_group %in% c("5-9y", "10-17y")) |>
    transmute(year, k_pos = ge100, n_tot,
              grp = ifelse(age_group == "5-9y", jpn_lvls_5e[1], jpn_lvls_5e[2])),
  jpn_sero |> filter(!age_group %in% c("0y", "1-4y")) |>
    group_by(year) |> summarise(k_pos = sum(ge100), n_tot = sum(n_tot), .groups = "drop") |>
    mutate(grp = jpn_lvls_5e[3])
) |>
  mutate(
    grp     = factor(grp, levels = jpn_lvls_5e),
    x_off   = year + c(-0.36, 0.0, 0.36)[as.integer(grp)],
    p_h     = k_pos / n_tot,
    den     = 1 + z95_5e^2 / n_tot,
    cen     = (p_h + z95_5e^2 / (2 * n_tot)) / den,
    hlf     = (z95_5e * sqrt((p_h * (1 - p_h) + z95_5e^2 / (4 * n_tot)) / n_tot)) / den,
    pos_pct = p_h * 100,
    lo_pct  = pmax(0, (cen - hlf) * 100),
    hi_pct  = (cen + hlf) * 100
  )

jpn_cases <- tibble(
  year  = c(2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026),
  cases = c(11190, 16845, 2938, 752, 505, 860, 4095, 89387, 5206)
)
x_brk_5e  <- seq(2007, 2027, 5)
y_brk_5e  <- seq(0, 18, 6)
scale_jpn <- 90000 / max(y_brk_5e)

p5e <- ggplot() +
  annotate("rect", xmin = 2020.2,  xmax = 2024.3,  ymin = 0, ymax = max(y_brk_5e), fill = nc_pal[["tint_blue"]], alpha = 0.55) +
  annotate("rect", xmin = 2025.45, xmax = 2026.55, ymin = 0, ymax = max(y_brk_5e), fill = nc_pal[["tint_grn"]],  alpha = 0.65) +
  geom_col(data = jpn_cases, aes(x = year, y = cases / scale_jpn, fill = "Cases"), width = 0.58, alpha = 0.30) +
  geom_errorbar(data = jpn_lines, aes(x = x_off, ymin = lo_pct, ymax = hi_pct, colour = grp),
                width = 0.22, linewidth = 0.34, alpha = 0.78, show.legend = FALSE) +
  geom_line(data = jpn_lines, aes(x = x_off, y = pos_pct, colour = grp), linewidth = 0.78, linetype = "solid") +
  geom_point(data = jpn_lines, aes(x = x_off, y = pos_pct, colour = grp, shape = grp), size = 1.50, fill = "white", stroke = 0.50) +
  scale_colour_manual(name = NULL, values = setNames(c(nc_sem[["age_5_9"]], nc_sem[["age_10_17"]], nc_sem[["age_18_39"]]), jpn_lvls_5e)) +
  scale_shape_manual(name = NULL, values = setNames(c(16, 17, 21), jpn_lvls_5e)) +
  scale_fill_manual(name = NULL, values = c("Cases" = nc_sem[["notif_bar"]])) +
  scale_x_continuous(breaks = x_brk_5e, limits = range(x_brk_5e), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_5e, limits = range(y_brk_5e), expand = c(0, 0),
                     name = "Japan \u2265100 EU/mL (%)",
                     sec.axis = sec_axis(~ . * scale_jpn / 1000, name = "Cases (thousands)", breaks = seq(0, 90, 30))) +
  labs(x = "Year (Japan)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.3, sp_x = 0.9, box = "horizontal") +
  theme(legend.spacing.x = grid::unit(1.0, "mm")) +
  guides(
    colour = guide_legend(order = 1, nrow = 1),
    shape  = guide_legend(order = 1, nrow = 1),
    fill   = guide_legend(order = 2, nrow = 1, override.aes = list(alpha = 0.45))
  )

# --- Panel 5f: Cross-Regional Replication (1-Row Legend) ----------------------
f5f_lvls  <- c("Canada (/100 PY, IU/mL)", "South Korea (% positive)")
x_lvls_5f <- c("2021", "2022", "2023", "1\u20135", "6\u201310", "11\u201320", "\u226521")

can_bars <- intl_df |> filter(metric_type == "paired_seroconv_100py") |>
  transmute(sub = factor(f5f_lvls[1], levels = f5f_lvls), x_fac = factor(c("2022", "2023"), levels = x_lvls_5f),
            y = value, lo = ci95_lo, hi = ci95_hi, ser = "Paired (/100 PY)")

kor_bars <- intl_df |> filter(metric_type == "euroimmun_age_pos_pct") |>
  transmute(sub = factor(f5f_lvls[2], levels = f5f_lvls), x_fac = factor(c("1\u20135", "6\u201310", "11\u201320", "\u226521"), levels = x_lvls_5f),
            y = value, lo = ci95_lo, hi = ci95_hi, ser = "Euroimmun (%)")

van_line <- intl_df |> filter(metric_type == "xsec_gmc_iu_ml") |>
  transmute(sub = factor(f5f_lvls[1], levels = f5f_lvls), x_fac = factor(c("2021", "2022", "2023"), levels = x_lvls_5f),
            y = value, lo = ci95_lo, hi = ci95_hi, ser = "GMC (IU/mL)")

kor_inhouse <- tibble(
  sub  = factor(f5f_lvls[2], levels = f5f_lvls),
  yint = 19.6,
  ser  = "In-house (%)"
)

x_anchor_5f <- tibble(sub = factor(c(rep(f5f_lvls[1], 3), rep(f5f_lvls[2], 4)), levels = f5f_lvls),
                      x_fac = factor(x_lvls_5f, levels = x_lvls_5f), y = 0)

y_brk_5f <- pretty(c(0, max(c(can_bars$hi, kor_bars$hi, van_line$hi, 19.6), na.rm = TRUE)), n = 4)

p5f <- ggplot() +
  geom_blank(data = x_anchor_5f, aes(x = x_fac, y = y)) +
  geom_hline(data = kor_inhouse, aes(yintercept = yint, colour = ser), linetype = "solid", linewidth = 0.62) +
  geom_col(data = can_bars, aes(x = x_fac, y = y, fill = ser),
           position = position_nudge(x = -0.17), width = 0.30, alpha = 0.86) +
  geom_errorbar(data = can_bars, aes(x = x_fac, ymin = lo, ymax = hi),
                position = position_nudge(x = -0.17), width = 0.11, colour = "#6E2F1A", linewidth = 0.36) +
  geom_errorbar(data = van_line, aes(x = x_fac, ymin = lo, ymax = hi),
                position = position_nudge(x = 0.17), width = 0.11, colour = "#2D3A6E", linewidth = 0.36) +
  geom_line(data = van_line, aes(x = x_fac, y = y, colour = ser, group = 1),
            position = position_nudge(x = 0.17), linewidth = 0.82, linetype = "solid") +
  geom_point(data = van_line, aes(x = x_fac, y = y, colour = ser),
             position = position_nudge(x = 0.17), shape = 21, fill = "white", size = 1.55, stroke = 0.52) +
  geom_col(data = kor_bars, aes(x = x_fac, y = y, fill = ser), width = 0.54, alpha = 0.86) +
  geom_errorbar(data = kor_bars, aes(x = x_fac, ymin = lo, ymax = hi),
                width = 0.14, colour = nc_pal[["ink"]], linewidth = 0.34) +
  facet_wrap(~ sub, scales = "free_x") +
  scale_fill_manual(name = NULL, values = c("Paired (/100 PY)" = "#A64B2A",
                                            "Euroimmun (%)" = nc_sem[["kit_euroimmun"]])) +
  scale_colour_manual(name = NULL, breaks = c("GMC (IU/mL)", "In-house (%)"),
                      values = c("GMC (IU/mL)" = "#2D3A6E", "In-house (%)" = "#9B4F96")) +
  scale_y_continuous(breaks = y_brk_5f, limits = range(y_brk_5f), expand = c(0, 0)) +
  labs(x = "Year or age (years)", y = "Value (panel units)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.3, sp_x = 0.8, box = "horizontal") +
  theme(strip.text = element_text(face = "bold", margin = margin(1.2, 1.5, 1.2, 1.5)),
        panel.spacing = grid::unit(1.8, "mm"),
        legend.spacing.x = grid::unit(0.9, "mm")) +
  guides(
    fill   = guide_legend(order = 1, nrow = 1, byrow = TRUE),
    colour = guide_legend(order = 2, nrow = 1, byrow = TRUE,
                          override.aes = list(shape = c(21, NA), fill = "white", linewidth = 0.78))
  )

# --- Panel 5g: 2D 15-Country Global Surge-Collapse Phase Portrait -------------
sync_14 <- who_df |>
  filter(iso3 != "JPN") |>
  transmute(
    iso3,
    lbl        = recode(iso3, "GBR" = "United Kingdom", "KOR" = "South Korea", "CHN" = "China", "NLD" = "Netherlands",
                        "ESP" = "Spain", "ITA" = "Italy", "DNK" = "Denmark", "CAN" = "Canada",
                        "CZE" = "Czechia", "AUT" = "Austria", "FIN" = "Finland", "DEU" = "Germany",
                        "NOR" = "Norway", "AUS" = "Australia"),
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
  lbl        = c("Japan 2025", "Japan 2026"),
  surge_x    = c(jpn_row$peak_over_2019_ratio[1], jpn_row$cases_2025[1] / jpn_row$cases_2019[1]),
  post_y     = c(jpn_row$cases_2025[1] / jpn_row$cases_2024[1], 5206 / 89387),
  peak_cases = c(jpn_row$cases_2024[1], jpn_row$cases_2025[1]),
  grp        = factor("Japan", levels = c("China", "Cohort", "WHO JRF", "Japan"))
)

phase_15 <- bind_rows(sync_14, jpn_pts)

lbl_spec_5g <- tibble(
  iso3 = c("CHN", "NLD", "KOR", "GBR", "DNK", "CZE", "AUS", "DEU", "JPN25", "JPN26"),
  dx   = c(1.22,  0.74,  0.80,  1.25,  0.76,  1.25,  1.28,  0.74,  1.28,    0.70),
  dy   = c(0.62,  1.28,  1.65,  0.52,  1.32,  0.96,  1.42,  1.34,  0.82,    0.72),
  hj   = c(0,     1,     1,     0,     1,     0,     0,     1,     0,       1)
) |> inner_join(phase_15, by = "iso3")

med_collapse_y <- median(sync_14$post_y)
x_brk_5g       <- c(0.2, 1, 5, 25, 125)
y_brk_5g       <- c(0.01, 0.1, 1, 10, 100)

p5g <- ggplot(phase_15, aes(x = surge_x, y = post_y)) +
  annotate("rect", xmin = min(x_brk_5g), xmax = max(x_brk_5g), ymin = 1.0, ymax = max(y_brk_5g),
           fill = nc_pal[["tint_red"]], alpha = 0.42) +
  annotate("rect", xmin = 1.0, xmax = max(x_brk_5g), ymin = min(y_brk_5g), ymax = 0.55,
           fill = nc_pal[["tint_grn"]], alpha = 0.65) +
  geom_hline(yintercept = 1.0, linetype = "solid", colour = "#BFC9D1", linewidth = 0.44) +
  geom_vline(xintercept = 1.0, linetype = "solid", colour = "#BFC9D1", linewidth = 0.44) +
  geom_hline(yintercept = med_collapse_y, linetype = "solid", colour = "#98C4AE", linewidth = 0.38) +
  annotate(
    "segment",
    x = jpn_pts$surge_x[1] * 1.15, y = jpn_pts$post_y[1] * 0.74,
    xend = jpn_pts$surge_x[2] * 0.86, yend = jpn_pts$post_y[2] * 1.38,
    colour = "#432E7A", linewidth = 0.74,
    arrow = arrow(length = grid::unit(1.5, "mm"), type = "closed")
  ) +
  geom_point(aes(fill = grp, size = log10(pmax(peak_cases, 1000))),
             shape = 21, colour = "#141D24", stroke = 0.46, alpha = 0.92) +
  geom_text(
    data = lbl_spec_5g,
    aes(x = surge_x * dx, y = post_y * dy, label = lbl, hjust = hj, colour = grp),
    family = nc_font, fontface = ifelse(lbl_spec_5g$iso3 %in% c("CHN", "JPN25", "JPN26"), "bold", "plain"),
    size = nc_sizes[["annot"]] / ggplot2::.pt, show.legend = FALSE
  ) +
  scale_fill_manual(name = "Group:", values = c("China" = "#A62639", "Cohort" = "#5C8A38",
                                                "WHO JRF" = "#5499C7", "Japan" = "#432E7A")) +
  scale_colour_manual(values = c("China" = "#A62639", "Cohort" = "#4A722C",
                                 "WHO JRF" = "#2C6B94", "Japan" = "#432E7A"), guide = "none") +
  scale_size_continuous(range = c(1.5, 3.0), guide = "none") +
  scale_x_log10(breaks = x_brk_5g,
                labels = c("0.2", "1", "5", "25", "125"),
                limits = range(x_brk_5g), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_5g,
                labels = c("\u221299%", "\u221290%", "0%", "+900%", "+9,900%"),
                limits = range(y_brk_5g), expand = c(0, 0)) +
  labs(x = "Peak / 2019 case ratio (log)", y = "Next-year change (log)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, sp_x = 1.1) +
  guides(fill = guide_legend(nrow = 1, title.position = "left", override.aes = list(size = 1.9)))

# --- Assemble Asymmetric 24-Col x 4-Row Wide Mosaic (7 Panels a–g; wider f, narrower g) ---
fig5_full <- nc_mosaic(
  panels = list(a = p5a, b = p5b, c = p5c, d = p5d, e = p5e, f = p5f, g = p5g),
  design = c(
    area(1, 1, 2, 10),
    area(1, 11, 1, 18),
    area(2, 11, 2, 18),
    area(1, 19, 2, 24),
    area(3, 1, 4, 7),
    area(3, 8, 4, 17),
    area(3, 18, 4, 24)
  ),
  free_types = c("label", "label", "panel", "label", "panel", "label", "label"),
  heights    = c(1.05, 0.95, 1.00, 1.00)
)

nc_save_figure(fig5_full, "Fig5_Independent_External_Validation", width_mm = 236, height_mm = 154)
