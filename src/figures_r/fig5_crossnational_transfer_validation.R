#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 5: Unrefitted Cross-National Parameter Transfer, Empirical Dutch
#                PPV Swings, Active Surveillance & Multi-Country Collapse
#                (236 x 148 mm; 5 panels a–e)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

nld_mo   <- nc_read("nc",  "u05_netherlands_monthly_fit_2010_2025.csv")
nld_sum  <- nc_read("nc",  "u05_netherlands_ridge_transfer_summary.csv")
nld_long <- nc_read("nc",  "u05_netherlands_longitudinal_5wave_validation.csv")
u07c_ppv <- nc_read("nc",  "u07c_pienter_empirical_ppv.csv")
yiwu_df  <- nc_read("nc",  "u05_yiwu_active_surveillance_validation.csv")
who_df   <- nc_read("tab", "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv")

col_pienter  <- "#0E8388"
col_transfer <- "#2B6CB0"

# --- Panel 5a: Netherlands 2010–2025 Frozen-Ridge Transfer & 2025 Collapse ---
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

lvls_5a  <- c("Inferred infections", "PIENTER", "Notification fit", "Observed")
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
             shape = 21, size = 1.65, fill = nc_sem[["nb2_fit"]], colour = "white", stroke = 0.36) +
  geom_point(data = pt_2025, aes(x = cal_yr_mid, y = obs_25),
             shape = 23, size = 1.90, fill = "#F4C542", colour = "#141D24", stroke = 0.45) +
  scale_colour_manual(name = "Series:", breaks = lvls_5a,
                      values = setNames(c(nc_sem[["true_inf"]], col_pienter, nc_sem[["nb2_fit"]], "#4A5568"), lvls_5a)) +
  scale_x_continuous(breaks = x_brk_5a, limits = range(x_brk_5a), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_5a,
                labels = c("0.01", "0.1", "1", "10", "100", "1,000", "10,000", "100,000"),
                limits = range(y_brk_5a), expand = c(0, 0)) +
  labs(x = "Calendar year (Netherlands)", y = "Annualized rate (per 100,000, log)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, sp_x = 1.2) +
  guides(colour = guide_legend(
    nrow = 1, byrow = TRUE, title.position = "left",
    override.aes = list(linetype = c("solid", "blank", "solid", "blank"),
                        shape = c(NA, 17, NA, 21), size = c(0, 1.5, 0, 1.2), fill = "white")
  ))

# --- Panel 5b: Dutch 5-Wave Longitudinal Truth vs Unrefitted Transfer --------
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
  theme(axis.text.x = element_text(lineheight = 0.90)) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 5c: Promoted Empirical Longitudinal Dutch PPV Swing (>=6y, 6m) ----
wave_lvls <- c("April 2023", "November 2023", "April 2024", "October 2024")
wave_lbls <- c("April\n2023", "November\n2023", "April\n2024", "October\n2024")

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

p5c <- ggplot(pienter_df, aes(x = wave_idx)) +
  geom_ribbon(aes(ymin = model_ridge_lo_ppv_total_seroconv_pct,
                  ymax = model_ridge_hi_ppv_total_seroconv_pct),
              fill = nc_pal[["tint_blue"]], alpha = 0.90) +
  geom_line(aes(y = model_r1_ppv_total_seroconv_pct, colour = "Frozen transfer", linetype = "Frozen transfer"),
            linewidth = 0.78) +
  geom_point(aes(y = model_r1_ppv_total_seroconv_pct, colour = "Frozen transfer", shape = "Frozen transfer"),
             size = 1.70, fill = "white", stroke = 0.52) +
  geom_errorbar(aes(ymin = emp_ppv_wilson_lo_pct, ymax = emp_ppv_wilson_hi_pct, colour = "Empirical (95% CI)"),
                width = 0.18, linewidth = 0.48) +
  geom_line(aes(y = emp_ppv_pct, colour = "Empirical (95% CI)", linetype = "Empirical (95% CI)"),
            linewidth = 0.72) +
  geom_point(aes(y = emp_ppv_pct, colour = "Empirical (95% CI)", shape = "Empirical (95% CI)"),
             size = 1.80, fill = nc_pal[["orange"]], stroke = 0.45) +
  geom_text(data = pienter_p, aes(x = wave_idx, y = y_lbl, label = p_lbl),
            parse = TRUE, colour = nc_pal[["orange"]], family = nc_font, fontface = "bold",
            size = 5.6 / ggplot2::.pt, hjust = 0.5) +
  facet_wrap(~ cut_fac, ncol = 2) +
  scale_colour_manual(name = NULL,
                      values = c("Empirical (95% CI)" = nc_pal[["orange"]],
                                 "Frozen transfer"    = nc_pal[["navy"]])) +
  scale_linetype_manual(name = NULL,
                        values = c("Empirical (95% CI)" = "solid",
                                   "Frozen transfer"    = "22")) +
  scale_shape_manual(name = NULL,
                     values = c("Empirical (95% CI)" = 16,
                                "Frozen transfer"    = 23)) +
  scale_x_continuous(breaks = 1:4, labels = wave_lbls, limits = c(0.60, 4.40), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 108), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Dutch PIENTER wave (\u22656 years)", y = expression("6-month PPV"[recent]*" (%)")) +
  nc_theme() +
  nc_bot_leg(key_w = 2.6, txt_sz = 5.8, title_sz = 5.9, sp_x = 0.8) +
  theme(strip.text = element_text(size = 6.5, face = "bold", margin = margin(1.2, 2, 1.2, 2)),
        axis.text.x = element_text(size = 5.4, lineheight = 0.86)) +
  guides(colour   = guide_legend(nrow = 1),
         linetype = guide_legend(nrow = 1),
         shape    = guide_legend(nrow = 1))

# --- Panel 5d: Held-Out Yiwu Active Community Surveillance -------------------
yw_ridge <- yiwu_df |> filter(regime_group == "confidence_ridge") |> arrange(grid_rank)
yw_eta0  <- yiwu_df |> filter(regime_group == "rejected_zero_boosting")

yw_comp <- tibble(
  stratum  = factor(c("20\u201359 years\n(model 18\u201364)", "6\u201319 years\n(model 5\u201317)", "1\u20135 years\n(model 1\u20134)", "All ages"),
                    levels = c("20\u201359 years\n(model 18\u201364)", "6\u201319 years\n(model 5\u201317)", "1\u20135 years\n(model 1\u20134)", "All ages")),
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
  labs(x = "Yiwu annual rate (per 100,000, log)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 1.3, txt_sz = 5.8, title_sz = 5.9, sp_x = 0.9) +
  theme(axis.text.y = element_text(lineheight = 0.88)) +
  guides(colour = guide_legend(nrow = 1, byrow = TRUE),
         shape  = guide_legend(nrow = 1, byrow = TRUE))

# --- Panel 5e: 15-Country Global Surge-to-Collapse Phase Portrait ------------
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
      TRUE ~ "Other countries"
    ), levels = c("China", "Cohort", "Other countries", "Japan"))
  )

jpn_row <- who_df |> filter(iso3 == "JPN")
jpn_pts <- tibble(
  iso3       = c("JPN25", "JPN26"),
  lbl        = c("Japan 2025", "Japan 2026"),
  surge_x    = c(jpn_row$peak_over_2019_ratio[1], jpn_row$cases_2025[1] / jpn_row$cases_2019[1]),
  post_y     = c(jpn_row$cases_2025[1] / jpn_row$cases_2024[1], 5206 / 89387),
  peak_cases = c(jpn_row$cases_2024[1], jpn_row$cases_2025[1]),
  grp        = factor("Japan", levels = c("China", "Cohort", "Other countries", "Japan"))
)

phase_15 <- bind_rows(sync_14, jpn_pts)

lbl_spec_5e <- tibble(
  iso3 = c("CHN", "NLD", "KOR", "GBR", "DNK", "CZE", "AUS", "DEU", "JPN25", "JPN26"),
  dx   = c(1.22,  0.74,  0.78,  1.26,  0.74,  1.26,  1.28,  0.74,  1.28,    0.70),
  dy   = c(0.60,  1.30,  1.65,  0.50,  1.34,  0.96,  1.45,  1.34,  0.80,    0.70),
  hj   = c(0,     1,     1,     0,     1,     0,     0,     1,     0,       1)
) |> inner_join(phase_15, by = "iso3")

med_collapse_y <- median(sync_14$post_y)
x_brk_5e       <- c(0.2, 1, 5, 25, 125)
y_brk_5e       <- c(0.01, 0.1, 1, 10, 100)

p5e <- ggplot(phase_15, aes(x = surge_x, y = post_y)) +
  annotate("rect", xmin = min(x_brk_5e), xmax = max(x_brk_5e), ymin = 1.0, ymax = max(y_brk_5e),
           fill = nc_pal[["tint_red"]], alpha = 0.42) +
  annotate("rect", xmin = 1.0, xmax = max(x_brk_5e), ymin = min(y_brk_5e), ymax = 0.55,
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
    data = lbl_spec_5e,
    aes(x = surge_x * dx, y = post_y * dy, label = lbl, hjust = hj, colour = grp),
    family = nc_font, fontface = ifelse(lbl_spec_5e$iso3 %in% c("CHN", "JPN25", "JPN26"), "bold", "plain"),
    size = 5.8 / ggplot2::.pt, show.legend = FALSE
  ) +
  scale_fill_manual(name = NULL, values = c("China" = "#A62639", "Cohort" = "#5C8A38",
                                            "Other countries" = "#5499C7", "Japan" = "#432E7A")) +
  scale_colour_manual(values = c("China" = "#A62639", "Cohort" = "#4A722C",
                                 "Other countries" = "#2C6B94", "Japan" = "#432E7A"), guide = "none") +
  scale_size_continuous(range = c(1.5, 3.0), guide = "none") +
  scale_x_log10(breaks = x_brk_5e,
                labels = c("0.2", "1", "5", "25", "125"),
                limits = range(x_brk_5e), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_5e,
                labels = c("\u221299%", "\u221290%", "0%", "+900%", "+9,900%"),
                limits = range(y_brk_5e), expand = c(0, 0)) +
  labs(x = "Peak-to-2019 case ratio (log)", y = "Next-year change (log)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, txt_sz = 5.8, title_sz = 5.9, sp_x = 0.8) +
  guides(fill = guide_legend(nrow = 1, override.aes = list(size = 1.8)))

# --- Assemble Asymmetric 24-Column Wide Mosaic & Export ----------------------
fig5_full <- nc_mosaic(
  panels = list(a = p5a, b = p5b, c = p5c, d = p5d, e = p5e),
  design = c(
    area(1, 1, 1, 14), area(1, 15, 1, 24),
    area(2, 1, 2, 10), area(2, 11, 2, 16), area(2, 17, 2, 24)
  ),
  free_types = c("label", "label", "panel", "panel", "label"),
  heights    = c(1.00, 1.00)
)

nc_save_figure(fig5_full, "Fig5_CrossNational_Transfer_Validation", width_mm = 236, height_mm = 148)
