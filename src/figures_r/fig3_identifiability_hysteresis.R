#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 3: China 2010–2025 5D Identifiability, 150-Stratum Platform
#                Calibration, Dynamic PPV & Shandong LOPO (236 x 148 mm)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u02_grid <- nc_read("nc",  "u02_orthogonal_4d_grid_results.csv")
u02_mo   <- nc_read("nc",  "u02_r1_nb2_monthly_fit_2010_2025.csv")
u09_env  <- nc_read("nc",  "u09_ridge9_biweekly_envelope_2010_2025.csv")
u02_lm   <- nc_read("nc",  "u02_landmark_5d_generative_mle.csv")
u02_bb   <- nc_read("nc",  "u02_r1_betabinom_serology_fit.csv")
u07c_lopo <- nc_read("nc", "u07c_strict_shandong_lopo_annual.csv")
sd_raw   <- nc_read("tab", "nc_china_shandong_serial_2017_2024.csv")

# Rank 1 Global MLE row (D_R = 80 yr, eta_b = 0.95, psi = 1.00)
lm_rank1 <- u02_lm |> filter(grepl("^R1_global_top", regime_label))
stopifnot(nrow(lm_rank1) == 1L)

# --- Panel 3a: National Cascade (Rank 1 Global MLE + Full 9-Set Ridge Band) ---
wk_r1 <- u09_env |>
  filter(age_key == "all_ages") |>
  transmute(
    cal_yr,
    inf_ann_rate_100k = inf_r1_100k,
    inf_lo_100k,
    inf_hi_100k,
    static_inv_100k   = static_r1_100k,
    static_lo_100k,
    static_hi_100k
  )

kappa_r1 <- lm_rank1$kappa_nb[1]
mo_3a <- u02_mo |>
  mutate(
    obs_rate_100k  = obs_cases * 12.0 / 14120.0,
    pred_rate_100k = pred_nb2_mle_cases * 12.0 / 14120.0,
    cv_nb          = sqrt(1.0 / pmax(pred_nb2_mle_cases, 1.0) + 1.0 / kappa_r1),
    lo_rate_100k   = pred_rate_100k * exp(-1.96 * cv_nb),
    hi_rate_100k   = pred_rate_100k * exp( 1.96 * cv_nb)
  )

lvls_3a <- c("True infection (95% CI)", "Static formula", "NB2 fit (95% interval)", "Observed monthly")
lines_3a <- bind_rows(
  wk_r1 |> transmute(x = cal_yr, y = inf_ann_rate_100k, s = lvls_3a[1]),
  wk_r1 |> transmute(x = cal_yr, y = static_inv_100k,   s = lvls_3a[2]),
  mo_3a |> transmute(x = cal_yr, y = pred_rate_100k,    s = lvls_3a[3]),
  mo_3a |> transmute(x = cal_yr, y = obs_rate_100k,     s = lvls_3a[4])
) |> mutate(s = factor(s, levels = lvls_3a))

ridge_3a <- u02_grid |> filter(kernel == "serion_2008", delta_ll_profiled >= -3.0)
stopifnot(nrow(ridge_3a) == 9L)
d21_lo <- min(ridge_3a$hysteresis_D_2021_trough)
d21_hi <- max(ridge_3a$hysteresis_D_2021_trough)
pk_miss_lo <- (1.0 - max(ridge_3a$hysteresis_D_2024_peak)) * 100.0
pk_miss_hi <- (1.0 - min(ridge_3a$hysteresis_D_2024_peak)) * 100.0
nndrs_19 <- readr::read_csv(
  file.path(nc_paths$root, "data/surveillance/unified/china_pertussis_age_year_2004_2025_19groups.csv"),
  show_col_types = FALSE
)
obs_drop_2025_pct <- (1.0 - sum(nndrs_19$cases[nndrs_19$year == 2025]) /
                            sum(nndrs_19$cases[nndrs_19$year == 2024])) * 100.0
lbl_3a_trough <- sprintf("Trough\n(D = %.1f\u2013%.1f)", d21_lo, d21_hi)
lbl_3a_peak   <- sprintf("Peak\n(\u2212%.0f\u2013%.0f%%)", pk_miss_lo, pk_miss_hi)
lbl_3a_2025   <- sprintf("2025\n(\u2212%.0f%%)", obs_drop_2025_pct)

x_brk_3a <- seq(2010, 2026, 2)
y_brk_3a <- c(0.01, 0.1, 1, 10, 100, 1000, 10000, 100000)

p3a <- ggplot() +
  annotate("rect", xmin = 2020.06, xmax = 2022.95, ymin = min(y_brk_3a), ymax = max(y_brk_3a), fill = nc_pal[["tint_blue"]], alpha = 0.76) +
  annotate("rect", xmin = 2023.90, xmax = 2025.00, ymin = min(y_brk_3a), ymax = max(y_brk_3a), fill = nc_pal[["tint_red"]], alpha = 0.76) +
  annotate("rect", xmin = 2025.00, xmax = 2026.00, ymin = min(y_brk_3a), ymax = max(y_brk_3a), fill = nc_pal[["tint_grn"]], alpha = 0.76) +
  geom_ribbon(data = wk_r1, aes(x = cal_yr, ymin = inf_lo_100k, ymax = inf_hi_100k), fill = nc_sem[["true_inf"]], alpha = 0.18) +
  geom_ribbon(data = wk_r1, aes(x = cal_yr, ymin = static_lo_100k, ymax = static_hi_100k), fill = nc_sem[["est_static"]], alpha = 0.14) +
  geom_ribbon(data = mo_3a, aes(x = cal_yr, ymin = lo_rate_100k, ymax = hi_rate_100k), fill = nc_sem[["nb2_fit"]], alpha = 0.17) +
  geom_line(data = lines_3a, aes(x = x, y = y, colour = s, linewidth = s), linetype = "solid") +
  geom_point(
    data = mo_3a |> mutate(s = factor(lvls_3a[4], levels = lvls_3a)),
    aes(x = cal_yr, y = obs_rate_100k, colour = s),
    fill = "white", shape = 21, size = 0.80, stroke = 0.36, alpha = 0.88
  ) +
  annotate("text", x = 2021.35, y = 48000, label = lbl_3a_trough,
           family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = nc_pal[["navy"]], lineheight = 0.88) +
  annotate("text", x = 2024.00, y = 48000, label = lbl_3a_peak,
           family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = nc_sem[["est_static"]], lineheight = 0.88) +
  annotate("text", x = 2025.60, y = 48000, label = lbl_3a_2025,
           family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = nc_pal[["green"]], lineheight = 0.88) +
  scale_colour_manual(name = "Series:", values = setNames(c(nc_sem[["true_inf"]], nc_sem[["est_static"]], nc_sem[["nb2_fit"]], nc_sem[["obs_pts"]]), lvls_3a)) +
  scale_linewidth_manual(values = setNames(c(0.84, 0.80, 0.82, 0.26), lvls_3a), guide = "none") +
  scale_x_continuous(breaks = x_brk_3a, limits = range(x_brk_3a), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_3a,
                labels = c("0.01", "0.1", "1", "10", "100", "1,000", "10,000", "100,000"),
                limits = range(y_brk_3a), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Calendar year", y = "Rate (per 100,000/year, log)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.6, sp_x = 1.2) +
  guides(colour = guide_legend(
    nrow = 1, title.position = "left",
    override.aes = list(linewidth = c(0.84, 0.80, 0.82, 0.36), linetype = "solid",
                        shape = c(NA, NA, NA, 21), size = c(0, 0, 0, 1.2), fill = "white")
  ))

# --- Panel 3b: 240-Cell 5D Profile Log-Likelihood Surface ---------------------
prof_2d <- u02_grid |>
  group_by(kernel, dr_yr, eta) |>
  summarise(max_dll = max(delta_ll_profiled), .groups = "drop") |>
  mutate(
    kernel_lbl = factor(ifelse(kernel == "serion_2008", "WHO Serion", "Clinical ECDC"),
                        levels = c("WHO Serion", "Clinical ECDC")),
    dr_fac     = factor(dr_yr, levels = c(20, 33.5, 50, 80, 120, 500),
                        labels = c("20", "34", "50", "80", "120", "500")),
    eta_fac    = factor(eta, levels = c(0, 0.35, 0.7, 0.85, 0.95)),
    in_ridge   = max_dll >= -3.0,
    is_mle     = max_dll >= -1e-6,
    dll_clamp  = pmax(max_dll, -65)
  )

p3b <- ggplot(prof_2d, aes(x = dr_fac, y = eta_fac)) +
  geom_tile(aes(fill = dll_clamp), colour = "white", linewidth = 0.32) +
  geom_point(data = prof_2d |> filter(in_ridge, !is_mle), shape = 16, size = 1.05, colour = "#F4C542") +
  geom_point(data = prof_2d |> filter(is_mle), shape = 23, size = 1.85, fill = "#F4C542", colour = "#141D24", stroke = 0.50) +
  facet_wrap(~ kernel_lbl, nrow = 1) +
  scale_fill_gradientn(
    colours = c("#F7D8D0", "#E7AFA3", "#DDE6ED", "#7FA5C3", "#246B96", "#133C55"),
    values  = scales::rescale(c(-65, -45, -20, -8, -3, 0)),
    limits  = c(-65, 0), breaks = c(-60, -30, 0), labels = c("\u2264\u221260", "\u221230", "0"),
    name    = expression("Profile "*Delta*log*italic(L)*":")
  ) +
  labs(x = expression(italic(D)[R]*" (years)"), y = expression("Boosting "*eta[b])) +
  nc_theme() +
  nc_bot_bar(bar_w = 14.0, bar_h = 2.0) +
  theme(axis.text.x = element_text(angle = 60, hjust = 1),
        strip.text = element_text(face = "bold", margin = margin(1.2, 2, 1.2, 2)),
        panel.spacing = grid::unit(1.5, "mm")) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

# --- Panel 3c: Scale Uncertainty Ridge vs Invariant Hysteresis D(t) -----------
ser_cells <- u02_grid |>
  filter(kernel == "serion_2008", delta_ll_profiled >= -12.0) |>
  mutate(inf24_m = inf_2024_10k / 100.0, is_conf = ifelse(delta_ll_profiled >= -3.0, "95% CI", "Plausible")) |>
  select(inf24_m, is_conf, `2025` = hysteresis_D_2025_hangover, `2021` = hysteresis_D_2021_trough, `2024` = hysteresis_D_2024_peak) |>
  pivot_longer(cols = -c(inf24_m, is_conf), names_to = "ep", values_to = "D") |>
  mutate(ep = factor(ep, levels = c("2025", "2021", "2024")))

ridge_3c   <- u02_grid |> filter(kernel == "serion_2008", delta_ll_profiled >= -3.0)
ridge_lo_m <- min(ridge_3c$inf_2024_10k) / 100.0
ridge_hi_m <- max(ridge_3c$inf_2024_10k) / 100.0
x_brk_3c   <- seq(40, 200, 40)
y_brk_3c   <- c(0.3, 1, 3, 10)

p3c <- ggplot(ser_cells, aes(x = inf24_m, y = D, colour = ep, shape = is_conf)) +
  annotate("rect", xmin = max(min(x_brk_3c), ridge_lo_m - 3), xmax = ridge_hi_m + 3,
           ymin = min(y_brk_3c), ymax = max(y_brk_3c),
           fill = nc_pal[["tint_warm"]], alpha = 0.85) +
  geom_hline(yintercept = 1.0, linetype = "solid", colour = nc_pal[["slate"]], linewidth = 0.38) +
  geom_point(size = 1.65, stroke = 0.52, alpha = 0.90) +
  annotate("text", x = 0.5 * (ridge_lo_m + ridge_hi_m), y = 1.55,
           label = "95% CI", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = "#8A5412", fontface = "bold") +
  scale_colour_manual(name = "Epoch:", values = c("#A63A50", "#4E92B8", "#4E8A3C")) +
  scale_shape_manual(values = c("95% CI" = 16, "Plausible" = 1), guide = "none") +
  scale_x_continuous(breaks = x_brk_3c, limits = range(x_brk_3c), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_3c, labels = c("0.3", "1", "3", "10"),
                limits = range(y_brk_3c), expand = c(0, 0)) +
  labs(x = "2024 infections (millions)", y = expression("Distortion "*italic(D)*"("*italic(t)*")")) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, sp_x = 1.1) +
  guides(colour = guide_legend(nrow = 1, title.position = "left",
                               override.aes = list(shape = 21, fill = "white", stroke = 0.65)))

# --- Panel 3d: 150-Stratum Calibration (sqrt-sqrt + Beta-Binomial 95% PI + Quintiles) ---
fam_lvls_3d <- c("Serion", "Euroimmun", "Domestic")
bb_cal <- u02_bb |>
  mutate(fam_lbl = factor(case_when(
    assay_family == "Virion_Serion" ~ fam_lvls_3d[1],
    assay_family == "Euroimmun"     ~ fam_lvls_3d[2],
    TRUE                            ~ fam_lvls_3d[3]
  ), levels = fam_lvls_3d))

z95_3d <- 1.959964
bb_study <- bb_cal |>
  group_by(study_id, fam_lbl, cutoff) |>
  summarise(
    k_sum  = sum(k_pos),
    n_sum  = sum(n_tot),
    obs_w  = k_sum / n_sum * 100,
    pred_w = sum(pred_bb_prov_offset_pct * n_tot) / n_sum,
    .groups = "drop"
  ) |>
  mutate(
    p_h = k_sum / n_sum, den = 1 + z95_3d^2 / n_sum,
    cen = (p_h + z95_3d^2 / (2 * n_sum)) / den,
    hlf = (z95_3d * sqrt((p_h * (1 - p_h) + z95_3d^2 / (4 * n_sum)) / n_sum)) / den,
    lo_w = pmax(0, (cen - hlf) * 100),
    hi_w = (cen + hlf) * 100
  )

x_brk_3d <- c(0, 2, 5, 10, 16)
y_brk_3d <- c(0, 2, 6, 12, 20, 32)

# Beta-Binomial 95% predictive envelope at Rank 1 Global MLE M_bb & median stratum n
m_bb_r1  <- lm_rank1$m_bb[1]
n_med_3d <- as.integer(round(median(bb_cal$n_tot)))
k_seq_3d <- 0:n_med_3d
bb_env_3d <- tibble(pred_pct = seq(0.15, max(x_brk_3d), length.out = 65)) |>
  rowwise() |>
  mutate(
    p0  = pred_pct / 100,
    cdf = list(cumsum(exp(lchoose(n_med_3d, k_seq_3d) +
                          lbeta(k_seq_3d + p0 * m_bb_r1, n_med_3d - k_seq_3d + (1 - p0) * m_bb_r1) -
                          lbeta(p0 * m_bb_r1, (1 - p0) * m_bb_r1)))),
    pi_lo = k_seq_3d[which(cdf >= 0.025)[1]] / n_med_3d * 100,
    pi_hi = pmin(max(y_brk_3d), k_seq_3d[which(cdf >= 0.975)[1]] / n_med_3d * 100)
  ) |>
  ungroup() |>
  select(pred_pct, pi_lo, pi_hi)

# Five predicted-probability quintiles (30 strata each, sample-weighted calibration curve)
bb_quint <- bb_cal |>
  mutate(qbin = dplyr::ntile(pred_bb_prov_offset_pct, 5)) |>
  group_by(qbin) |>
  summarise(
    pred_q = sum(pred_bb_prov_offset_pct * n_tot) / sum(n_tot),
    obs_q  = sum(k_pos) / sum(n_tot) * 100,
    .groups = "drop"
  )

p3d <- ggplot() +
  geom_ribbon(data = bb_env_3d, aes(x = pred_pct, ymin = pi_lo, ymax = pi_hi),
              fill = "#E4ECF2", alpha = 0.78) +
  geom_line(data = bb_env_3d, aes(x = pred_pct, y = pi_hi), colour = "#C3D1DC", linewidth = 0.34, linetype = "solid") +
  geom_line(data = bb_env_3d, aes(x = pred_pct, y = pi_lo), colour = "#C3D1DC", linewidth = 0.34, linetype = "solid") +
  geom_abline(slope = 1, intercept = 0, linetype = "solid", colour = "#899AA8", linewidth = 0.44) +
  geom_point(data = bb_cal, aes(x = pred_bb_prov_offset_pct, y = obs_pct, colour = fam_lbl),
             size = 0.78, alpha = 0.24, show.legend = FALSE) +
  geom_errorbar(data = bb_study, aes(x = pred_w, ymin = lo_w, ymax = hi_w, colour = fam_lbl),
                width = 0.05, linewidth = 0.32, alpha = 0.65, show.legend = FALSE) +
  geom_point(data = bb_study, aes(x = pred_w, y = obs_w, fill = fam_lbl, size = pmin(n_sum, 8000)),
             shape = 21, colour = "white", stroke = 0.34, alpha = 0.90) +
  geom_line(data = bb_quint, aes(x = pred_q, y = obs_q), colour = nc_pal[["ink"]], linewidth = 0.62, linetype = "solid") +
  geom_point(data = bb_quint, aes(x = pred_q, y = obs_q, shape = "Quintile"), size = 1.75,
             fill = "white", colour = nc_pal[["ink"]], stroke = 0.58) +
  scale_fill_manual(name = "Kit:", values = setNames(c(nc_sem[["kit_serion"]], nc_sem[["kit_euroimmun"]], nc_sem[["kit_domestic"]]), fam_lvls_3d)) +
  scale_colour_manual(values = setNames(c(nc_sem[["kit_serion"]], nc_sem[["kit_euroimmun"]], nc_sem[["kit_domestic"]]), fam_lvls_3d), guide = "none") +
  scale_shape_manual(name = NULL, values = c("Quintile" = 23)) +
  scale_size_continuous(range = c(1.35, 2.80), guide = "none") +
  scale_x_sqrt(breaks = x_brk_3d, limits = range(x_brk_3d), expand = c(0, 0)) +
  scale_y_sqrt(breaks = y_brk_3d, limits = range(y_brk_3d), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Predicted (%, square-root)", y = "Observed (%, square-root)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, sp_x = 1.1, box = "vertical") +
  theme(legend.spacing.y = grid::unit(0.15, "mm")) +
  guides(
    fill  = guide_legend(order = 1, nrow = 1, title.position = "left",
                         override.aes = list(shape = 21, colour = "white", size = 2.0)),
    shape = guide_legend(order = 2, nrow = 1,
                         override.aes = list(fill = "white", colour = nc_pal[["ink"]], size = 1.9, stroke = 0.58))
  )

# --- Panel 3e: China Real-World Dynamic PPV Trajectories ----------------------
ppv_ages_3e <- c("child_5_9y", "adolescent_10_17y", "young_adult_18_39y")
ppv_lbls_3e <- c("5\u20139 y", "10\u201317 y", "18\u201339 y")
x_brk_3e    <- seq(2014, 2026, 3)
y_brk_3e    <- seq(0, 45, 15)

ppv_cn <- u09_env |>
  filter(age_key %in% ppv_ages_3e, cal_yr >= min(x_brk_3e)) |>
  transmute(
    cal_yr,
    age_lbl = factor(age_key, levels = ppv_ages_3e, labels = ppv_lbls_3e),
    ppv_mid = ppv_mid_pct,
    ppv_lo  = ppv_lo_pct,
    ppv_hi  = ppv_hi_pct
  )

p3e <- ggplot(ppv_cn, aes(x = cal_yr, colour = age_lbl, fill = age_lbl)) +
  annotate("rect", xmin = 2020.06, xmax = 2022.95, ymin = 0, ymax = max(y_brk_3e), fill = nc_pal[["tint_blue"]], alpha = 0.72) +
  annotate("rect", xmin = 2023.90, xmax = 2025.00, ymin = 0, ymax = max(y_brk_3e), fill = nc_pal[["tint_red"]], alpha = 0.72) +
  geom_ribbon(aes(ymin = ppv_lo, ymax = ppv_hi), alpha = 0.16, colour = NA, show.legend = FALSE) +
  geom_line(aes(y = ppv_mid), linewidth = 0.84, linetype = "solid") +
  scale_colour_manual(name = "Age:", values = setNames(c(nc_sem[["age_5_9"]], nc_sem[["age_10_17"]], nc_sem[["age_18_39"]]), ppv_lbls_3e)) +
  scale_fill_manual(values = setNames(c(nc_sem[["age_5_9"]], nc_sem[["age_10_17"]], nc_sem[["age_18_39"]]), ppv_lbls_3e)) +
  scale_x_continuous(breaks = x_brk_3e, limits = range(x_brk_3e), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_3e, limits = range(y_brk_3e), expand = c(0, 0)) +
  labs(x = "Calendar year", y = expression("PPV"[recent]*" (%)")) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, sp_x = 1.1) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 3f: Strict 9-Cell Shandong 8-Yr Same-Lab LOPO Validation (Notifications Excluded) ---
sd_inc <- sd_raw |>
  filter(is_vaccine_screened_ge3y) |>
  group_by(survey_year) |>
  summarise(rep_inc = first(shandong_reported_all_age_per_100k), .groups = "drop")

sd_plot <- u07c_lopo |>
  left_join(sd_inc, by = c("year" = "survey_year")) |>
  rename(
    year_int = year,
    lo_pct   = obs_crude_wilson_lo_pct,
    hi_pct   = obs_crude_wilson_hi_pct
  )

lvls_3f  <- c("Observed", "LOPO", "Provincial offset")
cols_3f  <- setNames(c("#4A5568", "#9E4777", "#0D7A9C"), lvls_3f)
x_brk_3f <- seq(2016, 2025, 3)
y_brk_3f <- seq(0, 8, 2)

p3f <- ggplot(sd_plot, aes(x = year_int)) +
  geom_col(aes(y = rep_inc / 3.0, fill = "Notifications"), width = 0.50, alpha = 0.28) +
  geom_ribbon(aes(ymin = pred_strict_lopo_prov_ridge9_crude_lo_pct, ymax = pred_strict_lopo_prov_ridge9_crude_hi_pct,
                  fill = I("#0D7A9C")), alpha = 0.12, show.legend = FALSE) +
  geom_ribbon(aes(ymin = pred_strict_lopo_ridge9_crude_lo_pct, ymax = pred_strict_lopo_ridge9_crude_hi_pct,
                  fill = I("#9E4777")), alpha = 0.16, show.legend = FALSE) +
  geom_errorbar(aes(ymin = lo_pct, ymax = hi_pct), width = 0.16, colour = "#4A5568", linewidth = 0.36) +
  geom_line(aes(y = pred_strict_lopo_prov_r1_crude_pct, colour = lvls_3f[3]), linewidth = 0.68, linetype = "solid") +
  geom_point(aes(y = pred_strict_lopo_prov_r1_crude_pct, colour = lvls_3f[3]), shape = 18, size = 1.45) +
  geom_line(aes(y = pred_strict_lopo_r1_crude_pct, colour = lvls_3f[2]), linewidth = 0.84, linetype = "solid") +
  geom_point(aes(y = obs_crude_ge100_pct, colour = lvls_3f[1]), fill = "white", shape = 21, size = 1.70, stroke = 0.52) +
  scale_colour_manual(name = NULL, breaks = lvls_3f, values = cols_3f) +
  scale_fill_manual(name = NULL, values = c("Notifications" = nc_sem[["notif_bar"]])) +
  scale_x_continuous(breaks = x_brk_3f, limits = range(x_brk_3f), expand = c(0, 0)) +
  scale_y_continuous(
    breaks = y_brk_3f, limits = range(y_brk_3f), expand = c(0, 0),
    name = "Shandong \u2265100 IU/mL (%)",
    sec.axis = sec_axis(~ . * 3.0, name = "Notifications (per 100,000/year)", breaks = seq(0, 24, 6))
  ) +
  labs(x = "Survey year") +
  nc_theme() +
  nc_bot_leg(key_w = 1.9, sp_x = 1.1, box = "vertical") +
  theme(legend.spacing.y = grid::unit(0.12, "mm")) +
  guides(
    colour = guide_legend(
      order = 1, nrow = 1,
      override.aes = list(shape = c(21, NA, 18), linetype = c("blank", "solid", "solid"),
                          linewidth = c(0, 0.84, 0.68), size = c(1.5, 0, 1.3), fill = "white")
    ),
    fill = guide_legend(order = 2, nrow = 1, override.aes = list(alpha = 0.45))
  )

# --- Panel 3g: Shandong 40-Stratum Age x Year Matrix --------------------------
sd_cells <- sd_raw |>
  filter(is_vaccine_screened_ge3y) |>
  mutate(
    yr_fac    = factor(as.character(survey_year), levels = as.character(2017:2024)),
    age_fac   = factor(age_group, levels = c("3-5y", "6-12y", "13-16y", "17-19y", ">=20y"),
                       labels = c("3\u20135 years", "6\u201312 years", "13\u201316 years", "17\u201319 years", "\u226520 years")),
    pos_clamp = pmin(obs_pos_pct, 8.0)
  )

p3g <- ggplot(sd_cells, aes(x = yr_fac, y = age_fac)) +
  geom_tile(aes(fill = pos_clamp), colour = "white", linewidth = 0.36) +
  scale_fill_gradientn(
    colours = c("#F4F7FA", "#C4D6E5", "#6A96B5", "#246B96", "#C44E3A"),
    values  = scales::rescale(c(0, 1.5, 3.2, 5.0, 8.0)),
    limits  = c(0, 8.0), breaks = c(0, 4, 8), name = "Seroprevalence (%):"
  ) +
  labs(x = "Survey year", y = NULL) +
  nc_theme() +
  nc_bot_bar(bar_w = 13.0, bar_h = 2.0) +
  theme(axis.text.x = element_text(angle = 60, hjust = 1)) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

# --- Assemble Asymmetric 12-Column Wide Mosaic & Export -----------------------
fig3_full <- nc_mosaic(
  panels = list(a = p3a, b = p3b, c = p3c, d = p3d, e = p3e, f = p3f, g = p3g),
  design = c(
    area(1, 1, 1, 6), area(1, 7, 1, 9), area(1, 10, 1, 12),
    area(2, 1, 2, 3), area(2, 4, 2, 6), area(2, 7, 2, 9), area(2, 10, 2, 12)
  ),
  free_types = c("label", "panel", "label", "panel", "panel", "label", "panel"),
  heights    = c(1.03, 0.97)
)

nc_save_figure(fig3_full, "Fig3_China_5D_Identifiability_Hysteresis", width_mm = 236, height_mm = 148)
