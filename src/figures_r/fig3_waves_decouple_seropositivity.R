#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 3: Epidemic Waves Decouple Anti-PT IgG Seropositivity from
#                Transmission (Merged Hysteresis, China Calibration & Benchmark)
#                (236 x 146 mm; 5 panels a–e)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u01_full_wk <- nc_read("nc", "u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv")
u01_wk      <- u01_full_wk |> filter(age_key == "all_ages")
u01_sum     <- nc_read_json("nc", "u01_summary.json")
u07b_sum    <- nc_read_json("nc", "u07b_summary.json")
u02_grid    <- nc_read("nc", "u02_orthogonal_4d_grid_results.csv")
u02_mo      <- nc_read("nc", "u02_r1_nb2_monthly_fit_2010_2025.csv")
u09_env     <- nc_read("nc", "u09_ridge9_biweekly_envelope_2010_2025.csv")
u02_lm      <- nc_read("nc", "u02_landmark_5d_generative_mle.csv")

lm_rank1 <- u02_lm |> filter(grepl("^R1_global_top", regime_label))
stopifnot(nrow(lm_rank1) == 1L)

# --- Panel 3a: Counter-Clockwise Phase-Space Hysteresis Loop -----------------
loop_3a <- u01_wk |>
  arrange(cal_yr) |>
  mutate(
    inf_1k_inst = true_inf_ann_rate_100k / 100.0,
    inf_1k      = coalesce(as.numeric(stats::filter(inf_1k_inst, rep(1 / 26, 26), sides = 1)), inf_1k_inst),
    epoch_grp   = factor(
      case_when(
        cal_yr < 2020.1  ~ "Endemic",
        cal_yr < 2022.5  ~ "Trough",
        cal_yr < 2024.85 ~ "Surge",
        TRUE             ~ "Collapse"
      ),
      levels = c("Endemic", "Trough", "Surge", "Collapse")
    )
  ) |>
  filter(cal_yr >= 2019.0)

x_brk_3a <- seq(0, 150, 30)
y_brk_3a <- 1:5

eq_base_inf  <- mean(loop_3a$inf_1k[loop_3a$cal_yr < 2020.0])
eq_base_p    <- mean(loop_3a$p100_lagrangian_pct[loop_3a$cal_yr < 2020.0])
omega_eff_3a <- -log((1 - eq_base_p / 100) / (1 - 0.0025)) / (eq_base_inf / 1000)
eq_curve_3a  <- tibble(inf_1k = seq(0.05, max(x_brk_3a), length.out = 240)) |>
  mutate(p_eq = (1 - (1 - 0.0025) * exp(-(inf_1k / 1000) * omega_eff_3a)) * 100) |>
  filter(p_eq >= min(y_brk_3a), p_eq <= max(y_brk_3a))

idx_arr_3a <- vapply(c(2020.85, 2024.15, 2025.25), function(t0) which.min(abs(loop_3a$cal_yr - t0)), integer(1))
arr_3a <- tibble(
  x    = loop_3a$inf_1k[pmax(idx_arr_3a - 3L, 1L)],
  y    = loop_3a$p100_lagrangian_pct[pmax(idx_arr_3a - 3L, 1L)],
  xend = loop_3a$inf_1k[pmin(idx_arr_3a + 3L, nrow(loop_3a))],
  yend = loop_3a$p100_lagrangian_pct[pmin(idx_arr_3a + 3L, nrow(loop_3a))],
  col  = c("#21558A", "#E07A2B", "#B5447B")
)

landmarks_3a <- tibble(
  target_yr = c(2019.5, 2021.8, 2024.65, 2025.85),
  yr_tag    = c("2019", "2021", "2024", "2025"),
  nx        = c(-3.0, 2.2, -3.5, 3.2),
  ny        = c(0.15, -0.24, 0.12, 0.10),
  hj        = c(1, 0, 1, 0)
) |>
  mutate(
    idx = vapply(target_yr, function(t0) which.min(abs(loop_3a$cal_yr - t0)), integer(1)),
    px  = loop_3a$inf_1k[idx],
    py  = loop_3a$p100_lagrangian_pct[idx]
  )

p3a <- ggplot() +
  geom_line(data = eq_curve_3a, aes(x = inf_1k, y = p_eq),
            colour = "#B6C2CC", linewidth = 0.72, linetype = "dashed") +
  geom_path(data = loop_3a, aes(x = inf_1k, y = p100_lagrangian_pct, colour = epoch_grp),
            linewidth = 0.92, lineend = "round") +
  geom_segment(data = arr_3a, aes(x = x, y = y, xend = xend, yend = yend, colour = I(col)),
               linewidth = 0.80, arrow = arrow(length = grid::unit(1.35, "mm"), type = "closed"),
               show.legend = FALSE) +
  geom_point(data = landmarks_3a, aes(x = px, y = py),
             shape = 21, size = 1.65, fill = "white", colour = nc_pal[["ink"]], stroke = 0.58) +
  geom_text(data = landmarks_3a, aes(x = px + nx, y = py + ny, label = yr_tag, hjust = hj),
            family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  scale_colour_manual(
    name   = "Phase:",
    values = c("Endemic" = "#7A8691", "Trough" = "#21558A",
               "Surge" = "#E07A2B", "Collapse" = "#B5447B")
  ) +
  scale_x_continuous(breaks = x_brk_3a, limits = range(x_brk_3a), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_3a, limits = range(y_brk_3a), expand = c(0, 0)) +
  labs(x = "6-month infection rate (per 1,000 per year)", y = "Seroprevalence \u2265100 IU/mL (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.5, txt_sz = 6.0, title_sz = 6.1, sp_x = 0.8) +
  guides(colour = guide_legend(nrow = 1, byrow = TRUE, title.position = "left"))

# --- Panel 3b: China 2010–2025 National Cascade (9-Set Ridge + Static Bias) --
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
mo_3b <- u02_mo |>
  mutate(
    obs_rate_100k  = obs_cases * 12.0 / 14120.0,
    pred_rate_100k = pred_nb2_mle_cases * 12.0 / 14120.0,
    cv_nb          = sqrt(1.0 / pmax(pred_nb2_mle_cases, 1.0) + 1.0 / kappa_r1),
    lo_rate_100k   = pred_rate_100k * exp(-1.96 * cv_nb),
    hi_rate_100k   = pred_rate_100k * exp( 1.96 * cv_nb)
  )

lvls_3b <- c("True infection", "Static formula", "Notification fit", "Observed monthly")
lines_3b <- bind_rows(
  wk_r1 |> transmute(x = cal_yr, y = inf_ann_rate_100k, s = lvls_3b[1]),
  wk_r1 |> transmute(x = cal_yr, y = static_inv_100k,   s = lvls_3b[2]),
  mo_3b |> transmute(x = cal_yr, y = pred_rate_100k,    s = lvls_3b[3]),
  mo_3b |> transmute(x = cal_yr, y = obs_rate_100k,     s = lvls_3b[4])
) |> mutate(s = factor(s, levels = lvls_3b))

ridge_9 <- u02_grid |> filter(kernel == "serion_2008", delta_ll_profiled >= -3.0)
stopifnot(nrow(ridge_9) == 9L)
d21_lo <- min(ridge_9$hysteresis_D_2021_trough)
d21_hi <- max(ridge_9$hysteresis_D_2021_trough)
pk_miss_lo <- (1.0 - max(ridge_9$hysteresis_D_2024_peak)) * 100.0
pk_miss_hi <- (1.0 - min(ridge_9$hysteresis_D_2024_peak)) * 100.0
nndrs_19 <- readr::read_csv(
  file.path(nc_paths$root, "data/surveillance/unified/china_pertussis_age_year_2004_2025_19groups.csv"),
  show_col_types = FALSE
)
obs_drop_2025_pct <- (1.0 - sum(nndrs_19$cases[nndrs_19$year == 2025]) /
                            sum(nndrs_19$cases[nndrs_19$year == 2024])) * 100.0

x_brk_3b <- seq(2010, 2026, 2)
y_brk_3b <- c(0.01, 0.1, 1, 10, 100, 1000, 10000, 100000)

p3b <- ggplot() +
  annotate("rect", xmin = 2020.06, xmax = 2022.95, ymin = min(y_brk_3b), ymax = max(y_brk_3b), fill = nc_pal[["tint_blue"]], alpha = 0.72) +
  annotate("rect", xmin = 2023.90, xmax = 2025.00, ymin = min(y_brk_3b), ymax = max(y_brk_3b), fill = nc_pal[["tint_red"]], alpha = 0.72) +
  annotate("rect", xmin = 2025.00, xmax = 2026.00, ymin = min(y_brk_3b), ymax = max(y_brk_3b), fill = nc_pal[["tint_grn"]], alpha = 0.72) +
  geom_ribbon(data = wk_r1, aes(x = cal_yr, ymin = inf_lo_100k, ymax = inf_hi_100k), fill = nc_sem[["true_inf"]], alpha = 0.18) +
  geom_ribbon(data = wk_r1, aes(x = cal_yr, ymin = static_lo_100k, ymax = static_hi_100k), fill = nc_sem[["est_static"]], alpha = 0.14) +
  geom_ribbon(data = mo_3b, aes(x = cal_yr, ymin = lo_rate_100k, ymax = hi_rate_100k), fill = nc_sem[["nb2_fit"]], alpha = 0.17) +
  geom_line(data = lines_3b, aes(x = x, y = y, colour = s, linewidth = s), linetype = "solid") +
  geom_point(
    data = mo_3b |> mutate(s = factor(lvls_3b[4], levels = lvls_3b)),
    aes(x = cal_yr, y = obs_rate_100k, colour = s),
    fill = "white", shape = 21, size = 0.80, stroke = 0.36, alpha = 0.88
  ) +
  annotate("text", x = 2021.45, y = 46000,
           label = sprintf("Trough\n(%.1f\u2013%.1f\u00d7)", d21_lo, d21_hi),
           family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = nc_pal[["navy"]], lineheight = 0.88) +
  annotate("text", x = 2024.05, y = 46000,
           label = sprintf("Peak\n(\u2212%.0f\u2013%.0f%%)", pk_miss_lo, pk_miss_hi),
           family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = nc_sem[["est_static"]], lineheight = 0.88) +
  annotate("text", x = 2025.55, y = 46000,
           label = sprintf("2025\n(\u2212%.0f%%)", obs_drop_2025_pct),
           family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = nc_pal[["green"]], lineheight = 0.88) +
  scale_colour_manual(name = "Series:", values = setNames(c(nc_sem[["true_inf"]], nc_sem[["est_static"]], nc_sem[["nb2_fit"]], nc_sem[["obs_pts"]]), lvls_3b)) +
  scale_linewidth_manual(values = setNames(c(0.84, 0.80, 0.82, 0.26), lvls_3b), guide = "none") +
  scale_x_continuous(breaks = x_brk_3b, limits = range(x_brk_3b), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_3b,
                labels = c("0.01", "0.1", "1", "10", "100", "1,000", "10,000", "100,000"),
                limits = range(y_brk_3b), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Calendar year (China)", y = "Annualized rate (per 100,000, log)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.4, sp_x = 1.1) +
  guides(colour = guide_legend(
    nrow = 1, title.position = "left",
    override.aes = list(linewidth = c(0.84, 0.80, 0.82, 0.36), linetype = "solid",
                        shape = c(NA, NA, NA, 21), size = c(0, 0, 0, 1.2), fill = "white")
  ))

# --- Panel 3c: What a >=100 IU/mL Positive Measures (Four-Channel; ex-ED Fig 2c)
ch_lvls_3c <- c("Recent (<1 year)", "1\u201310 years", "Silent boost", "Background")
ph_long_3c <- nc_read("nc", "u01_dynamic_ppv_phase_age_table.csv") |>
  filter(age_key %in% c("child_5_9y", "young_adult_18_39y")) |>
  mutate(
    age_lbl = factor(ifelse(age_key == "child_5_9y", "5\u20139 years", "18\u201339 years"),
                     levels = c("5\u20139 years", "18\u201339 years")),
    ph_lbl  = factor(
      recode(phase, "2019_endemic" = "2019", "2020_strict_phsm" = "2020",
             "2021_2022_suppression" = "2021", "2024_resurgence_peak" = "2024", "2025_postpeak_collapse" = "2025"),
      levels = c("2019", "2020", "2021", "2024", "2025")
    )
  ) |>
  select(age_lbl, ph_lbl, domenech_steady_ppv_pct,
         "Recent (<1 year)" = ppv_recent_inf_lt1y_pct,
         "1\u201310 years"   = share_residual_inf_1_10y_pct,
         "Silent boost"     = share_immune_boost_pct,
         "Background"       = share_assay_bg_pct) |>
  pivot_longer(cols = all_of(ch_lvls_3c), names_to = "channel", values_to = "pct") |>
  group_by(age_lbl, ph_lbl) |>
  mutate(pct = pct / sum(pct) * 99.999) |>
  ungroup() |>
  mutate(channel = factor(channel, levels = ch_lvls_3c))

steady_3c <- ph_long_3c |> distinct(age_lbl, domenech_steady_ppv_pct)
y_brk_3c  <- seq(0, 100, 25)

p3c <- ggplot(ph_long_3c, aes(x = ph_lbl, y = pct, fill = factor(channel, levels = rev(ch_lvls_3c)))) +
  geom_col(width = 0.68, colour = "white", linewidth = 0.20) +
  geom_hline(data = steady_3c, aes(yintercept = domenech_steady_ppv_pct), linetype = "solid", colour = "white", linewidth = 0.95) +
  geom_hline(data = steady_3c, aes(yintercept = domenech_steady_ppv_pct), linetype = "solid", colour = "#141D24", linewidth = 0.48) +
  facet_wrap(~ age_lbl) +
  scale_fill_manual(
    name   = "Channel:",
    values = setNames(c(nc_sem[["ch_recent"]], nc_sem[["ch_residual"]], nc_sem[["ch_boost"]], nc_sem[["ch_bg"]]), ch_lvls_3c),
    breaks = ch_lvls_3c
  ) +
  scale_y_continuous(breaks = y_brk_3c, limits = range(y_brk_3c), expand = c(0, 0)) +
  labs(x = "Epoch", y = "Share of \u2265100 IU/mL (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, txt_sz = 5.9, title_sz = 6.0, sp_x = 0.8) +
  theme(axis.text.x = element_text(size = 6.2, angle = 45, hjust = 1),
        panel.spacing = grid::unit(2.0, "mm")) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"))

# --- Panel 3d: China Real-World Dynamic PPV Trajectories ---------------------
ppv_ages_3d <- c("child_5_9y", "adolescent_10_17y", "young_adult_18_39y")
ppv_lbls_3d <- c("5\u20139 years", "10\u201317 years", "18\u201339 years")
x_brk_3d    <- seq(2014, 2026, 3)
y_brk_3d    <- seq(0, 45, 15)

ppv_cn <- u09_env |>
  filter(age_key %in% ppv_ages_3d, cal_yr >= min(x_brk_3d)) |>
  transmute(
    cal_yr,
    age_lbl = factor(age_key, levels = ppv_ages_3d, labels = ppv_lbls_3d),
    ppv_mid = ppv_mid_pct,
    ppv_lo  = ppv_lo_pct,
    ppv_hi  = ppv_hi_pct
  )

p3d <- ggplot(ppv_cn, aes(x = cal_yr, colour = age_lbl, fill = age_lbl)) +
  annotate("rect", xmin = 2020.06, xmax = 2022.95, ymin = 0, ymax = max(y_brk_3d), fill = nc_pal[["tint_blue"]], alpha = 0.68) +
  annotate("rect", xmin = 2023.90, xmax = 2025.00, ymin = 0, ymax = max(y_brk_3d), fill = nc_pal[["tint_red"]], alpha = 0.68) +
  geom_ribbon(aes(ymin = ppv_lo, ymax = ppv_hi), alpha = 0.16, colour = NA, show.legend = FALSE) +
  geom_line(aes(y = ppv_mid), linewidth = 0.84, linetype = "solid") +
  scale_colour_manual(name = "Age:", values = setNames(c(nc_sem[["age_5_9"]], nc_sem[["age_10_17"]], nc_sem[["age_18_39"]]), ppv_lbls_3d)) +
  scale_fill_manual(values = setNames(c(nc_sem[["age_5_9"]], nc_sem[["age_10_17"]], nc_sem[["age_18_39"]]), ppv_lbls_3d)) +
  scale_x_continuous(breaks = x_brk_3d, limits = range(x_brk_3d), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_3d, limits = range(y_brk_3d), expand = c(0, 0)) +
  labs(x = "Calendar year", y = expression("PPV"[recent]*" (%)")) +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, txt_sz = 6.0, title_sz = 6.1, sp_x = 0.9) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 3e: Blinded Estimator Benchmark (rRMSE dot plot incl. misspecification)
bm_base <- nc_read("nc", "u07b_dynamic_comparator_benchmark.csv") |>
  filter(stratum == "all_ages") |>
  group_by(estimator) |>
  summarise(rrmse = mean(rel_rmse_pct), .groups = "drop") |>
  mutate(scen = "Baseline")
bm_e6 <- nc_read("nc", "u01_structural_misspecification_benchmark.csv") |>
  filter(stratum == "all_ages") |>
  group_by(estimator) |>
  summarise(rrmse = mean(rel_rmse_pct), .groups = "drop") |>
  mutate(estimator = recode(estimator,
                            "E1_struct_misspec_static"         = "E1_static_serocatalytic",
                            "E2_struct_misspec_const_ppv"      = "E2_steady_state_ppv_domenech2025",
                            "E6_lagrangian_structural_misspec" = "E5_lagrangian_blind_epistemic"),
         scen = "Triple misspecification")
bm_e78 <- nc_read("nc", "u07b_expanded_misspec_e7_e8.csv") |>
  filter(stratum == "all_ages") |>
  group_by(scenario, estimator) |>
  summarise(rrmse = mean(rel_rmse_pct), .groups = "drop") |>
  mutate(scen = ifelse(scenario == "E7_breakthrough_fast_decay", "Fast breakthrough decay", "12-province metapopulation")) |>
  select(estimator, rrmse, scen)

est_3e <- tribble(
  ~estimator,                          ~lbl,                                    ~cls,
  "E1_static_serocatalytic",           "Static formula",                        "Cross-sectional",
  "E_tvFoI_100",                       "Time-varying FoI (\u2265100, raw)",     "Serology-only",
  "E_tvFoI_multi",                     "Time-varying FoI (multi-cutoff, raw)",  "Serology-only",
  "E2_steady_state_ppv_domenech2025",  "Fixed PPV",                             "Cross-sectional",
  "E_tvFoI_100_ppv",                   "Time-varying FoI (\u2265100, PPV)",     "Serology-only",
  "E_tvFoI_multi_ppv",                 "Time-varying FoI (multi-cutoff, PPV)",  "Serology-only",
  "E3_eulerian_fixed_age_deconv",      "Fixed-age filter",                      "Surveillance-coupled",
  "E5_lagrangian_blind_epistemic",     "Birth-cohort filter (blind)",           "Surveillance-coupled",
  "E4_lagrangian_sveiars_sirws",       "Birth-cohort filter (known)",           "Surveillance-coupled"
)
scen_lvls_3e <- c("Baseline", "Triple misspecification", "Fast breakthrough decay", "12-province metapopulation")
e_df <- bind_rows(bm_base, bm_e6, bm_e78) |>
  inner_join(est_3e, by = "estimator") |>
  mutate(lbl  = factor(lbl, levels = rev(est_3e$lbl)),
         scen = factor(scen, levels = scen_lvls_3e))
stopifnot(sum(e_df$scen == "Baseline") == nrow(est_3e))
e_base <- e_df |> filter(scen == "Baseline") |>
  mutate(txt = ifelse(rrmse < 40, sprintf("%.1f%%", rrmse), sprintf("%.0f%%", rrmse)))
e_rng  <- e_df |> group_by(lbl) |> summarise(lo = min(rrmse), hi = max(rrmse), .groups = "drop")

p3e <- ggplot(e_df, aes(y = lbl)) +
  annotate("rect", xmin = 4, xmax = 100, ymin = 0.5, ymax = 3.5, fill = nc_pal[["tint_grn"]], alpha = 0.75) +
  annotate("rect", xmin = 100, xmax = 700, ymin = -Inf, ymax = Inf, fill = nc_pal[["tint_red"]], alpha = 0.45) +
  geom_vline(xintercept = 100, linetype = "dashed", colour = nc_pal[["slate"]], linewidth = 0.36) +
  geom_segment(data = e_rng, aes(x = lo, xend = hi, yend = lbl), colour = "#9FB0BE", linewidth = 0.9, alpha = 0.7) +
  geom_point(data = e_df |> filter(scen != "Baseline"), aes(x = rrmse, shape = scen),
             size = 1.35, colour = nc_pal[["slate"]], fill = "white", stroke = 0.45) +
  geom_point(data = e_base, aes(x = rrmse, colour = cls), size = 2.1) +
  geom_text(data = e_base, aes(x = 4.6, label = txt, colour = cls), hjust = 0, family = nc_font,
            fontface = "bold", size = 5.7 / ggplot2::.pt, show.legend = FALSE) +
  scale_colour_manual(name = NULL, values = c("Cross-sectional" = nc_sem[["est_static"]],
                                              "Serology-only" = nc_pal[["rose"]],
                                              "Surveillance-coupled" = nc_sem[["est_lagr_kn"]])) +
  scale_shape_manual(name = NULL, values = c("Triple misspecification" = 24, "Fast breakthrough decay" = 22,
                                             "12-province metapopulation" = 23)) +
  scale_x_log10(limits = c(4, 700), breaks = c(10, 30, 100, 300),
                labels = c("10%", "30%", "100%", "300%"), expand = c(0, 0)) +
  labs(x = "Relative RMSE across 5 epochs (%, log)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 1.4, txt_sz = 5.5, title_sz = 5.6, sp_x = 0.5, box = "vertical") +
  theme(axis.text.y = element_text(size = 6.1), legend.spacing.y = grid::unit(0.2, "mm")) +
  guides(colour = guide_legend(order = 1, nrow = 1), shape = guide_legend(order = 2, nrow = 2, byrow = TRUE))

# --- Assemble Asymmetric 24-Column Wide Mosaic & Export ----------------------
fig3_full <- nc_mosaic(
  panels = list(a = p3a, b = p3b, c = p3c, d = p3d, e = p3e),
  design = c(
    area(1, 1, 1, 8),  area(1, 9,  1, 24),
    area(2, 1, 2, 8),  area(2, 9,  2, 14), area(2, 15, 2, 24)
  ),
  free_types = c("panel", "label", "label", "panel", "label"),
  heights    = c(1.00, 1.00)
)

nc_save_figure(fig3_full, "Fig3_Waves_Decouple_Seropositivity", width_mm = 236, height_mm = 150)
