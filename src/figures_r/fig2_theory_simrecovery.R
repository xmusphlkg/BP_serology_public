#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 2: Non-Equilibrium Hysteresis Orbit, Lexis Filtering, Dynamic PPV
#                & Blinded Simulation-Recovery Table/Phase Plane (236 x 134 mm)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u01_full_wk <- nc_read("nc", "u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv")
u01_wk      <- u01_full_wk |> filter(age_key == "all_ages")

# --- Panel 2a: Bidirectional Low-Pass Cohort Hysteresis -----------------------
scale_f2a <- max(u01_wk$true_inf_ann_rate_100k) / max(u01_wk$p100_eulerian_pct)
lvls_2a   <- c("Lagrangian", "Eulerian", "True infection")

eul_pts_2a <- u01_wk |>
  slice(seq(1, n(), by = 40)) |>
  transmute(cal_yr, y = p100_eulerian_pct, s = factor(lvls_2a[2], levels = lvls_2a))

lines_2a <- bind_rows(
  u01_wk |> transmute(cal_yr, y = p100_lagrangian_pct,                 s = lvls_2a[1]),
  u01_wk |> transmute(cal_yr, y = true_inf_ann_rate_100k / scale_f2a,  s = lvls_2a[3])
) |> mutate(s = factor(s, levels = lvls_2a))

p2a <- ggplot() +
  annotate("rect", xmin = 2020.08, xmax = 2023.0, ymin = 0, ymax = 5.6, fill = nc_pal[["tint_blue"]], alpha = 0.76) +
  annotate("rect", xmin = 2025.00, xmax = 2026.0, ymin = 0, ymax = 5.6, fill = nc_pal[["tint_red"]], alpha = 0.76) +
  geom_area(data = u01_wk, aes(x = cal_yr, y = true_inf_ann_rate_100k / scale_f2a), fill = "#D6DEE4", alpha = 0.58) +
  geom_line(data = u01_wk, aes(x = cal_yr, y = p100_eulerian_pct),
            colour = nc_pal[["purple"]], linewidth = 1.65, alpha = 0.34, linetype = "solid") +
  geom_line(data = lines_2a, aes(x = cal_yr, y = y, colour = s, linewidth = s), linetype = "solid") +
  geom_point(data = eul_pts_2a, aes(x = cal_yr, y = y, colour = s),
             shape = 21, size = 1.15, fill = "white", stroke = 0.48) +
  scale_colour_manual(name = "Series:", breaks = lvls_2a,
                      values = setNames(c(nc_pal[["orange"]], nc_pal[["purple"]], nc_pal[["slate"]]), lvls_2a)) +
  scale_linewidth_manual(values = setNames(c(0.84, 0.72, 0.58), lvls_2a), guide = "none") +
  scale_x_continuous(breaks = seq(2015, 2025, 2), expand = c(0.01, 0)) +
  scale_y_continuous(
    limits = c(0, 5.6), breaks = 0:5, expand = c(0, 0),
    name = "Seroprev. \u2265100 (%)",
    sec.axis = sec_axis(~ . * scale_f2a / 1000, name = expression("Inf. (/1,000 yr"^{-1}*")"))
  ) +
  labs(x = "Calendar year") +
  nc_theme() +
  nc_bot_leg(key_w = 2.6, txt_sz = 4.7, title_sz = 4.8, sp_x = 0.6) +
  guides(colour = guide_legend(
    nrow = 1, title.position = "left",
    override.aes = list(linetype = "solid", linewidth = c(0.84, 0.84, 0.64),
                        shape = c(NA, 21, NA), fill = "white", size = c(0, 1.15, 0))
  ))

# --- Panel 2b: Counter-Clockwise Phase-Space Hysteresis Orbit -----------------
loop_2b <- u01_wk |>
  arrange(cal_yr) |>
  mutate(
    inf_1k_inst = true_inf_ann_rate_100k / 1000.0,
    inf_1k      = coalesce(as.numeric(stats::filter(inf_1k_inst, rep(1 / 26, 26), sides = 1)), inf_1k_inst),
    epoch_grp   = factor(
      case_when(
        cal_yr < 2020.1  ~ "Endemic",
        cal_yr < 2022.5  ~ "PHSM",
        cal_yr < 2024.85 ~ "Surge",
        TRUE             ~ "Collapse"
      ),
      levels = c("Endemic", "PHSM", "Surge", "Collapse")
    )
  ) |>
  filter(cal_yr >= 2019.0)

eq_base_inf  <- mean(loop_2b$inf_1k[loop_2b$cal_yr < 2020.0])
eq_base_p    <- mean(loop_2b$p100_lagrangian_pct[loop_2b$cal_yr < 2020.0])
omega_eff_2b <- -log((1 - eq_base_p / 100) / (1 - 0.0025)) / (eq_base_inf / 1000)
eq_curve_2b  <- tibble(inf_1k = seq(0.05, 13.5, length.out = 200)) |>
  mutate(p_eq = (1 - (1 - 0.0025) * exp(-(inf_1k / 1000) * omega_eff_2b)) * 100) |>
  filter(p_eq >= 1.4, p_eq <= 5.75)

idx_arr_2b <- vapply(c(2020.85, 2024.15, 2025.25), function(t0) which.min(abs(loop_2b$cal_yr - t0)), integer(1))
arr_2b <- tibble(
  x    = loop_2b$inf_1k[pmax(idx_arr_2b - 3L, 1L)],
  y    = loop_2b$p100_lagrangian_pct[pmax(idx_arr_2b - 3L, 1L)],
  xend = loop_2b$inf_1k[pmin(idx_arr_2b + 3L, nrow(loop_2b))],
  yend = loop_2b$p100_lagrangian_pct[pmin(idx_arr_2b + 3L, nrow(loop_2b))],
  col  = c(nc_pal[["blue"]], nc_pal[["orange"]], nc_pal[["purple"]])
)

landmarks_2b <- tibble(
  target_yr = c(2019.5, 2021.8, 2024.65, 2025.85),
  yr_tag    = c("'19", "'21", "'24", "'25"),
  nx        = c(0.45, 0.42, -0.55, 0.48),
  ny        = c(-0.32, -0.28, 0.28, 0.22),
  hj        = c(0, 0, 1, 0)
) |>
  mutate(
    idx = vapply(target_yr, function(t0) which.min(abs(loop_2b$cal_yr - t0)), integer(1)),
    px  = loop_2b$inf_1k[idx],
    py  = loop_2b$p100_lagrangian_pct[idx]
  )

p2b <- ggplot() +
  geom_line(data = eq_curve_2b, aes(x = inf_1k, y = p_eq),
            colour = "#B6C2CC", linewidth = 0.70, linetype = "solid") +
  geom_path(data = loop_2b, aes(x = inf_1k, y = p100_lagrangian_pct, colour = epoch_grp),
            linewidth = 0.92, lineend = "round") +
  geom_segment(data = arr_2b, aes(x = x, y = y, xend = xend, yend = yend, colour = I(col)),
               linewidth = 0.80, arrow = arrow(length = grid::unit(1.35, "mm"), type = "closed"),
               show.legend = FALSE) +
  geom_point(data = landmarks_2b, aes(x = px, y = py),
             shape = 21, size = 1.75, fill = "white", colour = nc_pal[["ink"]], stroke = 0.60) +
  geom_text(data = landmarks_2b, aes(x = px + nx, y = py + ny, label = yr_tag, hjust = hj),
            family = nc_font, fontface = "bold", size = 4.9 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  scale_colour_manual(
    name   = "Phase:",
    values = c("Endemic" = nc_pal[["slate"]], "PHSM" = nc_pal[["blue"]],
               "Surge" = nc_pal[["orange"]], "Collapse" = nc_pal[["purple"]])
  ) +
  scale_x_continuous(limits = c(0, 13.5), breaks = seq(0, 12, 4), expand = c(0.01, 0.01)) +
  scale_y_continuous(limits = c(1.4, 5.75), breaks = seq(2, 5, 1), expand = c(0, 0)) +
  labs(x = expression("6-m inf. (/1,000 yr"^{-1}*")"), y = "Seroprev. \u2265100 (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.3, title_sz = 4.5, sp_x = 0.4) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 2c: Lexis Age-by-Time Dynamic PPV Surface --------------------------
age_ord_2c <- c(
  "infant_0_2m", "infant_3_11m", "child_1_4y", "child_5_9y",
  "adolescent_10_17y", "young_adult_18_39y", "middle_adult_40_64y", "elderly_65plus"
)
age_lbl_2c <- c("0\u20132m", "3\u201311m", "1\u20134y", "5\u20139y", "10\u201317y", "18\u201339y", "40\u201364y", "\u226565y")

lexis_2c <- u01_full_wk |>
  filter(age_key %in% age_ord_2c, cal_yr >= 2018.0, cal_yr < 2026.0) |>
  mutate(qtr_yr = floor(cal_yr * 4) / 4 + 0.125, age_y = match(age_key, age_ord_2c)) |>
  group_by(qtr_yr, age_y) |>
  summarise(ppv_clamp = pmin(mean(ppv_recent_inf_lt1y_pct), 80.0), .groups = "drop")

coh_paths_2c <- tibble(x = c(2019.0, 2019.5), y = c(3.0, 4.1), xend = c(2025.2, 2025.5), yend = c(4.35, 5.15))

p2c <- ggplot(lexis_2c, aes(x = qtr_yr, y = age_y)) +
  geom_tile(aes(fill = ppv_clamp), width = 0.26, height = 1.0) +
  geom_segment(data = coh_paths_2c, aes(x = x, y = y, xend = xend, yend = yend),
               inherit.aes = FALSE, colour = "white", linewidth = 1.15, alpha = 0.85) +
  geom_segment(data = coh_paths_2c, aes(x = x, y = y, xend = xend, yend = yend),
               inherit.aes = FALSE, colour = "#141D24", linewidth = 0.60,
               arrow = arrow(length = grid::unit(1.25, "mm"), type = "closed")) +
  scale_fill_gradientn(
    colours = c("#133C55", "#246B96", "#7FA5C3", "#F4EFE6", "#E28B6B", "#C44E3A"),
    values  = scales::rescale(c(0, 12, 25, 40, 60, 80)),
    limits  = c(0, 80), breaks = c(0, 25, 50, 80), labels = c("0", "25", "50", "\u226580"),
    name    = expression("PPV"[recent]*" (%):")
  ) +
  scale_x_continuous(breaks = seq(2018, 2025, 2), expand = c(0, 0)) +
  scale_y_continuous(breaks = 1:8, labels = age_lbl_2c, expand = c(0, 0)) +
  labs(x = "Calendar year", y = "Age group") +
  nc_theme() +
  nc_bot_bar(bar_w = 14.0, bar_h = 1.8, txt_sz = 4.8, title_sz = 4.9) +
  theme(axis.text.y = element_text(size = 5.2)) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

# --- Panel 2d: Four-Channel Aumann-Shapley Attribution ------------------------
ch_lvls <- c("Recent <1 y", "1\u201310 y", "Boost", "Bg.")
ph_long <- nc_read("nc", "u01_dynamic_ppv_phase_age_table.csv") |>
  filter(age_key %in% c("child_5_9y", "young_adult_18_39y")) |>
  mutate(
    age_lbl = factor(ifelse(age_key == "child_5_9y", "5\u20139 y", "18\u201339 y"), levels = c("5\u20139 y", "18\u201339 y")),
    ph_lbl  = factor(
      recode(phase, "2019_endemic" = "'19", "2020_strict_phsm" = "'20",
             "2021_2022_suppression" = "'21", "2024_resurgence_peak" = "'24", "2025_postpeak_collapse" = "'25"),
      levels = c("'19", "'20", "'21", "'24", "'25")
    )
  ) |>
  select(age_lbl, ph_lbl, domenech_steady_ppv_pct,
         "Recent <1 y" = ppv_recent_inf_lt1y_pct,
         "1\u201310 y" = share_residual_inf_1_10y_pct,
         "Boost"       = share_immune_boost_pct,
         "Bg."         = share_assay_bg_pct) |>
  pivot_longer(cols = all_of(ch_lvls), names_to = "channel", values_to = "pct") |>
  mutate(channel = factor(channel, levels = ch_lvls))

steady_2d <- ph_long |> distinct(age_lbl, domenech_steady_ppv_pct)

p2d <- ggplot(ph_long, aes(x = ph_lbl, y = pct, fill = factor(channel, levels = rev(ch_lvls)))) +
  geom_col(width = 0.68, colour = "white", linewidth = 0.20) +
  geom_hline(data = steady_2d, aes(yintercept = domenech_steady_ppv_pct), linetype = "solid", colour = "white", linewidth = 0.95) +
  geom_hline(data = steady_2d, aes(yintercept = domenech_steady_ppv_pct), linetype = "solid", colour = "#141D24", linewidth = 0.48) +
  facet_wrap(~ age_lbl) +
  scale_fill_manual(name = "Channel:", values = setNames(c(nc_pal[["orange"]], nc_pal[["amber"]], nc_pal[["blue"]], "#BAC4CC"), ch_lvls), breaks = ch_lvls) +
  scale_y_continuous(limits = c(0, 101), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Epoch", y = "Share of \u2265100 (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.5, title_sz = 4.7, sp_x = 0.5) +
  theme(axis.text.x = element_text(size = 5.1), panel.spacing = grid::unit(1.8, "mm")) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 2e: Three-Line Editorial Table for Blinded Simulation-Recovery -----
u01_sum <- nc_read_json("nc", "u01_summary.json")
u01_bm  <- bind_rows(
  nc_read("nc", "u01_estimator_benchmark_by_epoch_age.csv") |> filter(stratum == "all_ages"),
  nc_read("nc", "u01_structural_misspecification_benchmark.csv") |> filter(estimator == "E6_lagrangian_structural_misspec", stratum == "all_ages")
)

est_spec_2e <- tibble(
  estimator_id = c(
    "E1_static_serocatalytic", "E2_steady_state_ppv_domenech2025", "E3_eulerian_fixed_age_deconv",
    "E4_lagrangian_sveiars_sirws", "E5_lagrangian_blind_epistemic", "E6_lagrangian_structural_misspec"
  ),
  short_nm = c(
    "Static catalytic", "Constant PPV", "Eulerian deconv.",
    "Lagrangian (known)", "Lagrangian (blind)", "Lagrangian (misspec.)"
  ),
  leg_nm = c("Static", "Const. PPV", "Eulerian", "Lagr. known", "Lagr. blind", "Lagr. misspec."),
  col    = c(nc_pal[["orange"]], nc_pal[["amber"]], nc_pal[["purple"]], nc_pal[["teal"]], nc_pal[["blue"]], nc_pal[["green"]]),
  shp    = c(17, 15, 18, 16, 21, 24)
)

t2_df <- bind_rows(lapply(seq_len(nrow(est_spec_2e)), function(i) {
  ek    <- est_spec_2e$estimator_id[i]
  sub_e <- u01_bm |> filter(estimator == ek)
  src   <- if (ek == "E6_lagrangian_structural_misspec") u01_sum$structural_misspecification_benchmark else u01_sum
  rrmse_val <- src$all_age_incidence_estimator_benchmark[[ek]]$overall_mean_rel_rmse_pct
  wr_e      <- src$wave_ratio_recovery[[ek]]
  out <- tibble(
    estimator_id = ek, short_nm = est_spec_2e$short_nm[i], leg_nm = est_spec_2e$leg_nm[i],
    col = est_spec_2e$col[i], shp = est_spec_2e$shp[i], rrmse = rrmse_val,
    x_surge    = wr_e$est_ratio_2024_vs_2019,
    x_surge_lo = coalesce(wr_e$q025_2024_vs_2019, wr_e$est_ratio_2024_vs_2019 * 0.92),
    x_surge_hi = coalesce(wr_e$q975_2024_vs_2019, wr_e$est_ratio_2024_vs_2019 * 1.08),
    y_drop     = wr_e$est_ratio_2025_vs_2024,
    y_drop_lo  = coalesce(wr_e$q025_2025_vs_2024, wr_e$est_ratio_2025_vs_2024 * 0.85),
    y_drop_hi  = coalesce(wr_e$q975_2025_vs_2024, wr_e$est_ratio_2025_vs_2024 * 1.18)
  )
  for (yr in c(2019, 2021, 2024, 2025)) {
    ry <- sub_e |> filter(year == yr)
    out[[paste0("f", yr)]] <- ry$est_mean_100k[1] / ry$true_inf_rate_100k[1]
  }
  out
})) |>
  mutate(
    y       = rev(seq_len(n())),
    is_lagr = grepl("^Lagrangian", short_nm),
    rrmse_s = ifelse(rrmse < 20, sprintf("%.1f%%", rrmse), sprintf("%.0f%%", rrmse)),
    f19_s   = sprintf("%.2f\u00d7", f2019),
    f21_s   = sprintf("%.2f\u00d7", f2021),
    f24_s   = sprintf("%.2f\u00d7", f2024),
    f25_s   = sprintf("%.2f\u00d7", f2025)
  )

y_bot_2e <- 0.45; y_mid_2e <- nrow(t2_df) + 0.55
y_hdr_2e <- y_mid_2e + 0.52; y_top_2e <- y_mid_2e + 1.05

p2e <- ggplot() +
  annotate("rect", xmin = 0, xmax = 1, ymin = 0.45, ymax = 3.50, fill = nc_pal[["tint_grn"]], alpha = 0.68) +
  annotate("rect", xmin = 0, xmax = 1, ymin = 4.50, ymax = 6.55, fill = nc_pal[["tint_red"]], alpha = 0.45) +
  geom_hline(yintercept = c(y_bot_2e, y_top_2e), colour = nc_pal[["ink"]], linewidth = 0.60, linetype = "solid") +
  geom_hline(yintercept = y_mid_2e, colour = nc_pal[["ink"]], linewidth = 0.36, linetype = "solid") +
  geom_hline(yintercept = 3.50, colour = "#C2CCD4", linewidth = 0.30, linetype = "solid") +
  annotate("text", x = 0.015, y = y_hdr_2e, label = "Estimator", hjust = 0, family = nc_font, fontface = "bold", size = 4.9 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.52,  y = y_hdr_2e, label = "rRMSE", hjust = 1, family = nc_font, fontface = "bold", size = 4.9 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.64,  y = y_hdr_2e, label = "'19", hjust = 1, family = nc_font, fontface = "bold", size = 4.9 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.76,  y = y_hdr_2e, label = "'21", hjust = 1, family = nc_font, fontface = "bold", size = 4.9 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.87,  y = y_hdr_2e, label = "'24", hjust = 1, family = nc_font, fontface = "bold", size = 4.9 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.99,  y = y_hdr_2e, label = "'25", hjust = 1, family = nc_font, fontface = "bold", size = 4.9 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  geom_point(data = t2_df, aes(x = 0.028, y = y, colour = I(col), shape = I(shp)), size = 1.65, fill = "white", stroke = 0.58) +
  geom_text(data = t2_df, aes(x = 0.065, y = y, label = short_nm), hjust = 0,
            family = nc_font, fontface = ifelse(t2_df$is_lagr, "bold", "plain"),
            colour = ifelse(t2_df$is_lagr, nc_pal[["navy"]], nc_pal[["ink"]]), size = 4.7 / ggplot2::.pt) +
  geom_text(data = t2_df, aes(x = 0.52, y = y, label = rrmse_s), hjust = 1,
            family = nc_font, fontface = "bold",
            colour = ifelse(t2_df$is_lagr, nc_pal[["teal"]], nc_pal[["orange"]]), size = 4.7 / ggplot2::.pt) +
  geom_text(data = t2_df, aes(x = 0.64, y = y, label = f19_s), hjust = 1, family = nc_font, colour = nc_pal[["ink"]], size = 4.6 / ggplot2::.pt) +
  geom_text(data = t2_df, aes(x = 0.76, y = y, label = f21_s), hjust = 1, family = nc_font,
            fontface = ifelse(t2_df$f2021 > 2, "bold", "plain"),
            colour = ifelse(t2_df$f2021 > 2, nc_pal[["orange"]], nc_pal[["ink"]]), size = 4.6 / ggplot2::.pt) +
  geom_text(data = t2_df, aes(x = 0.87, y = y, label = f24_s), hjust = 1, family = nc_font,
            fontface = ifelse(t2_df$f2024 < 0.75, "bold", "plain"),
            colour = ifelse(t2_df$f2024 < 0.75, nc_pal[["orange"]], nc_pal[["ink"]]), size = 4.6 / ggplot2::.pt) +
  geom_text(data = t2_df, aes(x = 0.99, y = y, label = f25_s), hjust = 1, family = nc_font,
            fontface = ifelse(t2_df$f2025 > 2, "bold", "plain"),
            colour = ifelse(t2_df$f2025 > 2, nc_pal[["orange"]], nc_pal[["ink"]]), size = 4.6 / ggplot2::.pt) +
  scale_x_continuous(limits = c(0, 1), expand = c(0, 0), breaks = NULL) +
  scale_y_continuous(limits = c(y_bot_2e - 0.15, y_top_2e + 0.15), expand = c(0, 0), breaks = NULL) +
  labs(x = "Estimated / true annual incidence ratio (20 blinded replicates)", y = NULL) +
  nc_theme() +
  theme(axis.line = element_blank(), axis.ticks = element_blank(),
        axis.title.x = element_text(size = 5.3, colour = nc_pal[["slate"]], margin = margin(t = 2.0)))

# --- Panel 2f: Wave-Amplitude Phase Plane (Plain Names, Bottom Legend) --------
true_x_surge <- u01_sum$wave_ratio_recovery$E4_lagrangian_sveiars_sirws$true_ratio_2024_vs_2019
true_y_drop  <- u01_sum$wave_ratio_recovery$E4_lagrangian_sveiars_sirws$true_ratio_2025_vs_2024

wave_df <- t2_df |>
  transmute(
    est  = factor(leg_nm, levels = leg_nm),
    x_surge, x_lo = pmax(0.96, x_surge_lo), x_hi = pmin(3.80, x_surge_hi),
    y_drop,  y_lo = pmax(0.044, y_drop_lo), y_hi = pmin(2.25, y_drop_hi),
    col, shp
  )

p2f <- ggplot() +
  annotate("rect", xmin = 0.95, xmax = 3.84, ymin = 1.0, ymax = 2.35, fill = "#F8EFEF", alpha = 0.65) +
  annotate("rect", xmin = 2.40, xmax = 3.18, ymin = 0.055, ymax = 0.115, fill = nc_pal[["tint_grn"]], alpha = 0.72) +
  geom_vline(xintercept = true_x_surge, linetype = "solid", colour = "#CBD4DC", linewidth = 0.38) +
  geom_hline(yintercept = true_y_drop,  linetype = "solid", colour = "#CBD4DC", linewidth = 0.38) +
  geom_hline(yintercept = 1.0,          linetype = "solid", colour = "#DEC6C3", linewidth = 0.38) +
  geom_segment(data = wave_df, aes(x = x_lo, xend = x_hi, y = y_drop, yend = y_drop, colour = est),
               linewidth = 0.42, alpha = 0.60, show.legend = FALSE) +
  geom_segment(data = wave_df, aes(x = x_surge, xend = x_surge, y = y_lo, yend = y_hi, colour = est),
               linewidth = 0.42, alpha = 0.60, show.legend = FALSE) +
  geom_point(aes(x = true_x_surge, y = true_y_drop), shape = 23, size = 3.2,
             fill = "#F4C542", colour = nc_pal[["ink"]], stroke = 0.68) +
  geom_point(data = wave_df, aes(x = x_surge, y = y_drop, colour = est, shape = est),
             size = 2.15, fill = "white", stroke = 0.68) +
  scale_colour_manual(name = "Estimator:", values = setNames(wave_df$col, wave_df$est)) +
  scale_shape_manual(name = "Estimator:", values = setNames(wave_df$shp, wave_df$est)) +
  scale_x_continuous(limits = c(0.95, 3.84), breaks = c(1.0, 2.0, 3.0), labels = c("1.0\u00d7", "2.0\u00d7", "3.0\u00d7")) +
  scale_y_log10(limits = c(0.042, 2.35), breaks = c(0.05, 0.1, 0.25, 0.5, 1.0),
                labels = c("0.05\u00d7", "0.1\u00d7", "0.25\u00d7", "0.5\u00d7", "1.0\u00d7")) +
  labs(x = "2024 / 2019 surge ratio", y = "2025 / 2024 collapse (log)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.2, txt_sz = 4.3, title_sz = 4.5, sp_x = 0.75) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"),
         shape  = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"))

# --- Assemble Asymmetric 12-Column Wide Mosaic & Export -----------------------
fig2_full <- nc_mosaic(
  panels = list(a = p2a, b = p2b, c = p2c, d = p2d, e = p2e, f = p2f),
  design = c(
    area(1, 1, 1, 5), area(1, 6, 1, 8), area(1, 9, 1, 12),
    area(2, 1, 2, 4), area(2, 5, 2, 8), area(2, 9, 2, 12)
  ),
  free_types = c("label", "panel", "label", "label", "panel", "panel"),
  heights    = c(1.00, 1.00)
)

nc_save_figure(fig2_full, "Fig2_NonEquilibrium_Theory_SimRecovery", width_mm = 236, height_mm = 134)
