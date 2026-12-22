#!/usr/bin/env Rscript
# ==============================================================================
# Extended Data Figure 1: Birth-Cohort Filtering, Lexis PPV Surface &
#                         Wave-Amplitude Recovery (236 x 146 mm; 3 panels a–c)
#   (Four-channel attribution, former panel c, promoted to main Fig 3c.)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u01_full_wk <- nc_read("nc", "u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv")
u01_wk      <- u01_full_wk |> filter(age_key == "all_ages")
u01_sum     <- nc_read_json("nc", "u01_summary.json")
u07b_sum    <- nc_read_json("nc", "u07b_summary.json")
u01_wr      <- nc_read("nc", "fig_ext_u01_wave_ratio_intervals.csv")

# --- Panel a: Simulated Suppression-to-Resurgence Wave -----------------------
x_brk_a  <- c(2015, 2017, 2019, 2021, 2023, 2025)
x_lim_a  <- c(2015, 2026)
y_brk_a  <- 0:5
scale_a  <- 4000.0
lvls_a   <- c("Birth-cohort", "Fixed-age", "True infection")

eul_pts_a <- u01_wk |>
  slice(seq(1, n(), by = 40)) |>
  transmute(cal_yr, y = p100_eulerian_pct, s = factor(lvls_a[2], levels = lvls_a))

lines_a <- bind_rows(
  u01_wk |> transmute(cal_yr, y = p100_lagrangian_pct,                s = lvls_a[1]),
  u01_wk |> transmute(cal_yr, y = true_inf_ann_rate_100k / scale_a,   s = lvls_a[3])
) |> mutate(s = factor(s, levels = lvls_a))

pa <- ggplot() +
  annotate("rect", xmin = 2020.08, xmax = 2023.0, ymin = 0, ymax = max(y_brk_a), fill = nc_pal[["tint_blue"]], alpha = 0.76) +
  annotate("rect", xmin = 2025.00, xmax = 2026.0, ymin = 0, ymax = max(y_brk_a), fill = nc_pal[["tint_red"]], alpha = 0.76) +
  geom_area(data = u01_wk, aes(x = cal_yr, y = true_inf_ann_rate_100k / scale_a), fill = "#DCE3E8", alpha = 0.60) +
  geom_line(data = u01_wk, aes(x = cal_yr, y = p100_eulerian_pct),
            colour = nc_sem[["est_euler"]], linewidth = 1.65, alpha = 0.32, linetype = "solid") +
  geom_line(data = lines_a, aes(x = cal_yr, y = y, colour = s, linewidth = s), linetype = "solid") +
  geom_point(data = eul_pts_a, aes(x = cal_yr, y = y, colour = s),
             shape = 21, size = 1.15, fill = "white", stroke = 0.48) +
  scale_colour_manual(name = "Series:", breaks = lvls_a,
                      values = setNames(c("#8E3B46", nc_sem[["est_euler"]], "#37474F"), lvls_a)) +
  scale_linewidth_manual(values = setNames(c(0.84, 0.72, 0.58), lvls_a), guide = "none") +
  scale_x_continuous(breaks = x_brk_a, limits = x_lim_a, expand = c(0, 0)) +
  scale_y_continuous(
    breaks = y_brk_a, limits = range(y_brk_a), expand = c(0, 0),
    name = "Seroprevalence \u2265100 IU/mL (%)",
    sec.axis = sec_axis(~ . * 40.0, name = "Infection rate (per 1,000 per year)", breaks = seq(0, 200, 40))
  ) +
  coord_cartesian(clip = "off") +
  labs(x = "Calendar year") +
  nc_theme() +
  nc_bot_leg(key_w = 2.4, sp_x = 1.1) +
  guides(colour = guide_legend(
    nrow = 1, title.position = "left",
    override.aes = list(linetype = "solid", linewidth = c(0.84, 0.84, 0.64),
                        shape = c(NA, 21, NA), fill = "white", size = c(0, 1.15, 0))
  ))

# --- Panel b: Lexis Age-by-Time Dynamic PPV Surface --------------------------
age_ord_b <- c(
  "infant_0_2m", "infant_3_11m", "child_1_4y", "child_5_9y",
  "adolescent_10_17y", "young_adult_18_39y", "middle_adult_40_64y", "elderly_65plus"
)
age_lbl_b <- c("0\u20132 months", "3\u201311 months", "1\u20134 years", "5\u20139 years",
               "10\u201317 years", "18\u201339 years", "40\u201364 years", "\u226565 years")

lexis_b <- u01_full_wk |>
  filter(age_key %in% age_ord_b, cal_yr >= 2018.0, cal_yr < 2026.0) |>
  mutate(qtr_yr = floor(cal_yr * 4) / 4 + 0.125, age_y = match(age_key, age_ord_b)) |>
  group_by(qtr_yr, age_y) |>
  summarise(ppv_clamp = pmin(mean(ppv_recent_inf_lt1y_pct), 80.0), .groups = "drop")

coh_paths_b <- tibble(x = c(2019.0, 2019.5), y = c(3.0, 4.1), xend = c(2025.2, 2025.5), yend = c(4.35, 5.15))
x_brk_b     <- seq(2018, 2026, 2)

pb <- ggplot(lexis_b, aes(x = qtr_yr, y = age_y)) +
  geom_tile(aes(fill = ppv_clamp), width = 0.25, height = 1.0) +
  geom_segment(data = coh_paths_b, aes(x = x, y = y, xend = xend, yend = yend),
               inherit.aes = FALSE, colour = "white", linewidth = 1.15, alpha = 0.85) +
  geom_segment(data = coh_paths_b, aes(x = x, y = y, xend = xend, yend = yend),
               inherit.aes = FALSE, colour = "#141D24", linewidth = 0.60,
               arrow = arrow(length = grid::unit(1.25, "mm"), type = "closed")) +
  scale_fill_gradientn(
    colours = c("#133C55", "#246B96", "#7FA5C3", "#F4EFE6", "#E28B6B", "#C44E3A"),
    values  = scales::rescale(c(0, 12, 25, 40, 60, 80)),
    limits  = c(0, 80), breaks = c(0, 25, 50, 80), labels = c("0", "25", "50", "\u226580"),
    name    = expression("PPV"[recent]*" (%):")
  ) +
  scale_x_continuous(breaks = x_brk_b, limits = range(x_brk_b), expand = c(0, 0)) +
  scale_y_continuous(breaks = 1:8, labels = age_lbl_b, limits = c(0.5, 8.5), expand = c(0, 0)) +
  labs(x = "Calendar year", y = "Age group") +
  nc_theme() +
  nc_bot_bar(bar_w = 28.0, bar_h = 2.0) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

# --- Panel c (former d): Wave-Amplitude Recovery Phase Plane (with clean bottom legend) -
tvfoi_wr_src <- u07b_sum$benchmark1_dynamic_comparators$wave_ratio_recovery$E_tvFoI_multi_ppv
u01_wr <- bind_rows(
  u01_wr,
  tibble(
    estimator_id            = "E_tvFoI_multi_ppv",
    true_ratio_2024_vs_2019 = tvfoi_wr_src$true_peak_2024_vs_2019,
    est_ratio_2024_vs_2019  = tvfoi_wr_src$est_peak_2024_vs_2019_ratio_of_means,
    q025_2024_vs_2019       = tvfoi_wr_src$est_peak_2024_vs_2019_q025,
    q975_2024_vs_2019       = tvfoi_wr_src$est_peak_2024_vs_2019_q975,
    true_ratio_2025_vs_2024 = tvfoi_wr_src$true_collapse_2025_vs_2024,
    est_ratio_2025_vs_2024  = tvfoi_wr_src$est_collapse_2025_vs_2024_ratio_of_means,
    q025_2025_vs_2024       = tvfoi_wr_src$est_collapse_2025_vs_2024_q025,
    q975_2025_vs_2024       = tvfoi_wr_src$est_collapse_2025_vs_2024_q975
  )
)

est_spec_d <- tibble(
  estimator_id = c(
    "E1_static_serocatalytic", "E2_steady_state_ppv_domenech2025", "E_tvFoI_multi_ppv",
    "E3_eulerian_fixed_age_deconv",
    "E4_lagrangian_sveiars_sirws", "E5_lagrangian_blind_epistemic", "E6_lagrangian_structural_misspec"
  ),
  leg_nm = c(
    "Static", "Fixed PPV", "Time-varying FoI", "Fixed-age",
    "Cohort (known)", "Cohort (blind)", "Cohort (misspecified)"
  ),
  col = c(
    nc_sem[["est_static"]], nc_sem[["est_fppv"]], nc_pal[["rose"]], nc_sem[["est_euler"]],
    nc_sem[["est_lagr_kn"]], nc_sem[["est_lagr_bl"]], nc_sem[["est_lagr_ms"]]
  ),
  shp = c(17, 15, 25, 18, 16, 21, 24)
)

true_x_surge <- u01_sum$wave_ratio_recovery$E4_lagrangian_sveiars_sirws$true_ratio_2024_vs_2019
true_y_drop  <- u01_sum$wave_ratio_recovery$E4_lagrangian_sveiars_sirws$true_ratio_2025_vs_2024
x_brk_d      <- seq(0.5, 4.5, 1.0)
y_brk_d      <- c(0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
y_lim_d      <- c(0.032, 2.0)

wave_df <- est_spec_d |>
  inner_join(u01_wr, by = "estimator_id") |>
  transmute(
    est        = factor(leg_nm, levels = leg_nm),
    x_surge    = est_ratio_2024_vs_2019,
    x_lo       = pmax(q025_2024_vs_2019, min(x_brk_d)),
    x_hi_clip  = pmin(q975_2024_vs_2019, max(x_brk_d)),
    x_hi_trunc = q975_2024_vs_2019 > max(x_brk_d),
    y_drop     = est_ratio_2025_vs_2024,
    y_lo       = pmax(q025_2025_vs_2024, y_lim_d[1]),
    y_hi       = pmin(q975_2025_vs_2024, y_lim_d[2]),
    col, shp
  )

pd <- ggplot() +
  annotate("rect", xmin = min(x_brk_d), xmax = max(x_brk_d), ymin = 1.0, ymax = y_lim_d[2], fill = "#F8EFEF", alpha = 0.65) +
  annotate("rect", xmin = 2.35, xmax = 3.56, ymin = 0.058, ymax = 0.138, fill = nc_pal[["tint_grn"]], alpha = 0.72) +
  geom_vline(xintercept = true_x_surge, linetype = "solid", colour = "#CBD4DC", linewidth = 0.38) +
  geom_hline(yintercept = true_y_drop,  linetype = "solid", colour = "#CBD4DC", linewidth = 0.38) +
  geom_hline(yintercept = 1.0,          linetype = "solid", colour = "#DEC6C3", linewidth = 0.38) +
  geom_segment(data = wave_df |> filter(!x_hi_trunc),
               aes(x = x_lo, xend = x_hi_clip, y = y_drop, yend = y_drop, colour = est),
               linewidth = 0.42, alpha = 0.65, show.legend = FALSE) +
  geom_segment(data = wave_df |> filter(x_hi_trunc),
               aes(x = x_lo, xend = x_hi_clip, y = y_drop, yend = y_drop, colour = est),
               linewidth = 0.48, alpha = 0.80,
               arrow = arrow(length = grid::unit(1.25, "mm"), type = "open"),
               show.legend = FALSE) +
  geom_segment(data = wave_df, aes(x = x_surge, xend = x_surge, y = y_lo, yend = y_hi, colour = est),
               linewidth = 0.42, alpha = 0.65, show.legend = FALSE) +
  geom_point(aes(x = true_x_surge, y = true_y_drop), shape = 23, size = 3.2,
             fill = "#F4C542", colour = nc_pal[["ink"]], stroke = 0.68) +
  geom_point(data = wave_df, aes(x = x_surge, y = y_drop, colour = est, shape = est),
             size = 2.10, fill = "white", stroke = 0.68) +
  scale_colour_manual(name = NULL, breaks = levels(wave_df$est), values = setNames(wave_df$col, wave_df$est)) +
  scale_shape_manual(name = NULL,  breaks = levels(wave_df$est), values = setNames(wave_df$shp, wave_df$est)) +
  scale_x_continuous(breaks = x_brk_d, labels = sprintf("%.1f", x_brk_d),
                     limits = range(x_brk_d), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_d,
                labels = c("0.05", "0.1", "0.25", "0.5", "1.0", "2.0"),
                limits = y_lim_d, expand = c(0, 0)) +
  labs(x = "2024-to-2019 surge rate ratio", y = "2025-to-2024 collapse rate ratio (log)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, txt_sz = 5.8, title_sz = 5.9, sp_x = 0.8) +
  guides(colour = guide_legend(ncol = 4, byrow = TRUE, override.aes = list(fill = "white", size = 1.9)),
         shape  = guide_legend(ncol = 4, byrow = TRUE))

ed2_full <- nc_mosaic(
  panels = list(a = pa, b = pb, c = pd),
  design = c(
    area(1, 1, 1, 24),
    area(2, 1, 2, 12), area(2, 13, 2, 24)
  ),
  free_types = c("panel", "label", "label"),
  heights    = c(0.85, 1.00)
)

nc_save_figure(ed2_full, "EDFig1_NonEquilibrium_Cohort_Lexis_Phase", width_mm = 236, height_mm = 146)
