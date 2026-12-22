#!/usr/bin/env Rscript
# ==============================================================================
# Extended Data Figure 3: Strict Notification-Excluded Leave-One-Province-Out
#                         Validation on the 8-Year Shandong Euroimmun Cohort
#                         (228 x 106 mm; 2 panels a–b)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u07c_lopo <- nc_read("nc",  "u07c_strict_shandong_lopo_annual.csv")
sd_raw    <- nc_read("tab", "nc_china_shandong_serial_2017_2024.csv")

# --- Panel a: Strict 9-Cell Shandong 8-Yr Same-Lab LOPO Validation -----------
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

lvls_a  <- c("Observed", "Leave-one-out", "Provincial offset")
cols_a  <- setNames(c("#4A5568", "#9E4777", "#0D7A9C"), lvls_a)
x_brk_a <- 2016:2025
y_brk_a <- seq(0, 8, 2)

pa <- ggplot(sd_plot, aes(x = year_int)) +
  geom_col(aes(y = rep_inc / 3.0, fill = "Notifications"), width = 0.50, alpha = 0.28) +
  geom_ribbon(aes(ymin = pred_strict_lopo_prov_ridge9_crude_lo_pct, ymax = pred_strict_lopo_prov_ridge9_crude_hi_pct,
                  fill = I("#0D7A9C")), alpha = 0.12, show.legend = FALSE) +
  geom_ribbon(aes(ymin = pred_strict_lopo_ridge9_crude_lo_pct, ymax = pred_strict_lopo_ridge9_crude_hi_pct,
                  fill = I("#9E4777")), alpha = 0.16, show.legend = FALSE) +
  geom_errorbar(aes(ymin = lo_pct, ymax = hi_pct), width = 0.16, colour = "#4A5568", linewidth = 0.38) +
  geom_line(aes(y = pred_strict_lopo_prov_r1_crude_pct, colour = lvls_a[3]), linewidth = 0.72, linetype = "solid") +
  geom_point(aes(y = pred_strict_lopo_prov_r1_crude_pct, colour = lvls_a[3]), shape = 18, size = 1.65) +
  geom_line(aes(y = pred_strict_lopo_r1_crude_pct, colour = lvls_a[2]), linewidth = 0.88, linetype = "solid") +
  geom_point(aes(y = obs_crude_ge100_pct, colour = lvls_a[1]), fill = "white", shape = 21, size = 1.90, stroke = 0.56) +
  scale_colour_manual(name = NULL, breaks = lvls_a, values = cols_a) +
  scale_fill_manual(name = NULL, values = c("Notifications" = nc_sem[["notif_bar"]])) +
  scale_x_continuous(breaks = seq(2017, 2024, 1), limits = c(2016.4, 2024.6), expand = c(0, 0)) +
  scale_y_continuous(
    breaks = y_brk_a, limits = range(y_brk_a), expand = c(0, 0),
    name = "Shandong \u2265100 IU/mL (%)",
    sec.axis = sec_axis(~ . * 3.0, name = "Annual notifications (per 100,000)", breaks = seq(0, 24, 6))
  ) +
  labs(x = "Survey year (Shandong Provincial CDC, N = 9,282)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, sp_x = 1.0, box = "horizontal") +
  guides(
    colour = guide_legend(
      order = 1, nrow = 1,
      override.aes = list(shape = c(21, NA, 18), linetype = c("blank", "solid", "solid"),
                          linewidth = c(0, 0.88, 0.72), size = c(1.6, 0, 1.5), fill = "white")
    ),
    fill = guide_legend(order = 2, nrow = 1, override.aes = list(alpha = 0.45))
  )

# --- Panel b: Shandong 40-Stratum Age x Year Matrix --------------------------
sd_cells <- sd_raw |>
  filter(is_vaccine_screened_ge3y) |>
  mutate(
    yr_fac    = factor(as.character(survey_year), levels = as.character(2017:2024)),
    age_fac   = factor(age_group, levels = c("3-5y", "6-12y", "13-16y", "17-19y", ">=20y"),
                       labels = c("3\u20135 years", "6\u201312 years", "13\u201316 years", "17\u201319 years", "\u226520 years")),
    pos_clamp = pmin(obs_pos_pct, 8.0),
    lbl_pct   = sprintf("%.1f", obs_pos_pct)
  )

pal_fn_b <- scales::gradient_n_pal(
  colours = c("#F4F7FA", "#C4D6E5", "#6A96B5", "#246B96", "#C44E3A"),
  values  = scales::rescale(c(0, 1.5, 3.2, 5.0, 8.0))
)
sd_cells <- sd_cells |> mutate(t_col = nc_contrast_ink(pal_fn_b(pos_clamp / 8.0)))

pb <- ggplot(sd_cells, aes(x = yr_fac, y = age_fac)) +
  geom_tile(aes(fill = pos_clamp), colour = "white", linewidth = 0.42) +
  geom_text(aes(label = lbl_pct, colour = I(t_col)),
            family = nc_font, size = 5.6 / ggplot2::.pt) +
  scale_fill_gradientn(
    colours = c("#F4F7FA", "#C4D6E5", "#6A96B5", "#246B96", "#C44E3A"),
    values  = scales::rescale(c(0, 1.5, 3.2, 5.0, 8.0)),
    limits  = c(0, 8.0), breaks = c(0, 4, 8), labels = c("0", "4", "\u22658"),
    name = "Observed \u2265100 IU/mL (%):"
  ) +
  labs(x = "Survey year", y = "Age group") +
  nc_theme() +
  nc_bot_bar(bar_w = 22.0, bar_h = 2.0) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

ed4_full <- nc_mosaic(
  panels = list(a = pa, b = pb),
  design = c(area(1, 1, 1, 13), area(1, 14, 1, 24)),
  free_types = c("label", "panel")
)

nc_save_figure(ed4_full, "EDFig3_Shandong_Strict_LOPO_Validation", width_mm = 228, height_mm = 106)
