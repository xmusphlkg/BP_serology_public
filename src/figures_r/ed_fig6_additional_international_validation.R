#!/usr/bin/env Rscript
# ==============================================================================
# Extended Data Figure 6: Additional Multi-Continent Validation Benchmarks —
#                         Dutch 6–18 y Paradox, Japan 17-Yr NESVPD & 2026 Drop,
#                         and Vancouver / South Korea Replication
#                         (236 x 114 mm; 3 panels a–c)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

nld_est  <- nc_read("nc",  "u05_netherlands_estimator_vs_longitudinal_truth.csv")
jpn_sero <- nc_read("tab", "nc_extval_japan_nesvpd_2008_2025.csv")
intl_df  <- nc_read("nc",  "fig_ext_vancouver_korea_cohorts.csv")

col_pienter  <- "#0E8388"
col_transfer <- "#2B6CB0"

# --- Panel a: Dutch 6–18 y Resurgence Estimator Comparison -------------------
est_6_18 <- bind_rows(
  nld_est |> filter(grepl("Constant steady-state PPV", estimator))     |> mutate(short_base = "Fixed PPV",      col = nc_sem[["est_fppv"]]),
  nld_est |> filter(grepl("Classical static serocatalytic", estimator)) |> mutate(short_base = "Static formula", col = nc_sem[["est_static"]]),
  nld_est |> filter(grepl("Frozen-immunology Lagrangian", estimator))  |> mutate(short_base = "Transfer",       col = col_transfer),
  nld_est |> filter(grepl("Direct 5-wave longitudinal", estimator))    |> mutate(short_base = "Longitudinal",   col = col_pienter)
) |> mutate(method = factor(short_base, levels = short_base), rate_12m = est_resurgence_12m_pct)

x_brk_a <- seq(0, 35, 10)

pa <- ggplot(est_6_18, aes(x = rate_12m, y = method)) +
  geom_col(aes(fill = I(col)), width = 0.56, alpha = 0.88) +
  geom_text(aes(x = rate_12m + 0.9, label = sprintf("%.1f%%", rate_12m)),
            hjust = 0, family = nc_font, fontface = "bold", size = 6.1 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  scale_x_continuous(breaks = c(0, 10, 20, 30), limits = c(0, 36), expand = c(0, 0)) +
  labs(x = "Dutch 6\u201318-year resurgence (% per year)", y = NULL) +
  nc_theme()

# --- Panel b: Japan 17-Yr 5-Wave NESVPD Serosurveys + 2026 Collapse ----------
jpn_lvls <- c("5\u20139 years", "10\u201317 years", "\u22655 years")
z95 <- 1.959964
jpn_lines <- bind_rows(
  jpn_sero |> filter(age_group %in% c("5-9y", "10-17y")) |>
    transmute(year, k_pos = ge100, n_tot,
              grp = ifelse(age_group == "5-9y", jpn_lvls[1], jpn_lvls[2])),
  jpn_sero |> filter(!age_group %in% c("0y", "1-4y")) |>
    group_by(year) |> summarise(k_pos = sum(ge100), n_tot = sum(n_tot), .groups = "drop") |>
    mutate(grp = jpn_lvls[3])
) |>
  mutate(
    grp     = factor(grp, levels = jpn_lvls),
    x_off   = year + c(-0.36, 0.0, 0.36)[as.integer(grp)],
    p_h     = k_pos / n_tot,
    den     = 1 + z95^2 / n_tot,
    cen     = (p_h + z95^2 / (2 * n_tot)) / den,
    hlf     = (z95 * sqrt((p_h * (1 - p_h) + z95^2 / (4 * n_tot)) / n_tot)) / den,
    pos_pct = p_h * 100,
    lo_pct  = pmax(0, (cen - hlf) * 100),
    hi_pct  = (cen + hlf) * 100
  )

jpn_cases <- tibble(
  year  = c(2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026),
  cases = c(11190, 16845, 2938, 752, 505, 860, 4095, 89387, 5206)
)
x_brk_b  <- seq(2007, 2027, 5)
y_brk_b  <- seq(0, 18, 6)
scale_jpn <- 90000 / max(y_brk_b)

pb <- ggplot() +
  annotate("rect", xmin = 2020.2,  xmax = 2024.3,  ymin = 0, ymax = max(y_brk_b), fill = nc_pal[["tint_blue"]], alpha = 0.55) +
  annotate("rect", xmin = 2025.45, xmax = 2026.55, ymin = 0, ymax = max(y_brk_b), fill = nc_pal[["tint_grn"]],  alpha = 0.65) +
  geom_col(data = jpn_cases, aes(x = year, y = cases / scale_jpn, fill = "Cases"), width = 0.58, alpha = 0.30) +
  geom_errorbar(data = jpn_lines, aes(x = x_off, ymin = lo_pct, ymax = hi_pct, colour = grp),
                width = 0.22, linewidth = 0.36, alpha = 0.78, show.legend = FALSE) +
  geom_line(data = jpn_lines, aes(x = x_off, y = pos_pct, colour = grp), linewidth = 0.80, linetype = "solid") +
  geom_point(data = jpn_lines, aes(x = x_off, y = pos_pct, colour = grp, shape = grp), size = 1.55, fill = "white", stroke = 0.52) +
  scale_colour_manual(name = NULL, values = setNames(c(nc_sem[["age_5_9"]], nc_sem[["age_10_17"]], nc_sem[["age_18_39"]]), jpn_lvls)) +
  scale_shape_manual(name = NULL, values = setNames(c(16, 17, 21), jpn_lvls)) +
  scale_fill_manual(name = NULL, values = c("Cases" = nc_sem[["notif_bar"]])) +
  scale_x_continuous(breaks = x_brk_b, limits = range(x_brk_b), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_b, limits = range(y_brk_b), expand = c(0, 0),
                     name = "Japan \u2265100 EU/mL (%)",
                     sec.axis = sec_axis(~ . * scale_jpn / 1000, name = "Cases (thousands)", breaks = seq(0, 90, 30))) +
  labs(x = "Calendar year (Japan)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.4, txt_sz = 6.0, title_sz = 6.1, sp_x = 0.9, box = "horizontal") +
  guides(
    colour = guide_legend(order = 1, nrow = 1),
    shape  = guide_legend(order = 1, nrow = 1),
    fill   = guide_legend(order = 2, nrow = 1, override.aes = list(alpha = 0.45))
  )

# --- Panel c: Vancouver Paired vs GMC & South Korea Dual-Platform ------------
fc_lvls  <- c("Canada (rate & titer)", "South Korea (% positive)")
x_lvls_c <- c("2021", "2022", "2023", "1\u20135", "6\u201310", "11\u201320", "\u226521")

can_bars <- intl_df |> filter(metric_type == "paired_seroconv_100py") |>
  transmute(sub = factor(fc_lvls[1], levels = fc_lvls), x_fac = factor(c("2022", "2023"), levels = x_lvls_c),
            y = value, lo = ci95_lo, hi = ci95_hi, ser = "Paired (per 100 person-years)")

kor_bars <- intl_df |> filter(metric_type == "euroimmun_age_pos_pct") |>
  transmute(sub = factor(fc_lvls[2], levels = fc_lvls), x_fac = factor(c("1\u20135", "6\u201310", "11\u201320", "\u226521"), levels = x_lvls_c),
            y = value, lo = ci95_lo, hi = ci95_hi, ser = "Euroimmun (%)")

van_line <- intl_df |> filter(metric_type == "xsec_gmc_iu_ml") |>
  transmute(sub = factor(fc_lvls[1], levels = fc_lvls), x_fac = factor(c("2021", "2022", "2023"), levels = x_lvls_c),
            y = value, lo = ci95_lo, hi = ci95_hi, ser = "Geometric mean (IU/mL)")

kor_inhouse <- tibble(sub = factor(fc_lvls[2], levels = fc_lvls), yint = 19.6, ser = "In-house (%)")

x_anchor_c <- tibble(sub = factor(c(rep(fc_lvls[1], 3), rep(fc_lvls[2], 4)), levels = fc_lvls),
                     x_fac = factor(x_lvls_c, levels = x_lvls_c), y = 0)

y_brk_c <- pretty(c(0, max(c(can_bars$hi, kor_bars$hi, van_line$hi, 19.6), na.rm = TRUE)), n = 4)

pc <- ggplot() +
  geom_blank(data = x_anchor_c, aes(x = x_fac, y = y)) +
  geom_hline(data = kor_inhouse, aes(yintercept = yint, colour = ser), linetype = "solid", linewidth = 0.64) +
  geom_col(data = can_bars, aes(x = x_fac, y = y, fill = ser),
           position = position_nudge(x = -0.17), width = 0.30, alpha = 0.86) +
  geom_errorbar(data = can_bars, aes(x = x_fac, ymin = lo, ymax = hi),
                position = position_nudge(x = -0.17), width = 0.11, colour = "#6E2F1A", linewidth = 0.36) +
  geom_errorbar(data = van_line, aes(x = x_fac, ymin = lo, ymax = hi),
                position = position_nudge(x = 0.17), width = 0.11, colour = "#2D3A6E", linewidth = 0.36) +
  geom_line(data = van_line, aes(x = x_fac, y = y, colour = ser, group = 1),
            position = position_nudge(x = 0.17), linewidth = 0.82, linetype = "solid") +
  geom_point(data = van_line, aes(x = x_fac, y = y, colour = ser),
             position = position_nudge(x = 0.17), shape = 21, fill = "white", size = 1.60, stroke = 0.52) +
  geom_col(data = kor_bars, aes(x = x_fac, y = y, fill = ser), width = 0.54, alpha = 0.86) +
  geom_errorbar(data = kor_bars, aes(x = x_fac, ymin = lo, ymax = hi),
                width = 0.14, colour = nc_pal[["ink"]], linewidth = 0.34) +
  facet_wrap(~ sub, scales = "free_x") +
  scale_fill_manual(name = NULL, values = c("Paired (per 100 person-years)" = "#A64B2A",
                                            "Euroimmun (%)" = nc_sem[["kit_euroimmun"]])) +
  scale_colour_manual(name = NULL, breaks = c("Geometric mean (IU/mL)", "In-house (%)"),
                      values = c("Geometric mean (IU/mL)" = "#2D3A6E", "In-house (%)" = "#9B4F96")) +
  scale_y_continuous(breaks = y_brk_c, limits = range(y_brk_c), expand = c(0, 0)) +
  labs(x = "Year or age (years)", y = "Value (panel units)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.4, txt_sz = 5.9, title_sz = 6.0, sp_x = 0.8, box = "vertical") +
  theme(strip.text = element_text(face = "bold", margin = margin(1.2, 1.5, 1.2, 1.5)),
        panel.spacing = grid::unit(1.8, "mm"),
        legend.spacing.y = grid::unit(0.15, "mm")) +
  guides(
    fill   = guide_legend(order = 1, nrow = 1, byrow = TRUE),
    colour = guide_legend(order = 2, nrow = 1, byrow = TRUE,
                          override.aes = list(shape = c(21, NA), fill = "white", linewidth = 0.78))
  )

ed7_full <- nc_mosaic(
  panels = list(a = pa, b = pb, c = pc),
  design = c(area(1, 1, 1, 6), area(1, 7, 1, 14), area(1, 15, 1, 24)),
  free_types = c("panel", "panel", "label")
)

nc_save_figure(ed7_full, "EDFig6_Additional_International_Validation", width_mm = 236, height_mm = 114)
