#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S10: Individual-Level Audit of the Zhejiang 2020
# 11-City Cross-Sectional Serosurvey (He et al., Vaccine 2022; N = 4,459;
# >=5 y N = 2,912) — Multi-Cutoff Tail, Multi-Antigen Co-Elevation, 11-City
# Spatial Overdispersion, and Age-5.00 Assay-Resolution Discontinuity
# (Wide 228 x 148 mm, 2x2 mosaic, aspect ratio 1.54:1)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

mc_df   <- nc_read("nc", "u08_zj2020_multicutoff_tail.csv")
ma_df   <- nc_read("nc", "u08_zj2020_multiantigen_coelevation.csv")
city_df <- nc_read("nc", "u08_zj2020_city_overdispersion.csv")
age_df  <- nc_read("nc", "u08_zj2020_age_waning_discontinuity.csv")

# --- Panel S10a: Multi-Cutoff Non-Equilibrium Ratio (>=5 y, N = 2,912) -------
s10a_df <- mc_df |>
  filter(cutoff_iu_ml %in% c(40, 62.5, 80, 100, 125)) |>
  mutate(
    cut_lbl = factor(
      paste0("\u2265", ifelse(cutoff_iu_ml == 62.5, "62.5", as.character(as.integer(cutoff_iu_ml)))),
      levels = c("\u226540", "\u226562.5", "\u226580", "\u2265100", "\u2265125")
    )
  )

eq_df <- s10a_df |> filter(!is.na(ecdc_eq_ratio_vs_100))
r40   <- mc_df |> filter(cutoff_iu_ml == 40) |> slice(1)
r80   <- mc_df |> filter(cutoff_iu_ml == 80) |> slice(1)

lbl_non_eq <- sprintf(
  "Non-equilibrium NPI trough:\nPR (\u226540/\u2265100) = %.2f [%.2f\u2013%.2f]",
  r40$ratio_vs_100, r40$ratio_ci_lo, r40$ratio_ci_hi
)
lbl_eq <- sprintf(
  "Diamonds: equilibrium kernel\n(PR \u226540/\u2265100 = %.2f; \u226580/\u2265100 = %.2f)",
  r40$ecdc_eq_ratio_vs_100, r80$ecdc_eq_ratio_vs_100
)

ps10a <- ggplot(s10a_df, aes(x = cut_lbl, y = ratio_vs_100)) +
  geom_hline(yintercept = 1.0, linetype = "dotted", colour = nc_pal[["muted"]], linewidth = 0.42) +
  geom_col(width = 0.56, fill = nc_pal[["navy"]], alpha = 0.86) +
  geom_errorbar(aes(ymin = ratio_ci_lo, ymax = ratio_ci_hi), width = 0.18, linewidth = 0.45, colour = nc_pal[["ink"]]) +
  geom_point(data = eq_df, aes(y = ecdc_eq_ratio_vs_100),
             shape = 23, size = 2.6, fill = nc_pal[["orange"]], colour = "white", stroke = 0.45) +
  geom_text(aes(y = ratio_ci_hi + 0.35, label = sprintf("%.2f\n(%.2f%%)", ratio_vs_100, obs_pct)),
            family = nc_font, size = 5.3 / ggplot2::.pt, lineheight = 0.90, colour = nc_pal[["ink"]], vjust = 0) +
  annotate("text", x = 3.55, y = 9.75, label = lbl_non_eq,
           family = nc_font, fontface = "bold", size = 5.4 / ggplot2::.pt,
           colour = nc_pal[["navy"]], hjust = 0.5, lineheight = 0.92) +
  annotate("text", x = 3.55, y = 7.75, label = lbl_eq,
           family = nc_font, fontface = "bold", size = 5.1 / ggplot2::.pt,
           colour = nc_pal[["orange"]], hjust = 0.5, lineheight = 0.92) +
  scale_y_continuous(limits = c(0, 11.2), breaks = seq(0, 10, 2), expand = c(0, 0)) +
  labs(x = "Anti-PT IgG cutoff (IU/mL; \u22655 y, N = 2,912)",
       y = "Prevalence ratio vs \u2265100 IU/mL") +
  nc_theme()

# --- Panel S10b: Multi-Antigen Co-Elevation (FHA & PRN by PT band) -----------
ma_long <- bind_rows(
  ma_df |> transmute(pt_band, n_tot, antigen = "Anti-FHA IgG", gmc = fha_gmc, lo = fha_gmc_lo, hi = fha_gmc_hi),
  ma_df |> transmute(pt_band, n_tot, antigen = "Anti-PRN IgG", gmc = prn_gmc, lo = prn_gmc_lo, hi = prn_gmc_hi)
) |>
  mutate(
    pt_fac = factor(pt_band, levels = c("<20", "20-39", "40-79", "80-99", ">=100"),
                    labels = c("<20\n(2,719)", "20\u201339\n(144)", "40\u201379\n(34)", "80\u201399\n(4)", "\u2265100\n(11)")),
    antigen = factor(antigen, levels = c("Anti-FHA IgG", "Anti-PRN IgG"))
  )

ps10b <- ggplot(ma_long, aes(x = pt_fac, y = gmc, colour = antigen, shape = antigen, group = antigen)) +
  annotate("rect", xmin = 2.55, xmax = 3.45, ymin = 4, ymax = 135, fill = nc_pal[["tint_warm"]], alpha = 0.70) +
  geom_line(linewidth = 0.78, position = position_dodge(width = 0.22)) +
  geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.14, linewidth = 0.42, position = position_dodge(width = 0.22)) +
  geom_point(size = 2.1, fill = "white", stroke = 0.55, position = position_dodge(width = 0.22)) +
  annotate("text", x = 3.0, y = 118, label = "GMCR vs <20:\nFHA 5.7, PRN 2.5",
           family = nc_font, fontface = "bold", size = 5.3 / ggplot2::.pt,
           colour = nc_pal[["orange"]], hjust = 0.5, lineheight = 0.90) +
  scale_colour_manual(name = "Co-measured antigen:",
                      values = c("Anti-FHA IgG" = nc_pal[["teal"]], "Anti-PRN IgG" = nc_pal[["purple"]])) +
  scale_shape_manual(name = "Co-measured antigen:", values = c("Anti-FHA IgG" = 16, "Anti-PRN IgG" = 21)) +
  scale_y_log10(limits = c(4, 140), breaks = c(5, 10, 20, 40, 80, 120), expand = c(0, 0)) +
  labs(x = "Anti-PT IgG tier (IU/mL; N in parentheses)",
       y = "Co-antigen GMC (IU/mL, log)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 5.7, title_sz = 5.9, sp_x = 0.45) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"),
         shape  = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S10c: 11-City Spatial Heterogeneity & Beta-Binomial Overdispersion -
overall_gmc <- 10^(sum(city_df$n_tot * log10(city_df$pt_gmc)) / sum(city_df$n_tot))
c_plot <- city_df |>
  mutate(
    city_fac = factor(city, levels = rev(city)),
    lbl_x = ifelse(
      pt_gmc_hi + 0.16 > overall_gmc - 0.50 & pt_gmc_hi + 0.16 < overall_gmc + 0.12,
      overall_gmc + 0.12,
      pt_gmc_hi + 0.16
    )
  )

ps10c <- ggplot(c_plot, aes(y = city_fac, x = pt_gmc)) +
  geom_vline(xintercept = overall_gmc, linetype = "dashed", colour = nc_pal[["muted"]], linewidth = 0.42) +
  geom_errorbar(aes(xmin = pt_gmc_lo, xmax = pt_gmc_hi), width = 0.25, orientation = "y", linewidth = 0.42, colour = nc_pal[["navy"]]) +
  geom_point(aes(size = pct_ge40, fill = pct_ge40), shape = 21, colour = nc_pal[["ink"]], stroke = 0.35) +
  geom_text(aes(x = lbl_x, label = sprintf("%.1f%% (%d)", pct_ge40, k_ge100)),
            family = nc_font, size = 5.0 / ggplot2::.pt, colour = nc_pal[["slate"]], hjust = 0) +
  annotate("text", x = 8.45, y = 2.3,
           label = "11-city heterogeneity:\nKW H = 192.0, p < 10\u207b\u00b3\u2075\nBB LRT (\u226540): p = 0.012\nLabels: %\u226540 (k\u2265100)",
           family = nc_font, size = 5.1 / ggplot2::.pt, colour = nc_pal[["ink"]],
           hjust = 1, lineheight = 0.94) +
  scale_fill_gradient(low = nc_pal[["tint_blue"]], high = nc_pal[["orange"]], guide = "none") +
  scale_size_continuous(range = c(1.6, 3.6), guide = "none") +
  scale_x_continuous(limits = c(2.4, 8.6), breaks = seq(3, 8, 1), expand = c(0, 0)) +
  labs(x = "Anti-PT IgG GMC (IU/mL; \u22655 y by city)", y = NULL) +
  nc_theme()

# --- Panel S10d: <5 y Homogeneous Waning vs Age-5.00 Assay Discontinuity ------
a_plot <- age_df |>
  mutate(reg_fac = factor(regime,
                          levels = c("<5 y (0.1 IU/mL step)", ">=5 y (0.2 IU/mL step)"),
                          labels = c("<5 y (0.1 IU/mL step)", "\u22655 y (0.2 IU/mL step)")))

ps10d <- ggplot(a_plot, aes(x = age_mid, y = pt_gmc, colour = reg_fac, shape = reg_fac)) +
  annotate("rect", xmin = 5.0, xmax = 9.8, ymin = 2.5, ymax = 115, fill = nc_pal[["tint_grn"]], alpha = 0.35) +
  geom_vline(xintercept = 5.0, linetype = "dashed", colour = nc_pal[["orange"]], linewidth = 0.55) +
  geom_line(linewidth = 0.78) +
  geom_errorbar(aes(ymin = pt_gmc_lo, ymax = pt_gmc_hi), width = 0.14, linewidth = 0.40) +
  geom_point(size = 1.9, fill = "white", stroke = 0.50) +
  annotate("text", x = 3.15, y = 84,
           label = "4-dose waning (1.75\u20135 y):\nt\u2081/\u2082 = 1.87 y [1.56\u20132.32]",
           family = nc_font, fontface = "bold", size = 5.2 / ggplot2::.pt,
           colour = nc_pal[["navy"]], hjust = 0.5, lineheight = 0.90) +
  annotate("text", x = 5.18, y = 24,
           label = "Age 5.00 step (2015Q2\u2013Q3):\nGMCR PT 5.31, FHA 6.13\nOdd-tenth: 48.9% \u2192 1.7%",
           family = nc_font, fontface = "bold", size = 5.1 / ggplot2::.pt,
           colour = nc_pal[["orange"]], hjust = 0, lineheight = 0.92) +
  scale_colour_manual(name = "Assay precision:",
                      values = c("<5 y (0.1 IU/mL step)" = nc_pal[["navy"]],
                                 "\u22655 y (0.2 IU/mL step)" = nc_pal[["teal"]])) +
  scale_shape_manual(name = "Assay precision:",
                     values = c("<5 y (0.1 IU/mL step)" = 16, "\u22655 y (0.2 IU/mL step)" = 21)) +
  scale_x_continuous(limits = c(0.4, 9.8), breaks = seq(1, 9, 1), expand = c(0, 0)) +
  scale_y_log10(limits = c(2.5, 115), breaks = c(3, 5, 10, 20, 40, 80), expand = c(0, 0)) +
  labs(x = "Exact age (years; half-year bins)", y = "Anti-PT IgG GMC (IU/mL, log)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, txt_sz = 5.5, title_sz = 5.7, sp_x = 0.40) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"),
         shape  = guide_legend(nrow = 1, title.position = "left"))

# --- Assemble 2x2 Mosaic & Save ----------------------------------------------
supp10_full <- nc_mosaic(
  panels = list(a = ps10a, b = ps10b, c = ps10c, d = ps10d),
  design = c(area(1, 1, 1, 1), area(1, 2, 1, 2), area(2, 1, 2, 1), area(2, 2, 2, 2)),
  free_types = c("label", "label", "label", "label"),
  heights = c(1.0, 1.05)
)

nc_save_figure(supp10_full, "SuppFig_S10_Zhejiang_Individual_Serology_Audit", width_mm = 228, height_mm = 148)
