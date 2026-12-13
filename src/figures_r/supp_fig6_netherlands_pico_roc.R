#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S6: Dutch PIENTER-3 Platform Falsification, Multi-Cutoff
# Decay, PiCo Contact Diaries & Square Anti-PT IgA ROC (Wide 228 x 124 mm)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

nl_p3   <- nc_read("nc",  "u05_netherlands_pienter3_platform_sensitivity.csv")
nl_sero <- nc_read("tab", "nc_extval_netherlands_gaasbeek2026_serology.csv")
nl_pico <- nc_read("nc",  "fig_ext_nl_pico_contacts_by_round.csv")
nl_roc  <- nc_read("nc",  "fig_ext_gaasbeek_pt_iga_roc.csv")

# --- Panel S6a: PIENTER-3 vs Held-Out Oct 2024 Platform-Offset Test -----------
p3_long <- nl_p3 |>
  group_by(survey_label, age_group) |>
  summarise(Observed = first(obs_ge100_pct), `Zero-refit` = mean(raw_pred_ge100_pct),
            Anchored = mean(pienter3_anchored_pred_ge100_pct), .groups = "drop") |>
  mutate(
    sv_fac  = factor(ifelse(grepl("PIENTER-3", survey_label), "PIENTER-3 ('16/17 fit)", "Held-out Oct 2024"),
                     levels = c("PIENTER-3 ('16/17 fit)", "Held-out Oct 2024")),
    age_fac = factor(age_group, levels = c("6-18y", "19-39y", "40-59y", "60+y"),
                     labels = c("6\u201318", "19\u201339", "40\u201359", "60+"))
  ) |>
  pivot_longer(cols = c("Observed", "Zero-refit", "Anchored"), names_to = "m", values_to = "val") |>
  mutate(m = factor(m, levels = c("Observed", "Zero-refit", "Anchored")))

ps6a <- ggplot(p3_long, aes(x = age_fac, y = val, fill = m)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, alpha = 0.90) +
  facet_wrap(~ sv_fac) +
  scale_fill_manual(name = "Model:", values = c(nc_pal[["ink"]], nc_pal[["blue"]], nc_pal[["orange"]])) +
  scale_y_continuous(limits = c(0, 23.0), breaks = seq(0, 20, 5), expand = c(0, 0)) +
  labs(x = "Dutch age group (years)", y = "Anti-PT IgG \u2265100 (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.7, title_sz = 4.8, sp_x = 0.5) +
  theme(strip.text = element_text(size = 5.1, face = "bold", margin = margin(1.2, 2, 1.2, 2))) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S6b: Intermediate 50–100 vs >=100 IU/mL Decay Retention ------------
mc_nl <- nl_sero |>
  filter(record_type == "cross_sectional_multicutoff",
         survey_label %in% c("PIENTER-3 (2016/2017)", "PIENTER-Corona (Oct 2024)")) |>
  mutate(
    sv_fac  = factor(ifelse(grepl("PIENTER-3", survey_label), "'16/17", "Oct 2024"), levels = c("'16/17", "Oct 2024")),
    age_fac = factor(age_group, levels = c("6-18y", "19-39y", "40-59y", "60+y"),
                     labels = c("6\u201318", "19\u201339", "40\u201359", "60+"))
  ) |>
  select(sv_fac, age_fac, "50\u2013100" = pct_50_100_iu_ml, "\u2265100" = pct_ge100_iu_ml) |>
  pivot_longer(cols = c("50\u2013100", "\u2265100"), names_to = "tier", values_to = "pct") |>
  mutate(tier = factor(tier, levels = c("50\u2013100", "\u2265100")))

ps6b <- ggplot(mc_nl, aes(x = age_fac, y = pct, fill = tier)) +
  geom_col(width = 0.62, colour = "white", linewidth = 0.18, alpha = 0.90) +
  facet_wrap(~ sv_fac) +
  scale_fill_manual(name = "Cutoff (IU/mL):",
                    values = c("\u2265100" = nc_pal[["orange"]], "50\u2013100" = nc_pal[["amber"]]),
                    breaks = c("\u2265100", "50\u2013100")) +
  scale_y_continuous(limits = c(0, 24.0), breaks = seq(0, 20, 5), expand = c(0, 0)) +
  labs(x = "Dutch age group (years)", y = "Positivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.7, title_sz = 4.8, sp_x = 0.5) +
  theme(strip.text = element_text(size = 5.1, face = "bold", margin = margin(1.2, 2, 1.2, 2))) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S6c: 11-Wave Dutch PiCo Contact Trajectory -------------------------
base_nhh  <- nl_pico$mean_non_hh[1]
pico_pand <- nl_pico |> filter(cal_yr >= 2020.0)

ps6c <- ggplot(pico_pand, aes(x = cal_yr, y = mean_non_hh)) +
  geom_hline(yintercept = base_nhh, linetype = "solid", colour = "#B9C5CF", linewidth = 0.46) +
  geom_ribbon(data = pico_pand |> filter(!is.na(ci95_lo_non_hh)),
              aes(ymin = ci95_lo_non_hh, ymax = ci95_hi_non_hh), fill = nc_pal[["blue"]], alpha = 0.18) +
  geom_line(aes(colour = "Non-household"), linewidth = 0.84, linetype = "solid") +
  geom_point(aes(colour = "Non-household"), shape = 21, fill = "white", size = 1.60, stroke = 0.50) +
  geom_line(aes(y = mean_hh, colour = "Household"), linewidth = 0.76, linetype = "solid") +
  scale_colour_manual(name = "Setting:", values = c("Non-household" = nc_pal[["blue"]], "Household" = nc_pal[["teal"]])) +
  scale_x_continuous(breaks = 2020:2023, expand = c(0.02, 0.02)) +
  scale_y_continuous(limits = c(0, 20.5), breaks = seq(0, 20, 5), expand = c(0, 0)) +
  labs(x = "PiCo survey year (Netherlands)", y = "Contacts / person / day") +
  nc_theme() +
  nc_bot_leg(key_w = 2.4, txt_sz = 4.7, title_sz = 4.8, sp_x = 0.6) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S6d: Square Empirical Anti-PT IgA ROC Curves -----------------------
pts_cut_s6d <- tibble(
  fpr  = c(16.67, 1.85,  1.85),
  sens = c(75.00, 8.33, 68.18),
  lx   = c(24.0,  8.5,  12.0),
  ly   = c(72.5, 10.5,  86.5),
  lbl  = c("\u22651.6", "\u226512", "\u226512"),
  col  = c(nc_pal[["teal"]], nc_pal[["orange"]], nc_pal[["blue"]])
)

ps6d <- ggplot() +
  geom_abline(slope = 1, intercept = 0, linetype = "solid", colour = "#DCE2E7", linewidth = 0.40) +
  geom_line(data = nl_roc |> mutate(bm = ifelse(grepl("Clinical", biomarker), "Clinical", "Mild 0\u20135 m")),
            aes(x = fpr_pct, y = sens_pct, colour = bm), linewidth = 0.86, linetype = "solid") +
  annotate("segment", x = 2.6, y = 70.0, xend = 11.2, yend = 85.0,
           colour = nc_pal[["blue"]], linewidth = 0.34, alpha = 0.80) +
  geom_point(data = pts_cut_s6d, aes(x = fpr, y = sens, fill = I(col)),
             shape = 21, colour = "#141D24", size = 2.0, stroke = 0.55) +
  geom_text(data = pts_cut_s6d, aes(x = lx, y = ly, label = lbl, colour = I(col)),
            hjust = 0, family = nc_font, fontface = "bold", size = 4.5 / ggplot2::.pt) +
  scale_colour_manual(name = "Cohort:", values = c("Mild 0\u20135 m" = nc_pal[["teal"]], "Clinical" = nc_pal[["blue"]])) +
  coord_cartesian(xlim = c(0, 100), ylim = c(0, 102), expand = FALSE) +
  scale_x_continuous(breaks = c(0, 50, 100)) +
  scale_y_continuous(breaks = c(0, 50, 100)) +
  labs(x = "1 \u2212 specificity (%)", y = "PT-IgA sensitivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.6, title_sz = 4.7, sp_x = 0.5) +
  theme(aspect.ratio = 1) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

supp6_full <- nc_mosaic(
  panels = list(a = ps6a, b = ps6b, c = ps6c, d = ps6d),
  design = c(area(1, 1, 1, 7), area(1, 8, 1, 12), area(2, 1, 2, 8), area(2, 9, 2, 12)),
  free_types = c("label", "label", "label", "label"),
  heights    = c(1.0, 1.0)
)

nc_save_figure(supp6_full, "SuppFig_S6_Netherlands_Platform_PiCo_IgA_ROC", width_mm = 228, height_mm = 124)
