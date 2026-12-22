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

# --- Panel S7a: PIENTER-3 vs Held-Out Oct 2024 Platform-Offset Test -----------
p3_long <- nl_p3 |>
  group_by(survey_label, age_group) |>
  summarise(Observed = first(obs_ge100_pct), `Zero-refit` = mean(raw_pred_ge100_pct),
            Anchored = mean(pienter3_anchored_pred_ge100_pct), .groups = "drop") |>
  mutate(
    sv_fac  = factor(ifelse(grepl("PIENTER-3", survey_label), "PIENTER-3 (2016\u20132017 fit)", "Held-out October 2024"),
                     levels = c("PIENTER-3 (2016\u20132017 fit)", "Held-out October 2024")),
    age_fac = factor(age_group, levels = c("6-18y", "19-39y", "40-59y", "60+y"),
                     labels = c("6\u201318", "19\u201339", "40\u201359", "\u226560"))
  ) |>
  pivot_longer(cols = c("Observed", "Zero-refit", "Anchored"), names_to = "m", values_to = "val") |>
  mutate(m = factor(m, levels = c("Observed", "Zero-refit", "Anchored")))

ps7a <- ggplot(p3_long, aes(x = age_fac, y = val, fill = m)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, alpha = 0.90) +
  facet_wrap(~ sv_fac) +
  scale_fill_manual(name = "Model:", values = c("#1C252C", "#2B6CB0", "#C84B31")) +
  scale_y_continuous(limits = c(0, 23.0), breaks = seq(0, 20, 5), expand = c(0, 0)) +
  labs(x = "Dutch age group (years)", y = "Anti-PT IgG \u2265100 (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 6.0, title_sz = 6.2, sp_x = 0.5) +
  theme(strip.text = element_text(size = 6.4, face = "bold", margin = margin(1.2, 2, 1.2, 2))) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S7b: Intermediate 50–100 vs >=100 IU/mL Decay Retention ------------
mc_nl <- nl_sero |>
  filter(record_type == "cross_sectional_multicutoff",
         survey_label %in% c("PIENTER-3 (2016/2017)", "PIENTER-Corona (Oct 2024)")) |>
  mutate(
    sv_fac  = factor(ifelse(grepl("PIENTER-3", survey_label), "2016\u20132017", "October 2024"),
                     levels = c("2016\u20132017", "October 2024")),
    age_fac = factor(age_group, levels = c("6-18y", "19-39y", "40-59y", "60+y"),
                     labels = c("6\u201318", "19\u201339", "40\u201359", "\u226560"))
  ) |>
  select(sv_fac, age_fac, "50\u2013100" = pct_50_100_iu_ml, "\u2265100" = pct_ge100_iu_ml) |>
  pivot_longer(cols = c("50\u2013100", "\u2265100"), names_to = "tier", values_to = "pct") |>
  mutate(tier = factor(tier, levels = c("50\u2013100", "\u2265100")))

ps7b <- ggplot(mc_nl, aes(x = age_fac, y = pct, fill = tier)) +
  geom_col(width = 0.62, colour = "white", linewidth = 0.18, alpha = 0.90) +
  facet_wrap(~ sv_fac) +
  scale_fill_manual(name = "Cutoff (IU/mL):",
                    values = c("\u2265100" = "#9E2A47", "50\u2013100" = "#D49A35"),
                    breaks = c("\u2265100", "50\u2013100")) +
  scale_y_continuous(limits = c(0, 24.0), breaks = seq(0, 20, 5), expand = c(0, 0)) +
  labs(x = "Dutch age group (years)", y = "Positivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 6.0, title_sz = 6.2, sp_x = 0.5) +
  theme(strip.text = element_text(size = 6.4, face = "bold", margin = margin(1.2, 2, 1.2, 2))) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S7c: 11-Wave Dutch PiCo Contact Trajectory -------------------------
base_nhh  <- nl_pico$mean_non_hh[1]
pico_pand <- nl_pico |> filter(cal_yr >= 2020.0)

ps7c <- ggplot(pico_pand, aes(x = cal_yr, y = mean_non_hh)) +
  geom_hline(yintercept = base_nhh, linetype = "solid", colour = "#B9C5CF", linewidth = 0.46) +
  geom_ribbon(data = pico_pand |> filter(!is.na(ci95_lo_non_hh)),
              aes(ymin = ci95_lo_non_hh, ymax = ci95_hi_non_hh), fill = "#197B8D", alpha = 0.18) +
  geom_ribbon(data = pico_pand |> filter(!is.na(ci95_lo_hh)),
              aes(ymin = ci95_lo_hh, ymax = ci95_hi_hh), fill = "#5C8A38", alpha = 0.24) +
  geom_line(aes(colour = "Non-household"), linewidth = 0.84, linetype = "solid") +
  geom_point(aes(colour = "Non-household"), shape = 21, fill = "white", size = 1.60, stroke = 0.50) +
  geom_line(aes(y = mean_hh, colour = "Household"), linewidth = 0.78, linetype = "solid") +
  scale_colour_manual(name = "Setting:", values = c("Non-household" = "#197B8D", "Household" = "#5C8A38")) +
  scale_x_continuous(breaks = 2020:2023, expand = c(0.02, 0.02)) +
  scale_y_continuous(limits = c(0, 20.5), breaks = seq(0, 20, 5), expand = c(0, 0)) +
  labs(x = "PIENTER-Corona survey year (Netherlands)", y = "Contacts per person per day") +
  nc_theme() +
  nc_bot_leg(key_w = 2.4, txt_sz = 6.0, title_sz = 6.2, sp_x = 0.6) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S7d: Square Empirical Anti-PT IgA ROC Curves -----------------------
pts_cut_s7d <- tibble(
  fpr  = c(16.67, 1.85,  1.85),
  sens = c(75.00, 8.33, 68.18),
  lx   = c(24.0,  8.5,  12.0),
  ly   = c(72.5, 10.5,  86.5),
  lbl  = c("\u22651.6", "\u226512", "\u226512"),
  col  = c("#7E8F1E", "#A63A50", "#4650A8")
)

ps7d <- ggplot() +
  geom_abline(slope = 1, intercept = 0, linetype = "solid", colour = "#DCE2E7", linewidth = 0.40) +
  geom_line(data = nl_roc |> mutate(bm = ifelse(grepl("Clinical", biomarker), "Clinical", "Mild 0\u20135 months")),
            aes(x = fpr_pct, y = sens_pct, colour = bm), linewidth = 0.86, linetype = "solid") +
  annotate("segment", x = 2.6, y = 70.0, xend = 11.2, yend = 85.0,
           colour = "#4650A8", linewidth = 0.34, alpha = 0.80) +
  geom_point(data = pts_cut_s7d, aes(x = fpr, y = sens, fill = I(col)),
             shape = 21, colour = "#141D24", size = 2.0, stroke = 0.55) +
  geom_text(data = pts_cut_s7d, aes(x = lx, y = ly, label = lbl, colour = I(col)),
            hjust = 0, family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt) +
  scale_colour_manual(name = "Cohort:", values = c("Mild 0\u20135 months" = "#7E8F1E", "Clinical" = "#4650A8")) +
  coord_cartesian(xlim = c(0, 100), ylim = c(0, 102), expand = FALSE) +
  scale_x_continuous(breaks = c(0, 50, 100)) +
  scale_y_continuous(breaks = c(0, 50, 100)) +
  labs(x = "1 \u2212 specificity (%)", y = "Anti-PT IgA sensitivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 5.9, title_sz = 6.1, sp_x = 0.5) +
  theme(aspect.ratio = 1) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

supp7_full <- nc_mosaic(
  panels = list(a = ps7a, b = ps7b, c = ps7c, d = ps7d),
  design = c(area(1, 1, 1, 7), area(1, 8, 1, 12), area(2, 1, 2, 8), area(2, 9, 2, 12)),
  free_types = c("label", "label", "label", "label"),
  heights    = c(1.0, 1.0)
)

nc_save_figure(supp7_full, "SuppFig_S6_Netherlands_Platform_PiCo_IgA_ROC", width_mm = 228, height_mm = 138)
