#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S8: Unboosted Post-Collapse September 2025 Serological
# Hangover in St. Petersburg & Leningrad Region (N = 3,525) vs Beijing & Model
# (Wide 228 x 106 mm, 3-panel mosaic)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

rus_raw  <- nc_read("tab", "nc_extval_russia_spb_2025.csv")
rus_hang <- nc_read("nc",  "u06_russia_spb_2025_hangover.csv")
comp_df  <- nc_read("nc",  "u06_hangover_cross_country_comp.csv")

# --- Panel S8a: 2015–2025 Official Notifications & 2025 Collapse --------------
notif_df <- rus_raw |>
  filter(record_type == "notifications_annual", region %in% c("St. Petersburg", "Leningrad Region")) |>
  mutate(
    reg_fac = factor(region, levels = c("St. Petersburg", "Leningrad Region")),
    cases   = as.numeric(notified_cases)
  )

ps8a <- ggplot(notif_df, aes(x = year, y = cases, colour = reg_fac, shape = reg_fac)) +
  annotate("rect", xmin = 2020.0, xmax = 2022.4, ymin = 1.5, ymax = 5500, fill = nc_pal[["tint_blue"]], alpha = 0.55) +
  annotate("rect", xmin = 2024.5, xmax = 2025.5, ymin = 1.5, ymax = 5500, fill = nc_pal[["tint_grn"]],  alpha = 0.65) +
  geom_vline(xintercept = 2025.7, linetype = "dashed", colour = nc_pal[["orange"]], linewidth = 0.48) +
  geom_line(linewidth = 0.84) +
  geom_point(size = 1.75, fill = "white", stroke = 0.52) +
  annotate("text", x = 2024.45, y = 3950, label = "\u221273.3%", colour = nc_pal[["navy"]],
           family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt, hjust = 0.5) +
  annotate("text", x = 2024.45, y = 26,   label = "\u221282.5%", colour = nc_pal[["teal"]],
           family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt, hjust = 0.5) +
  annotate("text", x = 2025.55, y = 3.0,  label = "September 2025", colour = nc_pal[["orange"]],
           family = nc_font, fontface = "bold", size = 5.6 / ggplot2::.pt, hjust = 1) +
  scale_colour_manual(name = "Region:", values = c("St. Petersburg" = nc_pal[["navy"]], "Leningrad Region" = nc_pal[["teal"]])) +
  scale_shape_manual(name = "Region:", values = c("St. Petersburg" = 16, "Leningrad Region" = 21)) +
  scale_x_continuous(breaks = seq(2015, 2025, 2), limits = c(2014.6, 2025.9), expand = c(0, 0)) +
  scale_y_log10(limits = c(1.5, 5500), breaks = c(3, 10, 30, 100, 300, 1000, 3000),
                labels = c("3", "10", "30", "100", "300", "1,000", "3,000"), expand = c(0, 0)) +
  labs(x = "Calendar year (Russia)", y = "Notified cases (log)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 5.8, title_sz = 6.0, sp_x = 0.45) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"),
         shape  = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S8b: September 2025 Age-Stratified Anti-PT IgG Tiers (N = 3,525) ---
age_lvls <- c("1-5y", "6-11y", "12-17y", "18-29y", "30-39y", "40-49y", "50-59y", "60-69y", "70+y")
age_lbls <- c("1\u20135", "6\u201311", "12\u201317", "18\u201329", "30\u201339", "40\u201349", "50\u201359", "60\u201369", "\u226570")

s8b_df <- rus_hang |>
  filter(record_type == "stratum") |>
  mutate(
    reg_fac = factor(region, levels = c("St. Petersburg", "Leningrad Region")),
    age_fac = factor(age_group, levels = age_lvls, labels = age_lbls)
  ) |>
  select(reg_fac, age_fac, "40\u2013<100" = pct_40_100, "\u2265100" = pct_ge100) |>
  pivot_longer(cols = c("40\u2013<100", "\u2265100"), names_to = "tier", values_to = "pct") |>
  mutate(tier = factor(tier, levels = c("40\u2013<100", "\u2265100")))

ps8b <- ggplot(s8b_df, aes(x = age_fac, y = pct, fill = tier)) +
  annotate("rect", xmin = 1.5, xmax = 3.5, ymin = 0, ymax = 25.5, fill = nc_pal[["tint_red"]], alpha = 0.30) +
  geom_col(width = 0.66, colour = "white", linewidth = 0.18, alpha = 0.92) +
  facet_wrap(~ reg_fac, ncol = 2) +
  scale_fill_manual(name = "Anti-PT IgG (IU/mL):",
                    values = c("\u2265100" = nc_pal[["orange"]], "40\u2013<100" = nc_pal[["amber"]]),
                    breaks = c("\u2265100", "40\u2013<100")) +
  scale_y_continuous(limits = c(0, 25.5), breaks = seq(0, 25, 5), expand = c(0, 0)) +
  labs(x = "Age group (years; September 2025)", y = "Seropositivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 5.8, title_sz = 6.0, sp_x = 0.45) +
  theme(axis.text.x = element_text(size = 5.8, angle = 90, vjust = 0.5, hjust = 1),
        strip.text = element_text(size = 6.5, face = "bold", margin = margin(1.2, 2, 1.2, 2))) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S8c: Cross-Country Unboosted Post-Collapse Hangover Comparison -----
c_df <- comp_df |>
  mutate(
    cohort_short = factor(case_when(
      grepl("Petersburg", cohort) ~ "Russia\n2025",
      grepl("Beijing", cohort)    ~ "Beijing\n2024\u2013\n2025",
      TRUE                        ~ "China\nmodel"
    ), levels = c("Russia\n2025", "Beijing\n2024\u2013\n2025", "China\nmodel")),
    grp_short = factor(ifelse(grepl("School", age_band), "School /\nAdolescents", "Adults\n "),
                       levels = c("School /\nAdolescents", "Adults\n "))
  ) |>
  select(cohort_short, grp_short, "40\u2013<100" = pct_40_100, "\u2265100" = pct_ge100) |>
  pivot_longer(cols = c("40\u2013<100", "\u2265100"), names_to = "tier", values_to = "pct") |>
  mutate(tier = factor(tier, levels = c("40\u2013<100", "\u2265100")))

ps8c <- ggplot(c_df, aes(x = cohort_short, y = pct, fill = tier)) +
  geom_col(width = 0.60, colour = "white", linewidth = 0.18, alpha = 0.92) +
  facet_wrap(~ grp_short, ncol = 2) +
  scale_fill_manual(name = "Tier:",
                    values = c("\u2265100" = nc_pal[["orange"]], "40\u2013<100" = nc_pal[["amber"]]),
                    breaks = c("\u2265100", "40\u2013<100")) +
  scale_y_continuous(limits = c(0, 18.5), breaks = seq(0, 18, 6), expand = c(0, 0)) +
  labs(x = "Post-collapse unboosted cohort", y = "Positivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 5.8, title_sz = 6.0, sp_x = 0.45) +
  theme(axis.text.x = element_text(size = 5.7, lineheight = 0.90),
        strip.text = element_text(size = 6.2, face = "bold", lineheight = 0.92, margin = margin(1.2, 2, 1.2, 2))) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

supp8_full <- nc_mosaic(
  panels = list(a = ps8a, b = ps8b, c = ps8c),
  design = c(area(1, 1, 1, 4), area(1, 5, 1, 10), area(1, 11, 1, 14)),
  free_types = c("label", "label", "label"),
  heights    = c(1.0)
)

nc_save_figure(supp8_full, "SuppFig_S8_Russia_Sep2025_PostCollapse_Hangover", width_mm = 228, height_mm = 104)
