#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S1: Coupled SVEIARS–SIRWS Transmission Structure and
# Lagrangian Birth-Cohort Antibody Convolution Architecture
# Moved out of Main Figure 2a to keep main figures focused on empirical &
# quantitative results; upgraded with proper plotmath typography (zero raw '_').
# ==============================================================================

root <- normalizePath(getwd())
source(file.path(root, "src/figures_r/nc_figure_design_system.R"))

out_dir <- file.path(root, "figures/nc_plan_a")

boxes_s1 <- tibble(
  id   = c("S", "V", "E", "I", "A", "R", "W"),
  xmin = c(3.0,  3.0,  33.0, 55.5, 55.5, 86.0, 101.0),
  xmax = c(25.0, 25.0, 48.0, 79.5, 79.5, 97.5, 117.5),
  ymin = c(31.5,  8.5, 19.5, 31.5,  9.0, 19.5,  19.5),
  ymax = c(44.5, 21.5, 34.5, 44.5, 22.0, 34.5,  34.5),
  fill = c("#EBF2F7", "#EDF6F1", "#EFF5FA", "#FCEEEB", "#E6F3F0", "#FDF6E8", "#F1F3F5"),
  col  = c(nc_pal[["blue"]], nc_pal[["green"]], nc_pal[["blue"]], nc_pal[["orange"]], nc_pal[["teal"]], nc_pal[["amber"]], nc_pal[["slate"]])
)

arrows_s1 <- tibble(
  x    = c(10.8, 17.2, 25.0, 25.0, 48.0, 48.0, 79.5, 79.5, 97.5, 101.0),
  y    = c(31.5, 21.5, 37.5, 16.0, 30.5, 23.5, 37.5, 16.0, 29.5,  24.5),
  xend = c(10.8, 17.2, 32.7, 32.7, 55.2, 55.2, 85.7, 85.7, 100.7, 97.8),
  yend = c(21.8, 31.2, 30.5, 23.5, 37.5, 16.0, 30.2, 23.8, 29.5,  24.5),
  col  = c(nc_pal[["green"]], nc_pal[["slate"]], nc_pal[["blue"]], nc_pal[["green"]],
           nc_pal[["orange"]], nc_pal[["teal"]], nc_pal[["orange"]], nc_pal[["teal"]],
           nc_pal[["amber"]], nc_pal[["amber"]]),
  lty  = c("solid", "22", "solid", "dashed", "solid", "solid", "solid", "solid", "solid", "solid")
)

ppv_cards <- tibble(
  ymin = c(36.2, 26.8, 17.4, 8.0),
  ymax = c(43.8, 34.4, 25.0, 15.6),
  fill = c("#FCEEEB", "#FDF6E8", "#EBF2F7", "#F0F2F4"),
  col  = c(nc_pal[["orange"]], nc_pal[["amber"]], nc_pal[["blue"]], nc_pal[["slate"]]),
  lbl1 = c("1. Recent shedding (<1 y)", "2. Residual memory (1\u201310 y)",
           "3. Subclinical boosting", "4. Assay background"),
  lbl2 = c("Defines dynamic PPV", "Drives post-peak hangover",
           "Non-shedding recall (W \u2192 R)", "Nonspecific baseline floor")
)

ps1 <- ggplot() +
  # Left container: SVEIARS-SIRWS transmission model
  annotate("rect", xmin = 1.0, xmax = 119.0, ymin = 2.0, ymax = 55.5, fill = "#FAFBFD", colour = "#8B9AA6", linewidth = 0.45) +
  annotate("rect", xmin = 1.0, xmax = 119.0, ymin = 49.8, ymax = 55.5, fill = "#EBF2F7", colour = "#8B9AA6", linewidth = 0.45) +
  annotate("text", x = 60.0, y = 52.65, label = "Age-structured SVEIARS\u2013SIRWS transmission model (8 age groups, 30 compartments)",
           family = nc_font, fontface = "bold", size = 6.5 / ggplot2::.pt, colour = nc_pal[["navy"]]) +
  # Right container: Lagrangian cohort filter
  annotate("rect", xmin = 122.2, xmax = 178.6, ymin = 2.0, ymax = 55.5, fill = "#FCFBF9", colour = "#9C815B", linewidth = 0.45) +
  annotate("rect", xmin = 122.2, xmax = 178.6, ymin = 49.8, ymax = 55.5, fill = "#F5ECE0", colour = "#9C815B", linewidth = 0.45) +
  annotate("text", x = 150.4, y = 52.65, label = "Lagrangian birth-cohort antibody filter",
           family = nc_font, fontface = "bold", size = 6.4 / ggplot2::.pt, colour = "#6E471B") +
  # Overhead W -> E breakthrough loop
  annotate("segment", x = 112.0, xend = 112.0, y = 34.5, yend = 47.6, colour = nc_pal[["amber"]], linewidth = 0.48, linetype = "dashed") +
  annotate("segment", x = 112.0, xend = 40.5,  y = 47.6, yend = 47.6, colour = nc_pal[["amber"]], linewidth = 0.48, linetype = "dashed") +
  annotate("segment", x = 40.5,  xend = 40.5,  y = 47.6, yend = 34.8, colour = nc_pal[["amber"]], linewidth = 0.48, linetype = "dashed",
           arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")) +
  annotate("text", x = 76.2, y = 46.0,
           label = "paste('Waned breakthrough: (1 ', '\u2212 ', eta[b], ') ', italic(s)[W], ' ', lambda[italic(a)], '(', italic(t), ') ', italic(W))",
           parse = TRUE, family = nc_font, size = 5.8 / ggplot2::.pt, colour = "#7C5B14") +
  # Bottom W -> S natural waning loop
  annotate("segment", x = 109.3, xend = 109.3, y = 19.5, yend = 5.0, colour = nc_pal[["slate"]], linewidth = 0.46, linetype = "22") +
  annotate("segment", x = 109.3, xend = 1.9,   y = 5.0,  yend = 5.0, colour = nc_pal[["slate"]], linewidth = 0.46, linetype = "22") +
  annotate("segment", x = 1.9,   xend = 1.9,   y = 5.0,  yend = 38.0, colour = nc_pal[["slate"]], linewidth = 0.46, linetype = "22") +
  annotate("segment", x = 1.9,   xend = 2.8,   y = 38.0, yend = 38.0, colour = nc_pal[["slate"]], linewidth = 0.46, linetype = "22",
           arrow = arrow(length = grid::unit(1.3, "mm"), type = "closed")) +
  annotate("text", x = 60.0, y = 3.4,
           label = "'Natural immunity cycle '*italic(R) %->% italic(W) %->% italic(S)*' (duration '*italic(D)[R]*' = 20\u201380 yr)'",
           parse = TRUE, family = nc_font, size = 5.9 / ggplot2::.pt, colour = nc_pal[["slate"]]) +
  # Arrows and boxes
  geom_segment(data = arrows_s1, aes(x = x, y = y, xend = xend, yend = yend, colour = I(col), linetype = I(lty)),
               linewidth = 0.54, arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")) +
  geom_rect(data = boxes_s1, aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax, fill = I(fill), colour = I(col)), linewidth = 0.50) +
  # Box labels
  annotate("text", x = 14.0,  y = 40.8, label = "S  Susceptible", family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 14.0,  y = 35.6, label = "Births & cohort\naging (WPP 2024)", family = nc_font, size = 5.4 / ggplot2::.pt, lineheight = 0.90, colour = nc_pal[["slate"]]) +
  annotate("text", x = 14.0,  y = 17.8, label = "V  Vaccinated", family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 14.0,  y = 12.6, label = "6 aP dose/wane states\n+ 2025 6 y booster", family = nc_font, size = 5.3 / ggplot2::.pt, lineheight = 0.90, colour = nc_pal[["slate"]]) +
  annotate("text", x = 40.5,  y = 29.8, label = "E  Exposed", family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 40.5,  y = 24.0, label = "Mean 9.0 d\n(7 origins)", family = nc_font, size = 5.4 / ggplot2::.pt, lineheight = 0.90, colour = nc_pal[["slate"]]) +
  annotate("text", x = 67.5,  y = 40.8, label = "I  Symptomatic", family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 67.5,  y = 35.6, label = "Mean 24 d shedding\n(scaled under MRBP)", family = nc_font, size = 5.3 / ggplot2::.pt, lineheight = 0.90, colour = nc_pal[["slate"]]) +
  annotate("text", x = 67.5,  y = 18.2, label = "A  Subclinical", family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 67.5,  y = 13.0, label = "Mean 17.3 d shedding\n(35% relative inf.)", family = nc_font, size = 5.3 / ggplot2::.pt, lineheight = 0.90, colour = nc_pal[["slate"]]) +
  annotate("text", x = 91.75, y = 29.8, label = "R", family = nc_font, fontface = "bold.italic", size = 6.6 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 91.75, y = 24.2, label = "Protected\nimmunity", family = nc_font, size = 5.3 / ggplot2::.pt, lineheight = 0.90, colour = nc_pal[["slate"]]) +
  annotate("text", x = 109.25, y = 29.8, label = "W  Waned", family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 109.25, y = 24.0, label = "'Boost '*eta[b]*lambda[italic(a)]*italic(W)",
           parse = TRUE, family = nc_font, size = 5.3 / ggplot2::.pt, colour = "#7C5B14") +
  # Flow labels
  annotate("text", x = 6.8,  y = 26.5, label = "DTaP", family = nc_font, fontface = "bold", size = 5.5 / ggplot2::.pt, colour = nc_pal[["green"]]) +
  annotate("text", x = 21.3, y = 26.5, label = "wane", family = nc_font, size = 5.5 / ggplot2::.pt, colour = nc_pal[["slate"]]) +
  annotate("text", x = 29.0, y = 37.8, label = "paste(lambda[italic(a)], '(', italic(t), ')')", parse = TRUE, family = nc_font, size = 5.8 / ggplot2::.pt, colour = nc_pal[["blue"]]) +
  annotate("text", x = 29.0, y = 15.0, label = "italic(s)[omega]*lambda[italic(a)]", parse = TRUE, family = nc_font, size = 5.6 / ggplot2::.pt, colour = nc_pal[["green"]]) +
  # Coupling arrows
  annotate("segment", x = 119.0, xend = 122.0, y = 36.5, yend = 36.5, colour = nc_pal[["orange"]], linewidth = 0.72,
           arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")) +
  annotate("segment", x = 119.0, xend = 122.0, y = 21.2, yend = 21.2, colour = nc_pal[["blue"]], linewidth = 0.72,
           arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")) +
  # Right panel equation & 4 Aumann-Shapley cards
  annotate("text", x = 150.4, y = 46.8,
           label = "paste('Cohort integral along (', italic(x) - tau, ', ', italic(t) - tau, '), ', tau <= 'min(', italic(x), ', 10 y)')",
           parse = TRUE, family = nc_font, size = 5.4 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  geom_rect(data = ppv_cards, aes(xmin = 124.2, xmax = 176.6, ymin = ymin, ymax = ymax, fill = I(fill), colour = I(col)), linewidth = 0.44) +
  geom_text(data = ppv_cards, aes(x = 125.7, y = ymax - 2.3, label = lbl1, colour = I(col)),
            hjust = 0, family = nc_font, fontface = "bold", size = 5.6 / ggplot2::.pt) +
  geom_text(data = ppv_cards, aes(x = 125.7, y = ymin + 2.0, label = lbl2),
            hjust = 0, family = nc_font, size = 5.3 / ggplot2::.pt, colour = nc_pal[["slate"]]) +
  annotate("text", x = 150.4, y = 4.6,
           label = "'Aumann\u2013Shapley: '*italic(p)[italic(k)] == italic(p)%.%Lambda[italic(k)] / sum(Lambda[italic(j)])",
           parse = TRUE, family = nc_font, size = 5.5 / ggplot2::.pt, colour = "#6E471B") +
  coord_fixed(ratio = 1, xlim = c(0.5, 179.2), ylim = c(1.5, 56.0), expand = FALSE) +
  theme_void() +
  theme(plot.margin = margin(2, 1.5, 2, 1.5, "mm"))

nc_save_figure(ps1, "SuppFig_S1_Model_Architecture", out_dir, width_mm = 180, height_mm = 62)
nc_save_figure(ps1, "SuppFig_S2_Model_Architecture", out_dir, width_mm = 180, height_mm = 62)
cat("[NC-SuppFig S2 Model Architecture] Completed rendering and QA audit.\n")
