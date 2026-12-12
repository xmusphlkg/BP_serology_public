#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S1: Bilingual PRISMA 2020 Literature Identification,
# Dual-Reviewer Screening, Full-Text Eligibility Audit, and Four-Stream
# Quantitative Allocation Flow Diagram
# ==============================================================================

root <- normalizePath(getwd())
source(file.path(root, "src/figures_r/nc_figure_design_system.R"))

out_dir <- file.path(root, "figures/nc_plan_a")

# Left vertical PRISMA 2020 stage rails
rails <- tibble(
  stage = c("IDENTIFICATION", "SCREENING", "ELIGIBILITY", "INCLUDED"),
  xmin  = 1.8,
  xmax  = 8.6,
  ymin  = c(113.5, 84.5, 48.5,  3.0),
  ymax  = c(136.0, 109.0, 80.0, 42.5),
  ymid  = (ymin + ymax) / 2,
  fill  = c(nc_pal[["navy"]], nc_pal[["blue"]], nc_pal[["teal"]], nc_pal[["green"]])
)

# Bottom four parallel analytical stream cards
cards <- tibble(
  idx   = 1:4,
  xmin  = c(11.5,  53.4,  95.3, 137.2),
  xmax  = c(50.8,  92.7, 134.6, 176.5),
  xmid  = (xmin + xmax) / 2,
  ymin  = 3.0,
  ymax  = 42.5,
  hymin = 33.3,
  fill  = c("#F7FAFC", "#FAF8FC", "#FDF9F8", "#F6FBF8"),
  hfill = c("#EBF2F7", "#EFEAF6", "#FCEEEB", "#EDF6F1"),
  col   = c(nc_pal[["blue"]], nc_pal[["purple"]], nc_pal[["orange"]], nc_pal[["green"]]),
  hdr1  = c("1. Assay heterogeneity", "2. Threshold & lifespan",
            "3. Dynamical calibration", "4. External validation"),
  hdr2  = c("3-level meta-regression (Fig. 1a,b)",
            "Elasticity & waning (Fig. 1c,d)",
            "5D joint likelihood (Figs. 3, 4)",
            "Held-out cohorts (Fig. 5; Table 3)"),
  l1    = c("\u2022 241 global baseline reports",
            "\u2022 20-country, 30-cohort panel",
            "\u2022 22 WHO 06/140 pure PT-IgG",
            "\u2022 Dutch 5-wave PIENTER (N = 418;"),
  l2    = c("\u2022 60 deduplicated Chinese",
            "  on identical sera (N = 21,780)",
            "  Chinese studies (12 provinces)",
            "  cross-sectional N = 5,724)"),
  l3    = c("  quantitative serosurveys",
            "\u2022 75 multi-cutoff Chinese",
            "\u2022 150 exact-integer \u22653 y strata",
            "\u2022 Japan 5-wave (N = 6,630) &"),
  l4    = c("  (644 age-by-cutoff strata;",
            "  lifespan strata (<5 IU/mL",
            "  (N = 54,407; Table 2), incl.",
            "  2026 W48; Canada, Korea,"),
  l5    = c("  Shapley variance audit)",
            "  waning reconstruction)",
            "  Shandong 8-yr (N = 9,282)",
            "  Norway, 15-country & Yiwu")
)

p_prisma <- ggplot() +
  # 1. Stage rails
  geom_rect(data = rails, aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax, fill = I(fill)),
            colour = NA) +
  geom_text(data = rails, aes(x = (xmin + xmax) / 2, y = ymid, label = stage),
            angle = 90, family = nc_font, fontface = "bold", size = 5.6 / ggplot2::.pt, colour = "white") +

  # 2. Row 1: Identification (y = 113.5..136.0)
  annotate("rect", xmin = 11.5, xmax = 110.5, ymin = 113.5, ymax = 136.0,
           fill = "#FAFBFD", colour = nc_pal[["blue"]], linewidth = 0.48) +
  annotate("rect", xmin = 11.5, xmax = 110.5, ymin = 130.0, ymax = 136.0,
           fill = "#EBF2F7", colour = nc_pal[["blue"]], linewidth = 0.48) +
  annotate("text", x = 13.5, y = 133.0, hjust = 0,
           label = "Bilingual database search and citation chasing (n = 5,916 raw records)",
           family = nc_font, fontface = "bold", size = 6.1 / ggplot2::.pt, colour = nc_pal[["navy"]]) +
  annotate("text", x = 13.5, y = 125.6, hjust = 0,
           label = "English & multilingual sources (n = 4,008): PubMed (1,631), Europe PMC (1,554),",
           family = nc_font, size = 5.5 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 15.5, y = 121.8, hjust = 0,
           label = "OpenAlex (537), Crossref (203), PubScholar (62), review citation chasing (21)",
           family = nc_font, size = 5.4 / ggplot2::.pt, colour = nc_pal[["slate"]]) +
  annotate("text", x = 13.5, y = 117.2, hjust = 0,
           label = "Chinese sources (n = 1,908): Wanfang (1,173), SinoMed (446), CNKI (143), VIP (63), NSTL (58), CMA TOCs (25)",
           family = nc_font, size = 5.3 / ggplot2::.pt, colour = nc_pal[["ink"]]) +

  # Row 1 right box: Duplicates removed
  annotate("segment", x = 110.5, xend = 116.8, y = 124.75, yend = 124.75,
           colour = nc_pal[["slate"]], linewidth = 0.52,
           arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")) +
  annotate("rect", xmin = 117.3, xmax = 176.5, ymin = 113.5, ymax = 136.0,
           fill = "#F8F9FA", colour = nc_pal[["slate"]], linewidth = 0.45) +
  annotate("rect", xmin = 117.3, xmax = 176.5, ymin = 130.0, ymax = 136.0,
           fill = "#EAEEF2", colour = nc_pal[["slate"]], linewidth = 0.45) +
  annotate("text", x = 119.3, y = 133.0, hjust = 0,
           label = "Duplicates removed (n = 3,071)",
           family = nc_font, fontface = "bold", size = 5.9 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 119.3, y = 124.4, hjust = 0,
           label = "Cross-database deduplication via PMID, PMCID,",
           family = nc_font, size = 5.3 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 119.3, y = 119.2, hjust = 0,
           label = "DOI, SinoMed UI & normalized bilingual keys",
           family = nc_font, size = 5.3 / ggplot2::.pt, colour = nc_pal[["slate"]]) +

  # Connector Row 1 -> Row 2
  annotate("segment", x = 61.0, xend = 61.0, y = 113.5, yend = 109.5,
           colour = nc_pal[["blue"]], linewidth = 0.56,
           arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")) +

  # 3. Row 2: Screening (y = 84.5..109.0)
  annotate("rect", xmin = 11.5, xmax = 110.5, ymin = 84.5, ymax = 109.0,
           fill = "#FAFBFD", colour = nc_pal[["blue"]], linewidth = 0.48) +
  annotate("rect", xmin = 11.5, xmax = 110.5, ymin = 103.0, ymax = 109.0,
           fill = "#EBF2F7", colour = nc_pal[["blue"]], linewidth = 0.48) +
  annotate("text", x = 13.5, y = 106.0, hjust = 0,
           label = "Unique deduplicated studies screened (n = 2,845)",
           family = nc_font, fontface = "bold", size = 6.1 / ggplot2::.pt, colour = nc_pal[["navy"]]) +
  annotate("text", x = 13.5, y = 98.4, hjust = 0,
           label = "Title, abstract, and bibliographic screening without language or date filters",
           family = nc_font, size = 5.5 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 13.5, y = 93.4, hjust = 0,
           label = "Blinded dual-reviewer audit of all 324 newly recovered & priority records:",
           family = nc_font, size = 5.4 / ggplot2::.pt, colour = nc_pal[["slate"]]) +
  annotate("text", x = 15.5, y = 89.0, hjust = 0,
           label = "98.46% agreement (319/324; Cohen's \u03ba = 0.970); third-author adjudication of all 5 ties",
           family = nc_font, size = 5.4 / ggplot2::.pt, colour = nc_pal[["ink"]]) +

  # Row 2 right box: Excluded at screening (n = 1,946)
  annotate("segment", x = 110.5, xend = 116.8, y = 96.75, yend = 96.75,
           colour = nc_pal[["orange"]], linewidth = 0.52,
           arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")) +
  annotate("rect", xmin = 117.3, xmax = 176.5, ymin = 84.5, ymax = 109.0,
           fill = "#FDF9F8", colour = nc_pal[["orange"]], linewidth = 0.45) +
  annotate("rect", xmin = 117.3, xmax = 176.5, ymin = 103.0, ymax = 109.0,
           fill = "#FCEEEB", colour = nc_pal[["orange"]], linewidth = 0.45) +
  annotate("text", x = 119.3, y = 106.0, hjust = 0,
           label = "Excluded at screening (n = 1,946)",
           family = nc_font, fontface = "bold", size = 5.9 / ggplot2::.pt, colour = "#8F2D1E") +
  annotate("text", x = 119.3, y = 98.8, hjust = 0,
           label = "No eligible population sera: 776",
           family = nc_font, size = 5.2 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 150.2, y = 98.8, hjust = 0,
           label = "Vaccine / QC trial: 512",
           family = nc_font, size = 5.2 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 119.3, y = 94.0, hjust = 0,
           label = "Non-pertussis serology: 301",
           family = nc_font, size = 5.2 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 150.2, y = 94.0, hjust = 0,
           label = "Review / guideline: 185",
           family = nc_font, size = 5.2 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 119.3, y = 89.2, hjust = 0,
           label = "Clinical diagnostic cases: 126",
           family = nc_font, size = 5.2 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 150.2, y = 89.2, hjust = 0,
           label = "Modelling / methods: 46",
           family = nc_font, size = 5.2 / ggplot2::.pt, colour = nc_pal[["ink"]]) +

  # Connector Row 2 -> Row 3
  annotate("segment", x = 61.0, xend = 61.0, y = 84.5, yend = 80.5,
           colour = nc_pal[["teal"]], linewidth = 0.56,
           arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")) +

  # 4. Row 3: Eligibility & Full-Text QA Audit (y = 48.5..80.0)
  annotate("rect", xmin = 11.5, xmax = 110.5, ymin = 48.5, ymax = 80.0,
           fill = "#F8FCFB", colour = nc_pal[["teal"]], linewidth = 0.48) +
  annotate("rect", xmin = 11.5, xmax = 110.5, ymin = 74.0, ymax = 80.0,
           fill = "#E6F3F0", colour = nc_pal[["teal"]], linewidth = 0.48) +
  annotate("text", x = 13.5, y = 77.0, hjust = 0,
           label = "Candidate population serosurvey records assessed for eligibility (n = 899)",
           family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt, colour = "#144D45") +
  annotate("text", x = 13.5, y = 70.0, hjust = 0,
           label = "491 global non-China serosurveys + 400 Chinese serosurveys + 8 linked secondary reports",
           family = nc_font, fontface = "bold", size = 5.4 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 13.5, y = 64.8, hjust = 0,
           label = "Modern priority full-text retrieval: 96.05% (73/76; 100% of archived peer-reviewed articles)",
           family = nc_font, size = 5.4 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 13.5, y = 59.8, hjust = 0,
           label = "Blinded dual-author full-text extraction (n = 74 reports): 98.65% WHO eligibility agreement (\u03ba = 0.970)",
           family = nc_font, size = 5.4 / ggplot2::.pt, colour = nc_pal[["slate"]]) +
  annotate("text", x = 13.5, y = 53.6, hjust = 0,
           label = "Dynamical calibration gate: WHO NIBSC 06/140 pure anti-PT IgG (IU/mL) + exact integer k/n +\n\u22653 y vaccine-screened strata + IRB duplicate check + UN WPP 2024 single-year weights",
           family = nc_font, size = 5.25 / ggplot2::.pt, lineheight = 0.96, colour = nc_pal[["ink"]]) +

  # Row 3 right box: Retrieval & Dynamical Calibration Exclusions
  annotate("segment", x = 110.5, xend = 116.8, y = 64.25, yend = 64.25,
           colour = nc_pal[["amber"]], linewidth = 0.52,
           arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")) +
  annotate("rect", xmin = 117.3, xmax = 176.5, ymin = 48.5, ymax = 80.0,
           fill = "#FEFCF7", colour = nc_pal[["amber"]], linewidth = 0.45) +
  annotate("rect", xmin = 117.3, xmax = 176.5, ymin = 74.0, ymax = 80.0,
           fill = "#FDF6E8", colour = nc_pal[["amber"]], linewidth = 0.45) +
  annotate("text", x = 119.3, y = 77.0, hjust = 0,
           label = "Retrieval & calibration exclusions",
           family = nc_font, fontface = "bold", size = 5.9 / ggplot2::.pt, colour = "#7C5B14") +
  annotate("text", x = 119.3, y = 69.5, hjust = 0,
           label = "Modern full text not retrieved (n = 3): 2 local\nCME/society notes; 1 stub superseded in 2026",
           family = nc_font, size = 5.2 / ggplot2::.pt, lineheight = 0.95, colour = nc_pal[["ink"]]) +
  annotate("text", x = 119.3, y = 62.2, hjust = 0,
           label = "Pre-2015 DTwP agglutination surveys: summary tier",
           family = nc_font, size = 5.2 / ggplot2::.pt, colour = nc_pal[["slate"]]) +
  annotate("text", x = 119.3, y = 54.4, hjust = 0,
           label = "Excluded from 5D calibration: mixed PT+FHA/wP\nor U/mL kits, anti-FHA kits, duplicate IRB\ncohorts, count mismatches & <3 y strata",
           family = nc_font, size = 5.15 / ggplot2::.pt, lineheight = 0.94, colour = nc_pal[["ink"]]) +

  # 5. Manifold connector Row 3 -> 4 Included Analytical Streams
  annotate("segment", x = 61.0, xend = 61.0, y = 48.5, yend = 45.6,
           colour = nc_pal[["green"]], linewidth = 0.56) +
  annotate("segment", x = cards$xmid[1], xend = cards$xmid[4], y = 45.6, yend = 45.6,
           colour = nc_pal[["green"]], linewidth = 0.56) +
  geom_segment(data = cards, aes(x = xmid, xend = xmid, y = 45.6, yend = 42.9),
               colour = nc_pal[["green"]], linewidth = 0.54,
               arrow = arrow(length = grid::unit(1.3, "mm"), type = "closed")) +

  # 6. Row 4: Four Parallel Analytical Allocation Cards
  geom_rect(data = cards, aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax,
                              fill = I(fill), colour = I(col)), linewidth = 0.48) +
  geom_rect(data = cards, aes(xmin = xmin, xmax = xmax, ymin = hymin, ymax = ymax,
                              fill = I(hfill), colour = I(col)), linewidth = 0.48) +
  geom_text(data = cards, aes(x = xmin + 1.8, y = 39.6, label = hdr1, colour = I(col)),
            hjust = 0, family = nc_font, fontface = "bold", size = 5.7 / ggplot2::.pt) +
  geom_text(data = cards, aes(x = xmin + 1.8, y = 35.8, label = hdr2),
            hjust = 0, family = nc_font, fontface = "italic", size = 5.05 / ggplot2::.pt, colour = nc_pal[["slate"]]) +
  geom_text(data = cards, aes(x = xmin + 1.8, y = 29.2, label = l1),
            hjust = 0, family = nc_font, fontface = "bold", size = 5.2 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  geom_text(data = cards, aes(x = xmin + 1.8, y = 24.4, label = l2),
            hjust = 0, family = nc_font, size = 5.2 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  geom_text(data = cards, aes(x = xmin + 1.8, y = 19.6, label = l3),
            hjust = 0, family = nc_font, size = 5.2 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  geom_text(data = cards, aes(x = xmin + 1.8, y = 14.8, label = l4),
            hjust = 0, family = nc_font, size = 5.2 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  geom_text(data = cards, aes(x = xmin + 1.8, y = 10.0, label = l5),
            hjust = 0, family = nc_font, size = 5.15 / ggplot2::.pt, colour = nc_pal[["slate"]]) +

  coord_fixed(ratio = 1, xlim = c(1.0, 177.5), ylim = c(2.0, 137.0), expand = FALSE) +
  theme_void() +
  theme(plot.margin = margin(1.5, 1.5, 1.5, 1.5, "mm"))

nc_save_figure(p_prisma, "SuppFig_S1_PRISMA_Flow", out_dir, width_mm = 180, height_mm = 138)
cat("[NC-SuppFig S1 PRISMA] Completed rendering and physical-mm QA audit.\n")
