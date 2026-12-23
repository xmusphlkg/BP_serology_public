#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S2: Global Serosurvey Coverage, Assay Standardization
# Evolution, JBI Methodological Quality Appraisal & Small-Sample Diagnostics
# (Wide 228 x 132 mm, GS(2021)648-compliant world map, zero dashed lines)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")
source("src/figures_r/china_standard_map_helper.R")

gmap_df <- nc_read("nc", "fig_ext_supp2_global_map.csv")
era_df  <- nc_read("nc", "fig_ext_supp2_global_assay_era.csv")
jbi_df  <- nc_read("nc", "fig_ext_supp2_jbi_quality_22cohorts.csv")
res_df  <- nc_read("nc", "fig_ext_supp2_small_sample_residuals.csv")

# --- Panel S2a: Global Coverage of 241 Baseline Serosurveys (65 countries) ----
wb <- load_china_compliant_world_base(nc_paths$root, use_who_keys = TRUE)

tier_lvls_s2a <- c("0", "1\u20132", "3\u20135", "6\u201310", "\u226511")
tier_cols_s2a <- setNames(
  c("#EAEFF3", "#C6DCEB", "#7FA5C3", "#246B96", "#133C55"),
  tier_lvls_s2a
)

gmap_join <- gmap_df |>
  transmute(CODE, tier_fac = factor(report_tier, levels = tier_lvls_s2a))

world_join <- wb$world |>
  left_join(gmap_join, by = "CODE") |>
  mutate(tier_fac = coalesce(tier_fac, factor("0", levels = tier_lvls_s2a)))

cn_tier_val <- gmap_join$tier_fac[gmap_join$CODE == "CHN"][1]
cn_poly_join <- wb$cn_poly |>
  mutate(tier_fac = factor(as.character(cn_tier_val), levels = tier_lvls_s2a))

ps2a <- ggplot() +
  geom_polygon(
    data = world_join,
    aes(x = lon, y = lat, group = shape, subgroup = ring, fill = tier_fac),
    rule = "evenodd", colour = "white", linewidth = 0.12
  ) +
  china_standard_map_layers(
    cn_poly_df       = cn_poly_join,
    cn_border_df     = wb$cn_border,
    cn_dash_df       = wb$cn_dash,
    fill_col         = "tier_fac",
    border_colour    = "white",
    border_linewidth = 0.16,
    dash_colour      = "#4D5B66",
    dash_linewidth   = 0.22,
    caption          = NULL
  ) +
  scale_fill_manual(name = "Reports:", values = tier_cols_s2a, drop = FALSE) +
  coord_fixed(ratio = 1.15, xlim = c(-165, 178), ylim = c(-54, 78), expand = FALSE) +
  labs(x = NULL, y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.4, txt_sz = 6.0, title_sz = 6.2, sp_x = 0.6) +
  theme(
    axis.line  = element_blank(),
    axis.ticks = element_blank(),
    axis.text  = element_blank(),
    plot.margin = margin(1.8, 2.2, 1.4, 1.8, unit = "mm")
  ) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S2b: Temporal Assay Standardization Evolution (241 Global Reports) -
era_short <- c(
  "1981\u20132004" = "1981\u2013\n2004",
  "2005\u20132009" = "2005\u2013\n2009",
  "2010\u20132014" = "2010\u2013\n2014",
  "2015\u20132019" = "2015\u2013\n2019",
  "2020\u20132022" = "2020\u2013\n2022",
  "2023\u20132026" = "2023\u2013\n2026"
)
assay_lvls <- c(
  "Anti-PT IgG (WHO IU/mL)",
  "Anti-PT IgG (non-IU / unspec.)",
  "Mixed / whole-cell / non-PT",
  "Unspecified antigen or unit"
)
assay_short <- c(
  "Anti-PT (WHO IU/mL)",
  "Anti-PT (non-IU)",
  "Mixed / whole-cell",
  "Unspecified"
)
assay_cols <- setNames(
  c("#355070", "#6D8EA0", "#76549A", "#C4CDD4"),
  assay_short
)

era_plot <- era_df |>
  mutate(
    era_fac   = factor(recode(era, !!!era_short), levels = unname(era_short)),
    assay_fac = factor(assay_class, levels = rev(assay_lvls), labels = rev(assay_short))
  )

who_top_lbl <- era_df |>
  filter(assay_class == "Anti-PT IgG (WHO IU/mL)") |>
  mutate(
    era_fac = factor(recode(era, !!!era_short), levels = unname(era_short)),
    lbl     = sprintf("%.0f%%", share_pct)
  )

ps2b <- ggplot(era_plot, aes(x = era_fac, y = n_reports, fill = assay_fac)) +
  geom_col(width = 0.68, colour = "white", linewidth = 0.18) +
  geom_text(
    data = who_top_lbl,
    aes(x = era_fac, y = era_total + 2.4, label = lbl),
    inherit.aes = FALSE,
    family = nc_font, fontface = "bold", size = 5.9 / ggplot2::.pt,
    colour = nc_pal[["navy"]]
  ) +
  scale_fill_manual(name = "Assay:", values = assay_cols, breaks = assay_short) +
  scale_y_continuous(limits = c(0, 62), breaks = seq(0, 60, 15), expand = c(0, 0)) +
  labs(x = "Publication era", y = "Global reports (count)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.9, txt_sz = 5.6, title_sz = 5.8, sp_x = 0.45) +
  theme(axis.text.x = element_text(size = 5.8, lineheight = 0.90)) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"))

# --- Panel S2c: JBI Methodological Quality Matrix (22 WHO Calibration Cohorts)
dom_lvls  <- c("Frame", "Sampling", "Sample N", "Age span", "WHO PT", "Vax screen", "Exact k/n")
dom_lbls  <- c("Sampling\nframe", "Probability\nsampling", "Sample\nsize", "Age\nspan", "WHO\nanti-PT", "Vaccine\nscreening", "Exact\ncounts")
rate_lvls <- c("Low", "Moderate/Unclear", "High")
rate_lbls <- c("Low risk", "Moderate / unclear", "High risk")
rate_cols <- setNames(c(nc_pal[["green"]], "#D9A441", nc_pal[["orange"]]), rate_lbls)

study_ord_tbl <- jbi_df |>
  distinct(study_order, study_label) |>
  arrange(study_order) |>
  mutate(
    study_clean = sub("Shaanxi \\(ped\\.\\)", "Shaanxi (pediatric)", study_label),
    y_pos = rev(row_number())
  )

jbi_plot <- jbi_df |>
  left_join(study_ord_tbl, by = c("study_order", "study_label")) |>
  mutate(
    dom_fac  = factor(domain, levels = dom_lvls, labels = dom_lbls),
    rate_fac = factor(rating, levels = rate_lvls, labels = rate_lbls)
  )

dom_summary <- jbi_df |>
  group_by(domain) |>
  summarise(pct_low = mean(rating == "Low") * 100, .groups = "drop") |>
  mutate(
    dom_fac = factor(domain, levels = dom_lvls, labels = dom_lbls),
    y_pos   = 23.35,
    lbl     = sprintf("%.0f%%", pct_low)
  )

ps2c <- ggplot(jbi_plot, aes(x = dom_fac, y = y_pos)) +
  geom_tile(aes(fill = rate_fac), width = 0.86, height = 0.82, colour = "white", linewidth = 0.30) +
  geom_hline(yintercept = 22.62, colour = nc_pal[["ink"]], linewidth = 0.36) +
  geom_text(
    data = dom_summary,
    aes(x = dom_fac, y = y_pos, label = lbl),
    inherit.aes = FALSE,
    family = nc_font, fontface = "bold", size = 5.9 / ggplot2::.pt,
    colour = nc_pal[["navy"]]
  ) +
  scale_fill_manual(name = "JBI risk:", values = rate_cols, drop = FALSE) +
  scale_x_discrete(position = "bottom", expand = c(0.03, 0.03)) +
  scale_y_continuous(
    limits = c(0.45, 24.05),
    breaks = c(study_ord_tbl$y_pos, 23.35),
    labels = c(study_ord_tbl$study_clean, "Low-risk share"),
    expand = c(0, 0)
  ) +
  labs(x = "JBI prevalence appraisal domain", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 5.8, title_sz = 6.0, sp_x = 0.45) +
  theme(
    axis.line.y  = element_blank(),
    axis.ticks.y = element_blank(),
    axis.text.y  = element_text(size = 5.9),
    axis.text.x  = element_text(size = 5.5, angle = 25, hjust = 1, lineheight = 0.90)
  ) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S2d: Regression-Adjusted Residual Funnel Plots (All Cohorts & Pure anti-PT IgG) ---
grp_raw_lvls <- unique(res_df$panel_group)
grp_all_raw  <- grp_raw_lvls[grepl("^All Chinese", grp_raw_lvls)][1]
grp_pt_raw   <- grp_raw_lvls[grepl("^Pure anti-PT", grp_raw_lvls)][1]
n_all_s2d    <- sum(res_df$panel_group == grp_all_raw)
n_pt_s2d     <- sum(res_df$panel_group == grp_pt_raw)
lbl_all_s2d  <- sprintf("All Chinese cohorts\n(n = %d)", n_all_s2d)
lbl_pt_s2d   <- sprintf("Pure anti-PT IgG\n(n = %d)", n_pt_s2d)

res_plot <- res_df |>
  mutate(
    grp_fac = factor(
      panel_group,
      levels = c(grp_all_raw, grp_pt_raw),
      labels = c(lbl_all_s2d, lbl_pt_s2d)
    )
  )

se_grid <- seq(0, 0.302, length.out = 120)
funnel_poly <- res_plot |>
  group_by(grp_fac) |>
  summarise(tau = first(tau_resid), .groups = "drop") |>
  tidyr::crossing(se = se_grid) |>
  mutate(
    re_lo = -1.959964 * sqrt(se^2 + tau^2),
    re_hi =  1.959964 * sqrt(se^2 + tau^2),
    band_lbl = "95% mixed-effects funnel"
  )

res_annot <- res_plot |>
  group_by(grp_fac) |>
  summarise(
    in_n   = first(in_re_funnel_n),
    n_tot  = n(),
    eg_p   = first(egger_p),
    pt_p   = first(peters_p),
    .groups = "drop"
  ) |>
  mutate(
    x_pos = -1.48,
    y_pos = 0.298,
    lbl   = sprintf("In band: %d/%d\nEgger P = %.2f\nPeters P = %.2f", in_n, n_tot, eg_p, pt_p)
  )

ps2d <- ggplot() +
  geom_ribbon(
    data = funnel_poly,
    aes(y = se, xmin = re_lo, xmax = re_hi, fill = band_lbl),
    colour = "#8FA7BA", linewidth = 0.32, orientation = "y"
  ) +
  geom_vline(xintercept = 0, colour = nc_pal[["slate"]], linewidth = 0.42) +
  geom_point(
    data = res_plot,
    aes(x = resid_probit, y = se_probit, colour = grp_fac),
    shape = 21, fill = "white", size = 1.35, stroke = 0.52, alpha = 0.94
  ) +
  geom_text(
    data = res_annot,
    aes(x = x_pos, y = y_pos, label = lbl),
    hjust = 0, vjust = 0,
    family = nc_font, fontface = "bold", size = 5.5 / ggplot2::.pt,
    lineheight = 1.06, colour = nc_pal[["ink"]]
  ) +
  facet_wrap(~ grp_fac, nrow = 1) +
  scale_fill_manual(
    name   = NULL,
    values = c("95% mixed-effects funnel" = "#E8F0F6")
  ) +
  scale_colour_manual(
    values = setNames(c("#1B4F72", "#1F8A78"), c(lbl_all_s2d, lbl_pt_s2d)),
    guide  = "none"
  ) +
  scale_x_continuous(limits = c(-1.55, 1.55), breaks = c(-1, 0, 1), labels = c("\u22121", "0", "+1"), expand = c(0, 0)) +
  scale_y_reverse(limits = c(0.305, 0.0), breaks = c(0.0, 0.1, 0.2, 0.3), expand = c(0.01, 0.01)) +
  labs(x = "Probit residual (observed \u2212 predicted)", y = "Model-evaluated standard error (probit)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.4, txt_sz = 5.8, title_sz = 6.0, sp_x = 0.45) +
  theme(
    strip.text    = element_text(size = 6.1, face = "bold", margin = margin(1.2, 1.2, 1.2, 1.2)),
    panel.spacing = grid::unit(2.6, "mm")
  )

supp2_full <- nc_mosaic(
  panels = list(a = ps2a, b = ps2b, c = ps2c, d = ps2d),
  design = c(
    area(1,  1, 1,  9),
    area(2,  1, 2,  4),
    area(1, 10, 2, 16),
    area(2,  5, 2,  9)
  ),
  free_types = c("panel", "label", "label", "label"),
  heights    = c(1.04, 0.96)
)

nc_save_figure(supp2_full, "SuppFig_S2_Global_Evidence_Quality_Sensitivity", width_mm = 228, height_mm = 144)
