#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 1: Spatial-Cohort Architecture, Assay Heterogeneity, Tdap
#                Co-Elevation & Lifespan Anti-PT IgG Waning (236 x 132 mm)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

# --- Panel 1a: China Serosurvey Coverage Map (No approval text, 1-row bottom legend) ---
cn_poly  <- nc_read("map", "china_standard_panel_outlines.csv.gz")
cn_lines <- nc_read("map", "china_standard_panel_lines.csv.gz")
cn_cov   <- nc_read("nc",  "fig_ext_china_prov_sero_coverage.csv")

tier_lvls_1a <- c(
  "WHO 06/140 + 8-yr serial (Shandong)",
  "WHO 06/140 pure PT-IgG calibration",
  "Non-WHO / mixed-antigen survey only",
  "No published serosurvey"
)
tier_short_1a <- c("WHO serial", "WHO PT", "Non-WHO", "None")

cn_cov <- cn_cov |>
  mutate(tier_fac = factor(coverage_tier, levels = tier_lvls_1a, labels = tier_short_1a))

cn_poly_join <- cn_poly |>
  left_join(cn_cov |> select(area, tier_fac), by = "area") |>
  mutate(tier_fac = coalesce(tier_fac, factor("None", levels = tier_short_1a)))

p1a <- ggplot() +
  annotate("rect", xmin = 0.8114, xmax = 0.9900, ymin = 0.0080, ymax = 0.2640,
           fill = "#F8FAFC", colour = NA) +
  geom_polygon(
    data = cn_poly_join,
    aes(x = x, y = y, group = ring, fill = tier_fac),
    colour = "white", linewidth = 0.18
  ) +
  geom_path(data = cn_lines |> filter(line_type == "ten_dash"),
            aes(x = x, y = y, group = line_id), colour = "#4D5B66", linewidth = 0.32, linetype = "solid") +
  geom_path(data = cn_lines |> filter(line_type == "inset_frame"),
            aes(x = x, y = y, group = line_id), colour = nc_pal[["slate"]], linewidth = 0.30, linetype = "solid") +
  geom_point(
    data = cn_cov |> filter(who_studies > 0, !is.na(centroid_x), !is.na(centroid_y)),
    aes(x = centroid_x, y = centroid_y, size = who_n_tested),
    shape = 21, fill = "#F4C542", colour = "#141D24", stroke = 0.44, alpha = 0.92, show.legend = FALSE
  ) +
  scale_fill_manual(
    name   = "Surveys:",
    values = setNames(c(nc_pal[["orange"]], nc_pal[["blue"]], "#AFC3D4", "#EAEFF3"), tier_short_1a),
    drop   = FALSE
  ) +
  scale_size_continuous(range = c(1.1, 3.6), guide = "none") +
  coord_fixed(ratio = 0.78, xlim = c(-0.01, 1.00), ylim = c(0.00, 0.98), expand = FALSE) +
  labs(x = NULL, y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.2, txt_sz = 4.6, title_sz = 4.8, sp_x = 0.5) +
  theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text = element_blank()) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 1b: 60 Chinese Surveys Probit Meta-Regression (Fixed Point + Line Legends) ---
set.seed(20261201)
s65_pts <- nc_read("exp", "ch4_ext2_china65_plotdata.csv") |>
  filter(!is.na(cutoff_num), !is.na(pos_pct)) |>
  mutate(
    era_en = factor(
      recode(period,
             "2005—2014年" = "'05\u201314", "2015—2019年" = "'15\u201319",
             "2020—2022年" = "'20\u201322", "2023—2025年" = "'23\u201325"),
      levels = c("'05\u201314", "'15\u201319", "'20\u201322", "'23\u201325")
    ),
    cutoff_jit = cutoff_num * exp(runif(n(), -0.034, 0.034))
  )

coefs_4c <- nc_read("exp", "ch4_ext2_china65_meta_coefs.csv")
b0_c  <- coefs_4c$probit_beta[1]
b_lnc <- coefs_4c$probit_beta[2]
b_mix <- coefs_4c$probit_beta[grepl("混合抗原", coefs_4c$parameter)]

s65_curves <- nc_read("exp", "ch4_ext2_china65_pred_curves.csv") |>
  filter(age_band %in% c("1～2岁", "5～9岁")) |>
  transmute(cutoff_iu_ml, pred_pos_pct,
            curve_en = ifelse(age_band == "1～2岁", "PT (1\u20132 y)", "PT (5\u20139 y)"))
c_grid <- sort(unique(s65_curves$cutoff_iu_ml))
f1b_curves <- bind_rows(
  tibble(cutoff_iu_ml = c_grid, pred_pos_pct = pnorm(b0_c + b_lnc * log(c_grid) + b_mix) * 100,
         curve_en = "Mixed (\u226520 y)"),
  s65_curves
) |>
  mutate(curve_en = factor(curve_en, levels = c("Mixed (\u226520 y)", "PT (1\u20132 y)", "PT (5\u20139 y)")))

marg_1b <- s65_pts |>
  mutate(kit_cls = ifelse(grepl("混合", target_grp), "Mixed", "Pure PT")) |>
  group_by(kit_cls) |>
  summarise(
    q10 = quantile(pos_pct, 0.10), q25 = quantile(pos_pct, 0.25),
    med = median(pos_pct), q75 = quantile(pos_pct, 0.75), q90 = quantile(pos_pct, 0.90),
    .groups = "drop"
  ) |>
  mutate(
    x_pos = ifelse(kit_cls == "Mixed", 118, 134),
    col   = ifelse(kit_cls == "Mixed", nc_pal[["purple"]], nc_pal[["ink"]])
  )

p1b <- ggplot() +
  annotate("rect", xmin = 109, xmax = 145, ymin = 0, ymax = 100, fill = "#F4F7FA", alpha = 0.90) +
  geom_vline(xintercept = 109, colour = nc_pal[["grid_soft"]], linewidth = 0.34, linetype = "solid") +
  geom_point(
    data = s65_pts,
    aes(x = cutoff_jit, y = pos_pct, fill = era_en, size = pmin(n_num, 1500)),
    alpha = 0.44, shape = 21, colour = "white", stroke = 0.12
  ) +
  geom_line(data = f1b_curves, aes(x = cutoff_iu_ml, y = pred_pos_pct, group = curve_en),
            colour = "white", linewidth = 1.35, alpha = 0.85, show.legend = FALSE) +
  geom_line(data = f1b_curves, aes(x = cutoff_iu_ml, y = pred_pos_pct, colour = curve_en),
            linewidth = 0.88, linetype = "solid", key_glyph = "path") +
  geom_segment(data = marg_1b, aes(x = x_pos, xend = x_pos, y = q10, yend = q90, colour = I(col)),
               linewidth = 0.45, alpha = 0.70, show.legend = FALSE) +
  geom_segment(data = marg_1b, aes(x = x_pos, xend = x_pos, y = q25, yend = q75, colour = I(col)),
               linewidth = 1.55, show.legend = FALSE) +
  geom_point(data = marg_1b, aes(x = x_pos, y = med, colour = I(col)),
             shape = 21, fill = "white", size = 1.85, stroke = 0.70, show.legend = FALSE) +
  scale_fill_manual(name = "Era:", values = c("#8E9CA6", nc_pal[["blue"]], nc_pal[["teal"]], nc_pal[["orange"]])) +
  scale_colour_manual(name = "Probit fit:", values = c(nc_pal[["purple"]], nc_pal[["ink"]], nc_pal[["amber"]])) +
  scale_size_continuous(range = c(0.75, 2.40), guide = "none") +
  scale_x_log10(limits = c(14.5, 146), breaks = c(16, 25, 40, 60, 100),
                labels = c("16", "25", "40", "60", "100"), expand = expansion(mult = c(0.01, 0.01))) +
  scale_y_continuous(limits = c(0, 100), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Cutoff (IU/mL or U/mL, log)", y = "Seropositivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 3.0, txt_sz = 4.6, title_sz = 4.7, sp_x = 0.5, box = "vertical") +
  theme(legend.spacing.y = grid::unit(0.15, "mm")) +
  guides(
    fill   = guide_legend(order = 1, nrow = 1, title.position = "left",
                          override.aes = list(shape = 21, linetype = 0, size = 1.9, alpha = 0.90, colour = "white")),
    colour = guide_legend(order = 2, nrow = 1, title.position = "left",
                          override.aes = list(shape = NA, linetype = "solid", linewidth = 0.95))
  )

# --- Panel 1c: Three-Line Editorial Table with Proportional Share Bars (Shapley) ---
decomp_all <- nc_read("exp", "ch4_ext2_china65_variance_decomp_cn.csv")
decomp_fac <- decomp_all |>
  filter(factor_key != "FULL_MODEL") |>
  mutate(
    ord = match(factor_key, c("cutoff", "target", "period", "age")),
    factor_en = recode(factor_key, cutoff = "Positivity cutoff", target = "Antigen & kit",
                       period = "Sampling era", age = "Age structure"),
    r2m = `多因素Shapley边际R2_m贡献(%)`,
    tau = `多因素Shapley研究间贡献(%)`,
    sig = `多因素Shapley研究内贡献(%)`,
    sh  = `占联合可解释边际方差份额(%)`
  ) |>
  arrange(ord)

full_row <- decomp_all |> filter(factor_key == "FULL_MODEL")
tab1c <- bind_rows(
  decomp_fac |> transmute(label = factor_en, r2m, tau, sig, sh, is_sum = FALSE, is_lab = ord <= 2),
  tibble(label = "Lab total (cutoff + kit)",
         r2m = sum(decomp_fac$r2m[1:2]), tau = sum(decomp_fac$tau[1:2]),
         sig = sum(decomp_fac$sig[1:2]), sh  = sum(decomp_fac$sh[1:2]),
         is_sum = TRUE, is_lab = TRUE),
  tibble(label = "Full mixed model",
         r2m = full_row$`多因素Shapley边际R2_m贡献(%)`[1],
         tau = full_row$`多因素Shapley研究间贡献(%)`[1],
         sig = full_row$`多因素Shapley研究内贡献(%)`[1],
         sh  = 100.0, is_sum = TRUE, is_lab = FALSE)
) |>
  mutate(
    y       = rev(seq_len(n())),
    r2m_s   = nc_num(r2m, 1),
    tau_s   = nc_num(tau, 1),
    sig_s   = nc_num(sig, 1),
    sh_s    = paste0(nc_num(sh, 1), "%"),
    bar_x0  = 0.76,
    bar_x1  = 0.76 + (sh / 100) * 0.21,
    bar_col = case_when(
      !is_sum & is_lab  ~ nc_pal[["blue"]],
      is_sum & is_lab   ~ nc_pal[["navy"]],
      !is_sum & !is_lab ~ "#9FB0BE",
      TRUE              ~ NA_character_
    )
  )

y_bot_1c <- 0.45; y_mid_1c <- nrow(tab1c) + 0.55
y_hdr_1c <- y_mid_1c + 0.52; y_top_1c <- y_mid_1c + 1.05

p1c <- ggplot() +
  annotate("rect", xmin = 0, xmax = 1, ymin = 4.5, ymax = 6.55, fill = nc_pal[["tint_blue"]], alpha = 0.70) +
  annotate("rect", xmin = 0, xmax = 1, ymin = 1.5, ymax = 2.50, fill = "#F1F5F8", alpha = 0.90) +
  geom_rect(data = tab1c |> filter(!is.na(bar_col)),
            aes(xmin = bar_x0, xmax = bar_x1, ymin = y - 0.26, ymax = y + 0.26, fill = I(bar_col)), alpha = 0.22) +
  geom_hline(yintercept = c(y_bot_1c, y_top_1c), colour = nc_pal[["ink"]], linewidth = 0.60, linetype = "solid") +
  geom_hline(yintercept = y_mid_1c, colour = nc_pal[["ink"]], linewidth = 0.36, linetype = "solid") +
  geom_hline(yintercept = 2.50, colour = "#C2CCD4", linewidth = 0.30, linetype = "solid") +
  annotate("text", x = 0.015, y = y_hdr_1c, label = "Variance source", hjust = 0,
           family = nc_font, fontface = "bold", size = 5.0 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.46, y = y_hdr_1c, label = "bold(italic(R)[m]^2)", parse = TRUE, hjust = 1,
           family = nc_font, size = 5.0 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.59, y = y_hdr_1c, label = "bold(tau^2)", parse = TRUE, hjust = 1,
           family = nc_font, size = 5.0 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.72, y = y_hdr_1c, label = "bold(sigma^2)", parse = TRUE, hjust = 1,
           family = nc_font, size = 5.0 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.985, y = y_hdr_1c, label = "Share", hjust = 1,
           family = nc_font, fontface = "bold", size = 5.0 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  geom_text(data = tab1c, aes(x = 0.015, y = y, label = label), hjust = 0,
            family = nc_font, fontface = ifelse(tab1c$is_sum | tab1c$is_lab, "bold", "plain"),
            colour = ifelse(tab1c$is_lab, nc_pal[["navy"]], nc_pal[["ink"]]), size = 4.9 / ggplot2::.pt) +
  geom_text(data = tab1c, aes(x = 0.46, y = y, label = r2m_s), hjust = 1,
            family = nc_font, fontface = ifelse(tab1c$is_sum, "bold", "plain"),
            colour = nc_pal[["ink"]], size = 4.9 / ggplot2::.pt) +
  geom_text(data = tab1c, aes(x = 0.59, y = y, label = tau_s), hjust = 1,
            family = nc_font, fontface = ifelse(tab1c$is_sum, "bold", "plain"),
            colour = nc_pal[["ink"]], size = 4.9 / ggplot2::.pt) +
  geom_text(data = tab1c, aes(x = 0.72, y = y, label = sig_s), hjust = 1,
            family = nc_font, fontface = ifelse(tab1c$is_sum, "bold", "plain"),
            colour = nc_pal[["ink"]], size = 4.9 / ggplot2::.pt) +
  geom_text(data = tab1c, aes(x = 0.985, y = y, label = sh_s), hjust = 1,
            family = nc_font, fontface = ifelse(tab1c$is_sum | tab1c$is_lab, "bold", "plain"),
            colour = ifelse(tab1c$is_lab, nc_pal[["navy"]], nc_pal[["slate"]]), size = 4.9 / ggplot2::.pt) +
  scale_x_continuous(limits = c(0, 1), expand = c(0, 0), breaks = NULL) +
  scale_y_continuous(limits = c(y_bot_1c - 0.15, y_top_1c + 0.15), expand = c(0, 0), breaks = NULL) +
  labs(x = "Shapley variance decomposition (%)", y = NULL) +
  nc_theme() +
  theme(axis.line = element_blank(), axis.ticks = element_blank(),
        axis.title.x = element_text(size = 5.6, colour = nc_pal[["slate"]], margin = margin(t = 2.0)))

# --- Panel 1d: Log-Log Power-Law RCDC Tail (Clean, 1-row bottom legend) ---
el_map <- c(
  "EU18_Pooled_40_59y"        = "EU (18)",
  "China_11Cohort_Adult"      = "China (11)",
  "Shaanxi_Serion_Calibrated" = "Shaanxi WHO",
  "Shaanxi_Nominal"           = "Shaanxi nom."
)
elast_m1 <- nc_read("fus", "ch4_m1_threshold_elasticity_curves.csv") |>
  filter(cutoff_iu_ml >= 20.0, cutoff_iu_ml <= 125.0) |>
  mutate(lbl = factor(unname(el_map[curve_id]), levels = unname(el_map)))

cohorts_30 <- nc_read("fus", "ch4_m1_multicutoff_30cohorts.csv")
set.seed(20261202)
pts_emp <- bind_rows(
  cohorts_30 |> filter(grepl("欧洲18国", region_group), !is.na(obs_ge50_pct))  |> transmute(cutoff_iu_ml = 50,  pos_pct = obs_ge50_pct,  grp = "Europe"),
  cohorts_30 |> filter(grepl("欧洲18国", region_group), !is.na(obs_ge100_pct)) |> transmute(cutoff_iu_ml = 100, pos_pct = obs_ge100_pct, grp = "Europe"),
  cohorts_30 |> filter(grepl("中国", region_group), !is.na(obs_ge40_pct))     |> transmute(cutoff_iu_ml = 40,  pos_pct = obs_ge40_pct,  grp = "China"),
  cohorts_30 |> filter(grepl("中国", region_group), is.na(obs_ge40_pct), !is.na(obs_ge_low_pct)) |> transmute(cutoff_iu_ml = 30, pos_pct = obs_ge_low_pct, grp = "China"),
  cohorts_30 |> filter(grepl("中国", region_group), !is.na(obs_ge80_pct))     |> transmute(cutoff_iu_ml = 80,  pos_pct = obs_ge80_pct,  grp = "China"),
  cohorts_30 |> filter(grepl("中国", region_group), !is.na(obs_ge100_pct))    |> transmute(cutoff_iu_ml = 100, pos_pct = obs_ge100_pct, grp = "China")
) |>
  filter(pos_pct >= 0.45) |>
  mutate(x_jit = cutoff_iu_ml * exp(runif(n(), -0.022, 0.022)))

col_el <- setNames(c(nc_pal[["blue"]], nc_pal[["green"]], nc_pal[["orange"]], nc_pal[["purple"]]), unname(el_map))

p1d <- ggplot() +
  geom_ribbon(
    data = elast_m1 |> filter(curve_id %in% c("EU18_Pooled_40_59y", "China_11Cohort_Adult")),
    aes(x = cutoff_iu_ml, ymin = pmax(pos_ci_lo_pct, 0.45), ymax = pos_ci_hi_pct, fill = lbl),
    alpha = 0.14, show.legend = FALSE
  ) +
  geom_point(data = pts_emp, aes(x = x_jit, y = pos_pct, shape = grp),
             size = 1.25, colour = "#53626E", fill = "white", alpha = 0.62, stroke = 0.42, show.legend = FALSE) +
  geom_line(data = elast_m1, aes(x = cutoff_iu_ml, y = pmax(pos_pred_pct, 0.45), colour = lbl),
            linewidth = 0.84, linetype = "solid") +
  scale_colour_manual(name = "Cohort:", values = col_el) +
  scale_fill_manual(values = col_el) +
  scale_shape_manual(values = c("Europe" = 16, "China" = 21)) +
  scale_x_log10(breaks = c(20, 40, 60, 100), labels = c("20", "40", "60", "100"),
                limits = c(19, 125), expand = c(0.01, 0.02)) +
  scale_y_log10(breaks = c(0.5, 1, 2, 5, 10, 25), labels = c("0.5", "1", "2", "5", "10", "25"),
                limits = c(0.45, 44), expand = c(0, 0)) +
  labs(x = "Cutoff c (WHO IU/mL, log)", y = expression(italic(P)*"("*italic(C) >= italic(c)*") (%, log)")) +
  nc_theme() +
  nc_bot_leg(key_w = 2.2, txt_sz = 4.4, title_sz = 4.6, sp_x = 0.45) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 1e: European 18-Country Ttx-IgG Co-Elevation Gradient ---
eu_ttx  <- nc_read("nc", "fig_ext_eu18_ttx_pt_coelevation.csv")
eu_ref  <- eu_ttx |> filter(!is_gradient_bin)
eu_bins <- eu_ttx |>
  filter(is_gradient_bin) |>
  arrange(tier_order) |>
  mutate(x_idx = row_number(), short_lbl = c("Q1", "Q2", "Q3", "75\u201390", "90\u201395", "Top 5%"))

eu_lines_1e <- bind_rows(
  eu_bins |> transmute(x_idx, pct = pt_ge50_pct,  tier = "\u226550"),
  eu_bins |> transmute(x_idx, pct = pt_ge100_pct, tier = "\u2265100")
) |> mutate(tier = factor(tier, levels = c("\u226550", "\u2265100")))

p1e <- ggplot() +
  annotate("rect", xmin = 5.5, xmax = 6.45, ymin = 0, ymax = 23.0, fill = nc_pal[["tint_red"]], alpha = 0.72) +
  geom_hline(yintercept = eu_ref$pt_ge100_pct[1], linetype = "solid", colour = "#C4CFD7", linewidth = 0.38) +
  geom_ribbon(data = eu_bins, aes(x = x_idx, ymin = pt_ge100_ci95_lo, ymax = pt_ge100_ci95_hi),
              fill = nc_pal[["orange"]], alpha = 0.14) +
  geom_line(data = eu_lines_1e, aes(x = x_idx, y = pct, colour = tier), linewidth = 0.84, linetype = "solid") +
  geom_errorbar(data = eu_bins, aes(x = x_idx, ymin = pt_ge100_ci95_lo, ymax = pt_ge100_ci95_hi),
                width = 0.14, colour = nc_pal[["orange"]], linewidth = 0.42) +
  geom_point(data = eu_lines_1e, aes(x = x_idx, y = pct, colour = tier, shape = tier),
             fill = "white", size = 1.70, stroke = 0.56) +
  scale_colour_manual(name = "PT cutoff (IU/mL):", values = c("\u226550" = nc_pal[["teal"]], "\u2265100" = nc_pal[["orange"]])) +
  scale_shape_manual(name = "PT cutoff (IU/mL):", values = c("\u226550" = 21, "\u2265100" = 16)) +
  scale_x_continuous(breaks = 1:6, labels = eu_bins$short_lbl, limits = c(0.7, 6.45), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 23.0), breaks = seq(0, 20, 5), expand = c(0, 0)) +
  labs(x = "Ttx-IgG percentile", y = "Anti-PT IgG (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.6, txt_sz = 4.7, title_sz = 4.8, sp_x = 0.6) +
  theme(axis.text.x = element_text(size = 5.1)) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"),
         shape  = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 1f: Clean Lifespan Undetectable Anti-PT IgG (<5 IU/mL) ---
curves_m1 <- nc_read("fus", "ch4_m1_lifespan_predicted_curves.csv")
strata_m1 <- nc_read("fus", "ch4_m1_chinese_lifespan_strata.csv")
s3_coh <- nc_read("s3", "pertussis_selected_single_age_cohorts.csv") |>
  filter(country == "CHN", observation_year == 2023) |>
  arrange(age) |>
  transmute(curve_type = "Cohort waning", age_years = as.numeric(age), pct_val = gap_waning_strict * 100)

c_base <- curves_m1 |>
  filter(epi_phase == "Baseline_PreResurg") |>
  transmute(curve_type = "Pre-2023", age_years, pct_val = lt5_pred_pct, ci_lo = lt5_ci_lo_pct, ci_hi = lt5_ci_hi_pct)
c_resurg <- curves_m1 |>
  filter(epi_phase == "Resurgence_2023_2025") |>
  transmute(curve_type = "2023\u201325 surge", age_years, pct_val = lt5_pred_pct)

lvls_1f  <- c("Pre-2023", "2023\u201325 surge", "Cohort waning")
lines_1f <- bind_rows(c_base |> select(curve_type, age_years, pct_val), c_resurg, s3_coh) |>
  mutate(curve_type = factor(curve_type, levels = lvls_1f))

pts_1f <- bind_rows(
  strata_m1 |> filter(age_mid <= 60, has_direct_obs_lt5) |>
    transmute(age_mid, y_val = obs_lt5_pct, eff_n,
              pt_grp = ifelse(epi_phase == "Resurgence_2023_2025", "Surge", "Baseline")),
  strata_m1 |> filter(age_mid <= 60, !has_direct_obs_lt5) |>
    transmute(age_mid, y_val = pred_lt5_pct, eff_n, pt_grp = "Latent")
) |> mutate(pt_grp = factor(pt_grp, levels = c("Baseline", "Surge", "Latent")))

p1f <- ggplot() +
  geom_ribbon(data = c_base, aes(x = age_years, ymin = ci_lo, ymax = ci_hi), fill = nc_pal[["blue"]], alpha = 0.14) +
  geom_point(
    data = pts_1f,
    aes(x = age_mid, y = y_val, shape = pt_grp, fill = pt_grp, size = pmin(eff_n, 1500)),
    colour = nc_pal[["ink"]], alpha = 0.72, stroke = 0.36, show.legend = FALSE
  ) +
  geom_line(data = lines_1f, aes(x = age_years, y = pct_val, colour = curve_type, linewidth = curve_type), linetype = "solid") +
  scale_colour_manual(name = "Trajectory:", values = setNames(c(nc_pal[["blue"]], nc_pal[["orange"]], nc_pal[["purple"]]), lvls_1f)) +
  scale_linewidth_manual(values = setNames(c(0.88, 0.86, 0.72), lvls_1f), guide = "none") +
  scale_shape_manual(values = c("Baseline" = 21, "Surge" = 24, "Latent" = 21)) +
  scale_fill_manual(values = c("Baseline" = nc_pal[["blue"]], "Surge" = nc_pal[["orange"]], "Latent" = "white")) +
  scale_size_continuous(range = c(0.85, 2.25), guide = "none") +
  scale_x_sqrt(
    breaks = c(0.15, 1, 2, 4, 6, 10, 16, 25, 40, 58),
    labels = c("0\u20132m", "1", "2", "4", "6", "10", "16", "25", "40", "60"),
    limits = c(0.08, 61.5), expand = expansion(mult = c(0.01, 0.015))
  ) +
  scale_y_continuous(limits = c(0, 104), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Age (years, sqrt scale)", y = "Undetectable <5 IU/mL (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.8, txt_sz = 4.7, title_sz = 4.8, sp_x = 0.6) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Assemble Asymmetric 12-Column Wide Mosaic & Export -----------------------
fig1_full <- nc_mosaic(
  panels = list(a = p1a, b = p1b, c = p1c, d = p1d, e = p1e, f = p1f),
  design = c(
    area(1, 1, 1, 4), area(1, 5, 1, 8), area(1, 9, 1, 12),
    area(2, 1, 2, 4), area(2, 5, 2, 7), area(2, 8, 2, 12)
  ),
  free_types = c("panel", "label", "panel", "label", "label", "label"),
  heights    = c(1.04, 0.96)
)

nc_save_figure(fig1_full, "Fig1_Global_China_Sero_Architecture", width_mm = 236, height_mm = 132)
