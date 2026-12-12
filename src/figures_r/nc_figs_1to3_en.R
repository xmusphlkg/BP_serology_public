#!/usr/bin/env Rscript
# ==============================================================================
# Nature Communications Main Figures 1–3 (Publication-Grade Refactored Suite)
# Built on `src/figures_r/nc_figure_design_system.R`
# ==============================================================================

root <- normalizePath(getwd())
source(file.path(root, "src/figures_r/nc_figure_design_system.R"))

out_dir <- file.path(root, "figures/nc_plan_a")
nc_dir  <- file.path(root, "results/nc_upgrades")
fus_dir <- file.path(root, "results/fusion")
exp_dir <- file.path(root, "results/expansion")
tab_dir <- file.path(root, "data/tables")
s3_dir  <- file.path(root, "data/demography_contact")

qa_log <- list()

# ==============================================================================
# FIGURE 1: Global & Chinese Anti-PT IgG Heterogeneity and Lifespan Waning Window
# Crisp 2x2 layout (180 x 156 mm):
#   a: 60 Chinese serosurveys (644 strata) by cutoff, antigen, and era
#   b: Three-level Shapley variance decomposition (pure lollipop graphic)
#   c: 20-country same-sera multi-cutoff RCDC elasticity & Serion recalibration
#   d: Lifespan undetectable anti-PT IgG (<5 IU/mL) waning & 2023–2025 back-fill
# ==============================================================================

# --- Panel 1a: 60 Deduplicated Chinese Serosurveys (644 strata) ---
s65_pts <- read_csv(file.path(exp_dir, "ch4_ext2_china65_plotdata.csv"), show_col_types = FALSE) |>
  filter(!is.na(cutoff_num), !is.na(pos_pct)) |>
  mutate(
    era_en = recode(
      period,
      "2005—2014年" = "2005\u20132014",
      "2015—2019年" = "2015\u20132019",
      "2020—2022年" = "2020\u20132022",
      "2023—2025年" = "2023\u20132025"
    ),
    era_en = factor(era_en, levels = c("2005\u20132014", "2015\u20132019", "2020\u20132022", "2023\u20132025"))
  )
set.seed(20261201)
s65_pts <- s65_pts |> mutate(cutoff_jit = cutoff_num * exp(runif(n(), -0.036, 0.036)))

coefs_4c <- read_csv(file.path(exp_dir, "ch4_ext2_china65_meta_coefs.csv"), show_col_types = FALSE)
b0_c  <- coefs_4c$probit_beta[1]
b_lnc <- coefs_4c$probit_beta[2]
b_mix <- coefs_4c$probit_beta[grepl("混合抗原", coefs_4c$parameter)]

s65_curves <- read_csv(file.path(exp_dir, "ch4_ext2_china65_pred_curves.csv"), show_col_types = FALSE) |>
  filter(age_band %in% c("1～2岁", "5～9岁")) |>
  transmute(
    cutoff_iu_ml = cutoff_iu_ml,
    pred_pos_pct = pred_pos_pct,
    curve_en = ifelse(age_band == "1～2岁", "Anti-PT IgG (1\u20132 y)", "Anti-PT IgG (5\u20139 y)")
  )
c_grid <- sort(unique(s65_curves$cutoff_iu_ml))
f1a_curves <- bind_rows(
  tibble(cutoff_iu_ml = c_grid, pred_pos_pct = pnorm(b0_c + b_lnc * log(c_grid) + b_mix) * 100,
         curve_en = "Mixed antigen (\u226520 y)"),
  s65_curves
) |>
  mutate(curve_en = factor(curve_en, levels = c("Mixed antigen (\u226520 y)", "Anti-PT IgG (1\u20132 y)", "Anti-PT IgG (5\u20139 y)")))

p1a <- ggplot() +
  geom_point(
    data = s65_pts,
    aes(x = cutoff_jit, y = pos_pct, colour = era_en, size = pmin(n_num, 1500)),
    alpha = 0.42, shape = 16
  ) +
  geom_line(
    data = f1a_curves,
    aes(x = cutoff_iu_ml, y = pred_pos_pct, linetype = curve_en),
    colour = nc_pal[["ink"]], linewidth = 0.80
  ) +
  scale_colour_manual(
    name = NULL,
    values = c("#8E9CA6", nc_pal[["blue"]], nc_pal[["teal"]], nc_pal[["orange"]])
  ) +
  scale_linetype_manual(
    name = NULL,
    values = c("dotdash", "solid", "dashed")
  ) +
  scale_size_continuous(range = c(0.8, 3.0), guide = "none") +
  scale_x_log10(
    limits = c(14.5, 114),
    breaks = c(16, 20, 30, 40, 50, 80, 100),
    labels = c("16", "20", "30", "40", "50", "80", "100"),
    expand = expansion(mult = c(0.01, 0.01))
  ) +
  scale_y_continuous(limits = c(0, 100), breaks = seq(0, 100, 20), expand = c(0, 0)) +
  labs(
    x = "Diagnostic cutoff (IU/mL or U/mL, log scale)",
    y = "Reported seropositivity (%)"
  ) +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.box = "vertical",
    legend.margin = margin(t = 0.5, b = 0),
    legend.spacing.y = grid::unit(0.2, "mm"),
    legend.key.width = grid::unit(5.5, "mm"),
    legend.text = element_text(size = 6.2)
  ) +
  guides(
    colour = guide_legend(order = 1, nrow = 1, override.aes = list(size = 2.0, alpha = 0.85)),
    linetype = guide_legend(order = 2, nrow = 1)
  )

# --- Panel 1b: Pure Grouped Lollipop Shapley Variance Decomposition ---
decomp_raw <- read_csv(file.path(exp_dir, "ch4_ext2_china65_variance_decomp_cn.csv"), show_col_types = FALSE) |>
  filter(factor_key != "FULL_MODEL") |>
  mutate(
    ord = match(factor_key, c("age", "period", "target", "cutoff")),
    factor_en = recode(
      factor_key,
      cutoff = "Positivity cutoff",
      target = "Antigen & kit",
      period = "Sampling era",
      age    = "Age structure"
    ),
    r2m_share = `占联合可解释边际方差份额(%)`,
    share_lbl = sprintf("%.1f%%", r2m_share)
  ) |>
  arrange(ord) |>
  mutate(y = row_number())

decomp_pts <- decomp_raw |>
  transmute(
    y,
    factor_en,
    `Marginal` = `多因素Shapley边际R2_m贡献(%)`,
    `Between-study` = `多因素Shapley研究间贡献(%)`,
    `Within-study` = `多因素Shapley研究内贡献(%)`
  ) |>
  pivot_longer(cols = c(`Marginal`, `Between-study`, `Within-study`), names_to = "metric", values_to = "pct") |>
  mutate(
    metric = factor(metric, levels = c("Marginal", "Between-study", "Within-study")),
    y_off = case_when(metric == "Marginal" ~ 0.22, metric == "Between-study" ~ 0.0, TRUE ~ -0.22),
    y_pos = y + y_off
  )

p1b <- ggplot() +
  annotate("rect", xmin = -2.2, xmax = 48.0, ymin = 2.52, ymax = 4.48,
           fill = nc_pal[["tint_blue"]], alpha = 0.65) +
  geom_vline(xintercept = 0, colour = nc_pal[["ink"]], linewidth = 0.35, linetype = "dashed") +
  geom_segment(
    data = decomp_pts,
    aes(x = 0, xend = pct, y = y_pos, yend = y_pos, colour = metric),
    linewidth = 0.90
  ) +
  geom_point(
    data = decomp_pts,
    aes(x = pct, y = y_pos, colour = metric, shape = metric),
    size = 2.15
  ) +
  geom_text(
    data = decomp_raw,
    aes(x = 42.5, y = y, label = share_lbl),
    hjust = 0.5, family = nc_font, fontface = ifelse(decomp_raw$y >= 3, "bold", "plain"),
    colour = ifelse(decomp_raw$y >= 3, nc_pal[["navy"]], nc_pal[["slate"]]),
    size = 6.2 / ggplot2::.pt
  ) +
  annotate("text", x = 42.5, y = 4.65, label = "bold('Share of '*italic(R)[m]^2)", parse = TRUE,
           hjust = 0.5, family = nc_font, colour = nc_pal[["ink"]], size = 5.9 / ggplot2::.pt) +
  annotate("text", x = 18.5, y = 2.68, label = "Assay + cutoff: 74.7% of variance",
           hjust = 0.5, family = nc_font, fontface = "bold", colour = nc_pal[["navy"]],
           size = 5.6 / ggplot2::.pt) +
  scale_colour_manual(
    name = NULL,
    values = c("Marginal" = nc_pal[["blue"]], "Between-study" = nc_pal[["orange"]], "Within-study" = nc_pal[["teal"]]),
    labels = expression("Marginal ("*italic(R)[m]^2*")", "Between-study ("*tau^2*")", "Within-study ("*sigma^2*")")
  ) +
  scale_shape_manual(
    name = NULL,
    values = c("Marginal" = 16, "Between-study" = 15, "Within-study" = 17),
    labels = expression("Marginal ("*italic(R)[m]^2*")", "Between-study ("*tau^2*")", "Within-study ("*sigma^2*")")
  ) +
  scale_x_continuous(limits = c(-2.2, 49.5), breaks = seq(0, 35, 5), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.45, 4.86), breaks = 1:4, labels = decomp_raw$factor_en, expand = c(0, 0)) +
  labs(x = "Shapley variance explained (%)", y = NULL) +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 6.2)
  ) +
  guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

# --- Panel 1c: 20-Country 30-Cohort Same-Sera RCDC Elasticity ---
elast_m1 <- read_csv(file.path(fus_dir, "ch4_m1_threshold_elasticity_curves.csv"), show_col_types = FALSE) |>
  filter(cutoff_iu_ml >= 20.0)
cohorts_30 <- read_csv(file.path(fus_dir, "ch4_m1_multicutoff_30cohorts.csv"), show_col_types = FALSE)

el_map <- c(
  "EU18_Pooled_40_59y"        = "Europe (18 countries)",
  "China_11Cohort_Adult"      = "China (11 cohorts)",
  "Shaanxi_Serion_Calibrated" = "Shaanxi (WHO calibrated)",
  "Shaanxi_Nominal"           = "Shaanxi (nominal kit)"
)
elast_m1 <- elast_m1 |>
  mutate(lbl = factor(unname(el_map[curve_id]), levels = unname(el_map)))

pts_emp <- bind_rows(
  cohorts_30 |> filter(grepl("欧洲18国", region_group), !is.na(obs_ge50_pct)) |>
    transmute(cutoff_iu_ml = 50, pos_pct = obs_ge50_pct, grp = "Europe"),
  cohorts_30 |> filter(grepl("欧洲18国", region_group), !is.na(obs_ge100_pct)) |>
    transmute(cutoff_iu_ml = 100, pos_pct = obs_ge100_pct, grp = "Europe"),
  cohorts_30 |> filter(grepl("中国", region_group), !is.na(obs_ge40_pct)) |>
    transmute(cutoff_iu_ml = 40, pos_pct = obs_ge40_pct, grp = "China"),
  cohorts_30 |> filter(grepl("中国", region_group), is.na(obs_ge40_pct), !is.na(obs_ge_low_pct)) |>
    transmute(cutoff_iu_ml = 30, pos_pct = obs_ge_low_pct, grp = "China"),
  cohorts_30 |> filter(grepl("中国", region_group), !is.na(obs_ge80_pct)) |>
    transmute(cutoff_iu_ml = 80, pos_pct = obs_ge80_pct, grp = "China"),
  cohorts_30 |> filter(grepl("中国", region_group), !is.na(obs_ge100_pct)) |>
    transmute(cutoff_iu_ml = 100, pos_pct = obs_ge100_pct, grp = "China")
)
set.seed(20261202)
pts_emp <- pts_emp |> mutate(x_jit = cutoff_iu_ml + runif(n(), -1.1, 1.1))

col_el <- setNames(c(nc_pal[["blue"]], nc_pal[["green"]], nc_pal[["orange"]], nc_pal[["purple"]]), unname(el_map))
lty_el <- setNames(c("solid", "solid", "dashed", "dotted"), unname(el_map))

p1c <- ggplot() +
  geom_vline(xintercept = c(40, 50, 80, 100), linetype = "dotted", colour = nc_pal[["grid_soft"]], linewidth = 0.35) +
  geom_ribbon(
    data = elast_m1 |> filter(curve_id %in% c("EU18_Pooled_40_59y", "China_11Cohort_Adult")),
    aes(x = cutoff_iu_ml, ymin = pos_ci_lo_pct, ymax = pos_ci_hi_pct, fill = lbl),
    alpha = 0.14, show.legend = FALSE
  ) +
  geom_point(
    data = pts_emp,
    aes(x = x_jit, y = pos_pct, shape = grp),
    size = 1.55, colour = "#53626E", fill = "white", alpha = 0.68, stroke = 0.50, show.legend = FALSE
  ) +
  geom_line(
    data = elast_m1,
    aes(x = cutoff_iu_ml, y = pos_pred_pct, colour = lbl, linetype = lbl),
    linewidth = 0.85
  ) +
  annotate("segment", x = 100, xend = 100, y = 1.23, yend = 3.93,
           colour = nc_pal[["orange"]], linewidth = 0.65,
           arrow = arrow(length = grid::unit(1.5, "mm"), type = "closed")) +
  annotate("text", x = 102.5, y = 2.60, hjust = 0, label = "2.9\u00d7",
           size = 6.2 / ggplot2::.pt, colour = nc_pal[["orange"]], fontface = "bold") +
  scale_colour_manual(name = NULL, values = col_el) +
  scale_fill_manual(values = col_el) +
  scale_linetype_manual(name = NULL, values = lty_el) +
  scale_shape_manual(values = c("Europe" = 16, "China" = 21)) +
  scale_x_continuous(breaks = c(20, 40, 60, 80, 100, 120), limits = c(18, 126), expand = expansion(mult = c(0.01, 0.02))) +
  scale_y_continuous(limits = c(0, 41), breaks = seq(0, 40, 10), expand = c(0, 0)) +
  labs(
    x = "Anti-PT IgG cutoff (WHO IU/mL)",
    y = expression(paste("Exceedance ", italic(P), "(", italic(C) >= italic(c), ") (%)"))
  ) +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.key.width = grid::unit(5.5, "mm"),
    legend.text = element_text(size = 6.2)
  ) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE), linetype = guide_legend(nrow = 2, byrow = TRUE))

# --- Panel 1d: Lifespan Undetectable Anti-PT IgG (<5 IU/mL) ---
curves_m1 <- read_csv(file.path(fus_dir, "ch4_m1_lifespan_predicted_curves.csv"), show_col_types = FALSE)
strata_m1 <- read_csv(file.path(fus_dir, "ch4_m1_chinese_lifespan_strata.csv"), show_col_types = FALSE)
s3_coh <- read_csv(file.path(s3_dir, "pertussis_selected_single_age_cohorts.csv"), show_col_types = FALSE) |>
  filter(country == "CHN", observation_year == 2023) |>
  arrange(age) |>
  transmute(curve_type = "Cohort waning ref.", age_years = as.numeric(age), pct_val = gap_waning_strict * 100)

c_base <- curves_m1 |>
  filter(epi_phase == "Baseline_PreResurg") |>
  transmute(curve_type = "Pre-2023 baseline", age_years, pct_val = lt5_pred_pct, ci_lo = lt5_ci_lo_pct, ci_hi = lt5_ci_hi_pct)
c_resurg <- curves_m1 |>
  filter(epi_phase == "Resurgence_2023_2025") |>
  transmute(curve_type = "2023\u20132025 surge", age_years, pct_val = lt5_pred_pct)

lvls_1d <- c("Pre-2023 baseline", "2023\u20132025 surge", "Cohort waning ref.")
lines_1d <- bind_rows(c_base |> select(curve_type, age_years, pct_val), c_resurg, s3_coh) |>
  mutate(curve_type = factor(curve_type, levels = lvls_1d))

pts_1d <- bind_rows(
  strata_m1 |> filter(age_mid <= 60, has_direct_obs_lt5) |>
    transmute(age_mid, y_val = obs_lt5_pct, eff_n,
              pt_grp = ifelse(epi_phase == "Resurgence_2023_2025", "Surge (direct)", "Baseline (direct)")),
  strata_m1 |> filter(age_mid <= 60, !has_direct_obs_lt5) |>
    transmute(age_mid, y_val = pred_lt5_pct, eff_n, pt_grp = "Reconstructed")
) |>
  mutate(pt_grp = factor(pt_grp, levels = c("Baseline (direct)", "Surge (direct)", "Reconstructed")))

p1d <- ggplot() +
  annotate("rect", xmin = 0.08, xmax = 0.30, ymin = 0, ymax = 115, fill = nc_pal[["tint_red"]], alpha = 0.72) +
  annotate("rect", xmin = 0.55, xmax = 2.50, ymin = 0, ymax = 115, fill = nc_pal[["tint_grn"]], alpha = 0.72) +
  annotate("rect", xmin = 5.00, xmax = 16.0, ymin = 0, ymax = 115, fill = nc_pal[["tint_warm"]], alpha = 0.78) +
  annotate("text", x = 1.38, y = 108.0, label = "Primary\n+ 18 m", size = 5.4 / ggplot2::.pt,
           lineheight = 0.86, colour = nc_pal[["green"]], fontface = "bold") +
  annotate("text", x = 6.0, y = 108.5, hjust = 0, label = "bold(paste('School-age waning (', hat(tau)[ab] == 3.45, ' yr)'))",
           parse = TRUE, size = 5.5 / ggplot2::.pt, colour = "#8A5412") +
  geom_ribbon(data = c_base, aes(x = age_years, ymin = ci_lo, ymax = ci_hi), fill = nc_pal[["blue"]], alpha = 0.14) +
  geom_point(
    data = pts_1d,
    aes(x = age_mid, y = y_val, shape = pt_grp, fill = pt_grp, size = pmin(eff_n, 1500)),
    colour = nc_pal[["ink"]], alpha = 0.74, stroke = 0.45, show.legend = FALSE
  ) +
  geom_line(data = lines_1d, aes(x = age_years, y = pct_val, colour = curve_type, linetype = curve_type), linewidth = 0.88) +
  scale_colour_manual(name = NULL, values = setNames(c(nc_pal[["blue"]], nc_pal[["orange"]], nc_pal[["amber"]]), lvls_1d)) +
  scale_linetype_manual(name = NULL, values = setNames(c("solid", "dotdash", "dashed"), lvls_1d)) +
  scale_shape_manual(values = c("Baseline (direct)" = 21, "Surge (direct)" = 24, "Reconstructed" = 21)) +
  scale_fill_manual(values = c("Baseline (direct)" = nc_pal[["blue"]], "Surge (direct)" = nc_pal[["orange"]], "Reconstructed" = "white")) +
  scale_size_continuous(range = c(1.0, 2.7), guide = "none") +
  scale_x_sqrt(
    breaks = c(0.15, 1, 2, 4, 6, 10, 16, 25, 40, 58),
    labels = c("0\u20132m", "1", "2", "4", "6", "10", "16", "25", "40", "60"),
    limits = c(0.08, 61.5), expand = expansion(mult = c(0.01, 0.015))
  ) +
  scale_y_continuous(limits = c(0, 115), breaks = seq(0, 100, 20), expand = c(0, 0)) +
  labs(x = "Age (years, square-root scale)", y = "Undetectable anti-PT IgG <5 IU/mL (%)") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.key.width = grid::unit(5.8, "mm"),
    legend.text = element_text(size = 6.2)
  ) +
  guides(colour = guide_legend(nrow = 1), linetype = guide_legend(nrow = 1))

fig1_full <- (nc_tag_panel(p1a, "a") | nc_tag_panel(p1b, "b")) /
             (nc_tag_panel(p1c, "c") | nc_tag_panel(p1d, "d")) +
  plot_layout(heights = c(1.0, 1.0))

qa_log[[1]] <- nc_save_figure(fig1_full, "Fig1_Global_China_Sero_Architecture", out_dir, width_mm = 180, height_mm = 156)


# ==============================================================================
# FIGURE 2: Non-Equilibrium Cohort Filtering, Dynamic PPV & Simulation Recovery
# Crisp 2x2 layout (180 x 158 mm) — detailed ODE schematic moved to Supp Fig S1
#   a: True incidence pulses vs lagged Lagrangian/Eulerian seroprevalence
#   b: Four-channel Aumann-Shapley Dynamic PPV decomposition across phases
#   c: Multi-epoch recovery forest plot across six blinded estimators (incl. structural misspec.)
#   d: Wave-amplitude phase plane (2024/2019 surge vs 2025/2024 collapse)
# ==============================================================================

# --- Panel 2a: Bidirectional Low-Pass Cohort Hysteresis ---
u01_wk <- read_csv(file.path(nc_dir, "u01_ground_truth_dynamic_ppv_weekly_2015_2025.csv"), show_col_types = FALSE) |>
  filter(age_key == "all_ages")
scale_f2a <- max(u01_wk$true_inf_ann_rate_100k) / max(u01_wk$p100_eulerian_pct)

lvls_2a <- c("Lagrangian seroprevalence", "Eulerian seroprevalence", "True infection rate (right)")
lines_2a <- bind_rows(
  u01_wk |> transmute(cal_yr, y = p100_lagrangian_pct, s = lvls_2a[1]),
  u01_wk |> transmute(cal_yr, y = p100_eulerian_pct, s = lvls_2a[2]),
  u01_wk |> transmute(cal_yr, y = true_inf_ann_rate_100k / scale_f2a, s = lvls_2a[3])
) |> mutate(s = factor(s, levels = lvls_2a))

p2a <- ggplot() +
  annotate("rect", xmin = 2020.08, xmax = 2023.0, ymin = 0, ymax = 5.8, fill = nc_pal[["tint_blue"]], alpha = 0.78) +
  annotate("rect", xmin = 2025.00, xmax = 2026.0, ymin = 0, ymax = 5.8, fill = nc_pal[["tint_red"]], alpha = 0.78) +
  geom_area(data = u01_wk, aes(x = cal_yr, y = true_inf_ann_rate_100k / scale_f2a), fill = "#D4DCE2", alpha = 0.58) +
  geom_line(data = lines_2a, aes(x = cal_yr, y = y, colour = s, linetype = s, linewidth = s)) +
  annotate("text", x = 2021.54, y = 5.32, label = "Suppression\noverhang",
           size = 6.0 / ggplot2::.pt, colour = nc_pal[["navy"]], fontface = "bold", lineheight = 0.90) +
  annotate("text", x = 2025.88, y = 5.32, hjust = 1, label = "Post-peak\nhangover",
           size = 6.0 / ggplot2::.pt, colour = nc_pal[["orange"]], fontface = "bold", lineheight = 0.90) +
  scale_colour_manual(name = NULL, values = setNames(c(nc_pal[["orange"]], nc_pal[["purple"]], nc_pal[["slate"]]), lvls_2a)) +
  scale_linetype_manual(name = NULL, values = setNames(c("solid", "dashed", "solid"), lvls_2a)) +
  scale_linewidth_manual(values = setNames(c(0.90, 0.76, 0.62), lvls_2a), guide = "none") +
  scale_x_continuous(breaks = seq(2015, 2025, 2), expand = c(0.01, 0)) +
  scale_y_continuous(
    limits = c(0, 5.8), breaks = 0:5, expand = c(0, 0),
    name = "Seroprevalence \u2265100 IU/mL (%)",
    sec.axis = sec_axis(~ . * scale_f2a / 1000, name = expression("True infection rate (/1,000 yr"^{-1}*")"))
  ) +
  labs(x = "Calendar year") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.key.width = grid::unit(5.5, "mm"),
    legend.text = element_text(size = 6.1)
  ) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE), linetype = guide_legend(nrow = 2, byrow = TRUE))

# --- Panel 2b: Four-Channel Aumann-Shapley Dynamic PPV Attribution ---
u01_ph <- read_csv(file.path(nc_dir, "u01_dynamic_ppv_phase_age_table.csv"), show_col_types = FALSE)
ch_lvls <- c("Recent <1 y (PPV)", "Residual 1\u201310 y", "Immune boost (W\u2192R)", "Assay background")

ph_long <- u01_ph |>
  filter(age_key %in% c("child_5_9y", "young_adult_18_39y")) |>
  mutate(
    age_lbl = factor(ifelse(age_key == "child_5_9y", "School-age (5\u20139 y)", "Young adults (18\u201339 y)"),
                     levels = c("School-age (5\u20139 y)", "Young adults (18\u201339 y)")),
    ph_lbl = factor(
      recode(phase, "2019_endemic" = "'19", "2020_strict_phsm" = "'20",
             "2021_2022_suppression" = "'21\u201322", "2024_resurgence_peak" = "'24", "2025_postpeak_collapse" = "'25"),
      levels = c("'19", "'20", "'21\u201322", "'24", "'25")
    )
  ) |>
  select(age_lbl, ph_lbl, domenech_steady_ppv_pct,
         "Recent <1 y (PPV)" = ppv_recent_inf_lt1y_pct,
         "Residual 1\u201310 y" = share_residual_inf_1_10y_pct,
         "Immune boost (W\u2192R)" = share_immune_boost_pct,
         "Assay background" = share_assay_bg_pct) |>
  pivot_longer(cols = all_of(ch_lvls), names_to = "channel", values_to = "pct") |>
  mutate(channel = factor(channel, levels = ch_lvls)) |>
  arrange(age_lbl, ph_lbl, channel) |>
  group_by(age_lbl, ph_lbl) |>
  mutate(
    cum_top = cumsum(pct),
    y_mid = cum_top - pct / 2,
    txt = ifelse(pct >= 15.0, sprintf("%.0f%%", pct), "")
  ) |>
  ungroup()

steady_2b <- ph_long |> distinct(age_lbl, domenech_steady_ppv_pct)

p2b <- ggplot(ph_long, aes(x = ph_lbl, y = pct, fill = factor(channel, levels = rev(ch_lvls)))) +
  geom_col(width = 0.66, colour = "white", linewidth = 0.22) +
  geom_text(aes(y = y_mid, label = txt), colour = "white", fontface = "bold", family = nc_font, size = 5.2 / ggplot2::.pt) +
  geom_hline(data = steady_2b, aes(yintercept = domenech_steady_ppv_pct), linetype = "dashed", colour = "#141D24", linewidth = 0.50) +
  facet_wrap(~ age_lbl) +
  scale_fill_manual(
    name = NULL,
    values = setNames(c(nc_pal[["orange"]], nc_pal[["amber"]], nc_pal[["blue"]], "#BAC4CC"), ch_lvls),
    breaks = ch_lvls
  ) +
  scale_y_continuous(limits = c(0, 101), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Epidemic epoch", y = "Share of \u2265100 IU/mL positives (%)") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 6.0),
    axis.text.x = element_text(size = 6.2)
  ) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE))

# --- Panel 2c: Pure Multi-Epoch Recovery Forest Plot (6 Blinded Estimators incl. E6) ---
u01_sum <- fromJSON(file.path(nc_dir, "u01_summary.json"))
u01_bm  <- read_csv(file.path(nc_dir, "u01_estimator_benchmark_by_epoch_age.csv"), show_col_types = FALSE) |>
  filter(stratum == "all_ages")
u01_sm  <- read_csv(file.path(nc_dir, "u01_structural_misspecification_benchmark.csv"), show_col_types = FALSE) |>
  filter(estimator == "E6_lagrangian_structural_misspec", stratum == "all_ages")

est_spec_2c <- tibble(
  estimator_id = c(
    "E1_static_serocatalytic",
    "E2_steady_state_ppv_domenech2025",
    "E3_eulerian_fixed_age_deconv",
    "E4_lagrangian_sveiars_sirws",
    "E5_lagrangian_blind_epistemic",
    "E6_lagrangian_structural_misspec"
  ),
  short_nm = c(
    "Static catalytic",
    "Steady-state PPV",
    "Eulerian deconv.",
    "Lagrangian (well-spec.)",
    "Lagrangian (blind prior)",
    "Lagrangian (struct. misspec.)"
  ),
  col = c(nc_pal[["orange"]], nc_pal[["amber"]], nc_pal[["purple"]], nc_pal[["teal"]], nc_pal[["blue"]], nc_pal[["green"]]),
  shp = c(17, 15, 18, 16, 21, 24)
)

u01_bm_all <- bind_rows(u01_bm, u01_sm)

t2_df <- bind_rows(lapply(seq_len(nrow(est_spec_2c)), function(i) {
  ek <- est_spec_2c$estimator_id[i]
  sub_e <- u01_bm_all |> filter(estimator == ek)
  if (ek == "E6_lagrangian_structural_misspec") {
    rrmse_val <- u01_sum$structural_misspecification_benchmark$all_age_incidence_estimator_benchmark[[ek]]$overall_mean_rel_rmse_pct
    wr_e      <- u01_sum$structural_misspecification_benchmark$wave_ratio_recovery[[ek]]
  } else {
    rrmse_val <- u01_sum$all_age_incidence_estimator_benchmark[[ek]]$overall_mean_rel_rmse_pct
    wr_e      <- u01_sum$wave_ratio_recovery[[ek]]
  }
  out <- tibble(
    estimator_id = ek,
    short_nm = est_spec_2c$short_nm[i],
    col = est_spec_2c$col[i],
    shp = est_spec_2c$shp[i],
    overall_mean_rrmse_pct = rrmse_val,
    x_surge = wr_e$est_ratio_2024_vs_2019,
    y_drop  = wr_e$est_ratio_2025_vs_2024
  )
  for (yr in c(2019, 2021, 2024, 2025)) {
    ry <- sub_e |> filter(year == yr)
    tr <- ry$true_inf_rate_100k[1]
    out[[paste0("fold_", yr, "_mean")]] <- ry$est_mean_100k[1] / tr
    out[[paste0("fold_", yr, "_q025")]] <- ry$est_q025_100k[1] / tr
    out[[paste0("fold_", yr, "_q975")]] <- ry$est_q975_100k[1] / tr
  }
  out
})) |>
  mutate(
    rrmse_lbl = ifelse(overall_mean_rrmse_pct < 100,
                       sprintf("rRMSE %.1f%%", overall_mean_rrmse_pct),
                       sprintf("rRMSE %.0f%%", overall_mean_rrmse_pct)),
    y = rev(seq_len(n()))
  )

ep_meta <- tibble(
  yr  = c(2019, 2021, 2024, 2025),
  lbl = c("2019 endemic", "2021 trough", "2024 peak", "2025 collapse"),
  off = c(0.24, 0.08, -0.08, -0.24),
  col = c(nc_pal[["slate"]], nc_pal[["blue"]], nc_pal[["orange"]], nc_pal[["purple"]]),
  shp = c(16, 15, 17, 18)
)
forest_2c <- bind_rows(lapply(seq_len(nrow(ep_meta)), function(i) {
  yr <- ep_meta$yr[i]
  t2_df |> transmute(
    y_pos = y + ep_meta$off[i],
    mn = .data[[paste0("fold_", yr, "_mean")]],
    lo = .data[[paste0("fold_", yr, "_q025")]],
    hi = .data[[paste0("fold_", yr, "_q975")]],
    ep = factor(ep_meta$lbl[i], levels = ep_meta$lbl)
  )
}))

p2c <- ggplot() +
  annotate("rect", xmin = 0.25, xmax = 80, ymin = 0.55, ymax = 3.48, fill = nc_pal[["tint_grn"]], alpha = 0.62) +
  geom_vline(xintercept = 1.0, linetype = "dashed", colour = nc_pal[["ink"]], linewidth = 0.42) +
  geom_segment(
    data = forest_2c,
    aes(x = lo, xend = hi, y = y_pos, yend = y_pos, colour = ep),
    linewidth = 0.58
  ) +
  geom_point(
    data = forest_2c,
    aes(x = mn, y = y_pos, colour = ep, shape = ep),
    size = 1.68
  ) +
  geom_text(
    data = t2_df,
    aes(x = 16.5, y = y, label = rrmse_lbl),
    hjust = 0, family = nc_font, fontface = ifelse(t2_df$y <= 3, "bold", "plain"),
    colour = ifelse(t2_df$y <= 3, nc_pal[["teal"]], nc_pal[["slate"]]),
    size = 5.4 / ggplot2::.pt
  ) +
  scale_colour_manual(name = NULL, values = setNames(ep_meta$col, ep_meta$lbl)) +
  scale_shape_manual(name = NULL, values = setNames(ep_meta$shp, ep_meta$lbl)) +
  scale_x_log10(
    limits = c(0.25, 88),
    breaks = c(0.3, 0.5, 1, 2, 4, 8, 12),
    labels = c("0.3\u00d7", "0.5\u00d7", "1\u00d7", "2\u00d7", "4\u00d7", "8\u00d7", "12\u00d7"),
    expand = c(0, 0)
  ) +
  scale_y_continuous(limits = c(0.5, 6.5), breaks = t2_df$y, labels = t2_df$short_nm, expand = c(0, 0)) +
  labs(x = "Estimated / true annual incidence (log scale)", y = NULL) +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 6.0),
    axis.text.y = element_text(size = 6.1)
  ) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE), shape = guide_legend(nrow = 2, byrow = TRUE))

# --- Panel 2d: Non-Equilibrium Wave-Amplitude Recovery Phase Plane ---
true_x_surge  <- u01_sum$wave_ratio_recovery$E4_lagrangian_sveiars_sirws$true_ratio_2024_vs_2019
true_y_drop   <- u01_sum$wave_ratio_recovery$E4_lagrangian_sveiars_sirws$true_ratio_2025_vs_2024
true_drop_pct <- round((1 - true_y_drop) * 100)

wave_df <- t2_df |>
  transmute(
    est = factor(short_nm, levels = short_nm),
    x_surge,
    y_drop,
    col,
    shp
  )

p2d <- ggplot() +
  annotate("rect", xmin = 2.40, xmax = 3.12, ymin = 0.055, ymax = 0.115,
           fill = nc_pal[["tint_grn"]], alpha = 0.72) +
  geom_vline(xintercept = true_x_surge, linetype = "dashed", colour = nc_pal[["muted"]], linewidth = 0.38) +
  geom_hline(yintercept = true_y_drop, linetype = "dashed", colour = nc_pal[["muted"]], linewidth = 0.38) +
  geom_hline(yintercept = 1.0, linetype = "dotted", colour = nc_pal[["rule"]], linewidth = 0.38) +
  geom_point(aes(x = true_x_surge, y = true_y_drop), shape = 23, size = 3.6, fill = "#F4C542", colour = nc_pal[["ink"]], stroke = 0.75) +
  geom_point(
    data = wave_df,
    aes(x = x_surge, y = y_drop, colour = est, shape = est),
    size = 2.40, fill = "white", stroke = 0.78
  ) +
  annotate("text", x = 1.02, y = 1.62,
           label = sprintf("Static catalytic (%.2f\u00d7, %.2f\u00d7)\nmisses %d%% drop", wave_df$x_surge[1], wave_df$y_drop[1], true_drop_pct),
           hjust = 0, size = 5.5 / ggplot2::.pt, colour = nc_pal[["orange"]], fontface = "bold", lineheight = 0.90) +
  annotate("segment", x = 1.18, xend = wave_df$x_surge[2], y = 0.76, yend = wave_df$y_drop[2] * 0.91,
           colour = nc_pal[["amber"]], linewidth = 0.40,
           arrow = arrow(length = grid::unit(1.1, "mm"), type = "closed")) +
  annotate("text", x = 1.02, y = 0.60,
           label = sprintf("Steady-state PPV\n(%.2f\u00d7, %.2f\u00d7)", wave_df$x_surge[2], wave_df$y_drop[2]),
           hjust = 0, size = 5.5 / ggplot2::.pt, colour = nc_pal[["amber"]], fontface = "bold", lineheight = 0.90) +
  annotate("segment", x = 2.99, xend = wave_df$x_surge[6], y = 0.34, yend = wave_df$y_drop[6] * 1.18,
           colour = nc_pal[["green"]], linewidth = 0.42,
           arrow = arrow(length = grid::unit(1.2, "mm"), type = "closed")) +
  annotate("text", x = 2.96, y = 0.45,
           label = sprintf("Struct. misspec.\n(%.2f\u00d7, %.3f\u00d7)", wave_df$x_surge[6], wave_df$y_drop[6]),
           hjust = 0.5, size = 5.5 / ggplot2::.pt, colour = nc_pal[["green"]], fontface = "bold", lineheight = 0.90) +
  annotate("segment", x = 3.44, xend = wave_df$x_surge[3] + 0.02, y = 0.155, yend = wave_df$y_drop[3] * 1.12,
           colour = nc_pal[["purple"]], linewidth = 0.42,
           arrow = arrow(length = grid::unit(1.2, "mm"), type = "closed")) +
  annotate("text", x = 3.76, y = 0.20,
           label = sprintf("Eulerian\n(%.2f\u00d7, %.3f\u00d7)", wave_df$x_surge[3], wave_df$y_drop[3]),
           hjust = 1.0, size = 5.5 / ggplot2::.pt, colour = nc_pal[["purple"]], fontface = "bold", lineheight = 0.90) +
  annotate("segment", x = 2.08, xend = wave_df$x_surge[4] - 0.08, y = 0.170, yend = wave_df$y_drop[4] * 1.08,
           colour = nc_pal[["teal"]], linewidth = 0.45,
           arrow = arrow(length = grid::unit(1.3, "mm"), type = "closed")) +
  annotate("text", x = 1.76, y = 0.23,
           label = sprintf("Lagrangian & blind prior\n(%.2f\u00d7, %.3f\u00d7)", wave_df$x_surge[4], wave_df$y_drop[4]),
           hjust = 0.5, size = 5.5 / ggplot2::.pt, colour = nc_pal[["teal"]], fontface = "bold", lineheight = 0.90) +
  annotate("text", x = true_x_surge, y = 0.052, label = "True wave", hjust = 0.5,
           size = 5.4 / ggplot2::.pt, colour = "#8A5412", fontface = "bold") +
  annotate("text", x = 3.76, y = 1.18, label = "No collapse (1.0\u00d7)", hjust = 1,
           size = 5.5 / ggplot2::.pt, colour = nc_pal[["muted"]], fontface = "italic") +
  scale_colour_manual(name = NULL, values = setNames(wave_df$col, wave_df$est), guide = "none") +
  scale_shape_manual(name = NULL, values = setNames(wave_df$shp, wave_df$est), guide = "none") +
  scale_x_continuous(limits = c(0.95, 3.84), breaks = seq(1.0, 3.5, 0.5),
                     labels = function(x) sprintf("%.1f\u00d7", x)) +
  scale_y_log10(
    limits = c(0.042, 2.35),
    breaks = c(0.05, 0.1, 0.25, 0.5, 1.0),
    labels = c("0.05\u00d7", "0.10\u00d7", "0.25\u00d7", "0.50\u00d7", "1.0\u00d7")
  ) +
  labs(
    x = "Recovered 2024 / 2019 surge ratio",
    y = "Recovered 2025 / 2024 ratio (log scale)"
  ) +
  nc_theme()

fig2_full <- (patchwork::free(nc_tag_panel(p2a, "a"), side = "l") | nc_tag_panel(p2b, "b")) /
             (nc_tag_panel(p2c, "c") | nc_tag_panel(p2d, "d")) +
  plot_layout(heights = c(1.02, 0.98))

qa_log[[2]] <- nc_save_figure(fig2_full, "Fig2_NonEquilibrium_Theory_SimRecovery", out_dir, width_mm = 180, height_mm = 158)


# ==============================================================================
# FIGURE 3: China 2010–2025 5D Identifiability, Hysteresis & Same-Lab Validation
# 3-row editorial layout (180 x 192 mm):
#   a: Panoramic 2010–2025 national multi-tier cascade & monthly NB2 fit
#   b: 240-cell 5D profile log-likelihood surface (interior peak at D_R = 50–80 y)
#   c: Scale ridge (51–81M) vs invariant bidirectional hysteresis D(t)
#   d: Shandong 8-year same-laboratory Leave-One-Province-Out (LOPO) validation
#   e: Shandong 40-stratum age-by-year seropositivity matrix (unclipped colorbar)
# ==============================================================================

u02_grid <- read_csv(file.path(nc_dir, "u02_orthogonal_4d_grid_results.csv"), show_col_types = FALSE)
u02_mo   <- read_csv(file.path(nc_dir, "u02_r1_nb2_monthly_fit_2010_2025.csv"), show_col_types = FALSE)
u02_wk   <- read_csv(file.path(nc_dir, "u02_china_dynamic_ppv_biweekly_2010_2025.csv"), show_col_types = FALSE)
u02_lm   <- read_csv(file.path(nc_dir, "u02_landmark_5d_generative_mle.csv"), show_col_types = FALSE)
u02_lopo <- read_csv(file.path(nc_dir, "u02_shandong_lopo_out_of_sample.csv"), show_col_types = FALSE)
sd_raw   <- read_csv(file.path(tab_dir, "nc_china_shandong_serial_2017_2024.csv"), show_col_types = FALSE)

# --- Panel 3a: Panoramic 2010-2025 National Cascade ---
wk_r1 <- u02_wk |> filter(grepl("^R1_primary_mle", regime), age_key == "all_ages")
wk_hi <- u02_wk |> filter(grepl("^R1_global_top", regime), age_key == "all_ages")

omega_100_serion <- 0.507
wk_r1 <- wk_r1 |>
  mutate(
    static_inv_100k = pmax(0, -log(pmax((1 - p100_pct / 100) / (1 - 0.0025), 1e-6)) / omega_100_serion * 1e5),
    inf_lo_100k = pmin(inf_ann_rate_100k, wk_hi$inf_ann_rate_100k),
    inf_hi_100k = pmax(inf_ann_rate_100k, wk_hi$inf_ann_rate_100k)
  )

pop_nat_100k <- 14120.0
kappa_r1 <- u02_lm$kappa_nb[1]
mo_3a <- u02_mo |>
  mutate(
    obs_rate_100k  = pmax(obs_cases * 12.0 / pop_nat_100k, 0.045),
    pred_rate_100k = pmax(pred_nb2_mle_cases * 12.0 / pop_nat_100k, 0.045),
    cv_nb = sqrt(1.0 / pmax(pred_nb2_mle_cases, 1.0) + 1.0 / kappa_r1),
    lo_rate_100k = pmax(pred_rate_100k * exp(-1.96 * cv_nb), 0.042),
    hi_rate_100k = pmin(pred_rate_100k * exp( 1.96 * cv_nb), 95000)
  )

lvls_3a <- c(
  "True infection rate (95% ridge)",
  "Static serocatalytic estimate",
  "Modelled notifications (95% PI)",
  "Observed monthly notifications"
)
lines_3a <- bind_rows(
  wk_r1 |> transmute(x = cal_yr, y = pmax(inf_ann_rate_100k, 0.045), s = lvls_3a[1]),
  wk_r1 |> transmute(x = cal_yr, y = pmax(static_inv_100k, 0.045), s = lvls_3a[2]),
  mo_3a |> transmute(x = cal_yr, y = pred_rate_100k, s = lvls_3a[3]),
  mo_3a |> transmute(x = cal_yr, y = obs_rate_100k, s = lvls_3a[4])
) |> mutate(s = factor(s, levels = lvls_3a))

ridge_3a <- u02_grid |> filter(kernel == "serion_2008", delta_ll_profiled >= -3.0)
d21_mean_3a <- mean(ridge_3a$hysteresis_D_2021_trough)
d24_lag_3a  <- (1 - mean(ridge_3a$hysteresis_D_2024_peak)) * 100
obs_drop_25 <- abs((sum(u02_mo$obs_cases[u02_mo$year == 2025]) / sum(u02_mo$obs_cases[u02_mo$year == 2024]) - 1) * 100)

p3a <- ggplot() +
  annotate("rect", xmin = 2020.06, xmax = 2022.95, ymin = 0.04, ymax = 125000, fill = nc_pal[["tint_blue"]], alpha = 0.78) +
  annotate("rect", xmin = 2023.90, xmax = 2025.00, ymin = 0.04, ymax = 125000, fill = nc_pal[["tint_red"]], alpha = 0.78) +
  annotate("rect", xmin = 2025.00, xmax = 2026.02, ymin = 0.04, ymax = 125000, fill = nc_pal[["tint_grn"]], alpha = 0.78) +
  geom_ribbon(data = wk_r1, aes(x = cal_yr, ymin = inf_lo_100k, ymax = inf_hi_100k), fill = nc_pal[["blue"]], alpha = 0.18) +
  geom_ribbon(data = mo_3a, aes(x = cal_yr, ymin = lo_rate_100k, ymax = hi_rate_100k), fill = nc_pal[["orange"]], alpha = 0.16) +
  geom_line(data = lines_3a, aes(x = x, y = y, colour = s, linetype = s, linewidth = s)) +
  geom_point(
    data = mo_3a |> mutate(s = factor(lvls_3a[4], levels = lvls_3a)),
    aes(x = cal_yr, y = obs_rate_100k, colour = s),
    fill = "white", shape = 21, size = 0.92, stroke = 0.40, alpha = 0.88
  ) +
  annotate("text", x = 2021.50, y = 62000, label = sprintf("PHSM\n%.1f\u00d7 overhang", d21_mean_3a),
           size = 5.8 / ggplot2::.pt, colour = nc_pal[["navy"]], fontface = "bold", lineheight = 0.90) +
  annotate("text", x = 2024.45, y = 62000, label = sprintf("2024\n\u2212%.0f%% lag", d24_lag_3a),
           size = 5.8 / ggplot2::.pt, colour = nc_pal[["orange"]], fontface = "bold", lineheight = 0.90) +
  annotate("text", x = 2025.55, y = 62000, label = sprintf("2025\n\u2212%.0f%%", obs_drop_25),
           size = 5.8 / ggplot2::.pt, colour = nc_pal[["green"]], fontface = "bold", lineheight = 0.90) +
  scale_colour_manual(name = NULL, values = setNames(c(nc_pal[["blue"]], nc_pal[["purple"]], nc_pal[["orange"]], nc_pal[["ink"]]), lvls_3a)) +
  scale_linetype_manual(name = NULL, values = setNames(c("solid", "dashed", "solid", "solid"), lvls_3a)) +
  scale_linewidth_manual(values = setNames(c(0.88, 0.85, 0.88, 0.30), lvls_3a), guide = "none") +
  scale_x_continuous(breaks = seq(2010, 2025, 2), limits = c(2010.0, 2026.05), expand = c(0, 0)) +
  scale_y_log10(
    limits = c(0.04, 125000),
    breaks = c(0.05, 0.5, 5, 50, 500, 5000, 50000),
    labels = c("0.05", "0.5", "5", "50", "500", "5,000", "50,000"),
    expand = c(0, 0)
  ) +
  labs(x = "Calendar year", y = "Annualized rate\n(per 100,000, log scale)") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.margin = margin(t = 0.5, b = 0),
    legend.key.width = grid::unit(6.0, "mm"),
    legend.text = element_text(size = 6.3)
  ) +
  guides(
    colour = guide_legend(
      nrow = 1,
      override.aes = list(
        linewidth = c(0.88, 0.85, 0.88, 0.40),
        linetype  = c("solid", "dashed", "solid", "solid"),
        shape     = c(NA, NA, NA, 21),
        size      = c(0, 0, 0, 1.4),
        fill      = "white"
      )
    ),
    linetype = "none"
  )

# --- Panel 3b: 240-Cell 5D Profile Log-Likelihood Matrix (Interior Peak at D_R = 50–80 y) ---
prof_2d <- u02_grid |>
  group_by(kernel, dr_yr, eta) |>
  summarise(
    max_dll = max(delta_ll_profiled),
    inf24_m = inf_2024_10k[which.max(delta_ll_profiled)] / 100.0,
    .groups = "drop"
  ) |>
  mutate(
    kernel_lbl = factor(
      ifelse(kernel == "serion_2008", "WHO-calibrated kernel", "Nominal ECDC kernel"),
      levels = c("WHO-calibrated kernel", "Nominal ECDC kernel")
    ),
    dr_fac  = factor(dr_yr, levels = c(20, 33.5, 50, 80, 120, 500),
                     labels = c("20", "33.5", "50", "80", "120", "500")),
    eta_fac = factor(eta, levels = c(0, 0.35, 0.7, 0.85, 0.95)),
    in_ridge = max_dll >= -3.0,
    dll_clamp = pmax(max_dll, -65),
    cell_txt = sprintf("%s\n(%.0fM)", nc_num(max_dll, 1), inf24_m)
  )

pal_fn_3b <- scales::gradient_n_pal(
  colours = c("#F7D8D0", "#E7AFA3", "#DDE6ED", "#7FA5C3", "#246B96", "#133C55"),
  values  = scales::rescale(c(-65, -45, -20, -8, -3, 0))
)
prof_2d <- prof_2d |>
  mutate(
    fill_hex = pal_fn_3b((dll_clamp - (-65)) / (0 - (-65))),
    txt_col  = nc_contrast_ink(fill_hex)
  )

p3b <- ggplot(prof_2d, aes(x = dr_fac, y = eta_fac)) +
  geom_tile(aes(fill = dll_clamp), colour = "white", linewidth = 0.40) +
  geom_tile(data = prof_2d |> filter(in_ridge), fill = NA, colour = "#E0A800", linewidth = 0.85) +
  geom_text(aes(label = cell_txt, colour = I(txt_col)), family = nc_font,
            fontface = ifelse(prof_2d$in_ridge, "bold", "plain"),
            size = 4.2 / ggplot2::.pt, lineheight = 0.82) +
  facet_wrap(~ kernel_lbl) +
  scale_fill_gradientn(
    colours = c("#F7D8D0", "#E7AFA3", "#DDE6ED", "#7FA5C3", "#246B96", "#133C55"),
    values  = scales::rescale(c(-65, -45, -20, -8, -3, 0)),
    limits  = c(-65, 0),
    breaks  = c(-60, -40, -20, 0),
    labels  = c("\u2264\u221260", "\u221240", "\u221220", "0"),
    name    = expression("Profile "*Delta*log*italic(L))
  ) +
  labs(
    x = expression("Natural immunity duration "*italic(D)[R]*" (years)"),
    y = expression("Boosting efficiency "*eta[b])
  ) +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.key.width = grid::unit(7.5, "mm"),
    legend.key.height = grid::unit(2.2, "mm"),
    legend.margin = margin(t = 0.5, b = 0),
    legend.title = element_text(size = 6.3, face = "bold"),
    legend.text = element_text(size = 6.1),
    axis.text.x = element_text(size = 5.6),
    axis.text.y = element_text(size = 6.2),
    panel.spacing = grid::unit(2.0, "mm")
  ) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

# --- Panel 3c: Scale Ridge vs Invariant Bidirectional Hysteresis D(t) ---
ser_cells <- u02_grid |>
  filter(kernel == "serion_2008", delta_ll_profiled >= -12.0) |>
  mutate(
    inf24_m = inf_2024_10k / 100.0,
    is_conf = ifelse(delta_ll_profiled >= -3.0, "95% ridge", "Plausible")
  ) |>
  select(inf24_m, is_conf,
         `2025 hangover` = hysteresis_D_2025_hangover,
         `2021 overhang` = hysteresis_D_2021_trough,
         `2024 peak lag` = hysteresis_D_2024_peak) |>
  pivot_longer(cols = -c(inf24_m, is_conf), names_to = "ep", values_to = "D") |>
  mutate(ep = factor(ep, levels = c("2025 hangover", "2021 overhang", "2024 peak lag")))

ridge_3c <- u02_grid |> filter(kernel == "serion_2008", delta_ll_profiled >= -3.0)
ridge_lo_m <- min(ridge_3c$inf_2024_10k) / 100.0
ridge_hi_m <- max(ridge_3c$inf_2024_10k) / 100.0
ridge_mid_m <- 0.5 * (ridge_lo_m + ridge_hi_m)
x_lo_3c <- floor((min(ser_cells$inf24_m, na.rm = TRUE) - 6) / 5) * 5
x_hi_3c <- ceiling((max(ser_cells$inf24_m, na.rm = TRUE) + 12) / 10) * 10

p3c <- ggplot(ser_cells, aes(x = inf24_m, y = D, colour = ep, shape = is_conf)) +
  annotate("rect", xmin = ridge_lo_m - 3, xmax = ridge_hi_m + 3, ymin = 0.28, ymax = 11.5, fill = nc_pal[["tint_warm"]], alpha = 0.85) +
  annotate("text", x = ridge_mid_m, y = 1.75,
           label = sprintf("95%% ridge\n(%.0f\u2013%.0fM)", ridge_lo_m, ridge_hi_m),
           size = 5.6 / ggplot2::.pt, colour = "#8A5412", fontface = "bold", lineheight = 0.88) +
  geom_hline(yintercept = 1.0, linetype = "dashed", colour = nc_pal[["ink"]], linewidth = 0.40) +
  geom_point(size = 1.95, stroke = 0.60, alpha = 0.90) +
  scale_colour_manual(name = NULL, values = c(nc_pal[["orange"]], nc_pal[["blue"]], nc_pal[["teal"]])) +
  scale_shape_manual(name = NULL, values = c("95% ridge" = 16, "Plausible" = 1)) +
  scale_y_log10(
    limits = c(0.28, 11.5),
    breaks = c(0.3, 0.5, 1, 2, 4, 8),
    labels = c("0.3\u00d7", "0.5\u00d7", "1\u00d7", "2\u00d7", "4\u00d7", "8\u00d7"),
    expand = c(0, 0)
  ) +
  scale_x_continuous(limits = c(x_lo_3c, x_hi_3c), breaks = seq(50, x_hi_3c, 50)) +
  labs(
    x = "Inferred 2024 infections (millions)",
    y = expression(paste("Hysteresis distortion ", italic(D), "(", italic(t), ")"))
  ) +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.box = "vertical",
    legend.spacing.y = grid::unit(0.15, "mm"),
    legend.margin = margin(t = 0.5, b = 0),
    legend.text = element_text(size = 6.0)
  ) +
  guides(colour = guide_legend(order = 1, nrow = 1), shape = guide_legend(order = 2, nrow = 1))

# --- Panel 3d: Shandong Same-Lab 8-Year Leave-One-Province-Out (LOPO) Validation ---
sd_inc <- sd_raw |>
  filter(is_vaccine_screened_ge3y) |>
  group_by(survey_year) |>
  summarise(rep_inc = first(shandong_reported_all_age_per_100k), .groups = "drop")

z95 <- 1.959964
sd_plot <- u02_lopo |>
  left_join(sd_inc, by = c("year_int" = "survey_year")) |>
  mutate(
    p_hat  = k_pos / n_tot,
    denom  = 1 + z95^2 / n_tot,
    center = (p_hat + z95^2 / (2 * n_tot)) / denom,
    half   = (z95 * sqrt((p_hat * (1 - p_hat) + z95^2 / (4 * n_tot)) / n_tot)) / denom,
    lo_pct = pmax(0, (center - half) * 100),
    hi_pct = (center + half) * 100
  )

lvls_3d <- c("Observed (\u22653 y)", "LOPO out-of-sample", "LOPO + prov. offset")
p3d <- ggplot(sd_plot, aes(x = year_int)) +
  geom_col(aes(y = rep_inc / 3.2, fill = "Shandong notified (right)"), width = 0.50, alpha = 0.25) +
  geom_ribbon(aes(ymin = pred_lopo_oos_crude_lo_pct, ymax = pred_lopo_oos_crude_hi_pct),
              fill = nc_pal[["orange"]], alpha = 0.16) +
  geom_errorbar(aes(ymin = lo_pct, ymax = hi_pct), width = 0.16, colour = nc_pal[["ink"]], linewidth = 0.40) +
  geom_line(aes(y = pred_lopo_oos_crude_pct, colour = lvls_3d[2], linetype = lvls_3d[2]), linewidth = 0.85) +
  geom_line(aes(y = pred_lopo_prov_offset_crude_pct, colour = lvls_3d[3], linetype = lvls_3d[3]), linewidth = 0.75) +
  geom_point(aes(y = obs_crude_ge100_pct, colour = lvls_3d[1]), fill = "white", shape = 21, size = 1.9, stroke = 0.60) +
  scale_colour_manual(name = NULL, breaks = lvls_3d, values = setNames(c(nc_pal[["ink"]], nc_pal[["orange"]], nc_pal[["blue"]]), lvls_3d)) +
  scale_linetype_manual(name = NULL, breaks = lvls_3d, values = setNames(c("blank", "solid", "dashed"), lvls_3d), guide = "none") +
  scale_fill_manual(name = NULL, values = c("Shandong notified (right)" = nc_pal[["slate"]])) +
  scale_x_continuous(breaks = 2017:2024) +
  scale_y_continuous(
    limits = c(0, 7.2), breaks = seq(0, 6, 2), expand = c(0, 0),
    name = "Shandong \u2265100 IU/mL (%)",
    sec.axis = sec_axis(~ . * 3.2, name = "Notified (/100,000)", breaks = seq(0, 20, 5))
  ) +
  labs(x = "Survey year") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.box = "vertical",
    legend.spacing.y = grid::unit(0.15, "mm"),
    legend.spacing.x = grid::unit(1.5, "mm"),
    legend.margin = margin(t = 0.5, b = 0),
    legend.key.width = grid::unit(4.5, "mm"),
    legend.text = element_text(size = 5.6)
  ) +
  guides(
    colour = guide_legend(order = 1, nrow = 1, override.aes = list(
      shape = c(21, NA, NA), linetype = c("blank", "solid", "dashed"),
      linewidth = c(0, 0.85, 0.75), fill = "white"
    )),
    fill = guide_legend(order = 2, nrow = 1)
  )

# --- Panel 3e: Shandong 40-Stratum Same-Lab Age x Year Heatmap ---
sd_cells <- sd_raw |>
  filter(is_vaccine_screened_ge3y) |>
  mutate(
    age_fac = factor(age_group, levels = c("3-5y", "6-12y", "13-16y", "17-19y", ">=20y"),
                     labels = c("3\u20135 y", "6\u201312 y", "13\u201316 y", "17\u201319 y", "\u226520 y")),
    pos_clamp = pmin(obs_pos_pct, 8.0),
    lbl = sprintf("%.1f", obs_pos_pct)
  )
pal_fn_sd <- scales::gradient_n_pal(colours = c("#F4F7FA", "#C4D6E5", "#6A96B5", "#246B96", "#C44E3A"),
                                    values = scales::rescale(c(0, 1.5, 3.2, 5.0, 8.0)))
sd_cells <- sd_cells |>
  mutate(
    f_hex = pal_fn_sd(pos_clamp / 8.0),
    t_col = nc_contrast_ink(f_hex)
  )

p3e <- ggplot(sd_cells, aes(x = factor(survey_year), y = age_fac)) +
  geom_tile(aes(fill = pos_clamp), colour = "white", linewidth = 0.5) +
  geom_tile(data = sd_cells |> filter(age_group == "6-12y", survey_year %in% c(2020, 2024)),
            fill = NA, colour = "#141D24", linewidth = 0.85) +
  geom_text(aes(label = lbl, colour = I(t_col)), family = nc_font,
            fontface = ifelse(sd_cells$age_group == "6-12y" & sd_cells$survey_year == 2024, "bold", "plain"),
            size = 5.5 / ggplot2::.pt) +
  scale_fill_gradientn(
    colours = c("#F4F7FA", "#C4D6E5", "#6A96B5", "#246B96", "#C44E3A"),
    values  = scales::rescale(c(0, 1.5, 3.2, 5.0, 8.0)),
    limits  = c(0, 8.0), breaks = c(0, 2, 4, 6, 8),
    name    = "Positivity (%)"
  ) +
  labs(x = "Survey year", y = "Age group") +
  nc_theme() +
  theme(
    legend.position = "bottom",
    legend.key.width = grid::unit(6.8, "mm"),
    legend.key.height = grid::unit(2.2, "mm"),
    legend.margin = margin(t = 0.5, b = 0),
    legend.title = element_text(size = 6.2, face = "bold"),
    legend.text = element_text(size = 6.0)
  ) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

row3_mid <- (nc_tag_panel(p3b, "b") | nc_tag_panel(p3c, "c")) + plot_layout(widths = c(1.10, 0.90))
row3_bot <- (nc_tag_panel(p3d, "d") | nc_tag_panel(p3e, "e")) + plot_layout(widths = c(1.00, 1.00))
fig3_full <- nc_tag_panel(p3a, "a") /
             row3_mid /
             row3_bot +
  plot_layout(heights = c(0.34, 0.34, 0.32))

qa_log[[3]] <- nc_save_figure(fig3_full, "Fig3_China_5D_Identifiability_Hysteresis", out_dir, width_mm = 180, height_mm = 194)

bind_rows(qa_log) |> write_tsv(file.path(root, "results/nc_tables/nc_figs_1to3_qa.tsv"))
cat("[NC-Figs 1-3] Completed rendering and physical-mm QA audit.\n")
