#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 1: Spatial-Cohort Architecture, Assay Heterogeneity, Tdap
#                Co-Elevation & Lifespan Anti-PT IgG Waning (236 x 146 mm)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

# --- Panel 1a: Global Surveillance Inequity & WHO Standardization (214 Unique Country-Mapped Reports, 65 Countries) ---
f1a_dedup <- nc_read("nc", "fig_ext_fig1a_wb_strata_dedup.csv") |>
  filter(stratum_key != "Unmapped")

strata_1a <- f1a_dedup |>
  transmute(
    stratum = stratum_label,
    n_tot   = n_unique_reports,
    n_who   = n_who_iu_reports,
    is_sub  = is_subset
  )
stopifnot(sum(strata_1a$n_tot[!strata_1a$is_sub]) == 214L)
stopifnot(sum(strata_1a$n_who[!strata_1a$is_sub]) == 78L)

lvl_1a <- rev(strata_1a$stratum)
strata_1a <- strata_1a |>
  mutate(
    stratum = factor(stratum, levels = lvl_1a),
    n_non   = n_tot - n_who,
    who_pct = 100 * n_who / n_tot,
    lbl     = sprintf("%d (%.0f%%)", n_tot, who_pct)
  )

bar_1a <- strata_1a |>
  select(stratum, n_who, n_non) |>
  pivot_longer(cols = c(n_who, n_non), names_to = "std", values_to = "n") |>
  mutate(
    std = factor(
      recode(std, "n_who" = "WHO anti-PT", "n_non" = "Non-WHO"),
      levels = c("Non-WHO", "WHO anti-PT")
    )
  )

cols_1a <- c("WHO anti-PT" = "#246B96", "Non-WHO" = "#C8D5E0")
x_brk_1a <- seq(0, 120, 40)

p1a <- ggplot(bar_1a, aes(x = n, y = stratum, fill = std)) +
  annotate("rect", xmin = 0, xmax = 148, ymin = 0.50, ymax = 3.50,
           fill = nc_pal[["tint_red"]], alpha = 0.45) +
  geom_hline(yintercept = 1.50, colour = "#8C9BA5", linewidth = 0.34, linetype = "dashed") +
  geom_col(width = 0.62, colour = "white", linewidth = 0.22) +
  geom_text(
    data = strata_1a,
    aes(x = n_tot + 2.8, y = stratum, label = lbl),
    inherit.aes = FALSE, hjust = 0,
    family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt,
    colour = nc_pal[["ink"]]
  ) +
  scale_fill_manual(name = "Assay:", values = cols_1a,
                    breaks = c("WHO anti-PT", "Non-WHO")) +
  scale_x_continuous(breaks = x_brk_1a, limits = c(0, 148), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Global reports (n; % WHO)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 6.0, title_sz = 6.1, sp_x = 0.9) +
  theme(
    axis.text.y = element_text(size = 6.0, colour = nc_pal[["ink"]]),
    plot.margin = margin(2.2, 3.0, 2.0, 1.4, unit = "mm")
  ) +
  guides(fill = guide_legend(nrow = 1, byrow = TRUE, title.position = "left"))

# --- Panel 1b: 60 Chinese Surveys Probit Meta-Regression (CRVE 95% CI + Labeled Right Strips) ---
set.seed(20261201)
x_brk_1b <- c(15, 25, 40, 60, 100)
y_brk_1b <- seq(0, 100, 25)

s65_pts <- nc_read("exp", "ch4_ext2_china65_plotdata.csv") |>
  filter(!is.na(cutoff_num), !is.na(pos_pct)) |>
  mutate(
    era_en = factor(
      recode(period,
             "2005—2014年" = "2005\u20132014", "2015—2019年" = "2015\u20132019",
             "2020—2022年" = "2020\u20132022", "2023—2025年" = "2023\u20132025"),
      levels = c("2005\u20132014", "2015\u20132019", "2020\u20132022", "2023\u20132025")
    ),
    cutoff_jit = pmin(pmax(cutoff_num * exp(runif(n(), -0.034, 0.034)), min(x_brk_1b) * 1.005), max(x_brk_1b) * 0.998)
  )

lvls_1b_curves <- c("Mixed (\u226520 years)", "Anti-PT (1\u20132 years)", "Anti-PT (5\u20139 years)")
cols_1b_curves <- setNames(c("#6D4C94", "#1E293B", "#B58122"), lvls_1b_curves)
cols_1b_era    <- c("#8C969E", "#547AA5", "#3B8EA5", "#E07A5F")

f1b_curves <- nc_read("nc", "fig_ext_china60_probit_curves_crve.csv") |>
  mutate(
    curve_en = factor(curve_en, levels = lvls_1b_curves),
    rib_fill = unname(cols_1b_curves[as.character(curve_en)])
  )

marg_1b <- bind_rows(
  s65_pts |> filter(target_grp == "全菌/混合抗原", age_band == "≥20岁") |> mutate(grp = lvls_1b_curves[1]),
  s65_pts |> filter(target_grp == "PT-IgG明确标定", age_band == "1～2岁") |> mutate(grp = lvls_1b_curves[2]),
  s65_pts |> filter(target_grp == "PT-IgG明确标定", age_band == "5～9岁") |> mutate(grp = lvls_1b_curves[3])
) |>
  mutate(grp = factor(grp, levels = lvls_1b_curves)) |>
  group_by(grp) |>
  summarise(
    q10 = quantile(pos_pct, 0.10), q25 = quantile(pos_pct, 0.25),
    med = median(pos_pct), q75 = quantile(pos_pct, 0.75), q90 = quantile(pos_pct, 0.90),
    .groups = "drop"
  ) |>
  mutate(
    x_pos   = 1:3,
    col     = unname(cols_1b_curves[as.character(grp)]),
    top_lbl = gsub(" years", " y", as.character(grp))
  )

p1b_main <- ggplot() +
  geom_ribbon(
    data = f1b_curves,
    aes(x = cutoff_iu_ml, ymin = ci95_lo_pct, ymax = ci95_hi_pct, group = curve_en, fill = I(rib_fill)),
    alpha = 0.14, show.legend = FALSE
  ) +
  geom_point(
    data = s65_pts,
    aes(x = cutoff_jit, y = pos_pct, fill = era_en, size = pmin(n_num, 1500)),
    alpha = 0.44, shape = 21, colour = "white", stroke = 0.12
  ) +
  geom_line(data = f1b_curves, aes(x = cutoff_iu_ml, y = pred_pos_pct, group = curve_en),
            colour = "white", linewidth = 1.30, alpha = 0.85, show.legend = FALSE) +
  geom_line(data = f1b_curves, aes(x = cutoff_iu_ml, y = pred_pos_pct, colour = curve_en),
            linewidth = 0.86, linetype = "solid", show.legend = FALSE) +
  scale_fill_manual(name = "Era:", values = cols_1b_era) +
  scale_colour_manual(values = cols_1b_curves, guide = "none") +
  scale_size_continuous(range = c(0.75, 2.35), guide = "none") +
  scale_x_log10(breaks = x_brk_1b, labels = as.character(x_brk_1b),
                limits = range(x_brk_1b), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_1b, limits = range(y_brk_1b), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Cutoff (IU/mL or U/mL, log)", y = "Seropositivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, sp_x = 0.9) +
  theme(plot.margin = margin(2.4, 0.8, 2.0, 2.4, unit = "mm")) +
  guides(
    fill = guide_legend(nrow = 1, byrow = TRUE, title.position = "left",
                        override.aes = list(shape = 21, linetype = 0, size = 1.9, alpha = 0.90, colour = "white"))
  )

p1b_strips <- ggplot(marg_1b, aes(x = x_pos)) +
  annotate("rect", xmin = 0.45, xmax = 3.55, ymin = 0, ymax = 100, fill = "#F4F7FA", alpha = 0.94) +
  geom_vline(xintercept = 0.45, colour = nc_pal[["grid_soft"]], linewidth = 0.34) +
  geom_segment(aes(xend = x_pos, y = q10, yend = q90, colour = I(col)),
               linewidth = 0.44, alpha = 0.72) +
  geom_segment(aes(xend = x_pos, y = q25, yend = q75, colour = I(col)),
               linewidth = 1.65) +
  geom_point(aes(y = med, colour = I(col)),
             shape = 21, fill = "white", size = 1.70, stroke = 0.64) +
  geom_text(aes(y = q90 + 2.2, label = top_lbl, colour = I(col)),
            angle = 90, hjust = 0, vjust = 0.5,
            family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt) +
  scale_x_continuous(limits = c(0.45, 3.55), breaks = NULL, expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_1b, limits = range(y_brk_1b), expand = c(0, 0)) +
  labs(x = NULL, y = NULL) +
  nc_theme() +
  theme(
    axis.line.y  = element_blank(),
    axis.ticks.y = element_blank(),
    axis.text.y  = element_blank(),
    axis.ticks.x = element_blank(),
    axis.text.x  = element_blank(),
    plot.margin  = margin(2.4, 2.4, 2.0, 0.4, unit = "mm")
  )

p1b <- (p1b_main + p1b_strips) +
  plot_layout(widths = c(3.45, 1.05), guides = "collect") &
  theme(legend.position = "bottom")

# --- Panel 1c: Three-Line Editorial Table (Exact Unclamped Shapley Matching Supp. Table 4) ---
decomp_all <- nc_read("nc", "u07c_metareg_fixed_cutoff_year.csv") |>
  filter(spec_id == "spec0_full644_4era_baseline")
decomp_fac <- decomp_all |>
  filter(block_key != "TOTAL_FIXED_EFFECTS") |>
  mutate(
    ord = match(block_key, c("cutoff", "target", "time", "age")),
    factor_en = recode(block_key, cutoff = "Positivity cutoff", target = "Antigen & kit",
                       time = "Sampling era", age = "Age structure"),
    r2m = shapley_pct_of_total_var,
    tau = shapley_hetero_r2_between_pct,
    sig = shapley_hetero_r2_within_pct,
    sh  = shapley_pct_of_r2_m
  ) |>
  arrange(ord)

full_row <- decomp_all |> filter(block_key == "TOTAL_FIXED_EFFECTS")
tab1c <- bind_rows(
  decomp_fac |> transmute(label = factor_en, r2m, tau, sig, sh, is_sum = FALSE, is_lab = ord <= 2),
  tibble(label = "Laboratory total\n(cutoff + kit)",
         r2m = sum(decomp_fac$r2m[1:2]), tau = sum(decomp_fac$tau[1:2]),
         sig = sum(decomp_fac$sig[1:2]), sh  = sum(decomp_fac$sh[1:2]),
         is_sum = TRUE, is_lab = TRUE),
  tibble(label = "Full mixed model",
         r2m = full_row$shapley_pct_of_total_var[1],
         tau = full_row$shapley_hetero_r2_between_pct[1],
         sig = full_row$shapley_hetero_r2_within_pct[1],
         sh  = 100.0, is_sum = TRUE, is_lab = FALSE)
) |>
  mutate(
    y     = rev(seq_len(n())),
    r2m_s = nc_num(r2m, 1),
    tau_s = nc_num(tau, 1),
    sig_s = nc_num(sig, 1),
    sh_s  = paste0(nc_num(sh, 1), "%")
  )

y_bot_1c <- 0.45; y_mid_1c <- nrow(tab1c) + 0.55
y_hdr_1c <- y_mid_1c + 0.52; y_top_1c <- y_mid_1c + 1.05

p1c <- ggplot() +
  annotate("rect", xmin = 0, xmax = 1, ymin = 4.5, ymax = 6.55, fill = "#EDF4F6", alpha = 0.78) +
  annotate("rect", xmin = 0, xmax = 1, ymin = 1.5, ymax = 2.50, fill = "#F1F5F8", alpha = 0.90) +
  geom_hline(yintercept = c(y_bot_1c, y_top_1c), colour = nc_pal[["ink"]], linewidth = 0.60, linetype = "solid") +
  geom_hline(yintercept = y_mid_1c, colour = nc_pal[["ink"]], linewidth = 0.36, linetype = "solid") +
  geom_hline(yintercept = 2.50, colour = "#C2CCD4", linewidth = 0.30, linetype = "solid") +
  annotate("text", x = 0.015, y = y_hdr_1c, label = "Variance source", hjust = 0,
           family = nc_font, fontface = "bold", size = nc_sizes[["tick"]] / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.56, y = y_hdr_1c, label = "bold(italic(R)[m]^2)", parse = TRUE, hjust = 1,
           family = nc_font, size = nc_sizes[["tick"]] / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.70, y = y_hdr_1c, label = "bold(tau^2)", parse = TRUE, hjust = 1,
           family = nc_font, size = nc_sizes[["tick"]] / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.84, y = y_hdr_1c, label = "bold(sigma^2)", parse = TRUE, hjust = 1,
           family = nc_font, size = nc_sizes[["tick"]] / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 0.985, y = y_hdr_1c, label = "Share", hjust = 1,
           family = nc_font, fontface = "bold", size = nc_sizes[["tick"]] / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  geom_text(data = tab1c, aes(x = 0.015, y = y, label = label), hjust = 0,
            family = nc_font, fontface = "plain", lineheight = 0.88,
            colour = ifelse(tab1c$is_lab, "#264653", nc_pal[["ink"]]), size = nc_sizes[["annot"]] / ggplot2::.pt) +
  geom_text(data = tab1c, aes(x = 0.56, y = y, label = r2m_s), hjust = 1,
            family = nc_font, fontface = "plain",
            colour = nc_pal[["ink"]], size = nc_sizes[["annot"]] / ggplot2::.pt) +
  geom_text(data = tab1c, aes(x = 0.70, y = y, label = tau_s), hjust = 1,
            family = nc_font, fontface = "plain",
            colour = nc_pal[["ink"]], size = nc_sizes[["annot"]] / ggplot2::.pt) +
  geom_text(data = tab1c, aes(x = 0.84, y = y, label = sig_s), hjust = 1,
            family = nc_font, fontface = "plain",
            colour = nc_pal[["ink"]], size = nc_sizes[["annot"]] / ggplot2::.pt) +
  geom_text(data = tab1c, aes(x = 0.985, y = y, label = sh_s), hjust = 1,
            family = nc_font, fontface = "plain",
            colour = ifelse(tab1c$is_lab, "#264653", nc_pal[["slate"]]), size = nc_sizes[["annot"]] / ggplot2::.pt) +
  scale_x_continuous(limits = c(0, 1), expand = c(0, 0), breaks = NULL) +
  scale_y_continuous(limits = c(y_bot_1c - 0.15, y_top_1c + 0.15), expand = c(0, 0), breaks = NULL) +
  labs(x = NULL, y = NULL) +
  nc_theme() +
  theme(axis.line = element_blank(), axis.ticks = element_blank())

# --- Panel 1d: Log-Log Power-Law RCDC Tail (All 4 Cohorts with 95% CI Ribbons) ---
el_map <- c(
  "EU18_Pooled_40_59y"        = "Europe (18)",
  "China_11Cohort_Adult"      = "China (11)",
  "Shaanxi_Serion_Calibrated" = "Shaanxi WHO",
  "Shaanxi_Nominal"           = "Shaanxi nominal"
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
  filter(pos_pct > 0) |>
  mutate(x_jit = cutoff_iu_ml * exp(runif(n(), -0.022, 0.022)))

col_el   <- setNames(c("#143D66", "#2E8540", "#C96A1B", "#9E4777"), unname(el_map))
x_brk_1d <- c(20, 35, 60, 100, 125)
y_brk_1d <- c(0.1, 0.3, 1, 3, 10, 40)

p1d <- ggplot() +
  geom_ribbon(
    data = elast_m1,
    aes(x = cutoff_iu_ml, ymin = pos_ci_lo_pct, ymax = pos_ci_hi_pct, fill = lbl),
    alpha = 0.13, show.legend = FALSE
  ) +
  geom_point(data = pts_emp, aes(x = x_jit, y = pos_pct, shape = grp),
             size = 1.25, colour = "#53626E", fill = "white", alpha = 0.62, stroke = 0.42, show.legend = FALSE) +
  geom_line(data = elast_m1, aes(x = cutoff_iu_ml, y = pos_pred_pct, colour = lbl),
            linewidth = 0.84, linetype = "solid") +
  scale_colour_manual(name = "Cohort:", values = col_el) +
  scale_fill_manual(values = col_el) +
  scale_shape_manual(values = c("Europe" = 16, "China" = 21)) +
  scale_x_log10(breaks = x_brk_1d, labels = as.character(x_brk_1d),
                limits = range(x_brk_1d), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_1d, labels = c("0.1", "0.3", "1", "3", "10", "40"),
                limits = range(y_brk_1d), expand = c(0, 0)) +
  labs(x = "Cutoff c (WHO IU/mL, log)", y = expression(italic(P)*"("*italic(C) >= italic(c)*") (%, log)")) +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, sp_x = 0.9) +
  guides(colour = guide_legend(nrow = 1, byrow = TRUE, title.position = "left"))

# --- Panel 1e: European 18-Country Ttx-IgG Co-Elevation Gradient (Both Curves with 95% Wilson CIs) ---
eu_ttx  <- nc_read("nc", "fig_ext_eu18_ttx_pt_coelevation.csv")
eu_ref  <- eu_ttx |> filter(!is_gradient_bin)
eu_bins <- eu_ttx |>
  filter(is_gradient_bin) |>
  arrange(tier_order) |>
  mutate(x_idx = row_number(), short_lbl = c("0\u201325", "25\u201350", "50\u201375", "75\u201390", "90\u201395", "Top 5%"))

eu_lines_1e <- bind_rows(
  eu_bins |> transmute(x_idx, pct = pt_ge50_pct,  ci_lo = pt_ge50_ci95_lo,  ci_hi = pt_ge50_ci95_hi,  tier = "\u226550"),
  eu_bins |> transmute(x_idx, pct = pt_ge100_pct, ci_lo = pt_ge100_ci95_lo, ci_hi = pt_ge100_ci95_hi, tier = "\u2265100")
) |> mutate(tier = factor(tier, levels = c("\u226550", "\u2265100")))

cols_1e  <- c("\u226550" = "#0E8388", "\u2265100" = "#9E2A47")
y_brk_1e <- seq(0, 24, 6)

p1e <- ggplot() +
  annotate("rect", xmin = 5.5, xmax = 6.45, ymin = 0, ymax = max(y_brk_1e), fill = nc_pal[["tint_red"]], alpha = 0.72) +
  geom_hline(yintercept = eu_ref$pt_ge100_pct[1], linetype = "solid", colour = "#C4CFD7", linewidth = 0.38) +
  geom_ribbon(data = eu_lines_1e, aes(x = x_idx, ymin = ci_lo, ymax = ci_hi, fill = tier),
              alpha = 0.14, show.legend = FALSE) +
  geom_line(data = eu_lines_1e, aes(x = x_idx, y = pct, colour = tier), linewidth = 0.84, linetype = "solid") +
  geom_errorbar(data = eu_lines_1e, aes(x = x_idx, ymin = ci_lo, ymax = ci_hi, colour = tier),
                width = 0.14, linewidth = 0.40, show.legend = FALSE) +
  geom_point(data = eu_lines_1e, aes(x = x_idx, y = pct, colour = tier),
             shape = 16, size = 1.65) +
  scale_colour_manual(name = "PT cutoff (IU/mL):", values = cols_1e) +
  scale_fill_manual(values = cols_1e) +
  scale_x_continuous(breaks = 1:6, labels = eu_bins$short_lbl, limits = c(0.7, 6.45), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_1e, limits = range(y_brk_1e), expand = c(0, 0)) +
  labs(x = "Ttx-IgG percentile", y = "Anti-PT IgG (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.6, sp_x = 1.2) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Panel 1f: Lifespan Undetectable Anti-PT IgG (<5 IU/mL; Both Fitted Curves with CRVE 95% CIs) ---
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
  transmute(curve_type = "2023\u20132025", age_years, pct_val = lt5_pred_pct, ci_lo = lt5_ci_lo_pct, ci_hi = lt5_ci_hi_pct)

lvls_1f  <- c("Pre-2023", "2023\u20132025", "Cohort waning")
cols_1f  <- setNames(c("#46589C", "#E07A5F", "#658B38"), lvls_1f)

ribs_1f <- bind_rows(c_base, c_resurg) |>
  mutate(rib_fill = unname(cols_1f[curve_type]))

lines_1f <- bind_rows(c_base |> select(curve_type, age_years, pct_val),
                      c_resurg |> select(curve_type, age_years, pct_val),
                      s3_coh) |>
  mutate(curve_type = factor(curve_type, levels = lvls_1f))

pts_1f <- bind_rows(
  strata_m1 |> filter(age_mid <= 60, has_direct_obs_lt5) |>
    transmute(age_mid, y_val = obs_lt5_pct, eff_n,
              pt_grp = ifelse(epi_phase == "Resurgence_2023_2025", "Surge", "Baseline")),
  strata_m1 |> filter(age_mid <= 60, !has_direct_obs_lt5) |>
    transmute(age_mid, y_val = pred_lt5_pct, eff_n, pt_grp = "Latent")
) |> mutate(pt_grp = factor(pt_grp, levels = c("Baseline", "Surge", "Latent")))

x_brk_1f <- c(0, 2, 6, 14, 25, 40, 60)
y_brk_1f <- seq(0, 100, 25)

p1f <- ggplot() +
  geom_ribbon(data = ribs_1f, aes(x = age_years, ymin = ci_lo, ymax = ci_hi, group = curve_type, fill = I(rib_fill)),
              alpha = 0.14, show.legend = FALSE) +
  geom_point(
    data = pts_1f,
    aes(x = age_mid, y = y_val, shape = pt_grp, fill = pt_grp, size = pmin(eff_n, 1500)),
    colour = nc_pal[["ink"]], alpha = 0.74, stroke = 0.36, show.legend = FALSE
  ) +
  geom_line(data = lines_1f, aes(x = age_years, y = pct_val, colour = curve_type, linewidth = curve_type), linetype = "solid") +
  scale_colour_manual(name = "Trajectory:", values = cols_1f) +
  scale_linewidth_manual(values = setNames(c(0.88, 0.86, 0.76), lvls_1f), guide = "none") +
  scale_shape_manual(values = c("Baseline" = 21, "Surge" = 24, "Latent" = 21)) +
  scale_fill_manual(values = c("Baseline" = "#46589C", "Surge" = "#E07A5F", "Latent" = "white")) +
  scale_size_continuous(range = c(0.85, 2.25), guide = "none") +
  scale_x_sqrt(breaks = x_brk_1f, labels = as.character(x_brk_1f),
               limits = range(x_brk_1f), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_1f, limits = range(y_brk_1f), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Age (years, square-root scale)", y = "Undetectable <5 IU/mL (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, sp_x = 0.9) +
  theme(legend.justification = c(1, 0.5)) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Assemble Asymmetric 24-Column Wide Mosaic & Export -----------------------
fig1_full <- nc_mosaic(
  panels = list(a = p1a, b = p1b, c = p1c, d = p1d, e = p1e, f = p1f),
  design = c(
    area(1, 1, 1, 8), area(1, 9,  1, 16), area(1, 17, 1, 24),
    area(2, 1, 2, 9), area(2, 10, 2, 16), area(2, 17, 2, 24)
  ),
  free_types = c("panel", "panel", "panel", "label", "label", "label"),
  heights    = c(1.03, 0.97)
)

nc_save_figure(fig1_full, "Fig1_Global_China_Sero_Architecture", width_mm = 236, height_mm = 146)
