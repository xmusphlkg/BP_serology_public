#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 2: Global Serosurveillance Inequity, Assay Dominance & Childhood
#                Immunity Gaps (236 x 142 mm; 4 panels a–d)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

# --- Panel 2a: Global Surveillance Inequity & WHO Standardization ------------
f2a_dedup <- nc_read("nc", "fig_ext_fig1a_wb_strata_dedup.csv") |>
  filter(stratum_key != "Unmapped")

strata_2a <- f2a_dedup |>
  transmute(
    stratum = gsub("prov\\.", "provinces", stratum_label),
    n_tot   = n_unique_reports,
    n_who   = n_who_iu_reports,
    is_sub  = is_subset
  )
stopifnot(sum(strata_2a$n_tot[!strata_2a$is_sub]) == 214L)
stopifnot(sum(strata_2a$n_who[!strata_2a$is_sub]) == 78L)

lvl_2a <- rev(strata_2a$stratum)
strata_2a <- strata_2a |>
  mutate(
    stratum = factor(stratum, levels = lvl_2a),
    n_non   = n_tot - n_who,
    who_pct = 100 * n_who / n_tot,
    lbl     = sprintf("%d (%.0f%%)", n_tot, who_pct)
  )

bar_2a <- strata_2a |>
  select(stratum, n_who, n_non) |>
  pivot_longer(cols = c(n_who, n_non), names_to = "std", values_to = "n") |>
  mutate(
    std = factor(
      recode(std, "n_who" = "WHO anti-PT", "n_non" = "Non-WHO"),
      levels = c("Non-WHO", "WHO anti-PT")
    )
  )

cols_2a <- c("WHO anti-PT" = "#246B96", "Non-WHO" = "#C8D5E0")
x_brk_2a <- seq(0, 120, 40)

p2a <- ggplot(bar_2a, aes(x = n, y = stratum, fill = std)) +
  annotate("rect", xmin = 0, xmax = 136, ymin = 0.50, ymax = 3.50,
           fill = nc_pal[["tint_red"]], alpha = 0.45) +
  geom_hline(yintercept = 1.50, colour = "#8C9BA5", linewidth = 0.34, linetype = "dashed") +
  geom_col(width = 0.62, colour = "white", linewidth = 0.22) +
  geom_text(
    data = strata_2a,
    aes(x = n_tot + 2.5, y = stratum, label = lbl),
    inherit.aes = FALSE, hjust = 0,
    family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt,
    colour = nc_pal[["ink"]]
  ) +
  scale_fill_manual(name = "Assay:", values = cols_2a,
                    breaks = c("WHO anti-PT", "Non-WHO")) +
  scale_x_continuous(breaks = x_brk_2a, limits = c(0, 136), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Global reports (count; % WHO)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 6.2, title_sz = 6.3, sp_x = 0.9) +
  theme(
    axis.text.y = element_text(size = 6.4, colour = nc_pal[["ink"]]),
    plot.margin = margin(2.2, 3.0, 2.0, 1.4, unit = "mm")
  ) +
  guides(fill = guide_legend(nrow = 1, byrow = TRUE, title.position = "left"))

# --- Panel 2b: 60 Chinese Surveys Probit Meta-Regression + Distribution Strips
set.seed(20261201)
x_brk_2b <- c(15, 25, 40, 60, 100)
y_brk_2b <- seq(0, 100, 25)

s65_pts <- nc_read("exp", "ch4_ext2_china65_plotdata.csv") |>
  filter(!is.na(cutoff_num), !is.na(pos_pct)) |>
  mutate(
    era_en = factor(
      recode(period,
             "2005—2014年" = "2005\u20132014", "2015—2019年" = "2015\u20132019",
             "2020—2022年" = "2020\u20132022", "2023—2025年" = "2023\u20132025"),
      levels = c("2005\u20132014", "2015\u20132019", "2020\u20132022", "2023\u20132025")
    ),
    cutoff_jit = pmin(pmax(cutoff_num * exp(runif(n(), -0.034, 0.034)), min(x_brk_2b) * 1.005), max(x_brk_2b) * 0.998)
  )

lvls_2b_curves <- c("Mixed (\u226520 years)", "Anti-PT (1\u20132 years)", "Anti-PT (5\u20139 years)")
cols_2b_curves <- setNames(c("#6D4C94", "#1E293B", "#B58122"), lvls_2b_curves)
cols_2b_era    <- c("#8C969E", "#547AA5", "#3B8EA5", "#E07A5F")

f2b_curves <- nc_read("nc", "fig_ext_china60_probit_curves_crve.csv") |>
  mutate(
    curve_en = factor(curve_en, levels = lvls_2b_curves),
    rib_fill = unname(cols_2b_curves[as.character(curve_en)])
  )

marg_2b <- bind_rows(
  s65_pts |> filter(target_grp == "全菌/混合抗原", age_band == "≥20岁") |> mutate(grp = lvls_2b_curves[1]),
  s65_pts |> filter(target_grp == "PT-IgG明确标定", age_band == "1～2岁") |> mutate(grp = lvls_2b_curves[2]),
  s65_pts |> filter(target_grp == "PT-IgG明确标定", age_band == "5～9岁") |> mutate(grp = lvls_2b_curves[3])
) |>
  mutate(grp = factor(grp, levels = lvls_2b_curves)) |>
  group_by(grp) |>
  summarise(
    q10 = quantile(pos_pct, 0.10), q25 = quantile(pos_pct, 0.25),
    med = median(pos_pct), q75 = quantile(pos_pct, 0.75), q90 = quantile(pos_pct, 0.90),
    .groups = "drop"
  ) |>
  mutate(
    x_pos   = 1:3,
    col     = unname(cols_2b_curves[as.character(grp)]),
    top_lbl = as.character(grp),
    lbl_y   = ifelse(q90 > 60, 99.0, q90 + 1.5),
    lbl_hj  = ifelse(q90 > 60, 1.0, 0.0)
  )

p2b_main <- ggplot() +
  geom_ribbon(
    data = f2b_curves,
    aes(x = cutoff_iu_ml, ymin = ci95_lo_pct, ymax = ci95_hi_pct, group = curve_en, fill = I(rib_fill)),
    alpha = 0.14, show.legend = FALSE
  ) +
  geom_point(
    data = s65_pts,
    aes(x = cutoff_jit, y = pos_pct, fill = era_en, size = pmin(n_num, 1500)),
    alpha = 0.44, shape = 21, colour = "white", stroke = 0.12
  ) +
  geom_line(data = f2b_curves, aes(x = cutoff_iu_ml, y = pred_pos_pct, group = curve_en),
            colour = "white", linewidth = 1.30, alpha = 0.85, show.legend = FALSE) +
  geom_line(data = f2b_curves, aes(x = cutoff_iu_ml, y = pred_pos_pct, colour = curve_en),
            linewidth = 0.86, linetype = "solid", show.legend = FALSE) +
  scale_fill_manual(name = "Era:", values = cols_2b_era) +
  scale_colour_manual(values = cols_2b_curves, guide = "none") +
  scale_size_continuous(range = c(0.80, 2.50), guide = "none") +
  scale_x_log10(breaks = x_brk_2b, labels = as.character(x_brk_2b),
                limits = range(x_brk_2b), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_2b, limits = range(y_brk_2b), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Cutoff (IU/mL or U/mL, log)", y = "Seropositivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, sp_x = 1.0) +
  theme(plot.margin = margin(2.4, 0.8, 2.0, 2.4, unit = "mm")) +
  guides(
    fill = guide_legend(nrow = 1, byrow = TRUE, title.position = "left",
                        override.aes = list(shape = 21, linetype = 0, size = 2.0, alpha = 0.90, colour = "white"))
  )

p2b_strips <- ggplot(marg_2b, aes(x = x_pos)) +
  annotate("rect", xmin = 0.45, xmax = 3.55, ymin = 0, ymax = 100, fill = "#F4F7FA", alpha = 0.94) +
  geom_vline(xintercept = 0.45, colour = nc_pal[["grid_soft"]], linewidth = 0.34) +
  geom_segment(aes(xend = x_pos, y = q10, yend = q90, colour = I(col)),
               linewidth = 0.44, alpha = 0.72) +
  geom_segment(aes(xend = x_pos, y = q25, yend = q75, colour = I(col)),
               linewidth = 1.75) +
  geom_point(aes(y = med, colour = I(col)),
             shape = 21, fill = "white", size = 1.75, stroke = 0.64) +
  geom_text(aes(y = lbl_y, label = top_lbl, colour = I(col), hjust = lbl_hj),
            angle = 90, vjust = 0.5,
            family = nc_font, fontface = "bold", size = 5.5 / ggplot2::.pt) +
  scale_x_continuous(limits = c(0.45, 3.55), breaks = NULL, expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_2b, limits = range(y_brk_2b), expand = c(0, 0)) +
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

p2b <- (p2b_main + p2b_strips) +
  plot_layout(widths = c(3.8, 0.95), guides = "collect") &
  theme(legend.position = "bottom")

# --- Panel 2c: Horizontal Stacked Shapley Variance Decomposition -------------
mr_raw <- nc_read("nc", "u07c_metareg_fixed_cutoff_year.csv") |>
  filter(spec_id %in% c("spec0_full644_4era_baseline",
                        "spec1_fixed_cutoff_100iu_4era",
                        "spec2_fixed_cutoff_40iu_4era"),
         block_key != "TOTAL_FIXED_EFFECTS")

n_all_strata_2c <- mr_raw$n_strata[mr_raw$spec_id == "spec0_full644_4era_baseline"][1]
spec_lvls <- c(
  "Fixed \u226540\n(IU or U/mL)",
  "Fixed \u2265100\n(IU or U/mL)",
  sprintf("All cutoffs\n(%d strata)", n_all_strata_2c)
)
fac_lvls  <- c("Positivity cutoff", "Antigen & kit", "Sampling era", "Age structure")

df_2c <- mr_raw |>
  mutate(
    spec_lbl = factor(recode(spec_id,
                             "spec0_full644_4era_baseline"   = spec_lvls[3],
                             "spec1_fixed_cutoff_100iu_4era" = spec_lvls[2],
                             "spec2_fixed_cutoff_40iu_4era"  = spec_lvls[1]),
                      levels = spec_lvls),
    fac_lbl  = factor(recode(block_key,
                             "cutoff" = fac_lvls[1],
                             "target" = fac_lvls[2],
                             "time"   = fac_lvls[3],
                             "age"    = fac_lvls[4]),
                      levels = fac_lvls),
    sh = shapley_pct_of_r2_m
  ) |>
  arrange(spec_lbl, fac_lbl) |>
  group_by(spec_lbl) |>
  mutate(
    xmax = cumsum(sh),
    xmin = xmax - sh,
    xmid = 0.5 * (xmin + xmax),
    seg_lbl = ifelse(sh >= 20.0, sprintf("%.1f%%", sh), "")
  ) |>
  ungroup()

lab_tot_2c <- df_2c |>
  filter(fac_lbl %in% c("Positivity cutoff", "Antigen & kit")) |>
  group_by(spec_lbl) |>
  summarise(lab_sh = sum(sh), .groups = "drop") |>
  mutate(txt = sprintf("Laboratory: %.1f%%", lab_sh))

cols_2c <- setNames(c("#133C55", "#246B96", "#D49A35", "#9BA7B2"), fac_lvls)
df_2c <- df_2c |> mutate(t_col = nc_contrast_ink(unname(cols_2c[as.character(fac_lbl)])))

p2c <- ggplot(df_2c, aes(y = spec_lbl)) +
  geom_col(aes(x = sh, fill = factor(fac_lbl, levels = rev(fac_lvls))),
           width = 0.54, colour = "white", linewidth = 0.32) +
  geom_text(data = df_2c |> filter(nzchar(seg_lbl)),
            aes(x = xmid, y = spec_lbl, label = seg_lbl, colour = I(t_col)),
            family = nc_font, fontface = "bold", size = 5.6 / ggplot2::.pt) +
  geom_text(data = lab_tot_2c, aes(x = 102.5, y = spec_lbl, label = txt),
            hjust = 0, family = nc_font, fontface = "bold",
            size = 6.0 / ggplot2::.pt, colour = nc_pal[["navy"]]) +
  scale_fill_manual(name = "Source:", values = cols_2c, breaks = fac_lvls) +
  scale_x_continuous(breaks = seq(0, 100, 25), limits = c(0, 144), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = expression("Share of explainable variance ("*italic(R)[m]^2*", %)"), y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 6.0, title_sz = 6.1, sp_x = 0.8) +
  theme(axis.text.y = element_text(size = 6.4, lineheight = 0.90),
        plot.margin = margin(2.4, 3.0, 2.0, 1.8, unit = "mm")) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"))

# --- Panel 2d: Same-Sera Power-Law Cutoff Tail (30 Cohorts, 20 Countries; ex-ED Fig 1a)
el_map_ss <- c(
  "EU18_Pooled_40_59y"        = "Europe (18)",
  "China_11Cohort_Adult"      = "China (11)",
  "Shaanxi_Serion_Calibrated" = "Shaanxi WHO",
  "Shaanxi_Nominal"           = "Shaanxi nominal"
)
elast_ss <- nc_read("fus", "ch4_m1_threshold_elasticity_curves.csv") |>
  filter(cutoff_iu_ml >= 20.0, cutoff_iu_ml <= 125.0) |>
  mutate(lbl = factor(unname(el_map_ss[curve_id]), levels = unname(el_map_ss)))

cohorts_ss <- nc_read("fus", "ch4_m1_multicutoff_30cohorts.csv")
set.seed(20261202)
pts_ss <- bind_rows(
  cohorts_ss |> filter(grepl("欧洲18国", region_group), !is.na(obs_ge50_pct))  |> transmute(cutoff_iu_ml = 50,  pos_pct = obs_ge50_pct,  grp = "Europe"),
  cohorts_ss |> filter(grepl("欧洲18国", region_group), !is.na(obs_ge100_pct)) |> transmute(cutoff_iu_ml = 100, pos_pct = obs_ge100_pct, grp = "Europe"),
  cohorts_ss |> filter(grepl("中国", region_group), !is.na(obs_ge40_pct))     |> transmute(cutoff_iu_ml = 40,  pos_pct = obs_ge40_pct,  grp = "China"),
  cohorts_ss |> filter(grepl("中国", region_group), is.na(obs_ge40_pct), !is.na(obs_ge_low_pct)) |> transmute(cutoff_iu_ml = 30, pos_pct = obs_ge_low_pct, grp = "China"),
  cohorts_ss |> filter(grepl("中国", region_group), !is.na(obs_ge80_pct))     |> transmute(cutoff_iu_ml = 80,  pos_pct = obs_ge80_pct,  grp = "China"),
  cohorts_ss |> filter(grepl("中国", region_group), !is.na(obs_ge100_pct))    |> transmute(cutoff_iu_ml = 100, pos_pct = obs_ge100_pct, grp = "China")
) |>
  filter(pos_pct > 0) |>
  mutate(x_jit = cutoff_iu_ml * exp(runif(n(), -0.022, 0.022)))

col_ss <- setNames(c("#143D66", "#2E8540", "#C96A1B", "#9E4777"), unname(el_map_ss))
x_brk_ss <- c(20, 35, 60, 100, 125)
y_brk_ss <- c(0.1, 0.3, 1, 3, 10, 40)

p2ss <- ggplot() +
  geom_ribbon(
    data = elast_ss,
    aes(x = cutoff_iu_ml, ymin = pos_ci_lo_pct, ymax = pos_ci_hi_pct, fill = lbl),
    alpha = 0.13, show.legend = FALSE
  ) +
  geom_point(data = pts_ss, aes(x = x_jit, y = pos_pct, shape = grp),
             size = 1.40, colour = "#53626E", fill = "white", alpha = 0.65, stroke = 0.44, show.legend = FALSE) +
  geom_line(data = elast_ss, aes(x = cutoff_iu_ml, y = pos_pred_pct, colour = lbl),
            linewidth = 0.88, linetype = "solid") +
  scale_colour_manual(name = "Cohort:", values = col_ss) +
  scale_fill_manual(values = col_ss) +
  scale_shape_manual(values = c("Europe" = 16, "China" = 21)) +
  scale_x_log10(breaks = x_brk_ss, labels = as.character(x_brk_ss),
                limits = range(x_brk_ss), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_ss, labels = c("0.1", "0.3", "1", "3", "10", "40"),
                limits = range(y_brk_ss), expand = c(0, 0)) +
  labs(x = "Cutoff c (WHO IU/mL, log), same sera", y = expression(italic(P)*"("*italic(C) >= italic(c)*") (%, log)")) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 6.0, title_sz = 6.1, sp_x = 0.9) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"))


# --- Panel 2e: Lifespan Undetectable Anti-PT IgG (<5 IU/mL) ------------------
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

lvls_2d  <- c("Pre-2023", "2023\u20132025", "Cohort waning")
cols_2d  <- setNames(c("#46589C", "#E07A5F", "#658B38"), lvls_2d)

ribs_2d <- bind_rows(c_base, c_resurg) |>
  mutate(rib_fill = unname(cols_2d[curve_type]))

lines_2d <- bind_rows(c_base |> select(curve_type, age_years, pct_val),
                      c_resurg |> select(curve_type, age_years, pct_val),
                      s3_coh) |>
  mutate(curve_type = factor(curve_type, levels = lvls_2d))

pts_2d <- bind_rows(
  strata_m1 |> filter(age_mid <= 60, has_direct_obs_lt5) |>
    transmute(age_mid, y_val = obs_lt5_pct, eff_n,
              pt_grp = ifelse(epi_phase == "Resurgence_2023_2025", "Surge", "Baseline")),
  strata_m1 |> filter(age_mid <= 60, !has_direct_obs_lt5) |>
    transmute(age_mid, y_val = pred_lt5_pct, eff_n, pt_grp = "Latent")
) |> mutate(pt_grp = factor(pt_grp, levels = c("Baseline", "Surge", "Latent")))

x_brk_2d <- c(0, 2, 6, 14, 25, 40, 60)
y_brk_2d <- seq(0, 100, 25)

p2d <- ggplot() +
  annotate("rect", xmin = 6, xmax = 15, ymin = 0, ymax = 100, fill = nc_pal[["tint_warm"]], alpha = 0.52) +
  geom_ribbon(data = ribs_2d, aes(x = age_years, ymin = ci_lo, ymax = ci_hi, group = curve_type, fill = I(rib_fill)),
              alpha = 0.14, show.legend = FALSE) +
  geom_point(
    data = pts_2d,
    aes(x = age_mid, y = y_val, shape = pt_grp, fill = pt_grp, size = pmin(eff_n, 1500)),
    colour = nc_pal[["ink"]], alpha = 0.74, stroke = 0.36, show.legend = FALSE
  ) +
  geom_line(data = lines_2d, aes(x = age_years, y = pct_val, colour = curve_type, linewidth = curve_type), linetype = "solid") +
  annotate("text", x = 10.0, y = 8.5, label = "School-age gap\n(>60% pre-2023)",
           family = nc_font, fontface = "bold", size = 5.6 / ggplot2::.pt,
           colour = "#8A5412", lineheight = 0.88) +
  scale_colour_manual(name = "Trajectory:", values = cols_2d) +
  scale_linewidth_manual(values = setNames(c(0.88, 0.86, 0.76), lvls_2d), guide = "none") +
  scale_shape_manual(values = c("Baseline" = 21, "Surge" = 24, "Latent" = 21)) +
  scale_fill_manual(values = c("Baseline" = "#46589C", "Surge" = "#E07A5F", "Latent" = "white")) +
  scale_size_continuous(range = c(0.85, 2.35), guide = "none") +
  scale_x_sqrt(breaks = x_brk_2d, labels = as.character(x_brk_2d),
               limits = range(x_brk_2d), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_2d, limits = range(y_brk_2d), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Age (years, square-root scale)", y = "Undetectable <5 IU/mL (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, sp_x = 1.0) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Assemble Asymmetric 24-Column Wide Mosaic & Export ----------------------
fig2_full <- nc_mosaic(
  panels = list(a = p2a, b = p2b, c = p2c, d = p2ss, e = p2d),
  design = c(
    area(1, 1, 1, 10), area(1, 11, 1, 24),
    area(2, 1, 2, 9),  area(2, 10, 2, 16), area(2, 17, 2, 24)
  ),
  free_types = c("panel", "panel", "panel", "panel", "label"),
  heights    = c(1.00, 1.00)
)

nc_save_figure(fig2_full, "Fig2_Global_Inequity_Assay_Gaps", width_mm = 236, height_mm = 150)
