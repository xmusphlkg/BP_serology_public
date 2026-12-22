#!/usr/bin/env Rscript
# ==============================================================================
# Main Figure 1 (result-first headline): Under current serosurveillance, an
# effective pertussis booster reform would appear to be failing.
#   a  Post-pandemic multi-country waves and China's 2025 booster (1-row legend)
#   b  Health impact vs raw cross-sectional serology under China's 2025 schedule
#   c  Reported 5–9-year incidence change, false surge, and bias across designs
#   d  Quantitative distortion ledger across assay, wave, booster, and corrected
# (236 x 134 mm; minimal text, no panel subtitles, full words without abbreviations)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

who_df   <- nc_read("tab", "nc_extval_who_jrf_resurgence_collapse_2016_2025.csv")
r9_all   <- nc_read("nc", "u07d_ridge9_schedule_and_inversion.csv")
r9_r1    <- r9_all |> filter(rank_profiled == 1)
stopifnot(nrow(r9_all) == 9L, nrow(r9_r1) == 1L)
pwr_cop  <- nc_read("nc", "u07d_copurified_osse_power.csv")
pwr_cmp  <- nc_read("nc", "u07d_rank1_component_osse_power.csv")
acc_cop  <- nc_read("nc", "u07d_copurified_osse_accuracy.csv")
acc_cmp  <- nc_read("nc", "u07d_rank1_component_osse_accuracy.csv")
coh30    <- nc_read("fus", "ch4_m1_multicutoff_30cohorts.csv")
u02_grid <- nc_read("nc", "u02_orthogonal_4d_grid_results.csv")
u01_bm   <- nc_read("nc", "u01_estimator_benchmark_by_epoch_age.csv")

rank1_id  <- "Rank1_Global_MLE_dr80_eta0.95_psi1.00"
col_good  <- "#2E7D5B"   # health benefit / corrected surveillance
col_bad   <- "#C0392B"   # serological inflation / single-cutoff distortion
col_mid   <- "#246B96"   # epidemic waves
col_warn  <- "#B58122"   # multi-bin or deconvolution cross-sectional
col_assay <- "#76549A"   # assay cutoff distortion

fmt_zero_signed <- function(x) ifelse(x == 0, "0", nc_signed(x, 0, ""))

# --- Panel 1a: Multi-Country Post-Pandemic Waves Indexed to 2019 (= 1) -------
who_long <- who_df |>
  select(iso3, country, cases_2018:cases_2025) |>
  pivot_longer(cols = starts_with("cases_"), names_to = "yr_col", values_to = "cases") |>
  mutate(year = as.integer(sub("cases_", "", yr_col))) |>
  select(iso3, country, year, cases) |>
  filter(!is.na(cases))

# Japan's missing 2022–2023 WHO JRF cells from official NESID totals & 2026 IDWR collapse
jpn_extra <- tibble(iso3 = "JPN", country = "Japan", year = c(2022L, 2023L, 2026L),
                    cases = c(505, 860, 5206))

waves_1a <- bind_rows(who_long, jpn_extra) |>
  group_by(iso3) |>
  mutate(base_2019 = cases[year == 2019L][1],
         rel_idx   = pmax(cases / base_2019, 0.008)) |>
  ungroup() |>
  arrange(iso3, year) |>
  mutate(grp = factor(case_when(iso3 == "CHN" ~ "China",
                                iso3 == "NLD" ~ "Netherlands",
                                iso3 == "JPN" ~ "Japan",
                                TRUE          ~ "12 other countries"),
                      levels = c("China", "Netherlands", "Japan", "12 other countries")))

bg_1a <- waves_1a |> filter(grp == "12 other countries")
hi_1a <- waves_1a |> filter(grp != "12 other countries")
x_brk_1a <- c(2018, 2020, 2022, 2024, 2026)
y_brk_1a <- c(0.01, 0.1, 1, 10, 100)

p1a <- ggplot() +
  annotate("rect", xmin = 2020.0, xmax = 2022.5, ymin = min(y_brk_1a), ymax = max(y_brk_1a),
           fill = nc_pal[["tint_blue"]], alpha = 0.65) +
  annotate("rect", xmin = 2022.5, xmax = 2024.8, ymin = min(y_brk_1a), ymax = max(y_brk_1a),
           fill = nc_pal[["tint_red"]], alpha = 0.50) +
  annotate("rect", xmin = 2024.8, xmax = 2026.2, ymin = min(y_brk_1a), ymax = max(y_brk_1a),
           fill = nc_pal[["tint_grn"]], alpha = 0.55) +
  geom_hline(yintercept = 1.0, colour = "#A8B5BF", linewidth = 0.36, linetype = "dashed") +
  geom_vline(xintercept = 2025.0, colour = col_good, linewidth = 0.55, linetype = "dotted") +
  geom_line(data = bg_1a, aes(x = year, y = rel_idx, group = iso3, colour = grp),
            linewidth = 0.32, alpha = 0.52) +
  geom_line(data = hi_1a, aes(x = year, y = rel_idx, group = iso3, colour = grp), linewidth = 0.92) +
  geom_point(data = hi_1a, aes(x = year, y = rel_idx, colour = grp, shape = grp),
             size = 1.50, fill = "white", stroke = 0.50) +
  annotate("text", x = 2021.25, y = 64, label = "Suppression", family = nc_font, fontface = "bold",
           size = 5.8 / ggplot2::.pt, colour = nc_pal[["navy"]]) +
  annotate("text", x = 2023.65, y = 64, label = "Surge", family = nc_font, fontface = "bold",
           size = 5.8 / ggplot2::.pt, colour = "#A62639") +
  annotate("text", x = 2025.55, y = 64, label = "Collapse", family = nc_font, fontface = "bold",
           size = 5.8 / ggplot2::.pt, colour = col_good) +
  annotate("text", x = 2024.82, y = 0.019, label = "China 2025\nbooster", hjust = 1,
           family = nc_font, fontface = "bold", size = 5.6 / ggplot2::.pt,
           colour = col_good, lineheight = 0.90) +
  scale_colour_manual(name = NULL, breaks = c("China", "Netherlands", "Japan", "12 other countries"),
                      values = c("China" = "#A62639", "Netherlands" = "#246B96",
                                 "Japan" = "#5B3E96", "12 other countries" = "#9AA7B2")) +
  scale_shape_manual(name = NULL, breaks = c("China", "Netherlands", "Japan", "12 other countries"),
                     values = c("China" = 16, "Netherlands" = 21, "Japan" = 17, "12 other countries" = NA)) +
  scale_x_continuous(breaks = x_brk_1a, limits = c(2017.8, 2026.2), expand = c(0, 0)) +
  scale_y_log10(breaks = y_brk_1a, labels = c("0.01", "0.1", "1", "10", "100"),
                limits = range(y_brk_1a), expand = c(0, 0)) +
  labs(x = "Calendar year", y = "Cases relative to 2019 (ratio, log)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 6.1, title_sz = 6.1, sp_x = 0.9) +
  guides(colour = guide_legend(nrow = 1, byrow = TRUE,
                               override.aes = list(shape = c(16, 21, 17, NA),
                                                   linewidth = c(0.92, 0.92, 0.92, 0.45),
                                                   alpha = c(1, 1, 1, 0.8), fill = "white")),
         shape = "none")

# --- Panel 1b: Health Impact vs Raw Cross-Sectional Serology -----------------
nat_chg    <- (r9_all$p100_5_9y_s1_nat_pct / r9_all$p100_5_9y_s0_nat_pct - 1) * 100
nat_chg_r1 <- (r9_r1$p100_5_9y_s1_nat_pct  / r9_r1$p100_5_9y_s0_nat_pct  - 1) * 100

row_b <- function(lbl, dom, mle, vec, y_pos) {
  tibble(lbl = lbl, dom = dom, mle = mle, lo = min(vec), hi = max(vec), y_pos = y_pos)
}

b_df <- bind_rows(
  row_b("<1-year hospitalizations",            "True impact (2025\u20132032)",  -r9_r1$hosp_lt1y_red_pct,  -r9_all$hosp_lt1y_red_pct,  9.55),
  row_b("0\u20132-month hospitalizations",    "True impact (2025\u20132032)",  -r9_r1$hosp_0_2m_red_pct,  -r9_all$hosp_0_2m_red_pct,  8.55),
  row_b("5\u20139-year symptomatic cases",    "True impact (2025\u20132032)",  -r9_r1$sym_5_9y_red_pct,   -r9_all$sym_5_9y_red_pct,   7.55),
  row_b("0\u20132-month infections",          "True impact (2025\u20132032)",  -r9_r1$inf_0_2m_red_pct,   -r9_all$inf_0_2m_red_pct,   6.55),
  row_b("5\u20139-year infections",           "True impact (2025\u20132032)",  -r9_r1$inf_5_9y_red_pct,   -r9_all$inf_5_9y_red_pct,   5.55),
  row_b("Infection-derived \u2265100 IU/mL",  "True impact (2025\u20132032)",   nat_chg_r1,                nat_chg,                    4.55),
  row_b("Raw \u2265100 IU/mL (co-purified)",  "Raw serology (2027\u20132032)",  r9_r1$copur_p100_raw_chg_pct, r9_all$copur_p100_raw_chg_pct, 3.00),
  row_b("Raw \u226540 IU/mL (co-purified)",   "Raw serology (2027\u20132032)",  r9_r1$copur_p40_raw_chg_pct,  r9_all$copur_p40_raw_chg_pct,  2.00),
  row_b("Raw \u2265100 IU/mL (component)",    "Raw serology (2027\u20132032)",  r9_r1$comp_p100_raw_chg_pct,  r9_all$comp_p100_raw_chg_pct,  1.00)
) |>
  mutate(
    dom   = factor(dom, levels = c("True impact (2025\u20132032)",
                                   "Raw serology (2027\u20132032)")),
    txt   = nc_signed(mle, digits = 1),
    x_txt = ifelse(mle < 0, pmin(mle, lo) - 1.3, pmax(mle, hi) + 1.3),
    hj    = ifelse(mle < 0, 1, 0)
  )

x_brk_1b <- c(-20, -10, 0, 10, 20, 30, 40, 50, 60)
stopifnot(all(b_df$lo > -27), all(b_df$hi < 56))

p1b <- ggplot(b_df, aes(y = y_pos)) +
  annotate("rect", xmin = -Inf, xmax = 0, ymin = -Inf, ymax = Inf, fill = nc_pal[["tint_grn"]], alpha = 0.55) +
  annotate("rect", xmin = 0, xmax = Inf, ymin = -Inf, ymax = Inf, fill = nc_pal[["tint_red"]], alpha = 0.55) +
  geom_hline(yintercept = 3.78, colour = nc_pal[["slate"]], linewidth = 0.36, linetype = "dashed") +
  geom_col(aes(x = mle, fill = dom), width = 0.64, alpha = 0.90, orientation = "y") +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.26, linewidth = 0.40,
                colour = nc_pal[["ink"]]) +
  geom_vline(xintercept = 0, colour = nc_pal[["ink"]], linewidth = 0.44) +
  geom_text(aes(x = x_txt, label = txt, hjust = hj, colour = dom), family = nc_font,
            fontface = "bold", size = 5.9 / ggplot2::.pt, show.legend = FALSE) +
  annotate("text", x = -1.2, y = 10.55, label = "\u2190 Health benefit", hjust = 1, vjust = 0.5,
           family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt, colour = col_good) +
  annotate("text", x = 1.4, y = 10.55, label = "Apparent failure \u2192", hjust = 0, vjust = 0.5,
           family = nc_font, fontface = "bold", size = 6.0 / ggplot2::.pt, colour = col_bad) +
  scale_fill_manual(name = NULL,
                    values = c("True impact (2025\u20132032)" = col_good,
                               "Raw serology (2027\u20132032)" = col_bad)) +
  scale_colour_manual(values = c("True impact (2025\u20132032)" = col_good,
                                 "Raw serology (2027\u20132032)" = col_bad),
                      guide = "none") +
  scale_x_continuous(breaks = x_brk_1b, labels = fmt_zero_signed(x_brk_1b),
                     limits = c(-28, 66), expand = c(0, 0)) +
  scale_y_continuous(breaks = b_df$y_pos, labels = b_df$lbl, limits = c(0.35, 11.15), expand = c(0, 0)) +
  labs(x = "Change under 2025 schedule (%)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.4, txt_sz = 6.1, title_sz = 6.1, sp_x = 1.4) +
  guides(fill = guide_legend(nrow = 1))

# --- Panel 1c: Surveillance Design Comparison (300 Blinded Trials) -----------
design_map <- tribble(
  ~src,  ~design,                              ~lbl,                                    ~tier,
  "cmp", "D1_single_cutoff_100_xsec",          "Single \u2265100 (component)",          "Single cutoff",
  "cop", "D1_ge40_single_cutoff_40_xsec",      "Single \u226540 (co-purified)",         "Single cutoff",
  "cop", "D1_single_cutoff_100_xsec",          "Single \u2265100 (co-purified)",        "Single cutoff",
  "cop", "D2_multicutoff_4bin_xsec",           "Four-bin (co-purified)",                "Multi-bin or deconvolution",
  "cop", "D3_repeat_xsec_lagrangian_deconv",   "Volterra deconvolution (co-purified)",  "Multi-bin or deconvolution",
  "cop", "D4_paired_12m_dual_marker",          "12-month paired sera",                  "Screened paired",
  "cop", "D4b_paired_12m_equal_assay_cost",    "Equal-draw paired sera",                "Screened paired"
)

pwr_all <- bind_rows(pwr_cop |> mutate(src = "cop"), pwr_cmp |> mutate(src = "cmp")) |>
  filter(param_set == rank1_id, target_stratum == "policy_effect_5_9y_2027_2032")
acc_all <- bind_rows(acc_cop |> mutate(src = "cop"), acc_cmp |> mutate(src = "cmp")) |>
  filter(param_set == rank1_id, target_stratum == "child_5_9y",
         schedule_arm == "S1", eval_window == "full_horizon_2025_2032")

c_df <- design_map |>
  left_join(pwr_all, by = c("src", "design")) |>
  left_join(acc_all |> select(src, design, sample_size_N, rel_bias_pct),
            by = c("src", "design", "sample_size_N")) |>
  mutate(
    rep_chg = -est_reduction_median_pct,
    lbl  = factor(lbl, levels = rev(design_map$lbl)),
    tier = factor(tier, levels = c("Single cutoff", "Multi-bin or deconvolution", "Screened paired"))
  )
stopifnot(nrow(c_df) == 28L, all(!is.na(c_df$rep_chg)), all(!is.na(c_df$rel_bias_pct)))

true_chg <- -unique(round(c_df$true_reduction_pct, 6))
stopifnot(length(true_chg) == 1L)

c_rng <- c_df |>
  group_by(lbl, tier) |>
  summarise(lo = min(rep_chg), hi = max(rep_chg), .groups = "drop")

c_n1000 <- c_df |>
  filter(sample_size_N == 1000) |>
  transmute(
    lbl, tier, rep_chg,
    fa_lbl   = sprintf("%.0f%%", false_alarm_significant_increase_pct),
    bias_lbl = nc_signed(rel_bias_pct, digits = 0)
  ) |>
  left_join(c_rng, by = c("lbl", "tier"))

tier_cols <- c("Single cutoff" = col_bad,
               "Multi-bin or deconvolution" = col_warn,
               "Screened paired" = col_good)

x_brk_1c <- c(-20, 0, 20, 40, 60)
p1c <- ggplot(c_n1000, aes(y = lbl)) +
  annotate("rect", xmin = -20, xmax = 0, ymin = -Inf, ymax = Inf, fill = nc_pal[["tint_grn"]], alpha = 0.45) +
  annotate("rect", xmin = 0, xmax = 63, ymin = -Inf, ymax = Inf, fill = nc_pal[["tint_red"]], alpha = 0.48) +
  geom_hline(yintercept = 4.5, colour = nc_pal[["rule"]], linewidth = 0.30, linetype = "dotted") +
  geom_hline(yintercept = 2.5, colour = nc_pal[["rule"]], linewidth = 0.30, linetype = "dotted") +
  geom_vline(xintercept = 0, colour = nc_pal[["muted"]], linewidth = 0.34) +
  geom_vline(xintercept = true_chg, colour = nc_pal[["ink"]], linewidth = 0.55, linetype = "dashed") +
  geom_segment(aes(x = 0, xend = rep_chg, yend = lbl, colour = tier), linewidth = 1.65, alpha = 0.65) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.22,
                linewidth = 0.42, colour = nc_pal[["ink"]]) +
  geom_point(aes(x = rep_chg, fill = tier), shape = 21, size = 2.45,
             colour = nc_pal[["ink"]], stroke = 0.45) +
  annotate("text", x = true_chg + 1.4, y = 7.72,
           label = sprintf("\u2190 True %s", nc_signed(true_chg, 1)),
           hjust = 0, vjust = 0.5, family = nc_font, fontface = "bold",
           size = 5.7 / ggplot2::.pt, colour = nc_pal[["ink"]]) +
  annotate("text", x = 71.5, y = 7.72, label = "False\nsurge",
           hjust = 0.5, vjust = 0.5, family = nc_font, fontface = "bold",
           size = 5.3 / ggplot2::.pt, colour = nc_pal[["slate"]], lineheight = 0.88) +
  annotate("text", x = 88.5, y = 7.72, label = "Incidence\nbias",
           hjust = 0.5, vjust = 0.5, family = nc_font, fontface = "bold",
           size = 5.3 / ggplot2::.pt, colour = nc_pal[["slate"]], lineheight = 0.88) +
  geom_text(aes(x = 71.5, label = fa_lbl, colour = tier), hjust = 0.5,
            family = nc_font, fontface = "bold", size = 5.7 / ggplot2::.pt, show.legend = FALSE) +
  geom_text(aes(x = 88.5, label = bias_lbl, colour = tier), hjust = 0.5,
            family = nc_font, fontface = "bold", size = 5.7 / ggplot2::.pt, show.legend = FALSE) +
  scale_colour_manual(name = NULL, values = tier_cols, guide = "none") +
  scale_fill_manual(name = NULL, values = tier_cols) +
  scale_x_continuous(breaks = x_brk_1c, labels = fmt_zero_signed(x_brk_1c),
                     limits = c(-20, 97), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = c(0.60, 1.40))) +
  labs(x = "Reported 5\u20139-year incidence change, 2027\u20132032 (%)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 6.0, title_sz = 6.0, sp_x = 0.9) +
  guides(fill = guide_legend(nrow = 1, override.aes = list(size = 2.3)))

# --- Panel 1d: Distortion Ledger (Estimated-to-True Ratio, Log) --------------
ridge_9 <- u02_grid |> filter(kernel == "serion_2008", delta_ll_profiled >= -3.0)
stopifnot(nrow(ridge_9) == 9L)
same_sera <- coh30 |> filter(!is.na(inflation_40_vs_100))
stopifnot(nrow(same_sera) == 30L)

acc_full <- function(acc, des) acc |>
  filter(param_set == rank1_id, target_stratum == "child_5_9y", schedule_arm == "S1",
         eval_window == "full_horizon_2025_2032", design == des) |>
  transmute(ratio = 1 + rel_bias_pct / 100)

e5 <- u01_bm |> filter(stratum == "all_ages", estimator == "E5_lagrangian_blind_epistemic")
stopifnot(nrow(e5) >= 4L)

d_pts <- bind_rows(
  tibble(layer = "Assay",     row = "40 versus 100 IU/mL, same sera",    ratio = same_sera$inflation_40_vs_100),
  tibble(layer = "Waves",     row = "Static formula, 2021 trough",       ratio = ridge_9$hysteresis_D_2021_trough),
  tibble(layer = "Waves",     row = "Static formula, 2024 peak",         ratio = ridge_9$hysteresis_D_2024_peak),
  tibble(layer = "Waves",     row = "Static formula, 2025 collapse",     ratio = ridge_9$hysteresis_D_2025_hangover),
  acc_full(acc_cop, "D1_single_cutoff_100_xsec") |> mutate(layer = "Booster", row = "Single \u2265100, co-purified booster"),
  acc_full(acc_cmp, "D1_single_cutoff_100_xsec") |> mutate(layer = "Booster", row = "Single \u2265100, component booster"),
  tibble(layer = "Corrected", row = "Birth-cohort filter, blind priors", ratio = e5$fold_ratio_est_over_true),
  bind_rows(acc_full(acc_cop, "D4_paired_12m_dual_marker"), acc_full(acc_cmp, "D4_paired_12m_dual_marker")) |>
    mutate(layer = "Corrected", row = "12-month screened paired sera")
)

row_coords <- tribble(
  ~layer,      ~row,                                    ~y_pos,
  "Assay",     "40 versus 100 IU/mL, same sera",        9.35,
  "Waves",     "Static formula, 2021 trough",           7.90,
  "Waves",     "Static formula, 2024 peak",             6.90,
  "Waves",     "Static formula, 2025 collapse",         5.90,
  "Booster",   "Single \u2265100, co-purified booster", 4.45,
  "Booster",   "Single \u2265100, component booster",   3.45,
  "Corrected", "Birth-cohort filter, blind priors",     2.00,
  "Corrected", "12-month screened paired sera",         1.00
)

d_pts <- d_pts |>
  left_join(row_coords, by = c("layer", "row")) |>
  mutate(layer = factor(layer, levels = c("Assay", "Waves", "Booster", "Corrected")))

d_sum <- d_pts |>
  group_by(layer, row, y_pos) |>
  summarise(med = median(ratio), lo = min(ratio), hi = max(ratio), .groups = "drop") |>
  mutate(
    dg  = ifelse(hi / lo < 1.05 | hi < 1.2, 2L, 1L),
    lbl = sprintf("%.*f\u2013%.*f\u00d7", dg, lo, dg, hi),
    lbl = ifelse(layer == "Assay", sprintf("%.2f\u00d7", med), lbl)
  )
stopifnot(abs(d_sum$med[d_sum$layer == "Assay"] - 3.56) < 0.01)

layer_cols <- c("Assay" = col_assay, "Waves" = col_mid, "Booster" = col_bad, "Corrected" = col_good)

x_brk_1d <- c(0.25, 0.5, 1, 2, 4, 8, 16)
set.seed(20261222)
p1d <- ggplot(d_pts, aes(y = y_pos)) +
  annotate("rect", xmin = 0.8, xmax = 1.25, ymin = -Inf, ymax = Inf, fill = nc_pal[["tint_grn"]], alpha = 0.85) +
  geom_hline(yintercept = c(8.62, 5.18, 2.72), colour = nc_pal[["rule"]], linewidth = 0.32, linetype = "dashed") +
  geom_vline(xintercept = 1, colour = nc_pal[["ink"]], linewidth = 0.48, linetype = "dashed") +
  geom_segment(data = d_sum, aes(x = 1, xend = med, y = y_pos, yend = y_pos, colour = layer),
               linewidth = 1.75, alpha = 0.55) +
  geom_linerange(data = d_sum, aes(xmin = lo, xmax = hi, colour = layer), linewidth = 2.4, alpha = 0.28) +
  geom_point(aes(x = ratio, colour = layer), position = position_jitter(width = 0, height = 0.13),
             size = 0.90, alpha = 0.72) +
  geom_point(data = d_sum, aes(x = med, fill = layer), shape = 23, size = 2.25,
             colour = nc_pal[["ink"]], stroke = 0.45) +
  geom_text(data = d_sum, aes(x = 18.0, label = lbl, colour = layer), hjust = 0,
            family = nc_font, fontface = "bold", size = 5.7 / ggplot2::.pt, show.legend = FALSE) +
  annotate("text", x = 0.84, y = 10.38, label = "\u2190 Missed", hjust = 1, vjust = 0.5,
           family = nc_font, fontface = "bold", size = 5.8 / ggplot2::.pt, colour = col_mid) +
  annotate("text", x = 1.24, y = 10.38, label = "Inflated \u2192", hjust = 0, vjust = 0.5,
           family = nc_font, fontface = "bold", size = 5.8 / ggplot2::.pt, colour = col_bad) +
  scale_colour_manual(values = layer_cols, guide = "none") +
  scale_fill_manual(name = NULL, values = layer_cols,
                    labels = c("Assay", "Waves", "Booster", "Corrected")) +
  scale_x_log10(breaks = x_brk_1d, labels = c("0.25", "0.5", "1", "2", "4", "8", "16"),
                limits = c(0.18, 56), expand = c(0, 0)) +
  scale_y_continuous(breaks = row_coords$y_pos, labels = row_coords$row,
                     limits = c(0.45, 10.95), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Estimated-to-true ratio (log)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 6.0, title_sz = 6.0, sp_x = 1.1) +
  guides(fill = guide_legend(nrow = 1, override.aes = list(shape = 23, size = 2.2, colour = nc_pal[["ink"]])))

# --- Assemble & Export -------------------------------------------------------
fig1_full <- nc_mosaic(
  panels = list(a = p1a, b = p1b, c = p1c, d = p1d),
  design = c(area(1, 1, 1, 11), area(1, 12, 1, 24),
             area(2, 1, 2, 13), area(2, 14, 2, 24)),
  free_types = c("panel", "panel", "panel", "panel"),
  heights = c(1.0, 1.02)
)

nc_save_figure(fig1_full, "Fig1_Booster_Paradox_Headline", width_mm = 236, height_mm = 134)
