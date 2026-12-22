#!/usr/bin/env Rscript
# ==============================================================================
# Extended Data Figure 7: 66-Regime Operating-Boundary Stress Tests for 12-Month
#                         Paired-Sera Cohorts Across Silent-Boosting IgA Reactivity,
#                         Prior Mismatch & Vaccine-Screening Protocols
#                         (228 x 112 mm; 2 panels a–b)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u07e_iga <- nc_read("nc", "u07e_rank1_iga_prior_sensitivity_sweep.csv")
u07e_fwd <- nc_read("nc", "u07e_rank1_forward_2025_2032_trajectories.csv")
r9_all   <- nc_read("nc", "u07d_ridge9_schedule_and_inversion.csv")
r9_r1    <- r9_all |> filter(rank_profiled == 1)
stopifnot(nrow(r9_all) == 9L, nrow(r9_r1) == 1L)

# --- Panel a (new): 2025–2032 Booster Trajectories (ex-Fig 6a)
lvls_6a <- c("Pre-2025", "2025 (component)", "2025 (co-purified)", "Natural-only")
f6_59 <- u07e_fwd |>
  filter(age_key == "child_5_9y", year >= 2025) |>
  mutate(arm_lbl = factor(ifelse(grepl("S0", schedule_arm), "Pre-2025", "2025 (component)"),
                          levels = lvls_6a))

f6a_lvls <- c("True infections (per 1,000 per year)", "Raw \u2265100 IU/mL (%)")

s0_copur_27_32 <- mean((f6_59 |> filter(grepl("S0", schedule_arm), year >= 2027, year <= 2032))$p100_copurified_raw_pct)
s1_copur_27_32 <- mean((f6_59 |> filter(grepl("S1", schedule_arm), year >= 2027, year <= 2032))$p100_copurified_raw_pct)
s1_comp_27_32  <- mean((f6_59 |> filter(grepl("S1", schedule_arm), year >= 2027, year <= 2032))$p100_raw_with_vax_pct)
stopifnot(abs(s0_copur_27_32 - r9_r1$copur_p100_s0_raw_pct[1]) < 1e-6)
stopifnot(abs(s1_copur_27_32 - r9_r1$copur_p100_s1_raw_pct[1]) < 1e-6)
stopifnot(abs(s1_comp_27_32  - r9_r1$comp_p100_s1_raw_pct[1])  < 1e-6)

f6a_long <- bind_rows(
  f6_59 |> transmute(year, arm_lbl, panel = f6a_lvls[1], val = true_inf_rate_100k / 100.0),
  f6_59 |> filter(grepl("S0", schedule_arm)) |>
    transmute(year, arm_lbl = factor("Pre-2025", levels = lvls_6a),
              panel = f6a_lvls[2], val = p100_copurified_raw_pct),
  f6_59 |> filter(grepl("S1", schedule_arm)) |>
    transmute(year, arm_lbl = factor("2025 (component)", levels = lvls_6a),
              panel = f6a_lvls[2], val = p100_raw_with_vax_pct),
  f6_59 |> filter(grepl("S1", schedule_arm)) |>
    transmute(year, arm_lbl = factor("2025 (co-purified)", levels = lvls_6a),
              panel = f6a_lvls[2], val = p100_copurified_raw_pct),
  f6_59 |> filter(grepl("S1", schedule_arm)) |>
    transmute(year, arm_lbl = factor("Natural-only", levels = lvls_6a),
              panel = f6a_lvls[2], val = p100_natural_only_pct)
) |> mutate(panel = factor(panel, levels = f6a_lvls))

vax_wedge <- f6_59 |>
  filter(grepl("S1", schedule_arm)) |>
  transmute(year, panel = factor(f6a_lvls[2], levels = f6a_lvls),
            p_nat = p100_natural_only_pct, p_raw = p100_raw_with_vax_pct)

x_brk_6a <- 2025:2032
f6a_bg   <- tibble(panel = factor(f6a_lvls, levels = f6a_lvls), ymax = c(80, 10))

p8traj <- ggplot(f6a_long, aes(x = year, y = val, colour = arm_lbl, linetype = arm_lbl)) +
  geom_rect(data = f6a_bg, aes(xmin = 2026.8, xmax = max(x_brk_6a), ymin = 0, ymax = ymax),
            inherit.aes = FALSE, fill = nc_pal[["tint_warm"]], alpha = 0.62) +
  geom_ribbon(data = vax_wedge, aes(x = year, ymin = p_nat, ymax = p_raw),
              inherit.aes = FALSE, fill = "#D96B27", alpha = 0.20) +
  geom_line(linewidth = 0.78) +
  geom_point(data = f6a_long |> filter(arm_lbl %in% c("Pre-2025", "2025 (component)", "2025 (co-purified)")),
             aes(shape = arm_lbl), size = 1.30, fill = "white", stroke = 0.46) +
  facet_wrap(~ panel, ncol = 1, scales = "free_y") +
  scale_colour_manual(name = "Schedule:", values = c("Pre-2025"           = "#5A6570",
                                                     "2025 (component)"   = "#D96B27",
                                                     "2025 (co-purified)" = "#246B96",
                                                     "Natural-only"       = "#265C42")) +
  scale_linetype_manual(name = "Schedule:", values = c("Pre-2025"           = "solid",
                                                       "2025 (component)"   = "solid",
                                                       "2025 (co-purified)" = "dashed",
                                                       "Natural-only"       = "solid")) +
  scale_shape_manual(name = "Schedule:", values = c("Pre-2025"           = 16,
                                                    "2025 (component)"   = 24,
                                                    "2025 (co-purified)" = 22,
                                                    "Natural-only"       = NA)) +
  scale_x_continuous(breaks = x_brk_6a, limits = range(x_brk_6a), expand = c(0, 0)) +
  scale_y_continuous(breaks = function(lims) if (max(lims, na.rm = TRUE) > 20) seq(0, 80, 20) else seq(0, 10, 2),
                     expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Projection year", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.2, txt_sz = 5.9, title_sz = 6.0, sp_x = 0.9) +
  theme(strip.text = element_text(face = "bold", margin = margin(1.2, 2, 1.2, 2)),
        panel.spacing = grid::unit(1.4, "mm"),
        legend.spacing.y = grid::unit(0.15, "mm")) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE, title.position = "left",
                               override.aes = list(shape    = c(16, 24, 22, NA),
                                                   linetype = c("solid", "solid", "dashed", "solid"),
                                                   fill     = "white")),
         linetype = "none",
         shape    = "none")



pal_fn_8 <- scales::gradient_n_pal(
  colours = c("#2A8277", "#6FB1A5", "#E9F0EC", "#E8B19D", "#C44E3A"),
  values  = scales::rescale(c(0, 12, 24, 50, 90))
)

fill_scale_8 <- scale_fill_gradientn(
  colours = c("#2A8277", "#6FB1A5", "#E9F0EC", "#E8B19D", "#C44E3A"),
  values  = scales::rescale(c(0, 12, 24, 50, 90)),
  limits  = c(0, 90), breaks = c(0, 20, 45, 90), labels = c("0", "20", "45", "\u226590"),
  name    = "|Relative bias| (%):"
)

# --- Panel b (former a): IgA Reactivity x Kinetic Prior Mismatch (Full 1.0N & Equal 0.5N at N=5,000)
iga_mat <- u07e_iga |>
  filter(design %in% c("D4_paired_12m_dual_marker", "D4b_paired_12m_equal_assay_cost"),
         sample_size_N == 5000,
         sweep_block == "iga_separation_x_prior_misspec") |>
  mutate(
    des_fac  = factor(ifelse(design == "D4_paired_12m_dual_marker", "Full paired (5,000 pairs)", "Equal-draw (2,500 pairs)"),
                      levels = c("Full paired (5,000 pairs)", "Equal-draw (2,500 pairs)")),
    x_fac    = factor(sprintf("%.0f%%", true_iga_bst0 * 100), levels = c("15%", "30%", "45%", "60%")),
    y_fac    = factor(recode(prior_misspec_regime,
                             "prior_overest_40pct"  = "+40% prior",
                             "well_calibrated"      = "Calibrated",
                             "prior_underest_40pct" = "\u221240% prior"),
                      levels = c("+40% prior", "Calibrated", "\u221240% prior")),
    abs_bias = pmin(abs(s1_5_9y_rel_bias_pct), 90.0),
    is_safe  = abs(s1_5_9y_rel_bias_pct) <= 20.0,
    cell_lbl = nc_signed(s1_5_9y_rel_bias_pct, 0, "%"),
    t_col    = nc_contrast_ink(pal_fn_8(abs_bias / 90.0))
  )

pa <- ggplot(iga_mat, aes(x = x_fac, y = y_fac)) +
  geom_tile(aes(fill = abs_bias), colour = "white", linewidth = 0.55) +
  geom_text(aes(label = cell_lbl, colour = I(t_col)),
            family = nc_font, fontface = ifelse(iga_mat$is_safe, "bold", "plain"), size = 6.2 / ggplot2::.pt) +
  facet_wrap(~ des_fac, ncol = 2) +
  fill_scale_8 +
  labs(x = "Silent-boosting anti-PT IgA reactivity", y = "Prior calibration") +
  nc_theme() +
  nc_bot_bar(bar_w = 26.0, bar_h = 2.2) +
  theme(strip.text = element_text(face = "bold", margin = margin(1.4, 2, 1.4, 2)),
        panel.spacing = grid::unit(2.2, "mm")) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

ed8_full <- nc_mosaic(
  panels = list(a = p8traj, b = pa),
  design = c(area(1, 1, 1, 10), area(1, 11, 1, 24)),
  free_types = c("label", "panel")
)

nc_save_figure(ed8_full, "EDFig7_Booster_Trajectories_Operating_Boundaries", width_mm = 228, height_mm = 112)
