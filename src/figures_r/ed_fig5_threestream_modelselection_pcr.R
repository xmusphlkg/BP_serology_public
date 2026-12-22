#!/usr/bin/env Rscript
# ==============================================================================
# Extended Data Figure 5: Three-Stream Factorial Model-Selection Plane &
#                         Multicenter Hospital PCR/tNGS Age-Positivity Spectrum
#                         (228 x 110 mm; 2 panels a–b)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

mrbp_sum <- nc_read("nc", "u02_mrbp_surge_sensitivity.csv")

# --- Panel a: 2D Factorial Model-Selection Plane -----------------------------
min_aic      <- min(mrbp_sum$aic_total_3stream)
obs_59_share <- unique(mrbp_sum$obs_5_9y_share_2024_pct)[1]
x_brk_a      <- seq(20, 60, 10)
y_brk_a      <- seq(40, 80, 10)

fa_df <- mrbp_sum |>
  mutate(
    delta_aic = aic_total_3stream - min_aic,
    pcr_grp   = factor(ifelse(allow_school_pcr_shift, "School PCR expansion", "Constant PCR"),
                       levels = c("School PCR expansion", "Constant PCR")),
    strain_grp = factor(case_when(
      mrbp_dur_mult <= 1.01 ~ "Single strain",
      mrbp_dur_mult <= 1.30 ~ "Moderate ptxP3",
      TRUE                  ~ "Strong ptxP3"
    ), levels = c("Single strain", "Moderate ptxP3", "Strong ptxP3")),
    pt_lbl = ifelse(delta_aic < 0.05, "\u0394AIC = 0", sprintf("+%.1f", delta_aic)),
    lx = case_when(
      regime_id == "M2_ModerateMRBP_SchoolPCRShift" ~ pred_5_9y_share_2024_pct - 1.5,
      regime_id == "M3_StrongMRBP_SchoolPCRShift"   ~ pred_5_9y_share_2024_pct - 1.5,
      regime_id == "M1_SingleStrain_SchoolPCRShift" ~ pred_5_9y_share_2024_pct - 1.5,
      regime_id == "M0_SingleStrain_NoAgePCRShift"  ~ pred_5_9y_share_2024_pct + 1.4,
      TRUE                                          ~ pred_5_9y_share_2024_pct + 1.4
    ),
    ly = case_when(
      regime_id == "M2_ModerateMRBP_SchoolPCRShift" ~ inf_2024_millions - 1.4,
      regime_id == "M3_StrongMRBP_SchoolPCRShift"   ~ inf_2024_millions + 2.6,
      regime_id == "M1_SingleStrain_SchoolPCRShift" ~ inf_2024_millions + 2.4,
      regime_id == "M0_SingleStrain_NoAgePCRShift"  ~ inf_2024_millions - 2.6,
      TRUE                                          ~ inf_2024_millions + 2.4
    ),
    lhj = ifelse(allow_school_pcr_shift, 1, 0)
  )

arr_a <- tibble(
  x    = c(fa_df$pred_5_9y_share_2024_pct[fa_df$regime_id == "M0_SingleStrain_NoAgePCRShift"] + 1.4,
           fa_df$pred_5_9y_share_2024_pct[fa_df$regime_id == "M4_StrongMRBP_NoAgePCRShift"] + 1.4),
  xend = c(fa_df$pred_5_9y_share_2024_pct[fa_df$regime_id == "M1_SingleStrain_SchoolPCRShift"] - 1.6,
           fa_df$pred_5_9y_share_2024_pct[fa_df$regime_id == "M3_StrongMRBP_SchoolPCRShift"] - 1.6),
  y    = c(fa_df$inf_2024_millions[fa_df$regime_id == "M0_SingleStrain_NoAgePCRShift"],
           fa_df$inf_2024_millions[fa_df$regime_id == "M4_StrongMRBP_NoAgePCRShift"]),
  yend = c(fa_df$inf_2024_millions[fa_df$regime_id == "M1_SingleStrain_SchoolPCRShift"],
           fa_df$inf_2024_millions[fa_df$regime_id == "M3_StrongMRBP_SchoolPCRShift"])
)

pa <- ggplot(fa_df, aes(x = pred_5_9y_share_2024_pct, y = inf_2024_millions)) +
  annotate("rect", xmin = min(x_brk_a), xmax = 34.5, ymin = min(y_brk_a), ymax = max(y_brk_a),
           fill = nc_pal[["tint_red"]], alpha = 0.52) +
  annotate("rect", xmin = 42.5, xmax = 51.5, ymin = min(y_brk_a), ymax = max(y_brk_a),
           fill = nc_pal[["tint_grn"]], alpha = 0.62) +
  annotate("text", x = 27.25, y = 77.6, label = "Constant PCR",
           family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = "#C84B31") +
  annotate("text", x = 47.0, y = 77.6, label = "School PCR expansion",
           family = nc_font, fontface = "bold", size = nc_sizes[["annot"]] / ggplot2::.pt, colour = "#2E6F32") +
  geom_vline(xintercept = obs_59_share, linetype = "solid", colour = nc_pal[["navy"]], linewidth = 0.56) +
  geom_segment(
    data = arr_a, aes(x = x, xend = xend, y = y, yend = yend),
    inherit.aes = FALSE, colour = "#8998A4", linewidth = 0.52,
    arrow = arrow(length = grid::unit(1.4, "mm"), type = "closed")
  ) +
  geom_point(aes(colour = pcr_grp, fill = pcr_grp, shape = strain_grp),
             size = 2.75, stroke = 0.65) +
  geom_text(
    aes(x = lx, y = ly, label = pt_lbl, hjust = lhj, colour = pcr_grp),
    family = nc_font, fontface = ifelse(fa_df$delta_aic < 0.05, "bold", "plain"),
    size = nc_sizes[["annot"]] / ggplot2::.pt, show.legend = FALSE
  ) +
  annotate("text", x = obs_59_share + 1.8, y = 60.0, angle = 90, hjust = 0.5, vjust = 0.5,
           label = "Observed (55.8%)", family = nc_font, fontface = "bold",
           size = nc_sizes[["annot"]] / ggplot2::.pt, colour = nc_pal[["navy"]]) +
  scale_colour_manual(values = c("School PCR expansion" = "#3B8B3E", "Constant PCR" = "#C84B31"), guide = "none") +
  scale_fill_manual(values = c("School PCR expansion" = "#3B8B3E", "Constant PCR" = "#C84B31"), guide = "none") +
  scale_shape_manual(name = "Strain:", values = c("Single strain" = 21, "Moderate ptxP3" = 23, "Strong ptxP3" = 24)) +
  scale_x_continuous(breaks = x_brk_a, limits = range(x_brk_a), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_a, limits = range(y_brk_a), expand = c(0, 0)) +
  labs(x = "Predicted 2024 5\u20139-year share (%)", y = "2024 infections (millions)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, sp_x = 1.2) +
  guides(
    colour = "none", fill = "none",
    shape  = guide_legend(nrow = 1, title.position = "left",
                          override.aes = list(fill = nc_pal[["slate"]], colour = nc_pal[["ink"]], size = 2.1))
  )

# --- Panel b: Multicenter Hospital PCR/tNGS Age-Positivity Spectrum ----------
jinan_age_2024 <- readr::read_csv(
  file.path(nc_paths$root, "data/serology/raw_provenance/ch03_web/jinan_pertussis_pcr_annual_2022_2024/aggregate/ch4_jinan_pertussis_tngs_age_2022_2024.csv"),
  show_col_types = FALSE
) |>
  filter(year == 2024) |>
  transmute(age_mid, pos_pct, ci_lo_pct, ci_hi_pct, coh_en = "Jinan tNGS")

pcr_age <- nc_read("exp", "ch4_ext1_pcr_positivity_plotdata.csv") |>
  filter(age_mid <= 40) |>
  transmute(
    age_mid, pos_pct, ci_lo_pct, ci_hi_pct,
    coh_en = recode(cohort_id, "ZJ_ARTI" = "Zhejiang", "CD_PED" = "Chengdu",
                    "HB_3HOSP" = "Hubei", "BJ_BCH" = "Beijing")
  ) |>
  bind_rows(jinan_age_2024) |>
  mutate(coh_en = factor(coh_en, levels = c("Zhejiang", "Chengdu", "Hubei", "Beijing", "Jinan tNGS")))

x_brk_b <- c(0, 1, 4, 9, 16, 25, 36)
y_brk_b <- seq(0, 80, 20)

pb <- ggplot(pcr_age, aes(x = age_mid, y = pos_pct, colour = coh_en)) +
  annotate("rect", xmin = 5.0, xmax = 11.5, ymin = 0, ymax = max(y_brk_b), fill = nc_pal[["tint_warm"]], alpha = 0.78) +
  geom_errorbar(aes(ymin = ci_lo_pct, ymax = ci_hi_pct), width = 0.12, linewidth = 0.36, alpha = 0.72) +
  geom_line(linewidth = 0.84, linetype = "solid") +
  geom_point(shape = 16, size = 1.70) +
  scale_colour_manual(
    name   = "Network:",
    breaks = c("Zhejiang", "Chengdu", "Hubei", "Beijing", "Jinan tNGS"),
    values = c("Zhejiang" = "#B5447B", "Chengdu" = "#1D7887",
               "Hubei" = "#6B8E23", "Beijing" = "#5A6570", "Jinan tNGS" = "#76549A")
  ) +
  scale_x_sqrt(breaks = x_brk_b, labels = as.character(x_brk_b),
               limits = range(x_brk_b), expand = c(0, 0)) +
  scale_y_continuous(breaks = y_brk_b, limits = range(y_brk_b), expand = c(0, 0)) +
  labs(x = "Patient age (years, square-root scale)", y = "PCR / tNGS positivity (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 1.6, sp_x = 0.9) +
  guides(colour = guide_legend(nrow = 1, title.position = "left",
                               override.aes = list(shape = 16, linetype = "solid", size = 1.6)))

ed6_full <- nc_mosaic(
  panels = list(a = pa, b = pb),
  design = c(area(1, 1, 1, 12), area(1, 13, 1, 24)),
  free_types = c("label", "label")
)

nc_save_figure(ed6_full, "EDFig5_ThreeStream_ModelSelection_Hospital_PCR", width_mm = 228, height_mm = 110)
