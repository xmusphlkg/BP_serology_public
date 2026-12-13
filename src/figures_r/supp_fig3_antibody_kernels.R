#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S3: Post-Infection & 6-Year DTaP Booster Antibody Kernels
# (Wide 228 x 122 mm, bottom titled legends)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

kern_df <- nc_read("nc", "fig_ext_antibody_kernels_daily.csv")
gmc_df  <- nc_read("nc", "fig_ext_booster_gmc_calibration.csv")

# --- Panel S3a: WHO Serion Multi-Cutoff Exceedance Kernels --------------------
ser_k <- kern_df |>
  filter(kernel_key == "serion_2008", lag_years <= 8.0) |>
  mutate(cut_lbl = factor(sprintf("\u2265%d", cutoff_iu_ml), levels = c("\u22655", "\u226540", "\u226580", "\u2265100")))

ps3a <- ggplot(ser_k, aes(x = lag_years, y = exceedance_prob_pct, colour = cut_lbl)) +
  geom_line(linewidth = 0.84, linetype = "solid") +
  scale_colour_manual(name = "Cutoff (IU/mL):", values = c(nc_pal[["teal"]], nc_pal[["blue"]], nc_pal[["amber"]], nc_pal[["orange"]])) +
  scale_x_continuous(limits = c(0, 8.0), breaks = seq(0, 8, 2), expand = c(0.01, 0.01)) +
  scale_y_continuous(limits = c(0, 102), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Time since infection \u03c4 (y)", y = expression("Serion "*italic(K)[italic(c)]*"("*tau*") (%)")) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.5, title_sz = 4.6, sp_x = 0.45) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S3b: WHO Serion vs Unscaled Clinical ECDC Kernels ------------------
comp_k <- kern_df |>
  filter(kernel_key %in% c("serion_2008", "nominal_ecdc"), cutoff_iu_ml %in% c(40, 100), lag_years <= 8.0) |>
  mutate(ser_lbl = factor(case_when(
    kernel_key == "serion_2008"  & cutoff_iu_ml == 100 ~ "Serion \u2265100",
    kernel_key == "nominal_ecdc" & cutoff_iu_ml == 100 ~ "ECDC \u2265100",
    kernel_key == "serion_2008"  & cutoff_iu_ml == 40  ~ "Serion \u226540",
    TRUE                                               ~ "ECDC \u226540"
  ), levels = c("Serion \u2265100", "ECDC \u2265100", "Serion \u226540", "ECDC \u226540")))

ps3b <- ggplot(comp_k, aes(x = lag_years, y = exceedance_prob_pct, colour = ser_lbl)) +
  geom_line(linewidth = 0.82, linetype = "solid") +
  scale_colour_manual(name = "Kernel:", values = c(nc_pal[["orange"]], nc_pal[["purple"]], nc_pal[["blue"]], nc_pal[["sky"]])) +
  scale_x_continuous(limits = c(0, 8.0), breaks = seq(0, 8, 2), expand = c(0.01, 0.01)) +
  scale_y_continuous(limits = c(0, 102), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Time since infection \u03c4 (y)", y = "Exceedance (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.4, title_sz = 4.6, sp_x = 0.45) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"))

# --- Panel S3c: Human 6-y DTaP Booster GMC Calibration ------------------------
gmc_curve <- gmc_df |> filter(record_type == "model_curve", lag_years <= 4.0)
gmc_emp   <- gmc_df |> filter(record_type == "empirical_benchmark") |>
  mutate(src_grp = factor(case_when(
    grepl("BERT", cohort_label)      ~ "BERT (7\u201310 y)",
    grepl("Quadracel", cohort_label) ~ "Quadracel (4\u20136 y)",
    grepl("Beijing", cohort_label)   ~ "Beijing DTaP4",
    TRUE                             ~ "Sweden follow-up"
  ), levels = c("BERT (7\u201310 y)", "Quadracel (4\u20136 y)", "Beijing DTaP4", "Sweden follow-up")))

ps3c <- ggplot() +
  geom_hline(yintercept = c(40, 100), linetype = "solid", colour = "#E6ECF0", linewidth = 0.40) +
  geom_ribbon(data = gmc_curve, aes(x = lag_years, ymin = iqr_lo_iu_ml, ymax = iqr_hi_iu_ml),
              fill = nc_pal[["orange"]], alpha = 0.16) +
  geom_line(data = gmc_curve, aes(x = lag_years, y = gmc_iu_ml), colour = nc_pal[["orange"]], linewidth = 0.88, linetype = "solid") +
  geom_errorbar(data = gmc_emp, aes(x = lag_years, ymin = iqr_lo_iu_ml, ymax = iqr_hi_iu_ml, colour = src_grp),
                width = 0.08, linewidth = 0.42) +
  geom_point(data = gmc_emp, aes(x = lag_years, y = gmc_iu_ml, colour = src_grp, shape = src_grp),
             size = 1.95, fill = "white", stroke = 0.56) +
  scale_colour_manual(name = "Cohort:", values = c(nc_pal[["navy"]], nc_pal[["blue"]], nc_pal[["teal"]], nc_pal[["purple"]])) +
  scale_shape_manual(name = "Cohort:", values = c(16, 17, 21, 15)) +
  scale_x_continuous(limits = c(0, 4.05), breaks = 0:4, expand = c(0.01, 0.01)) +
  scale_y_log10(limits = c(2.5, 420), breaks = c(5, 10, 25, 50, 100, 250),
                labels = c("5", "10", "25", "50", "100", "250"), expand = c(0, 0)) +
  labs(x = "Time since DTaP booster (y)", y = "Anti-PT IgG GMC (IU/mL, log)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.4, title_sz = 4.5, sp_x = 0.4) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"),
         shape  = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"))

# --- Panel S3d: Vaccine K_vax,c(tau) vs Natural K_c(tau) ----------------------
vax_k <- kern_df |>
  filter(kernel_key %in% c("dtap_vaccine_pt", "serion_2008"), cutoff_iu_ml %in% c(40, 100), lag_years <= 3.0) |>
  mutate(k_lbl = factor(case_when(
    kernel_key == "dtap_vaccine_pt" & cutoff_iu_ml == 100 ~ "Booster \u2265100 (\u03a9 = 0.17 y)",
    kernel_key == "dtap_vaccine_pt" & cutoff_iu_ml == 40  ~ "Booster \u226540 (\u03a9 = 0.51 y)",
    kernel_key == "serion_2008"     & cutoff_iu_ml == 100 ~ "Infection \u2265100 (\u03a9 = 0.51 y)",
    TRUE                                                  ~ "Infection \u226540 (\u03a9 = 1.48 y)"
  ), levels = c("Booster \u2265100 (\u03a9 = 0.17 y)", "Booster \u226540 (\u03a9 = 0.51 y)",
                "Infection \u2265100 (\u03a9 = 0.51 y)", "Infection \u226540 (\u03a9 = 1.48 y)")))

ps3d <- ggplot(vax_k, aes(x = lag_years, y = exceedance_prob_pct, colour = k_lbl)) +
  geom_line(linewidth = 0.86, linetype = "solid") +
  scale_colour_manual(name = "Exposure:", values = c(nc_pal[["orange"]], nc_pal[["amber"]], nc_pal[["blue"]], nc_pal[["teal"]])) +
  scale_x_continuous(limits = c(0, 3.0), breaks = seq(0, 3.0, 0.5), expand = c(0.01, 0.01)) +
  scale_y_continuous(limits = c(0, 102), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Time since booster or infection \u03c4 (years)", y = "Exceedance (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.4, txt_sz = 4.6, title_sz = 4.7, sp_x = 0.5) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

supp3_full <- nc_mosaic(
  panels = list(a = ps3a, b = ps3b, c = ps3c, d = ps3d),
  design = c(area(1, 1, 1, 4), area(1, 5, 1, 8), area(1, 9, 2, 12), area(2, 1, 2, 8)),
  free_types = c("label", "label", "label", "label"),
  heights    = c(1.0, 1.0)
)

nc_save_figure(supp3_full, "SuppFig_S3_Antibody_Kernels_Booster_Calibration", width_mm = 228, height_mm = 122)
