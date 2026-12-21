#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S4: Post-Infection & 6-Year DTaP Booster Antibody Kernels
# (Wide 228 x 122 mm, bottom titled legends)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

kern_df <- nc_read("nc", "fig_ext_antibody_kernels_daily.csv")
gmc_df  <- nc_read("nc", "fig_ext_booster_gmc_calibration.csv")

# --- Panel S4a: WHO Serion Multi-Cutoff Exceedance Kernels --------------------
ser_k <- kern_df |>
  filter(kernel_key == "serion_2008", lag_years <= 8.0) |>
  mutate(cut_lbl = factor(sprintf("\u2265%d", cutoff_iu_ml), levels = c("\u22655", "\u226540", "\u226580", "\u2265100")))

ps4a <- ggplot(ser_k, aes(x = lag_years, y = exceedance_prob_pct, colour = cut_lbl)) +
  geom_line(linewidth = 0.84, linetype = "solid") +
  scale_colour_manual(name = "Cutoff (IU/mL):", values = c("#0E8388", "#2B6CB0", "#C98A1B", "#9E2A47")) +
  scale_x_continuous(limits = c(0, 8.0), breaks = seq(0, 8, 2), expand = c(0.01, 0.01)) +
  scale_y_continuous(limits = c(0, 102), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Time since infection \u03c4 (years)", y = expression("Serion "*italic(K)[italic(c)]*"("*tau*") (%)")) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 5.9, title_sz = 6.1, sp_x = 0.45) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S4b: WHO Serion vs Unscaled Clinical ECDC Kernels ------------------
comp_k <- kern_df |>
  filter(kernel_key %in% c("serion_2008", "nominal_ecdc"), cutoff_iu_ml %in% c(40, 100), lag_years <= 8.0) |>
  mutate(ser_lbl = factor(case_when(
    kernel_key == "serion_2008"  & cutoff_iu_ml == 100 ~ "Serion \u2265100",
    kernel_key == "nominal_ecdc" & cutoff_iu_ml == 100 ~ "ECDC \u2265100",
    kernel_key == "serion_2008"  & cutoff_iu_ml == 40  ~ "Serion \u226540",
    TRUE                                               ~ "ECDC \u226540"
  ), levels = c("Serion \u2265100", "ECDC \u2265100", "Serion \u226540", "ECDC \u226540")))

ps4b <- ggplot(comp_k, aes(x = lag_years, y = exceedance_prob_pct, colour = ser_lbl)) +
  geom_line(linewidth = 0.82, linetype = "solid") +
  scale_colour_manual(name = "Kernel:", values = c("#9E2A47", "#76549A", "#2B6CB0", "#7FA5C3")) +
  scale_x_continuous(limits = c(0, 8.0), breaks = seq(0, 8, 2), expand = c(0.01, 0.01)) +
  scale_y_continuous(limits = c(0, 102), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Time since infection \u03c4 (years)", y = "Exceedance (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 5.8, title_sz = 6.0, sp_x = 0.45) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE, title.position = "left"))

# --- Panel S4c: Human 6-y DTaP Booster GMC Calibration ------------------------
gmc_curve <- gmc_df |> filter(record_type == "model_curve", lag_years <= 4.0)
gmc_copur <- gmc_df |> filter(record_type == "model_curve_copurified", lag_years <= 4.0)
gmc_emp   <- gmc_df |> filter(record_type == "empirical_benchmark") |>
  mutate(src_grp = factor(case_when(
    grepl("BERT", cohort_label)       ~ "BERT (7\u201310 years)",
    grepl("CanSino", cohort_label)    ~ "China Tdcp (6\u201311 years)",
    grepl("Quadracel", cohort_label)  ~ "Quadracel (4\u20136 years)",
    grepl("Zhejiang", cohort_label)   ~ "China co-purified (6 years)",
    grepl("Beijing", cohort_label)    ~ "Beijing DTaP4",
    TRUE                              ~ "Sweden follow-up"
  ), levels = c("BERT (7\u201310 years)", "China Tdcp (6\u201311 years)", "Quadracel (4\u20136 years)",
                "China co-purified (6 years)", "Beijing DTaP4", "Sweden follow-up")))

ps4c <- ggplot() +
  geom_hline(yintercept = c(40, 100), linetype = "solid", colour = "#E6ECF0", linewidth = 0.40) +
  geom_ribbon(data = gmc_copur,
              aes(x = lag_years, ymin = iqr_lo_iu_ml, ymax = iqr_hi_iu_ml),
              fill = "#8C5A1B", alpha = 0.13) +
  geom_ribbon(data = gmc_curve,
              aes(x = lag_years, ymin = iqr_lo_iu_ml, ymax = iqr_hi_iu_ml),
              fill = "#C84B31", alpha = 0.15) +
  geom_line(data = gmc_copur,
            aes(x = lag_years, y = gmc_iu_ml, linetype = factor("China co-purified", levels = c("Component-purified", "China co-purified"))),
            colour = "#8C5A1B", linewidth = 0.78) +
  geom_line(data = gmc_curve,
            aes(x = lag_years, y = gmc_iu_ml, linetype = factor("Component-purified", levels = c("Component-purified", "China co-purified"))),
            colour = "#C84B31", linewidth = 0.86) +
  geom_errorbar(data = gmc_emp, aes(x = lag_years, ymin = iqr_lo_iu_ml, ymax = iqr_hi_iu_ml, colour = src_grp),
                width = 0.08, linewidth = 0.40) +
  geom_point(data = gmc_emp, aes(x = lag_years, y = gmc_iu_ml, colour = src_grp, shape = src_grp),
             size = 1.85, fill = "white", stroke = 0.54) +
  scale_linetype_manual(
    name   = "Kernel:",
    breaks = c("Component-purified", "China co-purified"),
    limits = c("Component-purified", "China co-purified"),
    values = c("Component-purified" = "solid", "China co-purified" = "22")
  ) +
  scale_colour_manual(name = "Cohort:", values = c("#143D66", "#D96B27", "#3A7CA5",
                                                    "#658B38", "#1B7F6E", "#A63A6E")) +
  scale_shape_manual(name = "Cohort:", values = c(16, 23, 17, 18, 21, 15)) +
  scale_x_continuous(limits = c(0, 4.05), breaks = 0:4, expand = c(0.01, 0.01)) +
  scale_y_log10(limits = c(0.8, 420), breaks = c(1, 2.5, 5, 10, 25, 50, 100, 250),
                labels = c("1", "2.5", "5", "10", "25", "50", "100", "250"), expand = c(0, 0)) +
  labs(x = "Time since DTaP booster (years)", y = "Anti-PT IgG GMC (IU/mL, log)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.8, txt_sz = 5.2, title_sz = 5.4, sp_x = 0.55, box = "vertical") +
  theme(legend.spacing.y = grid::unit(0.25, "mm")) +
  guides(
    linetype = guide_legend(order = 1, nrow = 1, title.position = "left",
                            override.aes = list(colour = c("#C84B31", "#8C5A1B"), linewidth = 0.85)),
    colour   = guide_legend(order = 2, nrow = 3, byrow = TRUE, title.position = "left"),
    shape    = guide_legend(order = 2, nrow = 3, byrow = TRUE, title.position = "left")
  )

# --- Panel S4d: Vaccine K_vax,c(tau) vs Natural K_c(tau) ----------------------
vax_k <- kern_df |>
  filter(kernel_key %in% c("dtap_vaccine_pt", "dtap_copurified_pt", "serion_2008"), cutoff_iu_ml %in% c(40, 100), lag_years <= 3.0) |>
  mutate(k_lbl = factor(case_when(
    kernel_key == "dtap_vaccine_pt"    & cutoff_iu_ml == 100 ~ "Component \u2265100 (\u03a9 = 0.17 years)",
    kernel_key == "dtap_vaccine_pt"    & cutoff_iu_ml == 40  ~ "Component \u226540 (\u03a9 = 0.51 years)",
    kernel_key == "dtap_copurified_pt" & cutoff_iu_ml == 100 ~ "Co-purified \u2265100 (\u03a9 = 0.04 years)",
    kernel_key == "dtap_copurified_pt" & cutoff_iu_ml == 40  ~ "Co-purified \u226540 (\u03a9 = 0.17 years)",
    kernel_key == "serion_2008"        & cutoff_iu_ml == 100 ~ "Infection \u2265100 (\u03a9 = 0.51 years)",
    TRUE                                                     ~ "Infection \u226540 (\u03a9 = 1.48 years)"
  ), levels = c("Component \u2265100 (\u03a9 = 0.17 years)", "Component \u226540 (\u03a9 = 0.51 years)",
                "Co-purified \u2265100 (\u03a9 = 0.04 years)", "Co-purified \u226540 (\u03a9 = 0.17 years)",
                "Infection \u2265100 (\u03a9 = 0.51 years)", "Infection \u226540 (\u03a9 = 1.48 years)")))

ps4d <- ggplot(vax_k, aes(x = lag_years, y = exceedance_prob_pct, colour = k_lbl, linetype = k_lbl)) +
  geom_line(linewidth = 0.80) +
  scale_colour_manual(name = "Exposure:", values = c("#C84B31", "#8C5A1B",
                                                      "#C84B31", "#8C5A1B",
                                                      "#9E2A47", "#2B6CB0")) +
  scale_linetype_manual(name = "Exposure:", values = c("solid", "solid", "22", "22", "solid", "solid")) +
  scale_x_continuous(limits = c(0, 3.0), breaks = seq(0, 3.0, 0.5), expand = c(0.01, 0.01)) +
  scale_y_continuous(limits = c(0, 102), breaks = seq(0, 100, 25), expand = c(0, 0)) +
  labs(x = "Time since booster or infection \u03c4 (years)", y = "Exceedance (%)") +
  nc_theme() +
  nc_bot_leg(key_w = 3.2, txt_sz = 5.4, title_sz = 5.6, sp_x = 0.7) +
  guides(colour   = guide_legend(nrow = 3, byrow = TRUE, title.position = "left"),
         linetype = guide_legend(nrow = 3, byrow = TRUE, title.position = "left"))

supp4_full <- nc_mosaic(
  panels = list(a = ps4a, b = ps4b, c = ps4c, d = ps4d),
  design = c(area(1, 1, 1, 4), area(1, 5, 1, 8), area(1, 9, 2, 13), area(2, 1, 2, 8)),
  free_types = c("label", "label", "label", "label"),
  heights    = c(1.0, 1.0)
)

nc_save_figure(supp4_full, "SuppFig_S4_Antibody_Kernels_Booster_Calibration", width_mm = 228, height_mm = 136)
