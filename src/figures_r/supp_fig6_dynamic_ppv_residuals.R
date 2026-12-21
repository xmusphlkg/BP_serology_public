#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S6: All 8-Age-Group Dynamic PPV & 128-Cell Residual Matrices
# (Wide 228 x 124 mm, bottom titled legends, zero M0/M2 shorthand)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

s4_ppv <- nc_read("res_tab", "SuppTable_S4_Dynamic_PPV_4Way_Decomposition_2019_2025.csv")
mat128 <- nc_read("nc",      "fig_ext_mrbp_128cell_age_matrix.csv")

ch_s6       <- c("Recent (<1 year)", "1\u201310 years", "Boost", "Background")
age_lbls_s6 <- c("0\u20132 months", "3\u201311 months", "1\u20134 years", "5\u20139 years",
                 "10\u201317 years", "18\u201339 years", "40\u201364 years", "\u226565 years")

# --- Panel S6a: Full-Height 8-Age-Group 4-Channel Dynamic PPV -----------------
s6a_df <- s4_ppv |>
  filter(grepl("^R1_global_top", regime), age_idx >= 0,
         era %in% c("2019_endemic_baseline", "2020_2022_phsm_suppression", "2024_resurgence_peak")) |>
  mutate(
    era_fac = factor(recode(era, "2019_endemic_baseline" = "2019",
                            "2020_2022_phsm_suppression" = "2020\u20132022",
                            "2024_resurgence_peak" = "2024"),
                     levels = c("2019", "2020\u20132022", "2024")),
    age_fac = factor(age_idx, levels = 0:7, labels = age_lbls_s6)
  ) |>
  select(era_fac, age_fac,
         "Recent (<1 year)" = ppv_recent_inf_lt1y_pct,
         "1\u201310 years"     = share_residual_inf_1_10y_pct,
         "Boost"            = share_immune_boost_pct,
         "Background"       = share_assay_bg_pct) |>
  pivot_longer(cols = all_of(ch_s6), names_to = "channel", values_to = "pct") |>
  mutate(channel = factor(channel, levels = ch_s6))

ps6a <- ggplot(s6a_df, aes(x = pct, y = age_fac, fill = factor(channel, levels = rev(ch_s6)))) +
  geom_col(width = 0.72, colour = "white", linewidth = 0.16, orientation = "y") +
  facet_wrap(~ era_fac, nrow = 1) +
  scale_fill_manual(name = "Channel:",
                    values = setNames(c(nc_sem[["ch_recent"]], nc_sem[["ch_residual"]], nc_sem[["ch_boost"]], nc_sem[["ch_bg"]]), ch_s6),
                    breaks = ch_s6) +
  scale_x_continuous(limits = c(0, 100.5), breaks = c(0, 50, 100), labels = c("0", "50", "100"), expand = c(0.01, 0.01)) +
  labs(x = "Share of \u2265100 IU/mL positives (%)", y = "Age group") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 5.8, title_sz = 6.0, sp_x = 0.5) +
  theme(axis.text.x = element_text(size = 6.1), axis.text.y = element_text(size = 6.3),
        strip.text = element_text(size = 6.5, face = "bold", margin = margin(1.4, 1.5, 1.4, 1.5)),
        panel.spacing = grid::unit(3.4, "mm")) +
  guides(fill = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S6b: Observed 128-Cell Age-Share Matrix (2010–2025) ----------------
obs_128 <- mat128 |>
  filter(regime_id == "M2_ModerateMRBP_SchoolPCRShift") |>
  mutate(age_fac = factor(age_idx, levels = 0:7, labels = age_lbls_s6))

ps6b <- ggplot(obs_128, aes(x = year, y = age_fac, fill = pmin(obs_share_pct, 60))) +
  geom_tile(colour = "white", linewidth = 0.20) +
  scale_fill_gradientn(
    colours = c("#F5F8FA", "#C2D5E4", "#5F90B2", "#246B96", "#C44E3A"),
    values  = scales::rescale(c(0, 8, 22, 40, 60)),
    limits  = c(0, 60), breaks = c(0, 20, 40, 60), name = "Observed share (%):"
  ) +
  scale_x_continuous(breaks = seq(2010, 2025, 3), expand = c(0, 0)) +
  labs(x = "Calendar year (observed NNDRS)", y = NULL) +
  nc_theme() +
  nc_bot_bar(bar_w = 18.0, bar_h = 2.0, txt_sz = 6.0, title_sz = 6.2) +
  theme(axis.text.y = element_text(size = 6.2)) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

# --- Panels S6c & S6d: Flat-PCR vs School-PCR Residual Matrices ---------------
mk_res_plot <- function(reg_key, xlab_txt, show_y = TRUE, show_leg = FALSE) {
  sub <- mat128 |>
    filter(regime_id == reg_key) |>
    mutate(age_fac = factor(age_idx, levels = 0:7, labels = age_lbls_s6),
           diff_c  = pmax(pmin(share_diff_pp, 30), -30))
  p <- ggplot(sub, aes(x = year, y = age_fac, fill = diff_c)) +
    geom_tile(colour = "white", linewidth = 0.18) +
    scale_fill_gradientn(
      colours = c("#246B96", "#8BB1CC", "#F7F9FA", "#E39A88", "#C44E3A"),
      values  = scales::rescale(c(-30, -12, 0, 12, 30)),
      limits  = c(-30, 30), breaks = c(-30, 0, 30), labels = c("\u221230", "0", "+30"),
      name    = "Residual (percentage points):"
    ) +
    scale_x_continuous(breaks = c(2010, 2015, 2020, 2025), labels = c("2010", "2015", "2020", "2025"), expand = c(0, 0)) +
    labs(x = xlab_txt, y = NULL) +
    nc_theme() +
    theme(axis.text.x = element_text(size = 5.9, angle = 25, hjust = 1),
          axis.text.y = if (show_y) element_text(size = 6.1) else element_blank())
  if (show_leg) {
    p + nc_bot_bar(bar_w = 13.0, bar_h = 2.0, txt_sz = 5.8, title_sz = 6.0) +
      guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))
  } else {
    p + theme(legend.position = "none")
  }
}

ps6c <- mk_res_plot("M0_SingleStrain_NoAgePCRShift",  "Constant PCR (\u0394AIC = +77.9)", show_y = TRUE,  show_leg = FALSE)
ps6d <- mk_res_plot("M2_ModerateMRBP_SchoolPCRShift", "School-age PCR (\u0394AIC = 0.0)", show_y = FALSE, show_leg = TRUE)

supp6_full <- nc_mosaic(
  panels = list(a = ps6a, b = ps6b, c = ps6c, d = ps6d),
  design = c(area(1, 1, 2, 6), area(1, 7, 1, 14), area(2, 7, 2, 10), area(2, 11, 2, 14)),
  free_types = c("label", "panel", "panel", "panel"),
  heights    = c(1.0, 1.0)
)

nc_save_figure(supp6_full, "SuppFig_S6_AllAge_Dynamic_PPV_AgeMatrix_Residuals", width_mm = 228, height_mm = 138)
