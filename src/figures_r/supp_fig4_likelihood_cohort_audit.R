#!/usr/bin/env Rscript
# ==============================================================================
# Supplementary Figure S4: Full 5D Profile Slices, 7D Platform Multipliers,
# Full-Height 22-Cohort Forest & Frozen Capture Trajectory (Wide 228 x 126 mm)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u02_grid <- nc_read("nc", "u02_orthogonal_4d_grid_results.csv")
u02_af   <- nc_read("nc", "u02_assay_family_sensitivity.csv")
u02_bb   <- nc_read("nc", "u02_r1_betabinom_serology_fit.csv")
u02_mo   <- nc_read("nc", "u02_r1_nb2_monthly_fit_2010_2025.csv")

# --- Panel S4a: 1x4 Boost-Amplitude Likelihood Slices -------------------------
slices_s4a <- u02_grid |>
  filter(kernel == "serion_2008") |>
  mutate(
    psi_fac = factor(sprintf("\u03c8=%.2f", psi_boost), levels = c("\u03c8=0.00", "\u03c8=0.35", "\u03c8=0.70", "\u03c8=1.00")),
    dr_fac  = factor(dr_yr, levels = c(20, 33.5, 50, 80, 120, 500), labels = c("20", "34", "50", "80", "120", "500")),
    eta_fac = factor(eta, levels = c(0, 0.35, 0.7, 0.85, 0.95)),
    in_rdg  = delta_ll_profiled >= -3.0,
    dll_c   = pmax(delta_ll_profiled, -45)
  )

ps4a <- ggplot(slices_s4a, aes(x = dr_fac, y = eta_fac)) +
  geom_tile(aes(fill = dll_c), colour = "white", linewidth = 0.24) +
  geom_point(data = slices_s4a |> filter(in_rdg), shape = 16, size = 0.95, colour = "#F4C542") +
  facet_wrap(~ psi_fac, nrow = 1) +
  scale_fill_gradientn(
    colours = c("#F7D8D0", "#E7AFA3", "#DDE6ED", "#7FA5C3", "#246B96", "#133C55"),
    values  = scales::rescale(c(-45, -30, -15, -6, -3, 0)),
    limits  = c(-45, 0), breaks = c(-45, -20, 0), labels = c("\u2264\u221245", "\u221220", "0"),
    name    = expression(Delta*log*italic(L)*":")
  ) +
  labs(x = expression(italic(D)[R]*" (years)"), y = expression("Boosting "*eta[b])) +
  nc_theme() +
  nc_bot_bar(bar_w = 14.0, bar_h = 1.8, txt_sz = 4.8, title_sz = 5.0) +
  theme(axis.text.x = element_text(size = 4.3, angle = 35, hjust = 1), axis.text.y = element_text(size = 4.9),
        strip.text = element_text(size = 4.9, face = "bold", margin = margin(1.2, 1.5, 1.2, 1.5)),
        panel.spacing = grid::unit(1.2, "mm")) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

# --- Panel S4b: 7D Assay-Family Hazard Multipliers ----------------------------
af_plot <- u02_af |>
  mutate(row_lbl = ifelse(analysis_type != "profiled_fixed_5d", "7D re-opt", sprintf("Ridge #%d", rank_profiled)),
         y = rev(row_number()))
af_long <- bind_rows(
  af_plot |> transmute(y, row_lbl, kit = "Euroimmun", mult = mult_euroimmun),
  af_plot |> transmute(y, row_lbl, kit = "Domestic",  mult = mult_domestic_who)
)

ps4b <- ggplot(af_long, aes(x = mult, y = y, colour = kit, shape = kit)) +
  annotate("rect", xmin = 0.72, xmax = 1.12, ymin = 0.5, ymax = 1.5, fill = nc_pal[["tint_grn"]], alpha = 0.65) +
  geom_vline(xintercept = 1.0, linetype = "solid", colour = nc_pal[["slate"]], linewidth = 0.42) +
  geom_point(size = 1.75) +
  scale_colour_manual(name = "Kit:", values = c("Euroimmun" = nc_pal[["orange"]], "Domestic" = nc_pal[["teal"]])) +
  scale_shape_manual(name = "Kit:", values = c("Euroimmun" = 16, "Domestic" = 17)) +
  scale_x_continuous(limits = c(0.72, 1.12), breaks = c(0.8, 0.9, 1.0, 1.1),
                     labels = c("0.8\u00d7", "0.9\u00d7", "1.0\u00d7", "1.1\u00d7"), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.45, 10.55), breaks = af_plot$y, labels = af_plot$row_lbl, expand = c(0, 0)) +
  labs(x = "Multiplier vs Serion", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 1.8, txt_sz = 4.6, title_sz = 4.7, sp_x = 0.45) +
  theme(axis.text.y = element_text(size = 4.9)) +
  guides(colour = guide_legend(nrow = 1, title.position = "left"),
         shape  = guide_legend(nrow = 1, title.position = "left"))

# --- Panel S4c: Full-Height 22-Study Calibration Forest -----------------------
z95 <- 1.959964
st22 <- u02_bb |>
  group_by(study_id, province, cutoff) |>
  summarise(k = sum(k_pos), n = sum(n_tot), obs = k / n * 100,
            pred = sum(pred_bb_prov_offset_pct * n_tot) / sum(n_tot), .groups = "drop") |>
  mutate(
    p = k / n, den = 1 + z95^2 / n, cen = (p + z95^2 / (2 * n)) / den,
    hlf = (z95 * sqrt((p * (1 - p) + z95^2 / (4 * n)) / n)) / den,
    lo = pmax(0, (cen - hlf) * 100), hi = (cen + hlf) * 100,
    lbl = sprintf("%s (%d)", province, cutoff)
  ) |>
  arrange(obs) |>
  mutate(y = row_number())

ps4c <- ggplot(st22, aes(y = y)) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.24, colour = nc_pal[["slate"]], linewidth = 0.34) +
  geom_point(aes(x = obs,  colour = "Observed"),  shape = 21, fill = "white", size = 1.40, stroke = 0.48) +
  geom_point(aes(x = pred, colour = "Predicted"), shape = 16, size = 1.40) +
  scale_colour_manual(name = "Series:", values = c("Observed" = nc_pal[["ink"]], "Predicted" = nc_pal[["orange"]])) +
  scale_x_sqrt(limits = c(0, 29), breaks = c(0, 2, 6, 14, 25), expand = c(0.01, 0.02)) +
  scale_y_continuous(breaks = st22$y, labels = st22$lbl, expand = c(0.02, 0.02)) +
  labs(x = "Seropositivity (%, sqrt)", y = NULL) +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, txt_sz = 4.7, title_sz = 4.8, sp_x = 0.5) +
  theme(axis.text.y = element_text(size = 4.7)) +
  guides(colour = guide_legend(nrow = 1, title.position = "left",
                               override.aes = list(shape = c(21, 16), fill = c("white", nc_pal[["orange"]]))))

# --- Panel S4d: Diagnostic Capture Trajectory ---------------------------------
ps4d <- ggplot(u02_mo, aes(x = cal_yr, y = rho_nb2_mle_pct)) +
  annotate("rect", xmin = 2024.35, xmax = 2026.0, ymin = 0, ymax = 5.6, fill = nc_pal[["tint_grn"]], alpha = 0.72) +
  geom_vline(xintercept = 2024.35, linetype = "solid", colour = nc_pal[["green"]], linewidth = 0.44) +
  geom_line(colour = nc_pal[["blue"]], linewidth = 0.88, linetype = "solid") +
  annotate("text", x = 2025.15, y = 4.2, label = "Frozen",
           family = nc_font, fontface = "bold", size = 4.9 / ggplot2::.pt, colour = nc_pal[["green"]]) +
  scale_x_continuous(breaks = seq(2010, 2025, 3), limits = c(2010, 2026), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 5.6), breaks = 0:5, expand = c(0, 0)) +
  labs(x = "Calendar year (China)", y = "Reporting capture \u03c1(t) (%)") +
  nc_theme()

supp4_full <- nc_mosaic(
  panels = list(a = ps4a, b = ps4b, c = ps4c, d = ps4d),
  design = c(area(1, 1, 1, 5), area(1, 6, 1, 8), area(1, 9, 2, 12), area(2, 1, 2, 8)),
  free_types = c("panel", "label", "label", "label"),
  heights    = c(1.04, 0.96)
)

nc_save_figure(supp4_full, "SuppFig_S4_5D_Likelihood_Slices_Cohort_Audit", width_mm = 228, height_mm = 126)
