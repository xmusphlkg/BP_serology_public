#!/usr/bin/env Rscript
# ==============================================================================
# Extended Data Figure 2: 240-Cell 5D Profile Log-Likelihood Surface &
#                         150-Stratum Platform-Parity Calibration in China
#                         (228 x 114 mm; 2 panels a–b)
# ==============================================================================

if (!exists("nc_init_loaded", inherits = TRUE)) source("src/figures_r/nc_figure_init.R")

u02_grid <- nc_read("nc", "u02_orthogonal_4d_grid_results.csv")
u02_lm   <- nc_read("nc", "u02_landmark_5d_generative_mle.csv")
u02_bb   <- nc_read("nc", "u02_r1_betabinom_serology_fit.csv")

lm_rank1 <- u02_lm |> filter(grepl("^R1_global_top", regime_label))
stopifnot(nrow(lm_rank1) == 1L)

# --- Panel a: 240-Cell 5D Profile Log-Likelihood Surface ---------------------
prof_2d <- u02_grid |>
  group_by(kernel, dr_yr, eta) |>
  summarise(max_dll = max(delta_ll_profiled), .groups = "drop") |>
  mutate(
    kernel_lbl = factor(ifelse(kernel == "serion_2008", "WHO Serion", "Clinical ECDC"),
                        levels = c("WHO Serion", "Clinical ECDC")),
    dr_fac     = factor(dr_yr, levels = c(20, 33.5, 50, 80, 120, 500),
                        labels = c("20", "34", "50", "80", "120", "500")),
    eta_fac    = factor(eta, levels = c(0, 0.35, 0.7, 0.85, 0.95)),
    in_ridge   = max_dll >= -3.0,
    is_mle     = max_dll >= -1e-6,
    dll_clamp  = pmax(max_dll, -65)
  )

pa <- ggplot(prof_2d, aes(x = dr_fac, y = eta_fac)) +
  geom_tile(aes(fill = dll_clamp), colour = "white", linewidth = 0.36) +
  geom_point(data = prof_2d |> filter(in_ridge, !is_mle), shape = 16, size = 1.45, colour = "#F4C542") +
  geom_point(data = prof_2d |> filter(is_mle), shape = 23, size = 2.35, fill = "#F4C542", colour = "#141D24", stroke = 0.55) +
  facet_wrap(~ kernel_lbl, nrow = 1) +
  scale_fill_gradientn(
    colours = c("#F7D8D0", "#E7AFA3", "#DDE6ED", "#7FA5C3", "#246B96", "#133C55"),
    values  = scales::rescale(c(-65, -45, -20, -8, -3, 0)),
    limits  = c(-65, 0), breaks = c(-60, -30, 0), labels = c("\u2264\u221260", "\u221230", "0"),
    name    = expression("Profile "*Delta*log*italic(L)*":")
  ) +
  labs(x = expression("Natural immunity duration "*italic(D)[R]*" (years)"),
       y = expression("Silent boosting efficiency "*eta[b])) +
  nc_theme() +
  nc_bot_bar(bar_w = 24.0, bar_h = 2.2) +
  theme(strip.text = element_text(face = "bold", margin = margin(1.4, 2, 1.4, 2)),
        panel.spacing = grid::unit(2.5, "mm")) +
  guides(fill = guide_colorbar(title.position = "left", title.vjust = 0.85))

# --- Panel b: 150-Stratum Calibration across Commercial Assay Families -------
fam_lvls <- c("Serion", "Euroimmun", "Domestic")
bb_cal <- u02_bb |>
  mutate(fam_lbl = factor(case_when(
    assay_family == "Virion_Serion" ~ fam_lvls[1],
    assay_family == "Euroimmun"     ~ fam_lvls[2],
    TRUE                            ~ fam_lvls[3]
  ), levels = fam_lvls))

z95 <- 1.959964
bb_study <- bb_cal |>
  group_by(study_id, fam_lbl, cutoff) |>
  summarise(
    k_sum  = sum(k_pos),
    n_sum  = sum(n_tot),
    obs_w  = k_sum / n_sum * 100,
    pred_w = sum(pred_bb_prov_offset_pct * n_tot) / n_sum,
    .groups = "drop"
  ) |>
  mutate(
    p_h = k_sum / n_sum, den = 1 + z95^2 / n_sum,
    cen = (p_h + z95^2 / (2 * n_sum)) / den,
    hlf = (z95 * sqrt((p_h * (1 - p_h) + z95^2 / (4 * n_sum)) / n_sum)) / den,
    lo_w = pmax(0, (cen - hlf) * 100),
    hi_w = (cen + hlf) * 100
  )

x_brk_b <- c(0, 2, 5, 10, 16)
y_brk_b <- c(0, 2, 6, 12, 20, 32)

m_bb_r1  <- lm_rank1$m_bb[1]
n_med_b  <- as.integer(round(median(bb_cal$n_tot)))
k_seq_b  <- 0:n_med_b
bb_env_b <- tibble(pred_pct = seq(0.15, max(x_brk_b), length.out = 65)) |>
  rowwise() |>
  mutate(
    p0  = pred_pct / 100,
    cdf = list(cumsum(exp(lchoose(n_med_b, k_seq_b) +
                          lbeta(k_seq_b + p0 * m_bb_r1, n_med_b - k_seq_b + (1 - p0) * m_bb_r1) -
                          lbeta(p0 * m_bb_r1, (1 - p0) * m_bb_r1)))),
    pi_lo = k_seq_b[which(cdf >= 0.025)[1]] / n_med_b * 100,
    pi_hi = pmin(max(y_brk_b), k_seq_b[which(cdf >= 0.975)[1]] / n_med_b * 100)
  ) |>
  ungroup() |>
  select(pred_pct, pi_lo, pi_hi)

bb_quint <- bb_cal |>
  mutate(qbin = dplyr::ntile(pred_bb_prov_offset_pct, 5)) |>
  group_by(qbin) |>
  summarise(
    pred_q = sum(pred_bb_prov_offset_pct * n_tot) / sum(n_tot),
    obs_q  = sum(k_pos) / sum(n_tot) * 100,
    .groups = "drop"
  )

pb <- ggplot() +
  geom_ribbon(data = bb_env_b, aes(x = pred_pct, ymin = pi_lo, ymax = pi_hi),
              fill = "#E4ECF2", alpha = 0.78) +
  geom_line(data = bb_env_b, aes(x = pred_pct, y = pi_hi), colour = "#C3D1DC", linewidth = 0.34, linetype = "solid") +
  geom_line(data = bb_env_b, aes(x = pred_pct, y = pi_lo), colour = "#C3D1DC", linewidth = 0.34, linetype = "solid") +
  geom_abline(slope = 1, intercept = 0, linetype = "solid", colour = "#899AA8", linewidth = 0.44) +
  geom_point(data = bb_cal, aes(x = pred_bb_prov_offset_pct, y = obs_pct, colour = fam_lbl),
             size = 0.90, alpha = 0.25, show.legend = FALSE) +
  geom_errorbar(data = bb_study, aes(x = pred_w, ymin = lo_w, ymax = hi_w, colour = fam_lbl),
                width = 0.05, linewidth = 0.34, alpha = 0.65, show.legend = FALSE) +
  geom_point(data = bb_study, aes(x = pred_w, y = obs_w, fill = fam_lbl, size = pmin(n_sum, 8000)),
             shape = 21, colour = "white", stroke = 0.36, alpha = 0.90) +
  geom_line(data = bb_quint, aes(x = pred_q, y = obs_q), colour = nc_pal[["ink"]], linewidth = 0.66, linetype = "solid") +
  geom_point(data = bb_quint, aes(x = pred_q, y = obs_q, shape = "Quintile"), size = 1.90,
             fill = "white", colour = nc_pal[["ink"]], stroke = 0.58) +
  scale_fill_manual(name = "Kit:", values = setNames(c(nc_sem[["kit_serion"]], nc_sem[["kit_euroimmun"]], nc_sem[["kit_domestic"]]), fam_lvls)) +
  scale_colour_manual(values = setNames(c(nc_sem[["kit_serion"]], nc_sem[["kit_euroimmun"]], nc_sem[["kit_domestic"]]), fam_lvls), guide = "none") +
  scale_shape_manual(name = NULL, values = c("Quintile" = 23)) +
  scale_size_continuous(range = c(1.5, 3.0), guide = "none") +
  scale_x_sqrt(breaks = x_brk_b, limits = range(x_brk_b), expand = c(0, 0)) +
  scale_y_sqrt(breaks = y_brk_b, limits = range(y_brk_b), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Predicted seropositivity (%, square-root)", y = "Observed seropositivity (%, square-root)") +
  nc_theme() +
  nc_bot_leg(key_w = 2.0, sp_x = 1.1, box = "horizontal") +
  guides(
    fill  = guide_legend(order = 1, nrow = 1, title.position = "left",
                         override.aes = list(shape = 21, colour = "white", size = 2.1)),
    shape = guide_legend(order = 2, nrow = 1,
                         override.aes = list(fill = "white", colour = nc_pal[["ink"]], size = 2.0, stroke = 0.58))
  )

ed3_full <- nc_mosaic(
  panels = list(a = pa, b = pb),
  design = c(area(1, 1, 1, 13), area(1, 14, 1, 24)),
  free_types = c("panel", "panel")
)

nc_save_figure(ed3_full, "EDFig2_China_5D_Likelihood_Platform_Calibration", width_mm = 228, height_mm = 114)
