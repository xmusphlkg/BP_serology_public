#!/usr/bin/env Rscript
# Independent Base R RK4 Cross-Verification of Chapter 4 Module 4
# Unified 8-Age-Group Retrospective SVEIARS–Antibody Convolution Pipeline (2015–2025)
# Zero ODE solver packages required: pure Base R matrix-vectorized RK4 + eigen NGM + convolution.

suppressPackageStartupMessages({
  library(jsonlite)
})

find_root <- function() {
  d <- normalizePath(".", mustWork = TRUE)
  while (TRUE) {
    if (file.exists(file.path(d, ".bp_serology_root"))) return(d)
    parent <- dirname(d)
    if (parent == d) stop("Cannot find .bp_serology_root")
    d <- parent
  }
}

ROOT <- find_root()
OUT_DIR <- file.path(ROOT, "results/dynamic_burden")
TABLES <- file.path(ROOT, "data/tables")
FUSION_DIR <- file.path(ROOT, "results/fusion")

AGE_KEYS <- c(
  "infant_0_2m", "infant_3_11m", "child_1_4y", "child_5_9y",
  "adolescent_10_17y", "young_adult_18_39y", "middle_adult_40_64y", "elderly_65plus"
)
N_AGE <- 8L

# Exact Chapter 7 SVEIARS biological kernel constants
AGE_DUR_YR <- c(0.25, 0.75, 4.0, 5.0, 8.0, 22.0, 25.0, 15.0)
AGING_RATE <- 1.0 / (AGE_DUR_YR * 365.25)
SIGMA <- 1.0 / 9.0
GAMMA_I <- 1.0 / 24.0
GAMMA_A <- 1.0 / 17.3
RHO_A <- 0.35
VE_SUS <- 0.15
VE_SYM <- 0.8670588235
VE_INF <- 0.25
W_VAX <- 1.0 / 798.0
ETA_BOOST <- 0.70
S_W <- 0.35
SEAS_AMP <- 0.2993511246984506
SEAS_PHASE <- 155.33919112558587
IMPORT_RATE_PER_100K_YR <- 0.20
IMPORT_AGE_W <- c(0.02, 0.05, 0.12, 0.13, 0.20, 0.23, 0.16, 0.09)
B0_DEFAULT <- 0.0025

THETA_ORIG <- c(0.0, 0.45, 0.45 * 0.35, 0.75, 0.75 * 0.35, 1.0, 0.35)
SUS_ORIG <- 1.0 - VE_SUS * THETA_ORIG
INF_ORIG <- 1.0 - VE_INF * THETA_ORIG
P_SYM_0 <- c(0.75, 0.65, 0.45, 0.40, 0.28, 0.20, 0.18, 0.25)
P_SYM_8x7 <- pmin(pmax(outer(P_SYM_0, 1.0 - VE_SYM * THETA_ORIG, "*"), 0.0), 1.0)

VAX_COV_CHN <- c(0.0, 0.865485, 0.90896, 0.84968, 0.66196, 0.20, 0.12, 0.08)
TGT_DIST <- matrix(0.0, nrow = 8L, ncol = 7L)
TGT_DIST[2, c(2, 4, 6)] <- c(0.25, 0.35, 0.40)
TGT_DIST[3, c(6, 7)] <- c(0.65, 0.35)
TGT_DIST[4, c(6, 7)] <- c(0.50, 0.50)
TGT_DIST[5, c(6, 7)] <- c(0.30, 0.70)
TGT_DIST[6, c(6, 7)] <- c(0.10, 0.90)
TGT_DIST[7, c(6, 7)] <- c(0.05, 0.95)
TGT_DIST[8, c(6, 7)] <- c(0.03, 0.97)
VAX_TGT_FRAC <- VAX_COV_CHN * TGT_DIST

# Load exported contact matrices & WPP demography
read_mat <- function(path) {
  df <- read.csv(path, row.names = 1, check.names = FALSE)
  as.matrix(df[AGE_KEYS, AGE_KEYS])
}
C_home <- read_mat(file.path(OUT_DIR, "ch4_m4_C_home.csv"))
C_school <- read_mat(file.path(OUT_DIR, "ch4_m4_C_school.csv"))
C_work <- read_mat(file.path(OUT_DIR, "ch4_m4_C_work_other.csv"))

wpp_df <- read.csv(file.path(OUT_DIR, "ch4_m4_wpp_demography.csv"), check.names = FALSE)
wpp_years <- as.numeric(wpp_df$year)
wpp_pop <- as.matrix(wpp_df[, AGE_KEYS])
wpp_births <- as.numeric(wpp_df$births)
n_yrs <- length(wpp_years)
y0_wpp <- wpp_years[1]
yl_wpp <- wpp_years[n_yrs]

# Load exact daily ECDC antibody kernels (>=40, >=80, >=100 IU/mL)
ecdc <- read.csv(file.path(TABLES, "ch4_ecdc_model4_response_categories.csv"))
ecdc <- ecdc[order(ecdc$days_since_source_model_origin), ]
grid_d <- 0:3652
k40_nom <- approx(ecdc$days_since_source_model_origin, 1.0 - ecdc$p_le40, xout = grid_d)$y
k80_nom <- approx(ecdc$days_since_source_model_origin, ecdc$p_gt80_le100 + ecdc$p_gt100, xout = grid_d)$y
k100_nom <- approx(ecdc$days_since_source_model_origin, ecdc$p_gt100, xout = grid_d)$y
m2_sum <- fromJSON(file.path(FUSION_DIR, "ch4_m2_summary_metrics.json"))
serion_ratio <- as.numeric(m2_sum$kernels$serion_100_scale_ratio)
k40_ser <- k40_nom * serion_ratio
k80_ser <- k80_nom * serion_ratio
k100_ser <- k100_nom * serion_ratio

# Build exact Lagrangian birth-cohort quadrature grid (163 nodes, strict birth lower bound)
AGE_BIN_EDGES <- c(0.0, 0.25, 1.0, 5.0, 10.0, 18.0, 40.0, 65.0, 101.0)
age_to_bin_r <- function(val) {
  for (a in 1:8) {
    if (val >= AGE_BIN_EDGES[a] && val < AGE_BIN_EDGES[a + 1L]) return(a)
  }
  8L
}

x_nodes_r <- c(
  (0:11 + 0.5) / 12.0,
  as.numeric(outer((0:3 + 0.5) / 4.0, 1:17, "+")),
  18:100 + 0.5
)
age_int_r <- c(rep(0L, 12L), rep(1:17, each = 4L), 18:100)
sub_frac_r <- c(rep(1.0 / 12.0, 12L), rep(0.25, 17L * 4L), rep(1.0, 83L))
n_nodes_r <- length(x_nodes_r)

cohort_segs_r <- vector("list", n_nodes_r)
for (i in seq_len(n_nodes_r)) {
  x <- x_nodes_r[i]
  max_tau <- min(3652L, as.integer(floor(x * 365.25)))
  ca <- age_to_bin_r(x)
  clo <- 0L
  sa <- integer(0); slo <- integer(0); shi <- integer(0)
  if (max_tau >= 1L) {
    for (tau in 1:max_tau) {
      ap <- age_to_bin_r(x - tau / 365.25)
      if (ap != ca) {
        sa <- c(sa, ca); slo <- c(slo, clo); shi <- c(shi, tau)
        ca <- ap; clo <- tau
      }
    }
  }
  sa <- c(sa, ca); slo <- c(slo, clo); shi <- c(shi, max_tau + 1L)
  cohort_segs_r[[i]] <- list(a = sa, lo = slo, hi = shi)
}

convolve_cohort_nodes_r <- function(day_idx, sr, k_daily, b0 = B0_DEFAULT) {
  L <- min(length(k_daily), day_idx)
  hist_mat <- sr[seq(day_idx, day_idx - L + 1L, by = -1L), , drop = FALSE]
  w_hist <- k_daily[1:L] * hist_mat
  csum <- rbind(rep(0.0, 8L), apply(w_hist, 2, cumsum))
  p_out <- numeric(n_nodes_r)
  for (i in seq_len(n_nodes_r)) {
    sg <- cohort_segs_r[[i]]
    acc <- 0.0
    for (s in seq_along(sg$a)) {
      lo <- sg$lo[s]
      if (lo < L) {
        hi <- min(sg$hi[s], L)
        acc <- acc + (csum[hi + 1L, sg$a[s]] - csum[lo + 1L, sg$a[s]])
      }
    }
    p_out[i] <- b0 + (1.0 - b0) * (1.0 - exp(-max(acc, 0.0)))
  }
  p_out
}

wpp101_df <- read.csv(file.path(OUT_DIR, "ch4_m4_wpp_single_age_2010_2025.csv"), check.names = FALSE)
wpp101_mat <- as.matrix(wpp101_df[, paste0("age_", 0:100)])
rownames(wpp101_mat) <- as.character(wpp101_df$year)

interval_weights_r <- function(yr, age_lo, age_hi) {
  p101 <- wpp101_mat[as.character(yr), ]
  mk <- (x_nodes_r >= age_lo) & (x_nodes_r < age_hi)
  w <- ifelse(mk, p101[age_int_r + 1L] * sub_frac_r, 0.0)
  w / sum(w)
}

sero_bounds_df <- read.csv(file.path(OUT_DIR, "ch4_m4_serology_age_bounds_audit.csv"), stringsAsFactors = FALSE)

pre_ramp_r <- function(cal_yr, pre_scale) {
  if (cal_yr <= 2016.5) return(pre_scale)
  if (cal_yr >= 2019.9) return(1.0)
  u <- (cal_yr - 2016.5) / 3.4
  pre_scale + (1.0 - pre_scale) * 0.5 * (1.0 - cos(pi * u))
}

phsm_mult <- function(cal_yr, r20, r21, r23) {
  if (cal_yr < 2020.06) return(c(1.0, 1.0))
  if (cal_yr < 2020.42) return(c(max(0.05, 1.0 - r20 - 0.15), max(0.05, 1.0 - r20)))
  if (cal_yr < 2022.75) {
    mv <- max(0.05, 1.0 - r21)
    return(c(mv, mv))
  }
  if (cal_yr < 2023.17) return(c(max(0.05, 1.0 - r23 - 0.10), max(0.05, 1.0 - r23)))
  if (cal_yr < 2023.58) {
    pr <- (cal_yr - 2023.17) / 0.41
    bs <- max(0.05, 1.0 - r23 - 0.10)
    bo <- max(0.05, 1.0 - r23)
    return(c(bs + (1.0 - bs) * pr, bo + (1.0 - bo) * pr))
  }
  c(1.0, 1.0)
}

rhs_r <- function(cal_yr, doy, st, beta0, pre_scale, r20, r21, r23, dr_yr, return_aux = FALSE) {
  alpha_r <- 2.0 / (dr_yr * 365.25)
  alpha_w <- alpha_r
  vax_rate <- 2.0 / 365.0
  max_f <- 0.01

  stp <- pmax(st, 0.0)
  N <- pmax(rowSums(stp), 1.0)

  mm <- phsm_mult(cal_yr, r20, r21, r23)
  pm <- pre_ramp_r(cal_yr, pre_scale)
  C_t <- C_home + mm[1] * C_school + mm[2] * C_work
  seas <- 1.0 + SEAS_AMP * cos(2.0 * pi * (doy - SEAS_PHASE) / 365.25)

  I_blk <- stp[, 15:21, drop = FALSE]
  A_blk <- stp[, 22:28, drop = FALSE]
  J_sym <- as.numeric(I_blk %*% INF_ORIG) / N
  J_asym <- as.numeric(A_blk %*% (RHO_A * INF_ORIG)) / N
  J_tot <- J_sym + J_asym
  lam <- pmax(beta0 * pm * seas * as.numeric(C_t %*% J_tot), 0.0)

  ib <- sum(N) * IMPORT_RATE_PER_100K_YR / 1e5 / 365.25
  imp_a <- ib * IMPORT_AGE_W

  X_blk <- stp[, 1:7, drop = FALSE]
  E_blk <- stp[, 8:14, drop = FALSE]
  R_vec <- stp[, 29]
  W_vec <- stp[, 30]

  xs <- pmax(rowSums(X_blk), 1e-12)
  bsf <- ETA_BOOST * lam * W_vec
  bkf <- (1.0 - ETA_BOOST) * S_W * lam * W_vec

  fao <- (lam * X_blk) * rep(SUS_ORIG, each = 8L)
  uao <- pmin((imp_a / xs) * X_blk, 0.5 * X_blk)

  pr <- SIGMA * E_blk
  syo <- P_SYM_8x7 * pr
  asyo <- (1.0 - P_SYM_8x7) * pr
  rca <- rowSums(GAMMA_I * I_blk + GAMMA_A * A_blk)

  dY <- matrix(0.0, nrow = 8L, ncol = 30L)
  dY[, 1:7] <- -(fao + uao)
  dY[, 8:14] <- fao + uao - pr
  dY[, 8] <- dY[, 8] + bkf
  dY[, 15:21] <- syo - GAMMA_I * I_blk
  dY[, 22:28] <- asyo - GAMMA_A * A_blk

  # Vaccine waning (cols 2->3->1, 4->5->1, 6->7->1)
  for (ri in c(2L, 4L, 6L)) {
    frw <- W_VAX * stp[, ri]
    fws <- W_VAX * stp[, ri + 1L]
    dY[, ri] <- dY[, ri] - frw
    dY[, ri + 1L] <- dY[, ri + 1L] + frw - fws
    dY[, 1L] <- dY[, 1L] + fws
  }

  dY[, 29] <- rca - alpha_r * R_vec + bsf
  dY[, 30] <- alpha_r * R_vec - alpha_w * W_vec - bsf - bkf
  dY[, 1L] <- dY[, 1L] + alpha_w * W_vec

  # Exact Chapter 7 routine vaccination relaxation operator
  des_mat <- N * VAX_TGT_FRAC[, 2:7, drop = FALSE]
  def_mat <- pmax(des_mat - X_blk[, 2:7, drop = FALSE], 0.0)
  def_mat[VAX_TGT_FRAC[, 2:7, drop = FALSE] <= 0.0] <- 0.0
  td <- rowSums(def_mat)
  act <- td > 0.0 & VAX_COV_CHN > 0.0
  if (any(act)) {
    tfl <- pmin(vax_rate * td[act], max_f * stp[act, 1L])
    dY[act, 1L] <- dY[act, 1L] - tfl
    dY[act, 2:7] <- dY[act, 2:7] + (tfl / td[act]) * def_mat[act, , drop = FALSE]
  }

  # Demography interpolation
  if (cal_yr <= y0_wpp) {
    pt <- wpp_pop[1L, ]
    by <- wpp_births[1L]
  } else if (cal_yr >= yl_wpp) {
    pt <- wpp_pop[n_yrs, ]
    by <- wpp_births[n_yrs]
  } else {
    ix <- as.integer(floor(cal_yr - y0_wpp)) + 1L
    fr <- cal_yr - wpp_years[ix]
    pt <- (1.0 - fr) * wpp_pop[ix, ] + fr * wpp_pop[ix + 1L, ]
    by <- (1.0 - fr) * wpp_births[ix] + fr * wpp_births[ix + 1L]
  }

  # Aging + births + demographic nudge
  fl_age <- AGING_RATE[1:7] * stp[1:7, , drop = FALSE]
  dY[1:7, ] <- dY[1:7, ] - fl_age
  dY[2:8, ] <- dY[2:8, ] + fl_age
  dY[1L, 1L] <- dY[1L, 1L] + by / 365.25
  dY[8L, ] <- dY[8L, ] - AGING_RATE[8L] * stp[8L, ]

  ndg <- (pt - N) / (30.0 * N)
  dY <- dY + ndg * stp

  if (!return_aux) return(dY)
  list(
    dY = dY, N = N,
    inf_rate = (rowSums(fao + uao) + bkf) / N,
    bst_rate = bsf / N,
    sym_rate = rowSums(syo) / N,
    J_sym = J_sym, J_asym = J_asym
  )
}

run_regime_r <- function(beta0, pre_scale, r20, r21, r23, dr_yr) {
  Y <- matrix(0.0, nrow = 8L, ncol = 30L)
  ir <- c(0.0, 0.02, 0.05, 0.12, 0.25, 0.45, 0.52, 0.58)
  iw <- c(0.0, 0.01, 0.02, 0.08, 0.15, 0.25, 0.28, 0.28)
  for (a in 1:8) {
    p0 <- wpp_pop[1L, a]
    vc <- VAX_COV_CHN[a]
    rem <- max(0.05, 1.0 - vc)
    sf <- max(0.05, rem * (1.0 - ir[a] - iw[a]))
    Y[a, 1L] <- p0 * sf
    Y[a, 2:7] <- p0 * vc * TGT_DIST[a, 2:7]
    Y[a, 29L] <- p0 * ir[a] * rem
    Y[a, 30L] <- p0 * iw[a] * rem
    Y[a, 15L] <- p0 * 5e-5
    Y[a, 22L] <- p0 * 1e-4
  }

  start_yr <- 1955
  end_yr <- 2026
  rec_start_yr <- 1999
  n_days <- as.integer(round((end_yr - start_yr) * 365.25))
  rec_start_d <- as.integer(round((rec_start_yr - start_yr) * 365.25))
  n_rec <- n_days - rec_start_d + 2L

  rec_cal <- numeric(n_rec)
  rec_inf <- matrix(0.0, nrow = n_rec, ncol = 8L)
  rec_bst <- matrix(0.0, nrow = n_rec, ncol = 8L)
  rec_sym <- matrix(0.0, nrow = n_rec, ncol = 8L)
  rec_pop <- matrix(0.0, nrow = n_rec, ncol = 8L)
  rec_Js <- matrix(0.0, nrow = n_rec, ncol = 8L)
  rec_Ja <- matrix(0.0, nrow = n_rec, ncol = 8L)

  snap_targets <- c(2019.5, 2020.25, 2024.45)
  snaps <- vector("list", 3L)
  snap_done <- rep(FALSE, 3L)

  ridx <- 0L
  for (step in 0:n_days) {
    cy <- start_yr + step / 365.25
    doy <- step %% 365.25

    if (step >= rec_start_d && ridx < n_rec) {
      ridx <- ridx + 1L
      aux <- rhs_r(cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, return_aux = TRUE)
      rec_cal[ridx] <- cy
      rec_inf[ridx, ] <- aux$inf_rate
      rec_bst[ridx, ] <- aux$bst_rate
      rec_sym[ridx, ] <- aux$sym_rate
      rec_pop[ridx, ] <- aux$N
      rec_Js[ridx, ] <- aux$J_sym
      rec_Ja[ridx, ] <- aux$J_asym
      for (si in 1:3) {
        if (!snap_done[si] && cy >= snap_targets[si]) {
          snaps[[si]] <- Y
          snap_done[si] <- TRUE
        }
      }
      k1 <- aux$dY
    } else if (step < n_days) {
      k1 <- rhs_r(cy, doy, Y, beta0, pre_scale, r20, r21, r23, dr_yr, return_aux = FALSE)
    }

    if (step == n_days) break

    tm <- step + 0.5
    cm <- start_yr + tm / 365.25
    dm <- tm %% 365.25
    k2 <- rhs_r(cm, dm, Y + 0.5 * k1, beta0, pre_scale, r20, r21, r23, dr_yr)
    k3 <- rhs_r(cm, dm, Y + 0.5 * k2, beta0, pre_scale, r20, r21, r23, dr_yr)
    te <- step + 1.0
    ce <- start_yr + te / 365.25
    de <- te %% 365.25
    k4 <- rhs_r(ce, de, Y + k3, beta0, pre_scale, r20, r21, r23, dr_yr)

    Y <- pmax(Y + (1.0 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 0.0)
  }

  list(
    cal = rec_cal[1:ridx],
    inf = rec_inf[1:ridx, , drop = FALSE],
    bst = rec_bst[1:ridx, , drop = FALSE],
    sym = rec_sym[1:ridx, , drop = FALSE],
    pop = rec_pop[1:ridx, , drop = FALSE],
    Js = rec_Js[1:ridx, , drop = FALSE],
    Ja = rec_Ja[1:ridx, , drop = FALSE],
    snaps = snaps
  )
}

ngm_r <- function(state, beta0, pre_scale, cal_yr, r20, r21, r23) {
  stp <- pmax(state, 0.0)
  N <- pmax(rowSums(stp), 1.0)
  mm <- phsm_mult(cal_yr, r20, r21, r23)
  pm <- pre_ramp_r(cal_yr, pre_scale)
  C_t <- C_home + mm[1] * C_school + mm[2] * C_work

  S_eff <- numeric(8L)
  tau_I <- numeric(8L)
  tau_A <- numeric(8L)
  for (a in 1:8) {
    w_o <- stp[a, 1:7] * SUS_ORIG
    w_b <- (1.0 - ETA_BOOST) * S_W * stp[a, 30L]
    ts <- sum(w_o) + w_b
    S_eff[a] <- ts / N[a]
    pi_o <- w_o / ts
    pi_o[1L] <- pi_o[1L] + w_b / ts
    tau_I[a] <- sum(pi_o * INF_ORIG * P_SYM_8x7[a, ] * (1.0 / GAMMA_I))
    tau_A[a] <- sum(pi_o * INF_ORIG * (1.0 - P_SYM_8x7[a, ]) * RHO_A * (1.0 / GAMMA_A))
  }
  b_eff <- beta0 * pm
  K_I <- b_eff * (S_eff * C_t) * rep(tau_I, each = 8L)
  K_A <- b_eff * (S_eff * C_t) * rep(tau_A, each = 8L)
  K_tot <- K_I + K_A
  er <- eigen(K_tot)
  idx <- which.max(Re(er$values))
  Re_val <- Re(er$values[idx])
  u <- abs(Re(er$vectors[, idx]))
  el <- eigen(t(K_tot))
  idx_l <- which.max(Re(el$values))
  v <- abs(Re(el$vectors[, idx_l]))
  v <- v / sum(v * u)
  E_A <- outer(v, u) * K_A / Re_val
  E_tot <- outer(v, u) * K_tot / Re_val
  list(
    Re = Re_val,
    asym_share_pct = sum(E_A) * 100.0,
    school_5_17_pct = sum(E_tot[, c(4L, 5L)]) * 100.0,
    adult_18p_pct = sum(E_tot[, c(6L, 7L, 8L)]) * 100.0
  )
}

# Load Python summary & CSVs for comparison
py_sum <- fromJSON(file.path(OUT_DIR, "ch4_m4_summary_metrics.json"))
py_ann <- read.csv(file.path(OUT_DIR, "ch4_m4_annual_burden_trajectories.csv"))
py_dec <- read.csv(file.path(OUT_DIR, "ch4_m4_surge_decomposition_2021_2024.csv"))
py_wai <- read.csv(file.path(OUT_DIR, "ch4_m4_dynamic_waifw_phases.csv"))
py_ser <- read.csv(file.path(OUT_DIR, "ch4_m4_serology_convolved_fit.csv"))

checks <- list()
add_chk <- function(regime, metric, py_val, r_val) {
  rel <- abs(py_val - r_val) / max(abs(py_val), 1e-12)
  checks[[length(checks) + 1L]] <<- data.frame(
    regime = regime, metric = metric, py_value = py_val, r_value = r_val,
    rel_diff = rel, pass = rel < 5e-4, stringsAsFactors = FALSE
  )
}

for (reg in c("ch7_baseline_serion2008", "long_immunity_nominal_ecdc")) {
  cfg <- py_sum$regimes[[reg]]
  cat("Cross-verifying in Base R:", reg, "...\n")
  t0 <- proc.time()[[3]]
  sim <- run_regime_r(cfg$beta0, cfg$pre_scale, cfg$r20, cfg$r21, cfg$r23, cfg$dr_yr)
  cat(sprintf("  Completed 71-yr RK4 in %.1fs\n", proc.time()[[3]] - t0))

  ann_sub <- py_ann[py_ann$regime == reg, ]
  for (yr in c(2010L, 2014L, 2016L, 2018L, 2019L, 2020L, 2021L, 2024L, 2025L)) {
    mk <- sim$cal >= yr & sim$cal < (yr + 1.0)
    inf_10k <- sum(sim$inf[mk, ] * sim$pop[mk, ]) / 1e4
    sym_10k <- sum(sim$sym[mk, ] * sim$pop[mk, ]) / 1e4
    row_py <- ann_sub[ann_sub$year == yr, ]
    add_chk(reg, paste0("inf_total_10k_", yr), row_py$inf_total_10k, inf_10k)
    add_chk(reg, paste0("sym_total_10k_", yr), row_py$sym_total_10k, sym_10k)
  }

  # Mid-2024 exact Lagrangian birth-cohort convolution & dilution ratio
  sr <- sim$inf + cfg$psi_boost * sim$bst
  k_map <- if (cfg$kinetics == "serion_2008_scaled") {
    list("40" = k40_ser, "80" = k80_ser, "100" = k100_ser)
  } else {
    list("40" = k40_nom, "80" = k80_nom, "100" = k100_nom)
  }
  k100 <- k_map[["100"]]
  om100 <- sum(k100) / 365.25
  di24 <- which.min(abs(sim$cal - 2024.5))
  p_nodes_24 <- convolve_cohort_nodes_r(di24, sr, k100, B0_DEFAULT)
  p100_r <- numeric(8L)
  for (a in 1:8) {
    w_a <- interval_weights_r(2024L, AGE_BIN_EDGES[a], AGE_BIN_EDGES[a + 1L])
    p100_r[a] <- sum(w_a * p_nodes_24)
  }
  l_inv <- -log(pmin(pmax((1.0 - p100_r) / (1.0 - B0_DEFAULT), 1e-9), 1.0)) / om100
  mk24 <- sim$cal >= 2024 & sim$cal < 2025
  p24 <- colMeans(sim$pop[mk24, ])
  true_r24 <- sum(sr[mk24, ] * sim$pop[mk24, ]) / sum(p24) * 1e5
  stat_r24 <- sum((p24 / sum(p24)) * (1.0 - exp(-l_inv)) * 1e5)
  dil_r <- stat_r24 / true_r24
  row_py24 <- ann_sub[ann_sub$year == 2024L, ]
  add_chk(reg, "p100_convolved_all_pct_2024", row_py24$p100_convolved_all_pct, sum((p24 / sum(p24)) * p100_r) * 100.0)
  add_chk(reg, "p100_convolved_5_9_pct_2024", row_py24$p100_convolved_5_9_pct, p100_r[4L] * 100.0)
  add_chk(reg, "dilution_ratio_2024", row_py24$dilution_ratio_static_over_true, dil_r)

  # Independently verify key birth-cohort serology strata (children, adolescents, all-ages)
  ser_sub <- py_ser[py_ser$regime == reg, ]
  for (oid in c("CQ_2015_5_6", "CQ_2015_7_14", "JS_2019_22_5_9", "JS6_2024_5_9", "WJ_2024_6_9", "SD6_2024_all", "HN_2024_ge3")) {
    sb <- sero_bounds_df[sero_bounds_df$obs_id == oid, ]
    di_s <- which.min(abs(sim$cal - sb$survey_yr))
    pn_s <- convolve_cohort_nodes_r(di_s, sr, k_map[[as.character(sb$cutoff)]], B0_DEFAULT)
    ws <- interval_weights_r(sb$wpp_yr, sb$age_lo, sb$age_hi)
    pred_r <- sum(ws * pn_s) * 100.0
    pred_py <- ser_sub$pred_pct[ser_sub$obs_id == oid]
    add_chk(reg, paste0("sero_cohort_", oid), pred_py, pred_r)
  }

  # 2021->2024 F_epi across 5 age bands
  mk21 <- sim$cal >= 2021 & sim$cal < 2022
  p21 <- colMeans(sim$pop[mk21, ])
  s21 <- colSums(sim$sym[mk21, ] * sim$pop[mk21, ])
  s24 <- colSums(sim$sym[mk24, ] * sim$pop[mk24, ])
  bands <- list("<1岁" = c(1L, 2L), "1～4岁" = 3L, "5～9岁" = 4L, "10～19岁" = 5L, "≥20岁" = c(6L, 7L, 8L), "全人群合计" = 1:8)
  dec_sub <- py_dec[py_dec$regime == reg, ]
  for (bn in names(bands)) {
    gi <- bands[[bn]]
    fe_r <- (sum(s24[gi]) / sum(p24[gi])) / (sum(s21[gi]) / sum(p21[gi]))
    fe_py <- dec_sub$F_epi[dec_sub$age_band == bn]
    add_chk(reg, paste0("F_epi_", bn), fe_py, fe_r)
  }

  # NGM Re & hidden asymptomatic share (2019 baseline & 2024 peak)
  ng19 <- ngm_r(sim$snaps[[1L]], cfg$beta0, cfg$pre_scale, 2019.5, cfg$r20, cfg$r21, cfg$r23)
  ng24 <- ngm_r(sim$snaps[[3L]], cfg$beta0, cfg$pre_scale, 2024.45, cfg$r20, cfg$r21, cfg$r23)
  add_chk(reg, "ngm_Re_2019", cfg$ngm_2019$Re, ng19$Re)
  add_chk(reg, "ngm_asym_share_2019", cfg$ngm_2019$asym_share_pct, ng19$asym_share_pct)
  add_chk(reg, "ngm_Re_2024_peak", cfg$ngm_2024_peak$Re, ng24$Re)
  add_chk(reg, "ngm_asym_share_2024_peak", cfg$ngm_2024_peak$asym_share_pct, ng24$asym_share_pct)

  # Dynamic WAIFW 0-2m adult share across 2019, 2020 lockdown, 2024 peak
  ph_list <- list(
    "2019_base" = c(2019.0, 2020.0),
    "2020_lockdown" = c(2020.08, 2020.42),
    "2024_resurg" = c(2024.0, 2025.0)
  )
  wai_sub <- py_wai[py_wai$regime == reg & py_wai$infant_group == "0～2月龄", ]
  for (pk in names(ph_list)) {
    w <- ph_list[[pk]]
    idxs <- which(sim$cal >= w[1] & sim$cal < w[2])
    fs <- numeric(8L); fa <- numeric(8L)
    for (d in idxs) {
      mm <- phsm_mult(sim$cal[d], cfg$r20, cfg$r21, cfg$r23)
      c0 <- C_home[1L, ] + mm[1] * C_school[1L, ] + mm[2] * C_work[1L, ]
      fs <- fs + c0 * sim$Js[d, ]
      fa <- fa + c0 * sim$Ja[d, ]
    }
    sh <- (fs + fa) / sum(fs + fa) * 100.0
    row_w <- wai_sub[wai_sub$phase_key == pk, ]
    add_chk(reg, paste0("waifw_02m_adult_pct_", pk), row_w$source_adult_18p_pct, sum(sh[6:8]))
    add_chk(reg, paste0("waifw_02m_sib_pct_", pk), row_w$source_sibling_1_17_pct, sum(sh[3:5]))
  }
}

res_df <- do.call(rbind, checks)
write.csv(res_df, file.path(OUT_DIR, "ch4_m4_dual_engine_verification.csv"), row.names = FALSE)
n_pass <- sum(res_df$pass)
n_tot <- nrow(res_df)
max_diff <- max(res_df$rel_diff)
cat(sprintf("\n=== BASE R CROSS-VERIFICATION COMPLETE: %d/%d PASSED (max rel diff = %.2e) ===\n", n_pass, n_tot, max_diff))
if (n_pass < n_tot) {
  print(res_df[!res_df$pass, ])
  quit(status = 1)
}
