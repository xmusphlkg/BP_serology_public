#!/usr/bin/env Rscript
# Independent Base R Cross-Verification Engine for Chapter 4 Three-Module
# Sero-Epidemiological & Multi-Source Mechanistic Fusion Framework (Wave 1B).
# Re-estimates Module 1 (Joint Censored Probit-Log-Titer, Stage-1 GOF, JS6 Full-Sample
# Recovery, Two-Level REML+CRVE, True CRVE Curve Band, Free-tau LOO drop ZJ2020 & Exact-9,
# Deduplicated 20-Country 30-Cohort Uniform-Span Elasticity, Clean PT-IgG Age Regression),
# Module 2 (ECDC Dual Kernels, Dai 2025 Table 2 Direct Infant Hospitalization, Contact NGM,
# 26-Obs Mixture-Weighted Catalytic MLE [nominal_ecdc, serion_2008_scaled, strict_13], S2==S3a),
# and Module 3 (Maternal-Cord-Neonatal Decay & 0-180d Timeliness Person-Days)
# independently in Base R and asserts strict agreement with Python outputs.

options(stringsAsFactors = FALSE)
root <- normalizePath(getwd())
tables_dir <- file.path(root, "data/tables")
s3_dir <- file.path(root, "data/demography_contact")
fus_dir <- file.path(root, "results/fusion")

REG_LAMBDA_MU <- 1e-3
REG_LAMBDA_ETA <- 0.10
REG_ETA0 <- log(1.30)

fit_joint_censored_r <- function(strata_counts, strata_cutoffs, assay_delta = 0.0) {
  G <- length(strata_counts)
  log_c_list <- lapply(strata_cutoffs, function(ct) log(as.numeric(ct)) - assay_delta)
  totals <- vapply(strata_counts, sum, numeric(1))

  fn <- function(par) {
    mus <- par[seq_len(G)]
    eta <- min(max(par[G + 1L], -2.0), 2.0)
    sigma <- exp(eta)
    ll <- 0.0
    for (g in seq_len(G)) {
      z <- (log_c_list[[g]] - mus[g]) / sigma
      cdf_ext <- c(0.0, pnorm(z), 1.0)
      pi_v <- pmax(cdf_ext[-1] - cdf_ext[-length(cdf_ext)], 1e-15)
      ll <- ll + sum(strata_counts[[g]] * log(pi_v))
    }
    pen <- 0.5 * REG_LAMBDA_MU * sum(mus^2) + 0.5 * REG_LAMBDA_ETA * ((par[G + 1L] - REG_ETA0)^2)
    -(ll - pen)
  }

  gr <- function(par) {
    mus <- par[seq_len(G)]
    eta <- min(max(par[G + 1L], -2.0), 2.0)
    sigma <- exp(eta)
    grad <- numeric(G + 1L)
    for (g in seq_len(G)) {
      z <- (log_c_list[[g]] - mus[g]) / sigma
      cdf_ext <- c(0.0, pnorm(z), 1.0)
      pdf_ext <- c(0.0, dnorm(z), 0.0)
      zpdf_ext <- c(0.0, z * dnorm(z), 0.0)
      pi_v <- pmax(cdf_ext[-1] - cdf_ext[-length(cdf_ext)], 1e-15)
      w <- strata_counts[[g]] / pi_v
      grad[g] <- sum(-w * (pdf_ext[-1] - pdf_ext[-length(pdf_ext)]) / sigma) - REG_LAMBDA_MU * mus[g]
      grad[G + 1L] <- grad[G + 1L] + sum(-w * (zpdf_ext[-1] - zpdf_ext[-length(zpdf_ext)]))
    }
    grad[G + 1L] <- grad[G + 1L] - REG_LAMBDA_ETA * (par[G + 1L] - REG_ETA0)
    -grad
  }

  x0 <- c(rep(1.5, G), REG_ETA0)
  opt <- optim(x0, fn, gr, method = "BFGS", control = list(reltol = 1e-13, maxit = 1000))
  mus_hat <- opt$par[seq_len(G)]
  sigma_hat <- exp(opt$par[G + 1L])

  g2_tot <- 0.0
  for (g in seq_len(G)) {
    z <- (log_c_list[[g]] - mus_hat[g]) / sigma_hat
    cdf_ext <- c(0.0, pnorm(z), 1.0)
    pi_v <- pmax(cdf_ext[-1] - cdf_ext[-length(cdf_ext)], 1e-15)
    exp_c <- totals[g] * pi_v
    nv <- strata_counts[[g]]
    pos <- nv > 0
    g2_tot <- g2_tot + 2.0 * sum(nv[pos] * log(nv[pos] / exp_c[pos]))
  }
  list(mus = mus_hat, sigma = sigma_hat, g2 = g2_tot, par = opt$par)
}

fit_two_level_reml_r <- function(y, v, X, cluster_ids) {
  u_ids <- unique(cluster_ids)
  G <- length(u_ids)
  N <- nrow(X)
  p <- ncol(X)

  eval_reml <- function(t2) {
    XtWX <- matrix(0.0, p, p)
    XtWy <- numeric(p)
    ldv <- 0.0
    yvy <- 0.0
    for (cid in u_ids) {
      idx <- which(cluster_ids == cid)
      yc <- y[idx]; vc <- v[idx]; Xc <- X[idx, , drop = FALSE]
      inv_d <- 1.0 / vc
      sd <- sum(inv_d)
      den <- 1.0 + t2 * sd
      ldv <- ldv + sum(log(vc)) + log(den)
      DX <- Xc * inv_d
      Dy <- yc * inv_d
      s_DX <- colSums(DX)
      s_Dy <- sum(Dy)
      XtWX <- XtWX + crossprod(Xc, DX) - (t2 / den) * tcrossprod(s_DX)
      XtWy <- XtWy + as.numeric(crossprod(Xc, Dy)) - (t2 / den) * s_DX * s_Dy
      yvy <- yvy + sum(yc * Dy) - (t2 / den) * (s_Dy^2)
    }
    beta <- as.numeric(solve(XtWX, XtWy))
    ld_xwx <- as.numeric(determinant(XtWX, logarithm = TRUE)$modulus)
    q <- yvy - sum(beta * XtWy)
    nll <- 0.5 * ((N - p) * log(2.0 * pi) + ldv + ld_xwx + q)
    list(nll = nll, beta = beta, cov_model = solve(XtWX))
  }

  opt <- optimize(function(x) eval_reml(x)$nll, interval = c(0.0, 5.0), tol = 1e-10)
  t2_hat <- opt$minimum
  res <- eval_reml(t2_hat)
  beta_hat <- res$beta
  cov_mod <- res$cov_model

  meat <- matrix(0.0, p, p)
  for (cid in u_ids) {
    idx <- which(cluster_ids == cid)
    yc <- y[idx]; vc <- v[idx]; Xc <- X[idx, , drop = FALSE]
    rc <- as.numeric(yc - Xc %*% beta_hat)
    inv_d <- 1.0 / vc
    sd <- sum(inv_d)
    den <- 1.0 + t2_hat * sd
    s_dr <- sum(inv_d * rc)
    Vinv_r <- inv_d * rc - (t2_hat / den) * inv_d * s_dr
    sc <- as.numeric(crossprod(Xc, Vinv_r))
    meat <- meat + tcrossprod(sc)
  }
  cr1 <- (G / max(G - 1.0, 1.0)) * ((N - 1.0) / max(N - p, 1.0))
  cov_crve <- cr1 * (cov_mod %*% meat %*% cov_mod)
  se_crve <- sqrt(diag(cov_crve))
  df_crve <- max(G - p, 1L)
  p_crve <- 2.0 * (1.0 - pt(abs(beta_hat / se_crve), df = df_crve))
  list(
    tau2 = t2_hat, beta = beta_hat, se_model = sqrt(diag(cov_mod)), se_crve = se_crve,
    p_crve = p_crve, df_crve = df_crve, cov_model = cov_mod, cov_crve = cov_crve, nll = res$nll
  )
}

fit_m1_subset_free_tau_r <- function(df_sub) {
  y <- df_sub$mu_hat
  v <- df_sub$se_mu^2
  cl <- df_sub$study_id
  ages <- df_sub$age_mid
  res_p5 <- as.numeric(df_sub$epi_phase == "Resurgence_2023_2025") * as.numeric(ages >= 5.0)
  ser <- as.numeric(df_sub$assay_group == "Serion_IU_ELISA")
  make_X <- function(tau_ab) {
    rise <- 1.0 - exp(-pmax(ages - 0.22, 0.0) / 0.16)
    dec <- exp(-pmax(ages - 1.60, 0.0) / tau_ab)
    cbind(1.0, rise * dec, log1p(pmax(ages - 3.0, 0.0) / 5.0), res_p5, ser)
  }
  opt <- optimize(function(tb) fit_two_level_reml_r(y, v, make_X(tb), cl)$nll, interval = c(1.0, 6.0), tol = 1e-7)
  tau_hat <- opt$minimum
  nll_best <- opt$objective
  for (bnd in c(1.0, 6.0)) {
    nll_b <- fit_two_level_reml_r(y, v, make_X(bnd), cl)$nll
    if (nll_b < nll_best) {
      tau_hat <- bnd; nll_best <- nll_b
    }
  }
  fit <- fit_two_level_reml_r(y, v, make_X(tau_hat), cl)
  list(tau_ab = tau_hat, fit = fit)
}

checks <- list()
add_check <- function(module, metric, py_val, r_val, tol = 1e-4) {
  diff <- abs(as.numeric(py_val) - as.numeric(r_val))
  checks[[length(checks) + 1L]] <<- data.frame(
    module = module,
    metric = metric,
    python_value = round(as.numeric(py_val), 6),
    r_value = round(as.numeric(r_val), 6),
    abs_diff = signif(diff, 6),
    tolerance = tol,
    status = ifelse(diff <= tol, "PASS", "FAIL")
  )
}

# ---------------------------------------------------------------------------
# 1. Verify Module 1 (Refactored Wave 1A)
# ---------------------------------------------------------------------------
m1_json <- jsonlite::fromJSON(file.path(fus_dir, "ch4_m1_summary_metrics.json"))
m1_strata <- read.csv(file.path(fus_dir, "ch4_m1_chinese_lifespan_strata.csv"))
m1_params <- read.csv(file.path(fus_dir, "ch4_m1_hierarchical_parameters.csv"))
m1_curves <- read.csv(file.path(fus_dir, "ch4_m1_lifespan_predicted_curves.csv"))
m1_loo <- read.csv(file.path(fus_dir, "ch4_m1_loo_sensitivity.csv"))
m1_cohorts <- read.csv(file.path(fus_dir, "ch4_m1_multicutoff_30cohorts.csv"))

# 1A. Re-verify Zhejiang 2020 10-stratum joint fit + Stage-1 G^2 directly from raw table
zj <- read.csv(file.path(tables_dir, "ch4_zhejiang_serology_2020.csv"))
zj <- zj[zj$age_group_raw != "Total", ]
zj_c <- lapply(seq_len(nrow(zj)), function(i) {
  n <- zj$tested[i]; l5 <- zj$anti_pt_lt5_n[i]; g20 <- zj$anti_pt_ge20_n[i]
  g80 <- zj$anti_pt_ge80_n[i]; g100 <- zj$anti_pt_ge100_n[i]
  c(l5, n - l5 - g20, g20 - g80, g80 - g100, g100)
})
zj_r <- fit_joint_censored_r(zj_c, replicate(nrow(zj), c(5, 20, 80, 100), simplify = FALSE))
zj_py <- m1_strata[m1_strata$study_id == "ZJ2020", ]
add_check("M1_JointLatent", "ZJ2020_shared_sigma", zj_py$sigma_study[1], zj_r$sigma, 1e-5)
add_check("M1_JointLatent", "ZJ2020_G2_deviance", m1_json$lifespan_model$stage1_gof_summary$ZJ2020$g2_deviance, zj_r$g2, 1e-2)
for (i in c(1L, 4L, 8L, 10L)) {
  add_check("M1_JointLatent", paste0("ZJ2020_mu_row", i), zj_py$mu_hat[i], zj_r$mus[i], 1e-5)
}

# 1B. Re-verify JS6_2024 full-sample 10-stratum 4-bin recovery directly from ch1_denovo_china.csv
dn <- read.csv(file.path(tables_dir, "ch1_denovo_china.csv"))
js6_full <- dn[dn$record_id == "sinomed:2026293908" & dn$vaccine_rule == "未报告近期接种排除", ]
js6_ags <- c("<1岁", "1–2岁", "3–4岁", "5–6岁", "7–9岁", "10–14岁", "15–19岁", "20–29岁", "30–39岁", "≥40岁")
n_eq_js6 <- 2698.0 / 10.0
js6_c <- lapply(js6_ags, function(ag) {
  p5 <- js6_full$estimate[js6_full$age_group == ag & js6_full$threshold == "<5 IU/mL"][1] / 100.0
  p20 <- js6_full$estimate[js6_full$age_group == ag & js6_full$threshold == "≥20 IU/mL"][1] / 100.0
  p80 <- js6_full$estimate[js6_full$age_group == ag & js6_full$threshold == "≥80 IU/mL"][1] / 100.0
  c(n_eq_js6 * p5, n_eq_js6 * (1.0 - p5 - p20), n_eq_js6 * (p20 - p80), n_eq_js6 * p80)
})
js6_r <- fit_joint_censored_r(js6_c, replicate(10L, c(5, 20, 80), simplify = FALSE))
js6_py <- m1_strata[m1_strata$study_id == "JS6_2024", ]
add_check("M1_JS6_Fix", "JS6_shared_sigma", js6_py$sigma_study[1], js6_r$sigma, 1e-5)
add_check("M1_JS6_Fix", "JS6_G2_deviance", m1_json$lifespan_model$stage1_gof_summary$JS6_2024$g2_deviance, js6_r$g2, 1e-2)
add_check("M1_JS6_Fix", "JS6_ge5y_obs_ge80_median",
          m1_json$lifespan_model$high_titer_ge80_synthesis$direct_obs_ge80_ge5y$resurgence_js6_full_sample$median_pct,
          median(js6_py$obs_ge80_pct[js6_py$age_mid >= 5.0]), 1e-4)

# Verify true mixture P(C >= 80) vs omega_boost_pct formula on >=5y strata
mu_b <- m1_json$lifespan_model$ecdc_mu_boost
sig_b <- m1_json$lifespan_model$ecdc_sigma_boost
p80_b <- 1.0 - pnorm((log(80.0) - mu_b) / sig_b)
s5_res <- m1_strata[m1_strata$age_mid >= 5.0 & m1_strata$epi_phase == "Resurgence_2023_2025" & !is.na(m1_strata$omega_boost_pct), ]
p80_w_res <- 1.0 - pnorm((log(80.0) - s5_res$mu_wane_mix) / pmin(s5_res$sigma_study, 1.15))
om_res <- s5_res$omega_boost_pct / 100.0
p80_mix_r <- ((1.0 - om_res) * p80_w_res + om_res * p80_b) * 100.0
add_check("M1_JS6_Fix", "resurg_ge5y_true_p_ge80_mix_median",
          m1_json$lifespan_model$high_titer_ge80_synthesis$true_p_ge80_mix_model_ge5y$resurgence_all$median_pct,
          median(p80_mix_r), 1e-3)

# 1C. Re-verify REML profile over tau_ab, CRVE coefficients, true CRVE curve CI, LOO drop ZJ2020 & Exact-9
res_full_r <- fit_m1_subset_free_tau_r(m1_strata)
fit_m1_r <- res_full_r$fit
add_check("M1_REML_Lifespan", "tau_ab_years", m1_json$lifespan_model$tau_ab_years, res_full_r$tau_ab, 1e-4)
add_check("M1_REML_Lifespan", "log_titer_vax_component_halving_yr",
          m1_json$lifespan_model$log_titer_vax_component_halving_yr, res_full_r$tau_ab * log(2.0), 1e-4)
add_check("M1_REML_Lifespan", "tau2_between_main", m1_json$lifespan_model$tau2_between_main, fit_m1_r$tau2, 1e-4)
for (j in seq_len(nrow(m1_params))) {
  add_check("M1_REML_Lifespan", paste0("beta_", m1_params$param_code[j]), m1_params$beta_main[j], fit_m1_r$beta[j], 1e-4)
  add_check("M1_REML_Lifespan", paste0("se_crve_", m1_params$param_code[j]), m1_params$se_crve_main[j], fit_m1_r$se_crve[j], 1e-4)
}

# Verify true CRVE 95% CI band on Figure 4-11 predicted curve at age = 20y
c_b20 <- m1_curves[m1_curves$epi_phase == "Baseline_PreResurg" & abs(m1_curves$age_years - 20.0) < 1e-3, ][1, ]
a20 <- c_b20$age_years
x20 <- c(1.0, (1.0 - exp(-(a20 - 0.22) / 0.16)) * exp(-(a20 - 1.60) / res_full_r$tau_ab), log1p((a20 - 3.0) / 5.0), 0.0, 0.0)
mu20_r <- sum(x20 * fit_m1_r$beta)
se20_crve_r <- sqrt(as.numeric(t(x20) %*% fit_m1_r$cov_crve %*% x20))
t_crit_r <- qt(0.975, df = fit_m1_r$df_crve)
sig_pool_r <- m1_json$lifespan_model$sigma_pool
lt5_lo20_r <- pnorm((log(5.0) - (mu20_r + t_crit_r * se20_crve_r)) / sig_pool_r) * 100.0
lt5_hi20_r <- pnorm((log(5.0) - (mu20_r - t_crit_r * se20_crve_r)) / sig_pool_r) * 100.0
add_check("M1_CRVE_Curve", "age20_lt5_crve_ci_lo", c_b20$lt5_ci_lo_pct, lt5_lo20_r, 1e-2)
add_check("M1_CRVE_Curve", "age20_lt5_crve_ci_hi", c_b20$lt5_ci_hi_pct, lt5_hi20_r, 1e-2)

# Verify Free-tau LOO drop ZJ2020 & Exact-9
res_nozj_r <- fit_m1_subset_free_tau_r(m1_strata[m1_strata$study_id != "ZJ2020", ])
loo_nozj_py <- m1_loo[m1_loo$scenario_id == "LOO_drop_ZJ2020", ]
add_check("M1_LOO_FreeTau", "drop_ZJ2020_tau_ab", loo_nozj_py$tau_ab_years, res_nozj_r$tau_ab, 1e-3)
add_check("M1_LOO_FreeTau", "drop_ZJ2020_gamma_res", loo_nozj_py$gamma_res, res_nozj_r$fit$beta[4], 1e-4)
add_check("M1_LOO_FreeTau", "drop_ZJ2020_p_crve", loo_nozj_py$gamma_res_p_crve, res_nozj_r$fit$p_crve[4], 1e-4)

res_ex9_r <- fit_m1_subset_free_tau_r(m1_strata[m1_strata$data_grade == "exact_multicutoff", ])
loo_ex9_py <- m1_loo[m1_loo$scenario_id == "Exact_9_Studies", ]
add_check("M1_LOO_FreeTau", "exact9_free_tau_ab", loo_ex9_py$tau_ab_years, res_ex9_r$tau_ab, 1e-4)
add_check("M1_LOO_FreeTau", "exact9_gamma_res", loo_ex9_py$gamma_res, res_ex9_r$fit$beta[4], 1e-4)

# 1D. Verify Deduplicated 20-Country 30-Cohort Uniform-Span Elasticity & Clean PT-IgG Age Regression
add_check("M1_Elasticity30", "n_cohorts_total", m1_json$elasticity_calibration$n_multicutoff_cohorts_total, nrow(m1_cohorts), 0.0)
add_check("M1_Elasticity30", "n_subjects_total", m1_json$elasticity_calibration$n_subjects_multicutoff_total, sum(m1_cohorts$N), 0.0)
add_check("M1_Elasticity30", "n_countries_total", m1_json$elasticity_calibration$n_multicutoff_countries_total, length(unique(m1_cohorts$country_en)), 0.0)

bj19_r <- fit_joint_censored_r(list(c(485, 235, 14, 1)), list(c(5, 40, 100)))
bj19_py <- m1_cohorts[m1_cohorts$cohort_id == "TH_20", ]
add_check("M1_Elasticity30", "BJ2019_merged_mu", bj19_py$mu_hat, bj19_r$mus[1], 1e-5)
add_check("M1_Elasticity30", "BJ2019_merged_sigma", bj19_py$sigma_hat, bj19_r$sigma, 1e-5)

eu_sub <- m1_cohorts[m1_cohorts$region_group == "欧洲18国统一多重检测（40～59岁）", ]
cn_sub <- m1_cohorts[m1_cohorts$region_group == "中国多界值成人队列", ]
eu_r <- fit_two_level_reml_r(eu_sub$mu_hat, eu_sub$se_mu^2, matrix(1.0, nrow(eu_sub), 1L), seq_len(nrow(eu_sub)))
cn_r <- fit_two_level_reml_r(cn_sub$mu_hat, cn_sub$se_mu^2, matrix(1.0, nrow(cn_sub), 1L), seq_len(nrow(cn_sub)))
add_check("M1_Elasticity30", "eu18_mu_pooled", m1_json$elasticity_calibration$eu18_mu_pooled, eu_r$beta[1], 1e-5)
add_check("M1_Elasticity30", "cn11_mu_pooled", m1_json$elasticity_calibration$cn_adult_mu_pooled, cn_r$beta[1], 1e-5)
add_check("M1_Elasticity30", "eu18_med_inf_50_100", m1_json$elasticity_calibration$eu18_uniform_spans$`100_to_50`$cohort_median_fitted, median(eu_sub$inflation_50_vs_100), 1e-4)
add_check("M1_Elasticity30", "eu18_med_inf_40_100", m1_json$elasticity_calibration$eu18_uniform_spans$`100_to_40`$cohort_median_fitted, median(eu_sub$inflation_40_vs_100), 1e-4)
add_check("M1_Elasticity30", "cn11_med_inf_50_100", m1_json$elasticity_calibration$cn_uniform_spans$`100_to_50`$cohort_median_fitted, median(cn_sub$inflation_50_vs_100), 1e-4)
add_check("M1_Elasticity30", "cn11_med_inf_40_100", m1_json$elasticity_calibration$cn_uniform_spans$`100_to_40`$cohort_median_fitted, median(cn_sub$inflation_40_vs_100), 1e-4)

# Clean deduplicated explicit WHO IU/mL PT-IgG age-row probit regression (399 rows, 35 studies)
wb <- read.csv(file.path(tables_dir, "ch4_user_serology_observations.csv"))
wb <- wb[!(wb$study_id %in% c("PM-22", "CNKI-107", "CNKI-86", "CNKI-71")), ]
wb_iu <- wb[grepl("(^|[^A-Za-z-])IU/m", wb$criterion_raw, ignore.case = TRUE), ]
wb_iu$cutoff_num <- suppressWarnings(as.numeric(sub(".*?([0-9]+(?:\\.[0-9]+)?).*", "\\1", wb_iu$criterion_raw)))
wb_iu$rate_num <- suppressWarnings(as.numeric(wb_iu$positive_rate_raw))
wb_iu$n_num <- suppressWarnings(as.numeric(wb_iu$sample_size_raw))
wb_pt <- wb_iu[
  wb_iu$target_raw == "PT-IgG" & wb_iu$group_raw == "Age" &
  !is.na(wb_iu$cutoff_num) & !is.na(wb_iu$rate_num) & wb_iu$rate_num > 0 & wb_iu$rate_num < 1 &
  !is.na(wb_iu$n_num) & wb_iu$n_num >= 30,
]
z_wb <- qnorm(1.0 - wb_pt$rate_num)
v_wb <- (wb_pt$rate_num * (1.0 - wb_pt$rate_num) / wb_pt$n_num) / pmax(dnorm(z_wb)^2, 1e-8)
fit_wb_r <- fit_two_level_reml_r(z_wb, v_wb, cbind(1.0, log(wb_pt$cutoff_num)), wb_pt$study_id)
add_check("M1_PTIgG_Clean", "n_rows_pt_igg_age", m1_json$elasticity_calibration$pt_igg_age_cutoff_regression$n_rows, nrow(wb_pt), 0.0)
add_check("M1_PTIgG_Clean", "probit_slope_lnc", m1_json$elasticity_calibration$pt_igg_age_cutoff_regression$overall_probit_slope_lnc, fit_wb_r$beta[2], 1e-4)
add_check("M1_PTIgG_Clean", "probit_slope_se_crve", m1_json$elasticity_calibration$pt_igg_age_cutoff_regression$overall_probit_slope_se_crve, fit_wb_r$se_crve[2], 1e-4)

# ---------------------------------------------------------------------------
# 2. Verify Module 2 (Refactored Wave 1A: Dai 2025 Table 2, Dual Kernels,
#    26-Obs Mixture-Weighted Catalytic MLE, S2 == S3a Profile Identity)
# ---------------------------------------------------------------------------
m2_json <- jsonlite::fromJSON(file.path(fus_dir, "ch4_m2_summary_metrics.json"))
m2_pyr <- read.csv(file.path(fus_dir, "ch4_m2_surveillance_pyramid_8groups.csv"))
m2_dai <- read.csv(file.path(fus_dir, "ch4_m2_infant_hospitalization_dai2025.csv"))
m2_obs <- read.csv(file.path(fus_dir, "ch4_m2_serology_inputs_audit.csv"))
m2_prof <- read.csv(file.path(fus_dir, "ch4_m2_identifiability_profiles.csv"))

# 2A. ECDC trapezoidal integrals & Serion 2008 scale ratio
ecdc <- read.csv(file.path(tables_dir, "ch4_ecdc_model4_response_categories.csv"))
ecdc <- ecdc[order(ecdc$days_since_source_model_origin), ]
t_yr <- ecdc$days_since_source_model_origin / 365.25
dt <- diff(t_yr)
p40 <- 1.0 - ecdc$p_le40
p80 <- ecdc$p_gt80_le100 + ecdc$p_gt100
p100 <- ecdc$p_gt100
om40_r <- sum(0.5 * (p40[-length(p40)] + p40[-1]) * dt)
om80_nom_r <- sum(0.5 * (p80[-length(p80)] + p80[-1]) * dt)
om100_nom_r <- sum(0.5 * (p100[-length(p100)] + p100[-1]) * dt)

chk <- read.csv(file.path(tables_dir, "ch4_ecdc_measurement_category_checks.csv"))
nom_s <- chk[chk$scenario == "nominal" & chk$rate_branch == "full_log_grid", ]
ser_s <- chk[chk$scenario == "historical_Serion_2008" & chk$rate_branch == "full_log_grid", ]
ratio_ser_r <- sum(ser_s$predicted_category_2) / sum(nom_s$predicted_category_2)
om40_ser_r <- om40_r * ratio_ser_r
om80_ser_r <- om80_nom_r * ratio_ser_r
om100_ser_r <- om100_nom_r * ratio_ser_r

add_check("M2_Kernels", "omega_40_yr", m2_json$kernels$omega_40_yr, om40_r, 1e-4)
add_check("M2_Kernels", "omega_80_nominal_yr", m2_json$kernels$omega_80_nominal_yr, om80_nom_r, 1e-4)
add_check("M2_Kernels", "omega_100_nominal_yr", m2_json$kernels$omega_100_nominal_yr, om100_nom_r, 1e-4)
add_check("M2_Kernels", "omega_80_serion_yr", m2_json$kernels$omega_80_serion_yr, om80_ser_r, 1e-4)
add_check("M2_Kernels", "omega_100_serion_yr", m2_json$kernels$omega_100_serion_yr, om100_ser_r, 1e-4)

# 2B. Dai 2025 Table 2 direct infant hospitalization re-aggregation in Base R
dai_m <- m2_dai[m2_dai$construct_type == "population_hosp_rate_dai2025_table2_monthly", ]
m_0_2 <- dai_m[dai_m$age_stratum == "<3 m", ]
m_3_11 <- dai_m[dai_m$age_stratum != "<3 m", ]
r_0_2_pool <- sum(m_0_2$numerator_n) / sum(m_0_2$denominator_resident_pop * m_0_2$coverage_pct / 100.0) * 1e5
r_3_11_pool <- sum(m_3_11$numerator_n) / sum(m_3_11$denominator_resident_pop * m_3_11$coverage_pct / 100.0) * 1e5
add_check("M2_Dai2025_T2", "two_city_0_2m_rate", m2_pyr$hosp_active_per100k[1], r_0_2_pool, 0.05)
add_check("M2_Dai2025_T2", "two_city_3_11m_rate", m2_pyr$hosp_active_per100k[2], r_3_11_pool, 0.05)
add_check("M2_Dai2025_T2", "two_city_0_2m_vs_3_11m_ratio",
          m2_json$dai2025_infant_hospitalization$two_city_pooled_ratio_0_2m_vs_3_11m, r_0_2_pool / r_3_11_pool, 1e-3)

# 2C. Contact NGM dominant eigenvector
cm <- read.csv(file.path(tables_dir, "ch5_s17_contact_matrix_cn.csv"))
cm_chn <- cm[cm$iso3 == "CHN", ]
ag_keys <- c("infant_0_2m", "infant_3_11m", "child_1_4y", "child_5_9y", "adolescent_10_17y", "young_adult_18_39y", "middle_adult_40_64y", "elderly_65plus")
C_mat <- matrix(0.0, 8L, 8L)
for (i in 1:8) {
  for (j in 1:8) {
    C_mat[i, j] <- cm_chn$contacts_per_day[cm_chn$source_age_group == ag_keys[i] & cm_chn$target_age_group == ag_keys[j]][1]
  }
}
s3 <- read.csv(file.path(s3_dir, "pertussis_selected_single_age_cohorts.csv"))
s3_c <- s3[s3$country == "CHN" & s3$observation_year == 2023, ]
s3_c <- s3_c[order(s3_c$age), ]
prot_vec <- setNames(1.0 - s3_c$gap_waning_strict, as.character(s3_c$age))
P_vax <- c(0.03, 0.58, mean(prot_vec[as.character(1:4)]), mean(prot_vec[as.character(5:9)]),
           mean(c(prot_vec[as.character(10:14)], 0.04, 0.03, 0.02)), 0.0, 0.0, 0.0)
S_imm <- 1.0 - 0.55 * P_vax
K_ngm <- C_mat * S_imm
u_v <- rep(1.0, 8L)
for (iter in 1:300) {
  u_v <- as.numeric(K_ngm %*% u_v)
  u_v <- u_v / sqrt(sum(u_v^2))
}
eig_r <- sum(u_v * as.numeric(K_ngm %*% u_v))
cexp_r <- as.numeric(C_mat %*% u_v)
cexp_r <- cexp_r / cexp_r[4]
add_check("M2_NGM", "ngm_spectral_radius_unit", m2_json$ngm_spectral_radius_unit, eig_r, 1e-4)
for (i in c(1L, 4L, 5L, 6L, 7L)) {
  add_check("M2_NGM", paste0("contact_index_g", i), m2_pyr$contact_index_vs_5_9y[i], cexp_r[i], 1e-4)
}

# 2D. Independent Base R BFGS fit of 32-obs mixture-weighted catalytic MLE (dual kernels + strict-16)
w_cols <- paste0("w_", ag_keys)
fit_m2_mixture_r <- function(obs_df, om40, om80, om100, b0 = 0.0025, x0_psi = 0.02) {
  W_mat <- as.matrix(obs_df[, w_cols])
  k_v <- as.numeric(obs_df$k_pos)
  n_v <- as.numeric(obs_df$n_tot)
  is_res <- obs_df$era == "resurgence"
  om_v <- ifelse(obs_df$cutoff_iu_ml == 40, om40, ifelse(obs_df$cutoff_iu_ml == 80, om80, om100))

  neg_ll <- function(th) {
    psi <- exp(th[1]); xia <- exp(th[2]); xiad <- exp(th[3]); mres <- exp(th[4])
    xiv <- c(1, 1, 1, 1, xia, xiad, xiad * 0.88, xiad * 0.78)
    lb <- psi * S_imm * cexp_r * xiv
    lr <- mres * lb
    ll <- 0.0
    for (i in seq_len(nrow(obs_df))) {
      lv <- if (is_res[i]) lr else lb
      pv <- b0 + (1.0 - b0) * (1.0 - exp(-pmax(lv, 1e-10) * om_v[i]))
      pb <- min(max(sum(W_mat[i, ] * pv), 1e-12), 1.0 - 1e-12)
      ll <- ll + k_v[i] * log(pb) + (n_v[i] - k_v[i]) * log(1.0 - pb)
    }
    -ll
  }
  opt <- optim(log(c(x0_psi, 1.0, 1.0, 1.8)), neg_ll, method = "BFGS", control = list(reltol = 1e-13, maxit = 1000))
  th <- opt$par
  psi <- exp(th[1]); xia <- exp(th[2]); xiad <- exp(th[3]); mres <- exp(th[4])
  xiv <- c(1, 1, 1, 1, xia, xiad, xiad * 0.88, xiad * 0.78)
  lb <- psi * S_imm * cexp_r * xiv
  lr <- mres * lb
  chi2 <- 0.0
  for (i in seq_len(nrow(obs_df))) {
    lv <- if (is_res[i]) lr else lb
    pv <- b0 + (1.0 - b0) * (1.0 - exp(-pmax(lv, 1e-10) * om_v[i]))
    pb <- min(max(sum(W_mat[i, ] * pv), 1e-12), 1.0 - 1e-12)
    chi2 <- chi2 + ((k_v[i] - n_v[i] * pb)^2) / (n_v[i] * pb * (1.0 - pb))
  }
  phi <- max(chi2 / max(nrow(obs_df) - 4L, 1L), 1.0)
  list(
    psi = psi, xia = xia, xiad = xiad, mres = mres, phi = phi,
    inf18_39 = (1.0 - exp(-lb[6])) * 1e5
  )
}

fit_nom_r <- fit_m2_mixture_r(m2_obs, om40_r, om80_nom_r, om100_nom_r, b0 = 0.0025, x0_psi = 0.02)
py_nom <- m2_json$fits$nominal_ecdc_all_mixture_wpp
add_check("M2_DualKinetics", "nominal_psi_base", py_nom$psi_base, fit_nom_r$psi, 1e-4)
add_check("M2_DualKinetics", "nominal_xi_adolescent", py_nom$xi_adolescent, fit_nom_r$xia, 1e-4)
add_check("M2_DualKinetics", "nominal_xi_adult", py_nom$xi_adult, fit_nom_r$xiad, 1e-4)
add_check("M2_DualKinetics", "nominal_resurg_mult", py_nom$resurgence_foi_multiplier, fit_nom_r$mres, 1e-3)
add_check("M2_DualKinetics", "nominal_phi_pearson", py_nom$phi_pearson, fit_nom_r$phi, 1e-2)
add_check("M2_DualKinetics", "nominal_inf_18_39y_base", py_nom$inf_18_39y_base_per100k, fit_nom_r$inf18_39, 1.0)

fit_ser_r <- fit_m2_mixture_r(m2_obs, om40_ser_r, om80_ser_r, om100_ser_r, b0 = 0.0025, x0_psi = 0.05)
py_ser <- m2_json$fits$serion_2008_all_mixture_wpp
add_check("M2_DualKinetics", "serion_psi_base", py_ser$psi_base, fit_ser_r$psi, 1e-4)
add_check("M2_DualKinetics", "serion_resurg_mult", py_ser$resurgence_foi_multiplier, fit_ser_r$mres, 1e-3)
add_check("M2_DualKinetics", "serion_inf_18_39y_base", py_ser$inf_18_39y_base_per100k, fit_ser_r$inf18_39, 1.5)

m2_obs_strict <- m2_obs[tolower(as.character(m2_obs$strict_age_matched)) == "true", ]
fit_str_r <- fit_m2_mixture_r(m2_obs_strict, om40_r, om80_nom_r, om100_nom_r, b0 = 0.0025, x0_psi = 0.015)
py_str <- m2_json$fits$nominal_ecdc_strict_age_matched
add_check("M2_DualKinetics", "strict13_resurg_mult", py_str$resurgence_foi_multiplier, fit_str_r$mres, 1e-3)
add_check("M2_DualKinetics", "strict13_phi_pearson", py_str$phi_pearson, fit_str_r$phi, 1e-2)

# 2E. Verify S2 == S3a profile identity on interior (inf >= 40/100k, where s_a < 1) & S2 MLE alignment
p_s2 <- m2_prof[m2_prof$regime_id == "S2_MultiSero_Nominal_FixedBg", ]
p_s3a <- m2_prof[m2_prof$regime_id == "S3a_PlusYiwu_FlatS_Nominal", ]
interior_idx <- p_s2$inf_adult_per100k >= 40.0
add_check("M2_Profiles", "S2_vs_S3a_interior_max_delta_diff", 0.0,
          max(abs(p_s2$delta_loglik_quasi[interior_idx] - p_s3a$delta_loglik_quasi[interior_idx])), 1e-6)
add_check("M2_Profiles", "S2_vs_S3a_ci95_lo_identical",
          m2_json$identifiability_regimes$S2_MultiSero_Nominal_FixedBg$quasi_ci95_inf_per100k[1],
          m2_json$identifiability_regimes$S3a_PlusYiwu_FlatS_Nominal$quasi_ci95_inf_per100k[1], 1e-6)
add_check("M2_Profiles", "S2_peak_vs_nominal_inf18_39",
          m2_json$identifiability_regimes$S2_MultiSero_Nominal_FixedBg$mle_inf_per100k, fit_nom_r$inf18_39, 1.0)

# ---------------------------------------------------------------------------
# 3. Verify Module 3 (Current 7-Regime Dose-Specific Henan Delay Model)
# ---------------------------------------------------------------------------
m3_json <- jsonlite::fromJSON(file.path(fus_dir, "ch4_m3_summary_metrics.json"))
m3_sum <- read.csv(file.path(fus_dir, "ch4_m3_regime_person_days_summary.csv"))

days <- 0:180
mu_c0 <- m3_json$mu_cord_day0
sig_c0 <- m3_json$sigma_cord_day0
k_dec <- log(2.0) / m3_json$halflife_days
p_pas_unvax <- 1.0 - pnorm((log(20.0) - (mu_c0 - k_dec * days)) / sig_c0)
p_pas_tdap100 <- 1.0 - pnorm((log(20.0) - (log(85.0) - k_dec * days)) / 0.92)
p_pas_tdap62 <- 0.620 * p_pas_tdap100 + (1.0 - 0.620) * p_pas_unvax

# Exact Henan 2012-2021 dose-specific marginals matching ch4_m3_maternal_infant_kinetics.py
rem1 <- 0.9732 - 0.8126
s1_henan <- list(c(0.8126, 15.0), c(0.1260, 60.0), c(0.0159, 120.0), c(rem1 - 0.1260 - 0.0159, 180.0))
rem2 <- 0.9682 - 0.6843; t2 <- 19.57 + 5.82 + 3.00
s2_henan <- list(c(0.6843, 15.0), c(rem2 * 19.57 / t2, 60.0), c(rem2 * 5.82 / t2, 120.0), c(rem2 * 3.00 / t2, 180.0))
rem3 <- 0.9646 - 0.5483; t3 <- 24.17 + 8.50 + 5.46 + 3.50
s3_henan <- list(c(0.5483, 15.0), c(rem3 * 24.17 / t3, 60.0), c(rem3 * 8.50 / t3, 120.0),
                 c(rem3 * 5.46 / t3, 180.0), c(rem3 * 3.50 / t3, 240.0))
henan_marg <- list(s1_henan, s2_henan, s3_henan)
timely_marg <- list(list(c(1.0, 0.0)), list(c(1.0, 0.0)), list(c(1.0, 0.0)))

act_dose_r <- function(sched, marg_list) {
  incs <- c(0.48, 0.32, 0.12)
  out <- numeric(length(days))
  for (k in 1:3) {
    for (st in marg_list[[k]]) {
      out <- out + incs[k] * st[1] / (1.0 + exp(-(days - (sched[k] + st[2] + 14.0)) / 3.0))
    }
  }
  out
}

trapz_r <- function(y, x) sum(0.5 * (y[-length(y)] + y[-1]) * diff(x))

act_s0 <- act_dose_r(c(91.3, 121.8, 152.2), henan_marg)
act_d1 <- act_dose_r(c(60.9, 121.8, 152.2), henan_marg)
act_s1d <- act_dose_r(c(60.9, 121.8, 182.6), henan_marg)
act_s1t <- act_dose_r(c(60.9, 121.8, 182.6), timely_marg)

r_pds <- c(
  trapz_r((1.0 - p_pas_unvax) * (1.0 - act_s0), days),
  trapz_r((1.0 - p_pas_unvax) * (1.0 - act_d1), days),
  trapz_r((1.0 - p_pas_unvax) * (1.0 - act_s1d), days),
  trapz_r((1.0 - p_pas_unvax) * (1.0 - act_s1t), days),
  trapz_r((1.0 - p_pas_tdap62) * (1.0 - act_s1d), days),
  trapz_r((1.0 - p_pas_tdap100) * (1.0 - act_s1d), days),
  trapz_r((1.0 - p_pas_tdap100) * (1.0 - act_s1t), days)
)
for (k in seq_len(nrow(m3_sum))) {
  add_check("M3_InfantKinetics", paste0("pd_0_180d_", m3_sum$regime_id[k]), m3_sum$unprotected_person_days_0_180d[k], r_pds[k], 1e-2)
}

ver_df <- do.call(rbind, checks)
write.csv(ver_df, file.path(fus_dir, "ch4_fusion_dual_engine_verification.csv"), row.names = FALSE)
n_pass <- sum(ver_df$status == "PASS")
n_tot <- nrow(ver_df)
max_diff <- max(ver_df$abs_diff)
cat(sprintf("DUAL-ENGINE VERIFICATION: %d / %d PASS (max_abs_diff = %.3e)\n", n_pass, n_tot, max_diff))
if (n_pass != n_tot) {
  print(ver_df[ver_df$status != "PASS", ])
  stop("Dual-engine verification failed!")
}
