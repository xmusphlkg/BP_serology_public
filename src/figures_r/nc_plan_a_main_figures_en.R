#!/usr/bin/env Rscript
# ==============================================================================
# Master Figure Suite Runner (Nature Communications Wide-Format Mosaic Suite)
# Loads shared `src/figures_r/nc_figure_init.R` ONCE, executes each standalone
# per-figure script in an isolated child environment, and writes the combined
# physical-millimeter clipping & text-collision QA audit tables.
#
# Usage:
#   Rscript src/figures_r/nc_plan_a_main_figures_en.R             # build all 16
#   Rscript src/figures_r/nc_plan_a_main_figures_en.R fig4 fig6   # build subset
# ==============================================================================

init_env <- new.env(parent = globalenv())
sys.source("src/figures_r/nc_figure_init.R", envir = init_env)

main_scripts <- c(
  fig1 = "src/figures_r/fig1_sero_architecture.R",
  fig2 = "src/figures_r/fig2_theory_simrecovery.R",
  fig3 = "src/figures_r/fig3_identifiability_hysteresis.R",
  fig4 = "src/figures_r/fig4_mrbp_age_surge_collapse.R",
  fig6 = "src/figures_r/fig6_schedule_switch_osse.R",
  fig5 = "src/figures_r/fig5_external_validation.R"
)

supp_schematic_scripts <- c(
  supp1 = "src/figures_r/supp_fig1_prisma.R",
  supp3 = "src/figures_r/supp_fig3_model_architecture.R"
)

supp_data_scripts <- c(
  supp2 = "src/figures_r/supp_fig2_global_quality_sensitivity.R",
  supp4 = "src/figures_r/supp_fig4_antibody_kernels.R",
  supp5 = "src/figures_r/supp_fig5_likelihood_cohort_audit.R",
  supp6 = "src/figures_r/supp_fig6_dynamic_ppv_residuals.R",
  supp7 = "src/figures_r/supp_fig7_netherlands_pico_roc.R",
  supp8 = "src/figures_r/supp_fig8_russia_sep2025_hangover.R",
  supp9  = "src/figures_r/supp_fig9_robustness_empirical_ppv.R",
  supp10 = "src/figures_r/supp_fig10_zhejiang_individual_audit.R"
)

all_scripts <- c(main_scripts, supp_schematic_scripts, supp_data_scripts)
cli_args    <- commandArgs(trailingOnly = TRUE)

run_one <- function(key, path) {
  cat(sprintf("=== [%s] %s ===\n", key, basename(path)))
  ev  <- new.env(parent = init_env)
  res <- source(path, local = ev)$value
  if (inherits(res, "data.frame")) res else NULL
}

patch_qa_tsv <- function(tsv_path, new_rows) {
  if (is.null(new_rows) || nrow(new_rows) == 0L || !file.exists(tsv_path)) return(invisible(NULL))
  old <- readr::read_tsv(tsv_path, show_col_types = FALSE)
  upd <- dplyr::bind_rows(dplyr::filter(old, !(figure %in% new_rows$figure)), new_rows)
  ord <- match(c(old$figure, setdiff(new_rows$figure, old$figure)), upd$figure)
  upd <- upd[ord[!is.na(ord)], , drop = FALSE]
  readr::write_tsv(upd, tsv_path)
}

out_main <- file.path(init_env$nc_paths$res_tab, "nc_all_figures_qa.tsv")
out_supp <- file.path(init_env$nc_paths$res_tab, "nc_supp_figures_qa.tsv")

if (length(cli_args) > 0L) {
  bad <- setdiff(cli_args, names(all_scripts))
  if (length(bad) > 0L) stop("Unknown figure key(s): ", paste(bad, collapse = ", "))
  res_list <- Map(run_one, cli_args, unname(all_scripts[cli_args]))
  qa_sub   <- dplyr::bind_rows(Filter(Negate(is.null), res_list))
  patch_qa_tsv(out_main, dplyr::filter(qa_sub, !grepl("^SuppFig_", figure)))
  patch_qa_tsv(out_supp, dplyr::filter(qa_sub,  grepl("^SuppFig_", figure)))
  if (nrow(qa_sub) > 0L && any(qa_sub$n_out_of_bounds > 0)) {
    stop("Physical-mm clipping or text collision detected!")
  }
  quit(save = "no", status = 0)
}

qa_main <- dplyr::bind_rows(Map(run_one, names(main_scripts), main_scripts))
for (k in names(supp_schematic_scripts)) run_one(k, supp_schematic_scripts[[k]])
qa_supp <- dplyr::bind_rows(Map(run_one, names(supp_data_scripts), supp_data_scripts))

readr::write_tsv(qa_main, out_main)
readr::write_tsv(qa_supp, out_supp)

cat(sprintf("\n=== Main Figures Physical-mm QA Audit (%s) ===\n", out_main))
print(as.data.frame(qa_main))
cat(sprintf("\n=== Supplementary Data Figures S2 & S4–S10 QA Audit (%s) ===\n", out_supp))
print(as.data.frame(qa_supp))

if (any(qa_main$n_out_of_bounds > 0) || any(qa_supp$n_out_of_bounds > 0)) {
  stop("Physical-mm clipping or text collision detected! Inspect QA tables above.")
}
