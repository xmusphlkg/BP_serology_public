#!/usr/bin/env Rscript
# ==============================================================================
# Master Figure Suite Runner (Nature Health Wide-Format Mosaic Suite)
# Loads shared `src/figures_r/nc_figure_init.R` ONCE, executes each standalone
# per-figure script in an isolated child environment, and writes the combined
# physical-millimeter clipping & text-collision QA audit tables for:
#   - 6 Main Figures (Fig1..Fig6)
#   - 7 Extended Data Figures (EDFig1..EDFig7)
#   - 6 Supplementary Figures (SuppFig_S1..SuppFig_S6)
#
# Usage:
#   Rscript src/figures_r/nc_plan_a_main_figures_en.R                # build all 19
#   Rscript src/figures_r/nc_plan_a_main_figures_en.R fig1 ed4 supp5 # build subset
# ==============================================================================

init_env <- new.env(parent = globalenv())
sys.source("src/figures_r/nc_figure_init.R", envir = init_env)

main_scripts <- c(
  fig1 = "src/figures_r/fig1_booster_paradox_headline.R",
  fig2 = "src/figures_r/fig2_global_inequity_assay_gaps.R",
  fig3 = "src/figures_r/fig3_waves_decouple_seropositivity.R",
  fig4 = "src/figures_r/fig4_china_surge_infant_burden.R",
  fig5 = "src/figures_r/fig5_crossnational_transfer_validation.R",
  fig6 = "src/figures_r/fig6_booster_paradox_paired_surveillance.R"
)

ed_scripts <- c(
  ed1 = "src/figures_r/ed_fig1_nonequilibrium_lexis_phase.R",
  ed2 = "src/figures_r/ed_fig2_china_5d_likelihood_calibration.R",
  ed3 = "src/figures_r/ed_fig3_shandong_lopo_validation.R",
  ed4 = "src/figures_r/ed_fig4_zhejiang_individual_audit.R",
  ed5 = "src/figures_r/ed_fig5_threestream_modelselection_pcr.R",
  ed6 = "src/figures_r/ed_fig6_additional_international_validation.R",
  ed7 = "src/figures_r/ed_fig7_paired_sera_operating_boundaries.R"
)

supp_schematic_scripts <- c(
  supp1 = "src/figures_r/supp_fig1_prisma.R",
  supp3 = "src/figures_r/supp_fig3_model_architecture.R"
)

supp_data_scripts <- c(
  supp2 = "src/figures_r/supp_fig2_global_quality_sensitivity.R",
  supp4 = "src/figures_r/supp_fig4_likelihood_cohort_audit.R",
  supp5 = "src/figures_r/supp_fig5_continuous_profile_sensitivity.R",
  supp6 = "src/figures_r/supp_fig6_netherlands_pico_roc.R"
)

all_scripts <- c(main_scripts, ed_scripts, supp_schematic_scripts, supp_data_scripts)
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
out_ed   <- file.path(init_env$nc_paths$res_tab, "nc_ed_figures_qa.tsv")
out_supp <- file.path(init_env$nc_paths$res_tab, "nc_supp_figures_qa.tsv")

if (length(cli_args) > 0L) {
  bad <- setdiff(cli_args, names(all_scripts))
  if (length(bad) > 0L) stop("Unknown figure key(s): ", paste(bad, collapse = ", "))
  res_list <- Map(run_one, cli_args, unname(all_scripts[cli_args]))
  qa_sub   <- dplyr::bind_rows(Filter(Negate(is.null), res_list))
  patch_qa_tsv(out_main, dplyr::filter(qa_sub,  grepl("^Fig[0-9]", figure)))
  patch_qa_tsv(out_ed,   dplyr::filter(qa_sub,  grepl("^EDFig", figure)))
  patch_qa_tsv(out_supp, dplyr::filter(qa_sub,  grepl("^SuppFig_", figure)))
  if (nrow(qa_sub) > 0L && any(qa_sub$n_out_of_bounds > 0)) {
    stop("Physical-mm clipping or text collision detected!")
  }
  quit(save = "no", status = 0)
}

qa_main <- dplyr::bind_rows(Map(run_one, names(main_scripts), main_scripts))
qa_ed   <- dplyr::bind_rows(Map(run_one, names(ed_scripts), ed_scripts))
for (k in names(supp_schematic_scripts)) run_one(k, supp_schematic_scripts[[k]])
qa_supp <- dplyr::bind_rows(Map(run_one, names(supp_data_scripts), supp_data_scripts))

readr::write_tsv(qa_main, out_main)
readr::write_tsv(qa_ed,   out_ed)
readr::write_tsv(qa_supp, out_supp)

cat(sprintf("\n=== Main Figures Physical-mm QA Audit (%s) ===\n", out_main))
print(as.data.frame(qa_main))
cat(sprintf("\n=== Extended Data Figures Physical-mm QA Audit (%s) ===\n", out_ed))
print(as.data.frame(qa_ed))
cat(sprintf("\n=== Supplementary Data Figures S2 & S4–S6 QA Audit (%s) ===\n", out_supp))
print(as.data.frame(qa_supp))

if (any(qa_main$n_out_of_bounds > 0) || any(qa_ed$n_out_of_bounds > 0) || any(qa_supp$n_out_of_bounds > 0)) {
  stop("Physical-mm clipping or text collision detected! Inspect QA tables above.")
}
