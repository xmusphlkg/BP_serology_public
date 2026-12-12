#!/usr/bin/env Rscript
# ==============================================================================
# Master Entry Point: Nature Communications Editorial Main Figures 1–5 & Supp S1
# Executes:
#   1. `src/figures_r/nc_figs_1to3_en.R` (Fig 1, Fig 2, Fig 3)
#   2. `src/figures_r/nc_figs_4to5_en.R` (Fig 4, Fig 5)
#   3. `src/figures_r/nc_supp_fig_s1_en.R` (Supplementary Figure S1 schematic)
# Combines physical-millimeter clipping & pairwise text-collision QA audits for
# the 5 main figures into `results/nc_tables/nc_all_figures_qa.tsv`.
# ==============================================================================

root <- normalizePath(getwd())

cat("=== [1/3] Rendering Refactored Main Figures 1–3 ===\n")
sys.source(file.path(root, "src/figures_r/nc_figs_1to3_en.R"), envir = new.env(parent = globalenv()))

cat("=== [2/4] Rendering Refactored Main Figures 4–5 ===\n")
sys.source(file.path(root, "src/figures_r/nc_figs_4to5_en.R"), envir = new.env(parent = globalenv()))

cat("=== [3/4] Rendering Main Figure 6 (Independent External Validation) ===\n")
sys.source(file.path(root, "src/figures_r/nc_fig_6_external_validation_en.R"), envir = new.env(parent = globalenv()))

cat("=== [4/5] Rendering Supplementary Figure S1 (PRISMA 2020 Flow) ===\n")
sys.source(file.path(root, "src/figures_r/nc_supp_fig_prisma_en.R"), envir = new.env(parent = globalenv()))

cat("=== [5/5] Rendering Supplementary Figure S2 (Model Architecture) ===\n")
sys.source(file.path(root, "src/figures_r/nc_supp_fig_s1_en.R"), envir = new.env(parent = globalenv()))

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
})

qa13 <- read_tsv(file.path(root, "results/nc_tables/nc_figs_1to3_qa.tsv"), show_col_types = FALSE)
qa45 <- read_tsv(file.path(root, "results/nc_tables/nc_figs_4to5_qa.tsv"), show_col_types = FALSE)
qa6  <- read_tsv(file.path(root, "results/nc_tables/nc_fig_6_qa.tsv"), show_col_types = FALSE)
qa_all <- bind_rows(qa13, qa45, qa6)
out_qa <- file.path(root, "results/nc_tables/nc_all_figures_qa.tsv")
write_tsv(qa_all, out_qa)

cat(sprintf("\n=== Combined Physical-mm Geometry & Text-Collision Audit (%s) ===\n", out_qa))
print(as.data.frame(qa_all))
