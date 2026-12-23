.PHONY: help test lit-fetch lit-search lit-reconcile surveillance core crossverify nc-curate nc-pilot nc-full nc-tables nc-figures source-data all

PYTHON ?= python3
RSCRIPT ?= Rscript

help:
	@echo "BP_serology_public — Non-Equilibrium Pertussis Serodynamics & Dual-Marker Surveillance Pipeline"
	@echo ""
	@echo "Targets:"
	@echo "  make test          Run standalone repository integrity, zero-oracle AST & unit tests (40 checks)"
	@echo "  make crossverify   Run independent pure Base R dual-engine verification (79 + 88 = 167 checks)"
	@echo "  make lit-fetch     Fetch/refresh live bilingual literature caches (requires internet)"
	@echo "  make lit-search    Deduplicate, PRISMA-screen & rebuild data/serology/workbooks/search_updated.xlsx (offline)"
	@echo "  make lit-reconcile Reconcile blinded Author 1 & Author 2 full-text extractions & PRISMA audit (offline)"
	@echo "  make surveillance  Rebuild unified China 2004-2025 monthly & age-stratified surveillance tables"
	@echo "  make core          Run baseline multi-tier modeling suite (M1 latent titer, M2 pyramid, M3 maternal, multicenter, M4)"
	@echo "  make nc-curate     Curate 22 WHO-standardized exact-integer Chinese anti-PT IgG serosurveys (150 strata, N=54,407)"
	@echo "  make nc-pilot      Run fast pilot verification of simulation-recovery, grid scan & OSSE"
	@echo "  make nc-full       Run full 240-cell 5D profile scan, MRBPxPCR factorial, 300-trial OSSE & external validation"
	@echo "  make nc-tables     Compile standardized English Main Tables 1-6, Supp Tables S1-S15 & Results Compendium"
	@echo "  make nc-figures    Render Main Figs 1-6, Extended Data Figs 1-7 & Supp Data Figs S2, S4-S6 (.pdf & 450-dpi .png); S1/S3 SVGs preserved"
	@echo "  make source-data   Build Source_Data.xlsx (results/Source_Data.xlsx) for Main Figs 1-6, ED Figs 1-7 & Supp Figs 2, 4-6"
	@echo "  make all           Run surveillance + core + crossverify + nc-full + nc-figures + source-data + test"

test:
	$(PYTHON) -m unittest discover -s tests -v

lit-fetch:
	$(PYTHON) src/literature_search/fetch_cli.py

lit-search:
	$(PYTHON) src/literature_search/run_bilingual_search.py

lit-reconcile:
	$(PYTHON) -m src.literature_search.reconcile_all_fulltexts

surveillance:
	$(PYTHON) src/core/build_china_surveillance_unified.py

core: surveillance
	$(PYTHON) src/core/ch4_m1_latent_titer_model.py
	$(PYTHON) src/core/ch4_m2_catalytic_pyramid_model.py
	$(PYTHON) src/core/ch4_m3_maternal_infant_kinetics.py
	$(PYTHON) src/core/ch4_multicenter_burden_models.py
	$(PYTHON) src/core/ch4_expansion_analysis.py
	$(PYTHON) src/core/ch4_m4_dynamic_burden_model.py

crossverify:
	$(RSCRIPT) src/validation_r/ch4_sero_fusion_crossverify_r.R
	$(RSCRIPT) src/validation_r/ch4_m4_dynamic_burden_crossverify_r.R

nc-curate:
	$(PYTHON) src/nc_upgrades/u00_curate_fulltext_serology.py

nc-pilot: nc-curate
	$(PYTHON) src/nc_upgrades/u01_simulation_recovery.py --replicates 8 --workers 8
	$(PYTHON) src/nc_upgrades/u02_orthogonal_grid_scan.py --mode pilot
	$(PYTHON) src/nc_upgrades/u03_osse_serosurveillance_design.py --trials 150

nc-full: nc-curate
	$(PYTHON) src/nc_upgrades/u01_simulation_recovery.py --replicates 20 --workers 20
	$(PYTHON) src/nc_upgrades/u02_orthogonal_grid_scan.py --mode full --workers 52 --maxiter 85
	$(PYTHON) src/nc_upgrades/u03_osse_serosurveillance_design.py --trials 300
	$(PYTHON) src/nc_upgrades/u05_external_validation.py
	$(PYTHON) src/nc_upgrades/u04_compile_results_tables.py

nc-tables:
	$(PYTHON) src/nc_upgrades/u04_compile_results_tables.py

nc-figures:
	$(PYTHON) scripts/prepare_nc_extended_panel_data.py
	$(RSCRIPT) src/figures_r/nc_plan_a_main_figures_en.R

source-data:
	$(PYTHON) scripts/prepare_nc_extended_panel_data.py
	$(PYTHON) scripts/build_source_data_xlsx.py

all: core crossverify nc-full nc-figures source-data test
