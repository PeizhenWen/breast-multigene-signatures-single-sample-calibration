# Discordant Risk Classification Despite Highly Correlated PAM50 Research Scores in Breast Cancer

Reproducible Python and R analysis scripts, zero-leakage reference-anchored single-sample calibration (RA-SSC) pipelines, Bioconductor AIMS comparators, all-platform single-sample invariance unit tests, target-matched ROR scale recalibration diagnostics, complete signature reference gene lists and weights, figure-generation code, and frozen aggregate summary outputs across 11 deduplicated open-access breast cancer expression cohorts (9,249 unique patients across RNA-seq TPM/RSEM, Illumina HT-12 v3, Affymetrix HG-U133, and Agilent 44K: SCAN-B, TCGA-BRCA, METABRIC, seven Affymetrix GEO series, and I-SPY2).

## Contents

### `code/`
- `code/cohort_loaders_and_assays.py` — Cohort harmonization, cross-GEO deduplication, 50-HK affine reference fitting, and four-signature scoring proxies (RS, MP, PAM50/ROR, EP)
- `code/commutability_helpers.py` — Zero-leakage in-fold Affymetrix probe selection, I-SPY2 HGNC alias restoration, and programmatic 1e-8 single-sample invariance unit tests
- `code/01_download_full_data.py` — Public cohort download utilities from GEO, cBioPortal, and Mendeley Data
- `code/02a_analyze_multigene_cohorts.py` — Multi-cohort four-signature concordance and baseline harmonization pipeline
- `code/02b_r_survival_parity.R` — Independent R 4.5.3 survival parity verification
- `code/02c_prepare_aims_and_ispy2.py` — Entrez expression matrix preparation for Bioconductor AIMS across SCAN-B, I-SPY2, GSE25066, and GSE20685
- `code/02d_run_aims.R` — Bioconductor AIMS execution and single-sample invariance unit tests across all four benchmarked cohorts
- `code/02e_zero_leakage_pipeline.py` — Patient-disjoint zero-leakage benchmark across all 11 cohorts and composition-shift stress sweep
- `code/02f_ror_scale_diagnostics.py` — SCAN-B ROR Bland–Altman/CCC decomposition, all-subtype (n = 966) and target-matched ER+/HER2- (n = 652) isotonic recalibration, and nested 5-fold CV
- `code/02g_replicates_survival_audit.py` — SCANB.9206 technical vs multi-specimen repeat audit, nodal/size decomposition, and stratified survival C-indices
- `code/02h_recalibration_invariance_audit.py` — All-platform 1e-8 invariance tests, 9,249-patient HK slope clipping audit, 3-tier quadratic-weighted kappa, RS–ROR cutoff sensitivity, within-GPL20078 I-SPY2 stratification, HK negative-control ablations, and pure distant-recurrence survival sensitivity
- `code/04_make_figures.py` — Publication pure-vector figure generation (Figures 1–3 and Supplementary Figure S1)

### `reference_lists/`
- `reference_lists/hk_50_genes.csv` — Complete 50 canonical housekeeping reference genes and HGNC aliases
- `reference_lists/pam50_centroids.csv` — 50-gene PAM50 intrinsic subtype centroids
- `reference_lists/pam50_map.csv` — 50-gene PAM50 gene symbol and Entrez ID mapping
- `reference_lists/sig_oncotypedx.csv` — 16-gene Oncotype DX cancer gene list and module weights
- `reference_lists/sig_endoPredict.csv` — 8-gene EndoPredict target gene list and Filipits weights
- `reference_lists/sig_gene70.csv` — 70-probe / 52-unique-Entrez MammaPrint good-prognosis profile

### `results/`
- `results/aims_run_summary.json` — Bioconductor AIMS calls and all-4-cohort invariance unit-test results
- `results/aims_affymetrix_invariance_tests.json` — R 4.5.3 AIMS invariance unit tests on GSE25066 and GSE20685
- `results/composition_shift_stress.csv` — 300-tumor ER+ prevalence composition-shift stress results
- `results/ispy2_mp_ep_summary.json` — I-SPY2 HR+/HER2- pairwise MP vs EP concordance summary
- `results/lopo_calibration_curves.csv` — Leave-one-platform-out calibration summaries
- `results/master_results.json` — Core multi-cohort summary metrics
- `results/multiverse_10_specs.csv` — Multiverse specification sensitivity summaries
- `results/r_survival_parity.json` — Independent R 4.5.3 survival parity output
- `results/recalibration_invariance_audit_metrics.json` — Target-matched recalibration, nested 5-fold CV, 3-tier weighted kappa, all-platform unit tests, HK negative controls, and pure distant-recurrence survival metrics
- `results/replicates_survival_audit_metrics.json` — SCANB.9206 repeat-assay audit, nodal/size decomposition, and cohort-stratified survival summaries
- `results/ror_scale_diagnostics.json` — SCAN-B ROR quantization, subtype bias, and recalibration diagnostics
- `results/scanb_test_ror_diagnostic.csv` — Held-out SCAN-B ER+/HER2- test ROR model predictions (n = 1,586)
- `results/shapley_disagreement_decomp.csv` — Four-assay disagreement decomposition
- `results/uppsala_paired_replicates.csv` — 141 physical Uppsala RMA vs MAS5-ln replicate comparisons
- `results/zero_leakage_summary.json` — Zero-leakage benchmark summary across all 11 cohorts

### `environment/`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`
- `environment/manifest_sha256.json`

## Reproduction

1. Install the Python (3.10) and R (4.5.3) package dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Run `code/01_download_full_data.py` to retrieve the 11 open-access public cohorts from their upstream portals (NCBI GEO, cBioPortal, and Mendeley Data).
3. Execute `code/02e_zero_leakage_pipeline.py`, `code/02f_ror_scale_diagnostics.py`, `code/02g_replicates_survival_audit.py`, `code/02h_recalibration_invariance_audit.py`, and the independent R scripts (`code/02b_r_survival_parity.R`, `code/02d_run_aims.R`) to regenerate all aggregate outputs in `results/`.
4. Run `code/04_make_figures.py` to regenerate all pure-vector publication figures.
5. Verify file integrity of all scripts, reference gene lists, and frozen summary outputs against `environment/manifest_sha256.json`.
