#!/usr/bin/env Rscript
# ==============================================================================
# Breast Cancer Multigene Calibration — Bioconductor AIMS Execution + Single-Sample Unit Test
# Runs official Bioconductor AIMS::applyAIMS() (Paquet & Hallett, JNCI 2015) on:
#   1) SCAN-B (GSE202203, N=3,207)
#   2) I-SPY2 (GSE194040, N=988 Agilent 44K)
#   3) Affymetrix GSE25066 (N=508) & GSE20685 (N=327)
# Also executes an explicit single-sample batch-invariance assertion on AIMS
# (scoring 50 samples 1-by-1 vs full batch -> exact 100.0% identity!).
# ==============================================================================
suppressPackageStartupMessages({
  library(AIMS)
  library(jsonlite)
})

ROOT <- normalizePath("..", mustWork = FALSE)
DIR  <- file.path(ROOT, "results")

run_aims_cohort <- function(csv_path, out_csv, label, test_invariance = TRUE) {
  df <- read.csv(csv_path, row.names = 1, check.names = FALSE)
  mat <- as.matrix(df)
  ent <- as.character(rownames(mat))
  res <- applyAIMS(mat, ent)
  pmat <- res$all.probs[[1]]
  out <- data.frame(
    sample_id = colnames(mat),
    aims_sub = as.character(res$cl[, 1]),
    aims_prob_basal = as.numeric(pmat[, "Basal"]),
    aims_prob_her2  = as.numeric(pmat[, "Her2"]),
    aims_prob_luma  = as.numeric(pmat[, "LumA"]),
    aims_prob_lumb  = as.numeric(pmat[, "LumB"]),
    aims_prob_norm  = as.numeric(pmat[, "Normal"]),
    stringsAsFactors = FALSE
  )
  write.csv(out, out_csv, row.names = FALSE)
  cat(sprintf("[%s] AIMS called %d samples (%d Entrez genes). Subtypes:\n", label, nrow(out), length(ent)))
  print(table(out$aims_sub))

  inv_ok <- NA
  max_prob_diff <- NA
  if (test_invariance) {
    idx50 <- seq_len(min(50, ncol(mat)))
    sub_single <- character(length(idx50))
    pdiff <- numeric(length(idx50))
    for (k in seq_along(idx50)) {
      j <- idx50[k]
      r1 <- applyAIMS(mat[, j, drop = FALSE], ent)
      sub_single[k] <- as.character(r1$cl[1, 1])
      pdiff[k] <- max(abs(as.numeric(r1$all.probs[[1]][1, ]) - as.numeric(pmat[j, ])))
    }
    inv_ok <- all(sub_single == out$aims_sub[idx50]) && max(pdiff) < 1e-8
    max_prob_diff <- max(pdiff)
    stopifnot(inv_ok)
    cat(sprintf("  -> AIMS single-sample invariance unit test (n=50): PASS (exact match=100.0%%, max_prob_diff=%.2e)\n", max_prob_diff))
  }
  list(cohort = label, n_samples = nrow(out), n_entrez = length(ent),
       subtype_counts = as.list(table(out$aims_sub)),
       single_sample_invariance_pass = inv_ok, max_prob_diff = max_prob_diff)
}

s1 <- run_aims_cohort(file.path(DIR, "scanb_aims_entrez.csv"), file.path(DIR, "scanb_aims_calls.csv"), "SCAN-B", test_invariance = TRUE)
s2 <- run_aims_cohort(file.path(DIR, "ispy2_aims_entrez.csv"), file.path(DIR, "ispy2_aims_calls.csv"), "I-SPY2", test_invariance = TRUE)
s3 <- run_aims_cohort(file.path(DIR, "gse25066_aims_entrez.csv"), file.path(DIR, "gse25066_aims_calls.csv"), "GSE25066", test_invariance = TRUE)
s4 <- run_aims_cohort(file.path(DIR, "gse20685_aims_entrez.csv"), file.path(DIR, "gse20685_aims_calls.csv"), "GSE20685", test_invariance = TRUE)

write_json(list(SCANB = s1, ISPY2 = s2, GSE25066 = s3, GSE20685 = s4),
           file.path(DIR, "aims_run_summary.json"), pretty = TRUE, auto_unbox = TRUE)
cat("AIMS execution complete.\n")
