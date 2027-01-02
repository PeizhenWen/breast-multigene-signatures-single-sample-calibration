#!/usr/bin/env python3
"""
Breast Cancer Multigene Calibration Step 1:
  1) Map all 151 Bioconductor AIMS Entrez IDs cleanly (with exact HGNC aliases) to:
     - SCAN-B (GSE202203, N=3,207, full-genome RNA-seq TPM)
     - I-SPY2 (GSE194040, N=988, Agilent 44K GPL20078 + GPL30493)
     - Affymetrix GSE25066 (N=508) & GSE20685 (N=327)
  2) Extract I-SPY2 clinical metadata + union-gene expression matrix (same gene panel as cl)
  3) Save Entrez-indexed matrices for Bioconductor AIMS::applyAIMS() in R!
"""
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw_data"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

# 1. Load 151 AIMS Entrez IDs and map via GPL570.annot.gz + explicit HGNC aliases
with open(ROOT / "_WORK/03_results/aims_entrez_ids.txt") as f:
    aims_ents = [l.strip() for l in f if l.strip()]
aims_set = set(aims_ents)

e2sym = {}
sym2e = {}
with gzip.open(RAW / "geo_affy/GPL570.annot.gz", "rt", errors="ignore") as f:
    in_tbl = False
    hdr = None
    for line in f:
        if line.startswith("!platform_table_begin"):
            in_tbl = True; continue
        if line.startswith("!platform_table_end"):
            break
        if in_tbl:
            parts = line.rstrip("\n").split("\t")
            if hdr is None:
                hdr = parts; continue
            si, ei = hdr.index("Gene symbol"), hdr.index("Gene ID")
            if len(parts) > max(si, ei):
                for e_id, s_id in zip(parts[ei].split("///"), parts[si].split("///")):
                    e_id, s_id = e_id.strip(), s_id.strip().upper()
                    if e_id in aims_set and s_id and e_id not in e2sym:
                        e2sym[e_id] = s_id
                        sym2e[s_id] = e_id

assert len(e2sym) == 151, f"Expected 151 mapped Entrez IDs, got {len(e2sym)}"

# Verified HGNC aliases between older GPL570 symbols and SCAN-B / I-SPY2 symbols
ALIASES = {
    "C1ORF106": ["INAVA", "C1ORF106"],
    "FAM134B":  ["RETREG1", "FAM134B"],
    "KIAA0196": ["WASHC5", "KIAA0196"],
    "ARMT1":    ["C6ORF211", "ARMT1"],
    "PLPP3":    ["PPAP2B", "PLPP3"],
    "PUM3":     ["KIAA0020", "PUM3"],
}
alias_to_ent = {}
for ent, sym in e2sym.items():
    alias_to_ent[sym] = ent
    for alt in ALIASES.get(sym, []):
        alias_to_ent[alt] = ent

def extract_aims_from_tsv_gz(gz_path, out_csv, label):
    rows = {}
    with gzip.open(gz_path, "rt", errors="ignore") as f:
        hdr_raw = f.readline().rstrip("\n").split("\t")
        hdr = [h.strip().strip('"') for h in hdr_raw]
        for line in f:
            tab = line.find("\t")
            if tab < 0: continue
            gene = line[:tab].strip().strip('"').upper()
            ent = alias_to_ent.get(gene)
            if ent and ent not in rows:
                vals = line[tab + 1 :].rstrip("\n").split("\t")
                rows[ent] = [float(v) if v not in ("", "NA", "NaN", "null") else np.nan for v in vals]
    n_cols = len(next(iter(rows.values())))
    # Handle header with or without leading gene column name
    cols = hdr[1:] if len(hdr) == n_cols + 1 else hdr[:n_cols]
    df_out = pd.DataFrame.from_dict(rows, orient="index", columns=cols)
    df_out.index.name = "EntrezID"
    df_out.to_csv(out_csv)
    print(f"[{label}] Extracted {len(rows)}/151 AIMS Entrez genes x {df_out.shape[1]} samples -> {out_csv.name}")
    return df_out

# Extract SCAN-B AIMS matrix (full-genome 3,207 samples)
sb_aims = extract_aims_from_tsv_gz(
    RAW / "scanb/GSE202203_TPM_Raw_gene_3207.tsv.gz",
    OUT / "scanb_aims_entrez.csv", "SCAN-B"
)

# Extract I-SPY2 AIMS matrix (full-genome 988 samples)
ispy_aims = extract_aims_from_tsv_gz(
    RAW / "ispy2/GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz",
    OUT / "ispy2_aims_entrez.csv", "I-SPY2"
)

# Extract I-SPY2 union genes (matching cl union panel) & clinical metadata from both series matrices
sb_union_cols = list(pd.read_csv(RAW / "scanb/GSE202203_TPM_union_genes.tsv", sep="\t", index_col=0).index.str.upper())
union_set = set(sb_union_cols)
# Also include classic aliases for union genes (e.g., CTSL2/CTSV, KNTC2/NDC80, ORC6L/ORC6, CDCA1/NUF2, FAM176B/EVA1B)
UNION_ALIASES = {
    "CTSV": "CTSL2", "NDC80": "KNTC2", "ORC6": "ORC6L", "NUF2": "CDCA1",
    "C16ORF61": "CMC2", "C20ORF46": "TMEM74B", "GPR126": "ADGRG6", "DIAPH3": "DIAPH3",
    "KRT5": "KRT5", "MYC": "MYC",
}
ispy_union_rows = {}
with gzip.open(RAW / "ispy2/GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz", "rt") as f:
    hdr = [h.strip().strip('"') for h in f.readline().rstrip("\n").split("\t")]
    for line in f:
        tab = line.find("\t")
        if tab < 0: continue
        g = line[:tab].strip().strip('"').upper()
        target = g if g in union_set else UNION_ALIASES.get(g)
        if target and target in union_set and target not in ispy_union_rows:
            vals = [float(v) if v not in ("", "NA", "NaN") else np.nan for v in line[tab + 1 :].rstrip("\n").split("\t")]
            ispy_union_rows[target] = vals
n_c = len(next(iter(ispy_union_rows.values())))
cols = hdr[1:] if len(hdr) == n_c + 1 else hdr[:n_c]
df_ispy_union = pd.DataFrame.from_dict(ispy_union_rows, orient="index", columns=cols)
df_ispy_union.index.name = "Gene"
df_ispy_union.to_csv(OUT / "ispy2_union_genes.tsv", sep="\t")
print(f"[I-SPY2 union] Extracted {len(ispy_union_rows)}/{len(union_set)} union genes x {df_ispy_union.shape[1]} samples")

# Parse I-SPY2 clinical metadata from both GPL20078 and GPL30493 series matrices
meta_recs = []
for gpl, fn in [("GPL20078", "GSE194040-GPL20078_series_matrix.txt.gz"),
                ("GPL30493", "GSE194040-GPL30493_series_matrix.txt.gz")]:
    titles, gsms, chars = [], [], []
    with gzip.open(RAW / "ispy2" / fn, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                gsms = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                chars.append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                break
    for i in range(len(gsms)):
        rec = {"gsm": gsms[i], "title": titles[i], "gpl": gpl}
        for crow in chars:
            if i < len(crow) and ":" in crow[i]:
                k, v = crow[i].split(":", 1)
                rec[k.strip().lower().replace(" ", "_")] = v.strip()
        meta_recs.append(rec)

df_imeta = pd.DataFrame(meta_recs)
df_imeta["patient_id"] = df_imeta["patient_id"].astype(str).str.strip()
# Verify alignment with expression matrix columns
matched_ids = [c for c in df_ispy_union.columns if c in set(df_imeta["patient_id"])]
print(f"[I-SPY2 clinical] Total series_matrix rows={len(df_imeta)}, unique patient_id={df_imeta['patient_id'].nunique()}, matched expr cols={len(matched_ids)}")
print("  GPL counts:", df_imeta["gpl"].value_counts().to_dict())
print("  HR counts:", df_imeta["hr"].value_counts(dropna=False).to_dict())
print("  HER2 counts:", df_imeta["her2"].value_counts(dropna=False).to_dict())
print("  MP (MP2=1 vs MP1=0) counts:", df_imeta["mp"].value_counts(dropna=False).to_dict())
print("  Adjustment method:", df_imeta.get("adjustment_method", pd.Series()).value_counts(dropna=False).to_dict())
df_imeta.to_csv(OUT / "ispy2_clinical_meta.csv", index=False)

# Also extract AIMS Entrez matrices for Affymetrix GSE25066 (GPL96) and GSE20685 (GPL570)
def extract_affy_aims(gpl_gz, sm_gz, out_csv, label):
    # Map probe -> EntrezID for AIMS Entrez IDs
    p2e = {}
    with gzip.open(gpl_gz, "rt", errors="ignore") as f:
        in_tbl, hdr = False, None
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_tbl = True; continue
            if line.startswith("!platform_table_end"):
                break
            if in_tbl:
                parts = line.rstrip("\n").split("\t")
                if hdr is None:
                    hdr = parts; continue
                id_i = hdr.index("ID")
                ei = hdr.index("Gene ID")
                if len(parts) > max(id_i, ei):
                    for e_id in parts[ei].split("///"):
                        e_id = e_id.strip()
                        if e_id in aims_set:
                            p2e[parts[id_i].strip()] = e_id
                            break
    # Read probes matching p2e and pick max-variance probe per Entrez ID
    probe_rows = {}
    samples = None
    with gzip.open(sm_gz, "rt", errors="ignore") as f:
        in_tbl = False
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                in_tbl = True; continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_tbl:
                parts = line.rstrip("\n").split("\t")
                if samples is None:
                    samples = [x.strip('"') for x in parts[1:]]
                    continue
                pr = parts[0].strip('"')
                if pr in p2e:
                    vals = np.array([float(v) if v not in ("", "NA", "null", "NaN") else np.nan for v in parts[1:]], dtype=float)
                    ent = p2e[pr]
                    var = float(np.nanvar(vals))
                    if ent not in probe_rows or var > probe_rows[ent][0]:
                        probe_rows[ent] = (var, vals)
    df_a = pd.DataFrame({ent: v[1] for ent, v in probe_rows.items()}, index=samples).T
    df_a.index.name = "EntrezID"
    df_a.to_csv(out_csv)
    print(f"[{label}] Extracted {df_a.shape[0]}/151 AIMS Entrez genes x {df_a.shape[1]} samples -> {out_csv.name}")

extract_affy_aims(RAW / "geo_affy/GPL96.annot.gz", RAW / "geo_affy/GSE25066_series_matrix.txt.gz",
                  OUT / "gse25066_aims_entrez.csv", "GSE25066 (Affy GPL96)")
extract_affy_aims(RAW / "geo_affy/GPL570.annot.gz", RAW / "geo_affy/GSE20685_series_matrix.txt.gz",
                  OUT / "gse20685_aims_entrez.csv", "GSE20685 (Affy GPL570)")