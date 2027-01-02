#!/usr/bin/env python3
"""
Module 1 for Breast Cancer Multigene Reference-Anchored Calibration:
  - Loads and harmonizes all 10 strictly independent cohorts across 3 platforms:
      1. SCAN-B (GSE202203 RNA-seq TPM + Staaf 2022 MOESM2_ESM clinical; EXCLUDING GSE96058 & GSE81538!)
      2. TCGA-BRCA PanCanAtlas (RNA-seq + official ASCO/CAP clinical IHC/FISH from brca_tcga)
      3. METABRIC (Illumina HT-12 + 15-20 yr RFS/OS + adjuvant ET/Chemo)
      4-10. Seven strictly non-SCAN-B Affymetrix GEO cohorts (GSE6532 GPL96/570, GSE3494, GSE25066,
            GSE20685 Taiwan, GSE17705, GSE2034, GSE7390) with:
            * Strict cross-GEO deduplication (removing 141 Uppsala GSE6532∩GSE3494 duplicates +
              44 GSE7390 overlaps = 185 removed while preserving the 141 matched Uppsala RMA-vs-MAS5
              physical tumor pairs separately for technical summarization audit!)
            * Strict HG-U133A (GPL96) probe harmonization on GPL570 arrays (eliminating chip-generation
              probe-selection mismatch!)
            * Explicit separation of Pure ET-Only vs Systemically Untreated Natural History vs Chemo+ET
  - Implements exact official bhklab/genefu 4-assay algorithms (Naive Cohort-Centered) alongside:
      * Reference-Anchored Single-Sample Calibration (RA-SSC: per-sample housekeeping linear-regression
        anchor + frozen 50/50 ER-balanced platform reference -> EXACT 0.0% cohort-composition drift!)
      * Naive Cross-Platform HK-Bridge (demonstrating probe-affinity commutability failure)
      * Subtype-Balanced Centering, Quantile-Reference, and Empirical-Bayes Location-Scale comparators
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
GENEFU_DIR = RAW_DIR / "genefu_refs"

FORBIDDEN_GEO = {"GSE96058", "GSE81538"}

# Canonical 50 housekeeping genes (strictly disjoint from ER/HER2/proliferation axes)
HK_GENES = [
    "ACTB", "GAPDH", "RPLP0", "GUSB", "TFRC", "CALM2", "OAZ1", "RPL37A",
    "B2M", "HPRT1", "PPIA", "RPL13A", "RPS18", "SDHA", "TBP", "UBC", "YWHAZ",
    "PGK1", "HMBS", "EEF1A1", "EEF2", "RPL19", "RPL27", "RPL32", "RPS13",
    "RPS27A", "POLR2A", "POLR2B", "PSMB2", "PSMB4", "RAB7A", "REEP5", "SNRPD3",
    "VCP", "VPS29", "CHMP2A", "C1orf43", "EMC7", "GPI", "PUM1", "MRPL19",
    "SF3A1", "PRPF38A", "EIF2B2", "G6PD", "ALDOA", "LDHA", "TUBA1B", "HNRNPC", "NONO",
]

# Official gene aliases ensuring 100% symbol parity across platforms
SYMBOL_ALIASES = {
    "CTSL2": ["CTSL2", "CTSV"],
    "KNTC2": ["KNTC2", "NDC80"],
    "CDCA1": ["CDCA1", "NUF2"],
    "ORC6L": ["ORC6L", "ORC6"],
    "ZNF533": ["ZNF533", "ZNF385B"],
    "PECI": ["PECI", "ECI2"],
    "GPR126": ["GPR126", "ADGRG6"],
    "C16orf61": ["C16orf61", "CMC2"],
    "C20orf46": ["C20orf46", "TMEM74B"],
    "AYTL2": ["AYTL2", "LPCAT1"],
    "QSCN6L1": ["QSCN6L1", "QSOX2"],
    "DC13": ["DC13", "TMEM258"],
    "FLJ10540": ["FLJ10540", "CEP55"],
    "C9orf30": ["C9orf30", "MSANTD3"],
    "LGP2": ["DHX58", "LGP2"],
}


def load_genefu_signatures():
    o = pd.read_csv(GENEFU_DIR / "sig_oncotypedx.csv")
    o16 = o[o["group"] != "reference"].copy().reset_index(drop=True)
    ep = pd.read_csv(GENEFU_DIR / "sig_endoPredict.csv")
    ep8 = ep[ep["group"] != "REFERENCE"].copy().reset_index(drop=True)
    g70 = pd.read_csv(GENEFU_DIR / "sig_gene70.csv")
    g70_mapped = g70.dropna(subset=["EntrezGene.ID"]).drop_duplicates("EntrezGene.ID").copy().reset_index(drop=True)
    g70_mapped["EntrezGene.ID"] = g70_mapped["EntrezGene.ID"].astype(int)
    p50_map = pd.read_csv(GENEFU_DIR / "pam50_map.csv")
    p50_cent = pd.read_csv(GENEFU_DIR / "pam50_centroids.csv", index_col=0)
    return {"o16": o16, "ep8": ep8, "g70": g70_mapped, "p50_map": p50_map, "p50_cent": p50_cent}


def parse_gpl_annot(gz_path: Path):
    """Maps Affymetrix probe IDs -> all Entrez IDs and primary HUGO symbols."""
    probe_to_entrez = {}
    probe_to_sym = {}
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        in_t = False
        hdr = None
        for ln in f:
            if ln.startswith("!platform_table_begin"):
                in_t = True
                continue
            if ln.startswith("!platform_table_end"):
                break
            if in_t:
                parts = ln.rstrip("\n").split("\t")
                if hdr is None:
                    hdr = parts
                    i_id = hdr.index("ID")
                    i_sym = hdr.index("Gene symbol")
                    i_ent = hdr.index("Gene ID")
                    continue
                if len(parts) <= max(i_id, i_sym, i_ent):
                    continue
                pr = parts[i_id].strip()
                syms = [s.strip().upper() for s in parts[i_sym].split("///") if s.strip()]
                ents = [int(e.strip()) for e in parts[i_ent].split("///") if e.strip().isdigit()]
                if syms:
                    probe_to_sym[pr] = syms[0]
                if ents:
                    probe_to_entrez[pr] = ents
    return probe_to_entrez, probe_to_sym


def build_entrez_to_canonical_symbol(sigs: dict):
    """Unified Entrez -> canonical symbol map across all 4 assays + TCGA reference."""
    tc = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_pan_can_atlas_2018_expr_union_genes.tsv", sep="\t", usecols=[0, 1])
    e2s = {int(e): str(s).upper() for e, s in zip(tc["entrezGeneId"], tc["hugoGeneSymbol"]) if pd.notna(s)}
    for _, r in sigs["o16"].iterrows():
        e2s[int(r["EntrezGene.ID"])] = str(r["symbol"]).upper()
    for _, r in sigs["ep8"].iterrows():
        e2s[int(r["EntrezGene.ID"])] = str(r["symbol"]).upper()
    for _, r in sigs["p50_map"].iterrows():
        e2s[int(r["EntrezGene.ID"])] = str(r["probe"]).upper()
    return e2s


def _safe_float(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


def infer_bimodal_binary(vals: pd.Series, seed: int = 20261213):
    """Two-component GMM for ER or HER2 binary status strictly when clinical IHC is absent."""
    v = pd.to_numeric(vals, errors="coerce")
    ok = v.dropna().values.reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=seed, n_init=10).fit(ok)
    hi_comp = int(np.argmax(gmm.means_.ravel()))
    out = pd.Series(np.nan, index=v.index, dtype=float)
    probs = gmm.predict_proba(ok)[:, hi_comp]
    out.loc[v.notna()] = (probs >= 0.5).astype(float)
    return out


def _read_geo_matrix_subset(
    gz_path: Path,
    probe_to_entrez: dict,
    probe_to_sym: dict,
    sigs: dict,
    e2s: dict,
    target_syms: set,
    target_entrez: set,
    preferred_probe_map: dict = None,
    return_selected_probes: bool = False,
):
    """Reads an Affymetrix GEO series matrix and collapses probes to canonical gene symbols.
    When preferred_probe_map (derived from GPL96 reference GSE25066) is supplied, GPL570 arrays
    prioritize the exact same HG-U133A probe IDs per gene, eliminating chip-generation probe mismatch!"""
    forced_probe_to_sym = {}
    for _, r in sigs["o16"].iterrows():
        if pd.notna(r["probe.affy"]):
            forced_probe_to_sym[str(r["probe.affy"]).strip()] = str(r["symbol"]).upper()
    for _, r in sigs["ep8"].iterrows():
        if pd.notna(r["probe.affy"]):
            forced_probe_to_sym[str(r["probe.affy"]).strip()] = str(r["symbol"]).upper()

    want_probes = set(forced_probe_to_sym.keys())
    if preferred_probe_map:
        want_probes |= set(preferred_probe_map.values())
    probe_cand_sym = {}
    for pr, ents in probe_to_entrez.items():
        for e in ents:
            if e in target_entrez:
                want_probes.add(pr)
                probe_cand_sym[pr] = e2s.get(e, probe_to_sym.get(pr, ""))
                break
    for pr, sy in probe_to_sym.items():
        if sy in target_syms:
            want_probes.add(pr)
            probe_cand_sym.setdefault(pr, sy)

    gsm, titles = [], []
    chars_raw = []
    expr_rows = {}
    hdr = None
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        in_tab = False
        for ln in f:
            if ln.startswith("!Sample_geo_accession"):
                gsm = [x.strip().strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
            elif ln.startswith("!Sample_title"):
                titles = [x.strip().strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
            elif ln.startswith("!Sample_characteristics_ch1"):
                chars_raw.append([x.strip().strip('"') for x in ln.rstrip("\n").split("\t")[1:]])
            elif ln.startswith("!series_matrix_table_begin"):
                in_tab = True
                continue
            elif ln.startswith("!series_matrix_table_end"):
                break
            elif in_tab:
                if hdr is None:
                    hdr = [x.strip().strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
                    continue
                tab = ln.find("\t")
                if tab <= 0:
                    continue
                pid = ln[:tab].strip().strip('"')
                if pid in want_probes:
                    parts = ln.rstrip("\n").split("\t")[1:]
                    vals = [float(x) if x not in ("", "NA", "null", "NULL") else np.nan for x in parts]
                    expr_rows[pid] = vals

    n_samp = len(gsm)
    raw_df = pd.DataFrame(expr_rows, index=hdr[:n_samp])
    if np.nanpercentile(raw_df.values, 99) > 50.0:
        raw_df = np.log2(raw_df.clip(lower=1.0))

    gene_cols = {}
    selected_probes = {}
    # Priority 1: exact genefu forced Affymetrix probes
    for pr, sym in forced_probe_to_sym.items():
        if pr in raw_df.columns:
            gene_cols[sym] = raw_df[pr].values
            selected_probes[sym] = pr
    # Priority 2: preferred GPL96 probe map (harmonizes all GPL96 & GPL570 arrays to identical probe sequences!)
    if preferred_probe_map:
        for sym, pr in preferred_probe_map.items():
            if sym not in gene_cols and pr in raw_df.columns:
                gene_cols[sym] = raw_df[pr].values
                selected_probes[sym] = pr
    # Priority 3: highest-variance probe per canonical gene
    cand_groups = {}
    for pr in raw_df.columns:
        sym = probe_cand_sym.get(pr)
        if sym and sym not in gene_cols:
            cand_groups.setdefault(sym, []).append(pr)
    for sym, plist in cand_groups.items():
        if len(plist) == 1:
            best_p = plist[0]
        else:
            vars_p = [np.nanvar(raw_df[p].values) for p in plist]
            best_p = plist[int(np.argmax(vars_p))]
        gene_cols[sym] = raw_df[best_p].values
        selected_probes[sym] = best_p

    expr_df = pd.DataFrame(gene_cols, index=gsm)
    # Per-sample key:value parsing (prevents ragged GEO row-shift leakage, e.g., GSE20685!)
    recs = [{"gsm": gsm[j], "title": titles[j] if j < len(titles) else ""} for j in range(n_samp)]
    for ci, row in enumerate(chars_raw):
        for j, cell in enumerate(row):
            if j >= n_samp or not cell:
                continue
            if ":" in cell:
                k, v = cell.split(":", 1)
                k = k.strip().lower()
                v = v.strip()
                if k in recs[j] and recs[j][k] != v:
                    k = f"{k}_{ci}"
                recs[j][k] = v
            else:
                recs[j][f"char_{ci}"] = cell
    meta = pd.DataFrame(recs).set_index("gsm")
    meta["gsm"] = meta.index

    if return_selected_probes:
        return meta, expr_df, selected_probes
    return meta, expr_df


def load_all_10_cohorts():
    """Loads all 10 cohorts, enforces strict 2-layer deduplication firewall (excluding GSE96058/GSE81538
    and deduplicating GSE6532∩GSE3494∩GSE7390), and returns harmonized cohorts + 141 Uppsala RMA/MAS5 pairs."""
    for p in RAW_DIR.rglob("*"):
        for fg in FORBIDDEN_GEO:
            assert fg not in p.name, f"FORBIDDEN GEO FOUND: {p}"

    sigs = load_genefu_signatures()
    e2s = build_entrez_to_canonical_symbol(sigs)
    target_entrez = (
        set(sigs["o16"]["EntrezGene.ID"].astype(int))
        | set(sigs["ep8"]["EntrezGene.ID"].astype(int))
        | set(sigs["p50_map"]["EntrezGene.ID"].astype(int))
        | set(sigs["g70"]["EntrezGene.ID"].astype(int))
    )
    target_syms = set(e2s.values()) | set(HK_GENES) | {
        "ESR1", "PGR", "FOXA1", "GATA3", "ERBB2", "GRB7", "MKI67", "AURKA", "BIRC5",
        "CCNB1", "MYBL2", "UBE2C", "PTPRC", "CD3D", "STAT1", "CXCL9", "COL1A1", "FAP", "FN1",
    }

    p2e96, p2s96 = parse_gpl_annot(RAW_DIR / "geo_affy/GPL96.annot.gz")
    p2e570, p2s570 = parse_gpl_annot(RAW_DIR / "geo_affy/GPL570.annot.gz")

    cohorts = {}
    dedup_audit = {
        "forbidden_geo_excluded": sorted(FORBIDDEN_GEO),
        "forbidden_geo_present_count": 0,
    }

    # ------------------------------------------------------------------
    # 1. SCAN-B (GSE202203 RNA-seq TPM + Staaf 2022 MOESM2_ESM clinical)
    # ------------------------------------------------------------------
    sb_clin_all = pd.read_excel(RAW_DIR / "scanb/41523_2022_465_MOESM2_ESM.xlsx", sheet_name="SCANB.9206")
    sb_tpm = pd.read_csv(RAW_DIR / "scanb/GSE202203_TPM_union_genes.tsv", sep="\t", index_col=0)
    sb_tpm.index = sb_tpm.index.astype(str).str.upper()
    sb_expr_raw = np.log2(sb_tpm.T.clip(lower=0.0) + 0.1)
    for canon, alts in SYMBOL_ALIASES.items():
        if canon not in sb_expr_raw.columns:
            for a in alts:
                if a in sb_expr_raw.columns:
                    sb_expr_raw[canon] = sb_expr_raw[a]
                    break
    for _, canon in e2s.items():
        if canon not in sb_expr_raw.columns:
            for a in SYMBOL_ALIASES.get(canon, []):
                if a in sb_expr_raw.columns:
                    sb_expr_raw[canon] = sb_expr_raw[a]
                    break

    sb_sub = sb_clin_all[sb_clin_all["Sample"].isin(sb_expr_raw.index)].sort_values(
        "Follow.up.cohort", ascending=False
    ).drop_duplicates("Sample").set_index("Sample")
    sb_ids = sorted(set(sb_expr_raw.index) & set(sb_sub.index))
    sb_expr = sb_expr_raw.loc[sb_ids].copy()
    sb_c = sb_sub.loc[sb_ids].copy()
    age_col_sb = [c for c in sb_c.columns if c.startswith("Age")][0]
    sb_age = pd.to_numeric(sb_c[age_col_sb].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    sb_exact_age = {}
    for sm in ("GSE202203-GPL11154_series_matrix.txt.gz", "GSE202203-GPL18573_series_matrix.txt.gz"):
        with gzip.open(RAW_DIR / "scanb" / sm, "rt", encoding="utf-8", errors="ignore") as f:
            tits, ages = [], []
            for ln in f:
                if ln.startswith("!Sample_title"):
                    tits = [x.strip().strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
                elif ln.startswith("!Sample_characteristics_ch1") and "age at diagnosis" in ln.lower():
                    ages = [x.strip().strip('"').split(":")[-1].strip() for x in ln.rstrip("\n").split("\t")[1:]]
                elif ln.startswith("!series_matrix_table_begin"):
                    break
            for t, a in zip(tits, ages):
                sb_exact_age[t] = _safe_float(a)
    sb_age_exact = pd.Series([sb_exact_age.get(i, np.nan) for i in sb_ids], index=sb_ids).fillna(sb_age)

    tg_sb = sb_c["TreatGroup"].astype(str)
    sb_tg = np.where(
        tg_sb == "Endo", "ET_only",
        np.where(tg_sb.isin(["ChemoEndo", "ImmuChemoEndo"]), "Chemo_ET",
                 np.where(tg_sb == "None", "Untreated", "Other_Unknown"))
    )
    sb_meta = pd.DataFrame({
        "patient_id": sb_ids,
        "cohort": "SCAN-B",
        "platform": "RNA-seq",
        "region": "Europe (Sweden)",
        "er_pos": (sb_c["ER"] == "Positive").astype(float),
        "pr_pos": (sb_c["PR"] == "Positive").astype(float),
        "her2_pos": (sb_c["HER2"] == "Positive").astype(float),
        "er_source": "Clinical IHC",
        "age": sb_age_exact,
        "size_cm": pd.to_numeric(sb_c["Size.mm"], errors="coerce") / 10.0,
        "node_pos": pd.to_numeric(sb_c["LN"], errors="coerce"),
        "grade": pd.to_numeric(sb_c["NHG"], errors="coerce"),
        "treat_group": sb_tg,
        "et_only": (sb_tg == "ET_only").astype(float),
        "chemo_naive": np.isin(sb_tg, ["ET_only", "Untreated"]).astype(float),
        "chemo_et": (sb_tg == "Chemo_ET").astype(float),
        "drfs_years": pd.to_numeric(sb_c["DRFi_days"], errors="coerce") / 365.25,
        "drfs_event": pd.to_numeric(sb_c["DRFi_event"], errors="coerce"),
        "rfs_years": pd.to_numeric(sb_c["RFi_days"], errors="coerce") / 365.25,
        "rfs_event": pd.to_numeric(sb_c["RFi_event"], errors="coerce"),
        "os_years": pd.to_numeric(sb_c["OS_days"], errors="coerce") / 365.25,
        "os_event": pd.to_numeric(sb_c["OS_event"], errors="coerce"),
        "official_pam50_ncn": sb_c["NCN.PAM50"].astype(str),
        "official_pam50_ssp": sb_c["SSP.PAM50"].astype(str),
        "official_ror_ncn": pd.to_numeric(sb_c["NCN.ROR.asT0"], errors="coerce"),
        "official_ror_ssp": pd.to_numeric(sb_c["SSP.ROR.asT0"].astype(str).str.replace("^c", "", regex=True), errors="coerce"),
        "official_ror_cat_ncn": sb_c["NCN.ROR.risk.cat"].astype(str),
        "official_ror_cat_ssp": sb_c["SSP.ROR.risk.cat"].astype(str),
    }, index=sb_ids)
    sb_meta.loc[sb_c["ER"].isna(), "er_pos"] = np.nan
    sb_meta.loc[sb_c["HER2"].isna(), "her2_pos"] = np.nan
    cohorts["SCAN-B"] = {"meta": sb_meta, "expr": sb_expr, "n_registry_total": int(sb_clin_all["Patient"].nunique())}

    # ------------------------------------------------------------------
    # 2. TCGA-BRCA PanCanAtlas (US RNA-seq + Official Clinical IHC/FISH!)
    # ------------------------------------------------------------------
    tc_p = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_pan_can_atlas_2018_clinical_patient.tsv", sep="\t", low_memory=False)
    tc_s = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_pan_can_atlas_2018_clinical_sample.tsv", sep="\t", low_memory=False)
    tc_ihc = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_clinical_ihc_patient.tsv", sep="\t", low_memory=False)
    tc_e = pd.read_csv(RAW_DIR / "cbioportal/brca_tcga_pan_can_atlas_2018_expr_union_genes.tsv", sep="\t")
    tc_e["canon"] = tc_e["entrezGeneId"].map(lambda x: e2s.get(int(x), "")).replace("", np.nan).fillna(tc_e["hugoGeneSymbol"].astype(str).str.upper())
    tc_mat = np.log2(tc_e.drop_duplicates("canon").set_index("canon").drop(columns=["entrezGeneId", "hugoGeneSymbol"]).T.clip(lower=0.0) + 1.0)
    ihc_cols = [c for c in ["patientId", "ER_STATUS_BY_IHC", "PR_STATUS_BY_IHC", "IHC_HER2", "HER2_FISH_STATUS"] if c in tc_ihc.columns]
    tc_clin = tc_s.merge(tc_p, on="patientId", how="left").merge(tc_ihc[ihc_cols].drop_duplicates("patientId"), on="patientId", how="left").drop_duplicates("sampleId").set_index("sampleId")
    tc_ids = sorted(set(tc_mat.index) & set(tc_clin.index))
    tc_expr = tc_mat.loc[tc_ids].copy()
    tc_c = tc_clin.loc[tc_ids].copy()

    # ASCO/CAP IHC + FISH resolution for TCGA-BRCA (zero silent imputation of missing!)
    er_ihc = tc_c["ER_STATUS_BY_IHC"].astype(str)
    tc_er = np.where(er_ihc == "Positive", 1.0, np.where(er_ihc == "Negative", 0.0, np.nan))
    pr_ihc = tc_c["PR_STATUS_BY_IHC"].astype(str)
    tc_pr = np.where(pr_ihc == "Positive", 1.0, np.where(pr_ihc == "Negative", 0.0, np.nan))
    h2_ihc = tc_c["IHC_HER2"].astype(str)
    h2_fish = tc_c["HER2_FISH_STATUS"].astype(str)
    tc_her2 = np.where(
        (h2_ihc == "Positive") | (h2_fish == "Positive"), 1.0,
        np.where((h2_ihc == "Negative") | ((h2_ihc == "Equivocal") & (h2_fish == "Negative")) | (h2_fish == "Negative"), 0.0, np.nan)
    )
    t_stage = tc_c.get("PATH_T_STAGE", pd.Series("", index=tc_ids)).astype(str)
    n_stage = tc_c.get("PATH_N_STAGE", pd.Series("", index=tc_ids)).astype(str)
    tc_size = np.where(t_stage.str.startswith("T1"), 1.5, np.where(t_stage.str.startswith("T2"), 3.2, np.where(t_stage.str.startswith("T3") | t_stage.str.startswith("T4"), 5.5, np.nan)))
    tc_node = np.where(n_stage.str.startswith("N0"), 0.0, np.where(n_stage.str.contains(r"^N[123]", regex=True), 1.0, np.nan))
    tc_meta = pd.DataFrame({
        "patient_id": tc_ids,
        "cohort": "TCGA-BRCA",
        "platform": "RNA-seq",
        "region": "North America (US)",
        "er_pos": tc_er,
        "pr_pos": tc_pr,
        "her2_pos": tc_her2,
        "er_source": "Clinical IHC/FISH",
        "age": pd.to_numeric(tc_c.get("AGE"), errors="coerce"),
        "size_cm": tc_size,
        "node_pos": tc_node,
        "grade": np.nan,
        "treat_group": "Other_Unknown",
        "et_only": 0.0,
        "chemo_naive": 0.0,
        "chemo_et": 0.0,
        "drfs_years": pd.to_numeric(tc_c.get("PFS_MONTHS"), errors="coerce") / 12.0,
        "drfs_event": tc_c.get("PFS_STATUS", pd.Series("", index=tc_ids)).astype(str).str.startswith("1").astype(float),
        "rfs_years": pd.to_numeric(tc_c.get("DFS_MONTHS"), errors="coerce") / 12.0,
        "rfs_event": tc_c.get("DFS_STATUS", pd.Series("", index=tc_ids)).astype(str).str.startswith("1").astype(float),
        "os_years": pd.to_numeric(tc_c.get("OS_MONTHS"), errors="coerce") / 12.0,
        "os_event": tc_c.get("OS_STATUS", pd.Series("", index=tc_ids)).astype(str).str.startswith("1").astype(float),
    }, index=tc_ids)
    tc_meta.loc[tc_meta["drfs_years"].isna(), "drfs_event"] = np.nan
    cohorts["TCGA-BRCA"] = {"meta": tc_meta, "expr": tc_expr, "n_registry_total": int(len(tc_p))}

    # ------------------------------------------------------------------
    # 3. METABRIC (UK/Canada Illumina HT-12)
    # ------------------------------------------------------------------
    mb_p = pd.read_csv(RAW_DIR / "cbioportal/brca_metabric_clinical_patient.tsv", sep="\t", low_memory=False)
    mb_s = pd.read_csv(RAW_DIR / "cbioportal/brca_metabric_clinical_sample.tsv", sep="\t", low_memory=False)
    mb_e = pd.read_csv(RAW_DIR / "cbioportal/brca_metabric_expr_union_genes.tsv", sep="\t")
    mb_e["canon"] = mb_e["entrezGeneId"].map(lambda x: e2s.get(int(x), "")).replace("", np.nan).fillna(mb_e["hugoGeneSymbol"].astype(str).str.upper())
    mb_mat = mb_e.drop_duplicates("canon").set_index("canon").drop(columns=["entrezGeneId", "hugoGeneSymbol"]).T
    mb_clin = mb_s.merge(mb_p, on="patientId", how="left").drop_duplicates("sampleId").set_index("sampleId")
    mb_ids = sorted(set(mb_mat.index) & set(mb_clin.index))
    mb_expr = mb_mat.loc[mb_ids].copy()
    mb_c = mb_clin.loc[mb_ids].copy()
    mb_ht = mb_c.get("HORMONE_THERAPY", pd.Series("", index=mb_ids)).astype(str).str.upper() == "YES"
    mb_ht_no = mb_c.get("HORMONE_THERAPY", pd.Series("", index=mb_ids)).astype(str).str.upper() == "NO"
    mb_ct = mb_c.get("CHEMOTHERAPY", pd.Series("", index=mb_ids)).astype(str).str.upper() == "YES"
    mb_ct_no = mb_c.get("CHEMOTHERAPY", pd.Series("", index=mb_ids)).astype(str).str.upper() == "NO"
    mb_tg = np.where(
        mb_ht & mb_ct_no, "ET_only",
        np.where(mb_ht & mb_ct, "Chemo_ET",
                 np.where(mb_ht_no & mb_ct_no, "Untreated", "Other_Unknown"))
    )
    ln_n = pd.to_numeric(mb_c.get("LYMPH_NODES_EXAMINED_POSITIVE"), errors="coerce")
    mb_meta = pd.DataFrame({
        "patient_id": mb_ids,
        "cohort": "METABRIC",
        "platform": "Illumina HT-12",
        "region": "Europe/NA (UK/CA)",
        "er_pos": np.where(mb_c["ER_STATUS"] == "Positive", 1.0, np.where(mb_c["ER_STATUS"] == "Negative", 0.0, np.nan)),
        "pr_pos": np.where(mb_c["PR_STATUS"] == "Positive", 1.0, np.where(mb_c["PR_STATUS"] == "Negative", 0.0, np.nan)),
        "her2_pos": np.where(mb_c["HER2_STATUS"] == "Positive", 1.0, np.where(mb_c["HER2_STATUS"] == "Negative", 0.0, np.nan)),
        "er_source": "Clinical IHC",
        "age": pd.to_numeric(mb_c.get("AGE_AT_DIAGNOSIS"), errors="coerce"),
        "size_cm": pd.to_numeric(mb_c.get("TUMOR_SIZE"), errors="coerce") / 10.0,
        "node_pos": np.where(ln_n.notna(), (ln_n > 0).astype(float), np.nan),
        "node_count": ln_n,
        "grade": pd.to_numeric(mb_c.get("GRADE"), errors="coerce"),
        "treat_group": mb_tg,
        "et_only": (mb_tg == "ET_only").astype(float),
        "chemo_naive": np.isin(mb_tg, ["ET_only", "Untreated"]).astype(float),
        "chemo_et": (mb_tg == "Chemo_ET").astype(float),
        "drfs_years": pd.to_numeric(mb_c.get("RFS_MONTHS"), errors="coerce") / 12.0,
        "drfs_event": mb_c.get("RFS_STATUS", pd.Series("", index=mb_ids)).astype(str).str.startswith("1").astype(float),
        "rfs_years": pd.to_numeric(mb_c.get("RFS_MONTHS"), errors="coerce") / 12.0,
        "rfs_event": mb_c.get("RFS_STATUS", pd.Series("", index=mb_ids)).astype(str).str.startswith("1").astype(float),
        "os_years": pd.to_numeric(mb_c.get("OS_MONTHS"), errors="coerce") / 12.0,
        "os_event": mb_c.get("OS_STATUS", pd.Series("", index=mb_ids)).astype(str).str.startswith("1").astype(float),
    }, index=mb_ids)
    mb_meta.loc[mb_meta["drfs_years"].isna(), "drfs_event"] = np.nan
    cohorts["METABRIC"] = {"meta": mb_meta, "expr": mb_expr, "n_registry_total": int(len(mb_p))}

    # ------------------------------------------------------------------
    # 4-10. Seven Strictly Non-SCAN-B Affymetrix GEO Cohorts!
    # Load GSE25066 FIRST to lock canonical GPL96 probe map for ALL 7 Affy cohorts (incl. GPL570)!
    # ------------------------------------------------------------------
    m25, e25, gpl96_probe_map = _read_geo_matrix_subset(
        RAW_DIR / "geo_affy/GSE25066_series_matrix.txt.gz",
        p2e96, p2s96, sigs, e2s, target_syms, target_entrez,
        return_selected_probes=True,
    )
    t_s25 = m25.get("clinical_t_stage", pd.Series("", index=m25.index)).astype(str)
    n_s25 = m25.get("clinical_nodal_status", pd.Series("", index=m25.index)).astype(str)
    g25_meta = pd.DataFrame({
        "patient_id": m25.index,
        "cohort": "GSE25066",
        "platform": "Affymetrix",
        "region": "North America (US)",
        "er_pos": np.where(m25.get("er_status_ihc") == "P", 1.0, np.where(m25.get("er_status_ihc") == "N", 0.0, np.nan)),
        "pr_pos": np.where(m25.get("pr_status_ihc") == "P", 1.0, np.where(m25.get("pr_status_ihc") == "N", 0.0, np.nan)),
        "her2_pos": np.where(m25.get("her2_status") == "P", 1.0, np.where(m25.get("her2_status") == "N", 0.0, np.nan)),
        "er_source": "Clinical IHC",
        "age": pd.to_numeric(m25.get("age_years"), errors="coerce"),
        "size_cm": np.where(t_s25 == "T1", 1.5, np.where(t_s25 == "T2", 3.2, np.where(t_s25.isin(["T3", "T4"]), 5.5, np.nan))),
        "node_pos": np.where(n_s25 == "N0", 0.0, np.where(n_s25.isin(["N1", "N2", "N3"]), 1.0, np.nan)),
        "grade": pd.to_numeric(m25.get("grade"), errors="coerce"),
        "treat_group": "Chemo_ET",
        "et_only": 0.0,
        "chemo_naive": 0.0,
        "chemo_et": 1.0,
        "drfs_years": pd.to_numeric(m25.get("drfs_even_time_years"), errors="coerce"),
        "drfs_event": pd.to_numeric(m25.get("drfs_1_event_0_censored"), errors="coerce"),
        "rfs_years": pd.to_numeric(m25.get("drfs_even_time_years"), errors="coerce"),
        "rfs_event": pd.to_numeric(m25.get("drfs_1_event_0_censored"), errors="coerce"),
        "os_years": np.nan,
        "os_event": np.nan,
    }, index=m25.index)

    # 4. GSE6532 (GPL96 n=327 + GPL570 n=87 = 414; linked to GSE6532_LUMINAL_demo.txt.gz)
    m65_96, e65_96 = _read_geo_matrix_subset(RAW_DIR / "geo_affy/GSE6532-GPL96_series_matrix.txt.gz", p2e96, p2s96, sigs, e2s, target_syms, target_entrez, preferred_probe_map=gpl96_probe_map)
    m65_570, e65_570 = _read_geo_matrix_subset(RAW_DIR / "geo_affy/GSE6532-GPL570_series_matrix.txt.gz", p2e570, p2s570, sigs, e2s, target_syms, target_entrez, preferred_probe_map=gpl96_probe_map)
    demo65 = pd.read_csv(RAW_DIR / "geo_affy/GSE6532_LUMINAL_demo.txt.gz", sep="\t")
    demo65_96 = demo65.dropna(subset=["geo_accn_hg-u133a"]).drop_duplicates("geo_accn_hg-u133a").set_index("geo_accn_hg-u133a")
    demo65_570 = demo65.dropna(subset=["geo_accn_hg-u133plus2"]).drop_duplicates("geo_accn_hg-u133plus2").set_index("geo_accn_hg-u133plus2")

    e65 = pd.concat([e65_96, e65_570], axis=0)
    m65_raw = pd.concat([m65_96[["gsm", "title"]], m65_570[["gsm", "title"]]], axis=0)
    d65_map = pd.concat([demo65_96, demo65_570], axis=0)
    d65_map = d65_map[~d65_map.index.duplicated(keep="first")]
    m65_j = m65_raw.join(d65_map, how="left")
    m65_j["code_clean"] = m65_j["title"].astype(str).str.split().str[0].str.replace(r"^(KIT|KIU|OXFT|OXFU|GUYT|GUY2)_", "", regex=True).str.upper()
    g65_her2 = infer_bimodal_binary(e65["ERBB2"])
    tr65 = m65_j["treatment"].astype(str).str.lower()
    g65_tg = np.where(tr65 == "tamoxifen", "ET_only", np.where(tr65 == "untreated", "Untreated", "Other_Unknown"))
    g65_meta = pd.DataFrame({
        "patient_id": m65_j.index,
        "code_clean": m65_j["code_clean"],
        "cohort": "GSE6532",
        "platform": "Affymetrix",
        "region": "Europe (UK/Sweden)",
        "er_pos": pd.to_numeric(m65_j["er"], errors="coerce"),
        "pr_pos": pd.to_numeric(m65_j["pgr"], errors="coerce"),
        "her2_pos": g65_her2,
        "er_source": "Clinical ER + Bimodal ERBB2",
        "age": pd.to_numeric(m65_j["age"], errors="coerce"),
        "size_cm": pd.to_numeric(m65_j["size"], errors="coerce"),
        "node_pos": pd.to_numeric(m65_j["node"], errors="coerce"),
        "grade": pd.to_numeric(m65_j["grade"], errors="coerce"),
        "treat_group": g65_tg,
        "et_only": (g65_tg == "ET_only").astype(float),
        "chemo_naive": np.isin(g65_tg, ["ET_only", "Untreated"]).astype(float),
        "chemo_et": 0.0,
        "drfs_years": pd.to_numeric(m65_j["t.dmfs"], errors="coerce") / 365.25,
        "drfs_event": pd.to_numeric(m65_j["e.dmfs"], errors="coerce"),
        "rfs_years": pd.to_numeric(m65_j["t.rfs"], errors="coerce") / 365.25,
        "rfs_event": pd.to_numeric(m65_j["e.rfs"], errors="coerce"),
        "os_years": np.nan,
        "os_event": np.nan,
    }, index=m65_j.index)
    cohorts["GSE6532"] = {"meta": g65_meta, "expr": e65, "n_registry_total": int(len(g65_meta))}

    # 5. GSE3494 (Uppsala Miller, raw n=251 -> STRICTLY REMOVE 141 GSE6532∩GSE3494 UPPSALA DUPLICATES!)
    m34, e34 = _read_geo_matrix_subset(RAW_DIR / "geo_affy/GSE3494-GPL96_series_matrix.txt.gz", p2e96, p2s96, sigs, e2s, target_syms, target_entrez, preferred_probe_map=gpl96_probe_map)
    upp_clin = pd.read_csv(RAW_DIR / "geo_affy/GSE3494_UPP_clinical.tsv", sep="\t")
    upp_clin["code_clean"] = upp_clin["id"].astype(str).str.strip().str.upper()
    m34["code_clean"] = m34["title"].astype(str).str.split().str[0].str.replace(r"^X", "", regex=True).str.upper()
    m34_j = m34.merge(upp_clin.drop_duplicates("code_clean"), on="code_clean", how="left").set_index(m34.index)

    codes_65 = set(g65_meta["code_clean"].dropna())
    dup_34_mask = m34_j["code_clean"].isin(codes_65)
    n_34_raw = int(len(m34_j))
    n_34_dup = int(dup_34_mask.sum())

    # Preserve the 141 matched Uppsala RMA (GSE6532) vs MAS5-ln (GSE3494) pairs separately!
    code_to_gsm65 = g65_meta.loc[e65_96.index].drop_duplicates("code_clean").set_index("code_clean")["patient_id"].to_dict()
    uppsala_pair_rows = []
    for gsm34_i, code_i in zip(m34_j.index[dup_34_mask], m34_j.loc[dup_34_mask, "code_clean"]):
        if code_i in code_to_gsm65:
            uppsala_pair_rows.append((code_i, code_to_gsm65[code_i], gsm34_i))
    e_rma_p = e65_96.loc[[r[1] for r in uppsala_pair_rows]].copy()
    e_mas_p = e34.loc[[r[2] for r in uppsala_pair_rows]].copy()
    m_pair_p = g65_meta.loc[[r[1] for r in uppsala_pair_rows]].copy()
    codes_p = [r[0] for r in uppsala_pair_rows]
    e_rma_p.index = codes_p
    e_mas_p.index = codes_p
    m_pair_p.index = codes_p
    uppsala_rma_mas5_pairs = {
        "n_pairs": len(uppsala_pair_rows),
        "codes": codes_p,
        "expr_rma_gse6532": e_rma_p,
        "expr_mas5_gse3494": e_mas_p,
        "meta_gse6532": m_pair_p,
    }

    keep_34 = ~dup_34_mask
    e34_u = e34.loc[keep_34].copy()
    m34_u = m34_j.loc[keep_34].copy()
    g34_her2 = infer_bimodal_binary(e34_u["ERBB2"])
    # Verified from breastCancerUPP: treatment == 2 is Endocrine Therapy, 0 is Untreated!
    tr34 = pd.to_numeric(m34_u["treatment"], errors="coerce")
    g34_tg = np.where(tr34 == 2.0, "ET_only", np.where(tr34 == 0.0, "Untreated", "Other_Unknown"))
    g34_meta = pd.DataFrame({
        "patient_id": m34_u.index,
        "code_clean": m34_u["code_clean"],
        "cohort": "GSE3494",
        "platform": "Affymetrix",
        "region": "Europe (Sweden-Uppsala)",
        "er_pos": pd.to_numeric(m34_u["er"], errors="coerce"),
        "pr_pos": pd.to_numeric(m34_u["pgr"], errors="coerce"),
        "her2_pos": g34_her2,
        "er_source": "Clinical ER + Bimodal ERBB2",
        "age": pd.to_numeric(m34_u["age"], errors="coerce"),
        "size_cm": pd.to_numeric(m34_u["size"], errors="coerce"),
        "node_pos": pd.to_numeric(m34_u["node"], errors="coerce"),
        "grade": pd.to_numeric(m34_u["grade"], errors="coerce"),
        "treat_group": g34_tg,
        "et_only": (g34_tg == "ET_only").astype(float),
        "chemo_naive": np.isin(g34_tg, ["ET_only", "Untreated"]).astype(float),
        "chemo_et": 0.0,
        "drfs_years": pd.to_numeric(m34_u["t.rfs"], errors="coerce") / 365.25,
        "drfs_event": pd.to_numeric(m34_u["e.rfs"], errors="coerce"),
        "rfs_years": pd.to_numeric(m34_u["t.rfs"], errors="coerce") / 365.25,
        "rfs_event": pd.to_numeric(m34_u["e.rfs"], errors="coerce"),
        "os_years": np.nan,
        "os_event": np.nan,
    }, index=m34_u.index)
    cohorts["GSE3494"] = {"meta": g34_meta, "expr": e34_u, "n_registry_total": n_34_raw}

    # 6. GSE7390 (TRANSBIG Europe LN- untreated, raw n=198 -> remove overlaps with GSE6532/GSE3494!)
    m73, e73 = _read_geo_matrix_subset(RAW_DIR / "geo_affy/GSE7390_series_matrix.txt.gz", p2e96, p2s96, sigs, e2s, target_syms, target_entrez, preferred_probe_map=gpl96_probe_map)
    m73["code_clean"] = m73["title"].astype(str).str.split().str[0].str.replace(r"^VDX[A-Z]+_", "", regex=True).str.upper()
    codes_seen = codes_65 | set(g34_meta["code_clean"].dropna())
    dup_73_mask = m73["code_clean"].isin(codes_seen)
    n_73_raw = int(len(m73))
    n_73_dup = int(dup_73_mask.sum())
    keep_73 = ~dup_73_mask
    e73_u = e73.loc[keep_73].copy()
    m73_u = m73.loc[keep_73].copy()
    g73_her2 = infer_bimodal_binary(e73_u["ERBB2"])
    g73_meta = pd.DataFrame({
        "patient_id": m73_u.index,
        "code_clean": m73_u["code_clean"],
        "cohort": "GSE7390",
        "platform": "Affymetrix",
        "region": "Europe (TRANSBIG)",
        "er_pos": pd.to_numeric(m73_u.get("er"), errors="coerce"),
        "pr_pos": np.nan,
        "her2_pos": g73_her2,
        "er_source": "Clinical ER + Bimodal ERBB2",
        "age": pd.to_numeric(m73_u.get("age"), errors="coerce"),
        "size_cm": pd.to_numeric(m73_u.get("size"), errors="coerce"),
        "node_pos": pd.to_numeric(m73_u.get("node"), errors="coerce"),
        "grade": pd.to_numeric(m73_u.get("grade"), errors="coerce"),
        "treat_group": "Untreated",  # Systemically untreated LN- natural history (strictly separated from ET_only!)
        "et_only": 0.0,
        "chemo_naive": 1.0,
        "chemo_et": 0.0,
        "drfs_years": pd.to_numeric(m73_u.get("t.dmfs"), errors="coerce") / 365.25,
        "drfs_event": pd.to_numeric(m73_u.get("e.dmfs"), errors="coerce"),
        "rfs_years": pd.to_numeric(m73_u.get("t.rfs"), errors="coerce") / 365.25,
        "rfs_event": pd.to_numeric(m73_u.get("e.rfs"), errors="coerce"),
        "os_years": pd.to_numeric(m73_u.get("t.os"), errors="coerce") / 365.25,
        "os_event": pd.to_numeric(m73_u.get("e.os"), errors="coerce"),
    }, index=m73_u.index)
    cohorts["GSE7390"] = {"meta": g73_meta, "expr": e73_u, "n_registry_total": n_73_raw}

    # 7. Store GSE25066 (already loaded above to lock GPL96 probe map!)
    cohorts["GSE25066"] = {"meta": g25_meta, "expr": e25, "n_registry_total": int(len(g25_meta))}

    # 8. GSE20685 (East Asian Taiwan Kao, GPL570 n=327, harmonized to GPL96 probes + per-sample parsed!)
    m206, e206 = _read_geo_matrix_subset(RAW_DIR / "geo_affy/GSE20685_series_matrix.txt.gz", p2e570, p2s570, sigs, e2s, target_syms, target_entrez, preferred_probe_map=gpl96_probe_map)
    er206 = infer_bimodal_binary(e206["ESR1"])
    her2_206 = infer_bimodal_binary(e206["ERBB2"])
    t206 = pd.to_numeric(m206.get("t_stage"), errors="coerce")
    n206 = pd.to_numeric(m206.get("n_stage"), errors="coerce")
    adj_str = m206.get("adjuvant_chemotherapy", pd.Series("", index=m206.index)).astype(str).str.strip().str.lower()
    g206_tg = np.where(adj_str == "yes", "Chemo_ET", np.where(adj_str == "no", "No_Chemo", "Other_Unknown"))
    ev_met206 = pd.to_numeric(m206.get("event_metastasis"), errors="coerce")
    ttm206 = pd.to_numeric(m206.get("time_to_metastasis (years)"), errors="coerce")
    fud206 = pd.to_numeric(m206.get("follow_up_duration (years)"), errors="coerce")
    # Strictly use time_to_metastasis (years) for metastatic events and follow_up_duration for censored!
    drfs_y206 = np.where((ev_met206 == 1) & ttm206.notna(), ttm206, fud206)
    g206_meta = pd.DataFrame({
        "patient_id": m206.index,
        "cohort": "GSE20685",
        "platform": "Affymetrix",
        "region": "East Asia (Taiwan)",
        "er_pos": er206,
        "pr_pos": np.nan,
        "her2_pos": her2_206,
        "er_source": "Bimodal ESR1/ERBB2 GMM",
        "age": pd.to_numeric(m206.get("age at diagnosis"), errors="coerce"),
        "size_cm": np.where(t206 == 1, 1.5, np.where(t206 == 2, 3.2, np.where(t206 >= 3, 5.5, np.nan))),
        "node_pos": np.where(n206.notna(), (n206 > 0).astype(float), np.nan),
        "grade": np.nan,
        "treat_group": g206_tg,
        "et_only": 0.0,
        "chemo_naive": (adj_str == "no").astype(float),
        "chemo_et": (adj_str == "yes").astype(float),
        "drfs_years": drfs_y206,
        "drfs_event": ev_met206,
        "rfs_years": drfs_y206,
        "rfs_event": ev_met206,
        "os_years": fud206,
        "os_event": pd.to_numeric(m206.get("event_death"), errors="coerce"),
    }, index=m206.index)
    cohorts["GSE20685"] = {"meta": g206_meta, "expr": e206, "n_registry_total": int(len(g206_meta))}

    # 9. GSE17705 (US MDACC Symmans pure Tamoxifen ER+, raw n=298 -> STRICTLY REMOVE 103 JBI/Oxford duplicates in GSE6532 OXFT!)
    m177, e177 = _read_geo_matrix_subset(RAW_DIR / "geo_affy/GSE17705_series_matrix.txt.gz", p2e96, p2s96, sigs, e2s, target_syms, target_entrez, preferred_probe_map=gpl96_probe_map)
    dup_177_mask = m177.get("profiling lab", pd.Series("", index=m177.index)).astype(str).str.strip().str.upper() == "JBI"
    n_177_raw = int(len(m177))
    n_177_dup = int(dup_177_mask.sum())

    # Preserve matched Oxford/JBI RMA (GSE6532 OXFT) vs MAS5 (GSE17705 JBI) physical pairs as 2nd technical summarization check!
    ox_pairs_rows = []
    m177_jbi = m177.loc[dup_177_mask]
    for gsm177_i, pid_i in zip(m177_jbi.index, m177_jbi.get("patient id", pd.Series("", index=m177_jbi.index)).astype(str).str.strip().str.upper()):
        if pid_i in code_to_gsm65:
            ox_pairs_rows.append((pid_i, code_to_gsm65[pid_i], gsm177_i))
    ox_e_rma = e65_96.loc[[r[1] for r in ox_pairs_rows]].copy()
    ox_e_mas = e177.loc[[r[2] for r in ox_pairs_rows]].copy()
    ox_meta = g65_meta.loc[[r[1] for r in ox_pairs_rows]].copy()
    ox_codes = [r[0] for r in ox_pairs_rows]
    ox_e_rma.index = ox_codes
    ox_e_mas.index = ox_codes
    ox_meta.index = ox_codes
    uppsala_rma_mas5_pairs["oxford_pairs"] = {
        "n_pairs": len(ox_pairs_rows),
        "codes": ox_codes,
        "expr_rma_gse6532": ox_e_rma,
        "expr_mas5_gse17705": ox_e_mas,
        "meta_gse6532": ox_meta,
    }

    keep_177 = ~dup_177_mask
    m177_u = m177.loc[keep_177].copy()
    e177_u = e177.loc[keep_177].copy()
    her2_177 = infer_bimodal_binary(e177_u["ERBB2"])
    node_col_177 = [c for c in m177_u.columns if "nodal status" in c][0]
    dr_col_177 = [c for c in m177_u.columns if "distant relapse" in c][0]
    tm_col_177 = [c for c in m177_u.columns if "event time" in c][0]
    g177_meta = pd.DataFrame({
        "patient_id": m177_u.index,
        "cohort": "GSE17705",
        "platform": "Affymetrix",
        "region": "North America (US)",
        "er_pos": 1.0,
        "pr_pos": np.nan,
        "her2_pos": her2_177,
        "er_source": "Clinical ER+ + Bimodal ERBB2",
        "age": np.nan,
        "size_cm": np.nan,
        "node_pos": pd.to_numeric(m177_u[node_col_177], errors="coerce"),
        "grade": np.nan,
        "treat_group": "ET_only",
        "et_only": 1.0,
        "chemo_naive": 1.0,
        "chemo_et": 0.0,
        "drfs_years": pd.to_numeric(m177_u[tm_col_177], errors="coerce"),
        "drfs_event": pd.to_numeric(m177_u[dr_col_177], errors="coerce"),
        "rfs_years": pd.to_numeric(m177_u[tm_col_177], errors="coerce"),
        "rfs_event": pd.to_numeric(m177_u[dr_col_177], errors="coerce"),
        "os_years": np.nan,
        "os_event": np.nan,
    }, index=m177_u.index)
    cohorts["GSE17705"] = {"meta": g177_meta, "expr": e177_u, "n_registry_total": n_177_raw}

    # 10. GSE2034 (European Rotterdam Wang LN- untreated, GPL96 n=286)
    m203, e203 = _read_geo_matrix_subset(RAW_DIR / "geo_affy/GSE2034_series_matrix.txt.gz", p2e96, p2s96, sigs, e2s, target_syms, target_entrez, preferred_probe_map=gpl96_probe_map)
    vdx = pd.read_csv(RAW_DIR / "geo_affy/GSE2034_VDX_clinical.tsv", sep="\t")
    vdx["gsm"] = vdx["filename"].astype(str).str.replace(".CEL.gz", "", regex=False).str.strip()
    vdx_m = vdx[vdx["gsm"].isin(m203.index)].drop_duplicates("gsm").set_index("gsm")
    m203_j = m203.join(vdx_m, how="left")
    her2_203 = infer_bimodal_binary(e203["ERBB2"])
    g203_meta = pd.DataFrame({
        "patient_id": m203_j.index,
        "cohort": "GSE2034",
        "platform": "Affymetrix",
        "region": "Europe (Netherlands)",
        "er_pos": pd.to_numeric(m203_j["er"], errors="coerce"),
        "pr_pos": np.nan,
        "her2_pos": her2_203,
        "er_source": "Clinical ER + Bimodal ERBB2",
        "age": pd.to_numeric(m203_j["age"], errors="coerce"),
        "size_cm": pd.to_numeric(m203_j["size"], errors="coerce"),
        "node_pos": 0.0,
        "grade": pd.to_numeric(m203_j["grade"], errors="coerce"),
        "treat_group": "Untreated",  # Systemically untreated LN- natural history
        "et_only": 0.0,
        "chemo_naive": 1.0,
        "chemo_et": 0.0,
        "drfs_years": pd.to_numeric(m203_j["t.dmfs"], errors="coerce") / 365.25,
        "drfs_event": pd.to_numeric(m203_j["e.dmfs"], errors="coerce"),
        "rfs_years": pd.to_numeric(m203_j["t.dmfs"], errors="coerce") / 365.25,
        "rfs_event": pd.to_numeric(m203_j["e.dmfs"], errors="coerce"),
        "os_years": np.nan,
        "os_event": np.nan,
    }, index=m203_j.index)
    cohorts["GSE2034"] = {"meta": g203_meta, "expr": e203, "n_registry_total": int(len(g203_meta))}

    dedup_audit.update({
        "gse3494_raw_n": n_34_raw,
        "gse3494_uppsala_dups_removed": n_34_dup,
        "gse3494_unique_retained_n": int(len(g34_meta)),
        "gse7390_raw_n": n_73_raw,
        "gse7390_overlap_dups_removed": n_73_dup,
        "gse7390_unique_retained_n": int(len(g73_meta)),
        "gse17705_raw_n": n_177_raw,
        "gse17705_jbi_dups_removed": n_177_dup,
        "gse17705_unique_retained_n": int(len(g177_meta)),
        "uppsala_rma_vs_mas5_matched_pairs_n": uppsala_rma_mas5_pairs["n_pairs"],
        "oxford_rma_vs_mas5_matched_pairs_n": uppsala_rma_mas5_pairs["oxford_pairs"]["n_pairs"],
        "total_cross_geo_dups_removed": n_34_dup + n_73_dup + n_177_dup,
    })

    return cohorts, sigs, e2s, dedup_audit, uppsala_rma_mas5_pairs


# =============================================================================
# REFERENCE-ANCHORED SINGLE-SAMPLE CALIBRATION (RA-SSC) & 4-ASSAY ENGINE
# =============================================================================

def _align_by_hk_linear(expr: pd.DataFrame, hk: list, hk_ref: pd.Series) -> pd.DataFrame:
    """Single-sample housekeeping linear-regression anchor:
    For each tumor i independently, fits x_raw(i, h) = alpha_i + beta_i * hk_ref(h) across HK genes,
    and outputs x_cal(i, g) = (x_raw(i, g) - alpha_i) / beta_i.
    Simultaneously removes per-sample library-size/background offset (alpha_i) AND dynamic-range/log-base
    compression (beta_i, e.g., ln(2) in GSE3494 or RSEM vs TPM compression in TCGA) with ZERO cohort dependence!"""
    hk_u = [g for g in hk if g in expr.columns and g in hk_ref.index]
    xr = hk_ref[hk_u].values.astype(float)
    xr_c = xr - np.mean(xr)
    denom = float(np.dot(xr_c, xr_c)) + 1e-9
    Y = expr[hk_u].values.astype(float)
    ym = np.nanmean(Y, axis=1)
    yc = np.where(np.isfinite(Y), Y - ym[:, None], 0.0)
    beta = np.clip((yc @ xr_c) / denom, 0.25, 4.0)
    alpha = ym - beta * np.mean(xr)
    return expr.sub(alpha, axis=0).div(beta, axis=0)


def fit_rassc_reference(expr: pd.DataFrame, er_series: pd.Series, hk_genes: list = HK_GENES) -> dict:
    """Fits frozen 50/50 ER-balanced Platform Reference strictly on a calibration cohort/fold."""
    hk = [g for g in hk_genes if g in expr.columns]
    er_a = er_series.reindex(expr.index)
    p_idx = er_a[er_a == 1].index
    n_idx = er_a[er_a == 0].index
    if len(p_idx) >= 5 and len(n_idx) >= 5:
        hk_ref = 0.5 * expr.loc[p_idx, hk].median() + 0.5 * expr.loc[n_idx, hk].median()
        x_cal = _align_by_hk_linear(expr, hk, hk_ref)
        bal_med = 0.5 * x_cal.loc[p_idx].median() + 0.5 * x_cal.loc[n_idx].median()
        bal_sd = np.sqrt(0.5 * x_cal.loc[p_idx].var(ddof=1) + 0.5 * x_cal.loc[n_idx].var(ddof=1)).clip(lower=0.15)
    else:
        hk_ref = expr[hk].median()
        x_cal = _align_by_hk_linear(expr, hk, hk_ref)
        bal_med = x_cal.median()
        bal_sd = x_cal.std(ddof=1).clip(lower=0.15)
    return {"hk": hk, "hk_ref": hk_ref, "bal_med": bal_med, "bal_sd": bal_sd}


def apply_rassc(expr: pd.DataFrame, ref: dict) -> pd.DataFrame:
    """Pure single-sample transformation: patient i depends ONLY on its own expression and frozen ref."""
    x_cal = _align_by_hk_linear(expr, ref["hk"], ref["hk_ref"])
    common = [g for g in expr.columns if g in ref["bal_med"].index]
    return x_cal[common].sub(ref["bal_med"][common], axis=1).div(ref["bal_sd"][common], axis=1)


def apply_rassc_oof(expr: pd.DataFrame, er_series: pd.Series, hk_genes: list = HK_GENES, n_splits: int = 5, seed: int = 20261213):
    """Strict 5-fold out-of-fold RA-SSC transformation for platform reference cohorts so ZERO tumors
    are ever calibrated using their own expression statistics!"""
    strat = er_series.reindex(expr.index).fillna(-1).astype(int).values
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    z_parts = []
    for tr_i, te_i in skf.split(np.zeros(len(expr)), strat):
        e_tr = expr.iloc[tr_i]
        er_tr = er_series.reindex(e_tr.index)
        ref_k = fit_rassc_reference(e_tr, er_tr, hk_genes)
        z_parts.append(apply_rassc(expr.iloc[te_i], ref_k))
    z_oof = pd.concat(z_parts, axis=0).reindex(expr.index)
    full_ref = fit_rassc_reference(expr, er_series, hk_genes)
    return z_oof, full_ref


def compute_4_assays_from_Z(Z: pd.DataFrame, meta: pd.DataFrame, sigs: dict, e2s: dict,
                            ror_q: tuple = None, ep_ref: tuple = None, mp_cutoff: float = -0.30):
    """Scores all 4 guideline multi-gene assays + clinical-pathologic integrations (ROR-PT, EPclin)
    and 5 biological axes from commutable standardized matrix Z (frozen reference scale)."""
    idx = Z.index
    n = len(idx)

    # 1. 21-Gene Recurrence Score (Paik et al., NEJM 2004; calibrated linear +/-3SD clinical scale)
    o_genes = list(sigs["o16"]["symbol"].str.upper())
    Xo = pd.DataFrame({g: (7.5 + 2.5 * Z[g]).clip(0.0, 15.0) if g in Z.columns else pd.Series(7.5, index=idx) for g in o_genes}, index=idx)
    grb7 = (0.9 * Xo["GRB7"] + 0.1 * Xo["ERBB2"]).clip(lower=8.0)
    er = (0.8 * Xo["ESR1"] + 1.2 * Xo["PGR"] + Xo["BCL2"] + Xo["SCUBE2"]) / 4.0
    prolif = ((Xo["BIRC5"] + Xo["MKI67"] + Xo["MYBL2"] + Xo["CCNB1"] + Xo["AURKA"]) / 5.0).clip(lower=6.5)
    inv = (Xo["CTSL2"] + Xo["MMP11"]) / 2.0
    rsu = 0.47 * grb7 - 0.34 * er + 1.04 * prolif + 0.10 * inv + 0.05 * Xo["CD68"] - 0.08 * Xo["GSTM1"] - 0.07 * Xo["BAG1"]
    rs_score = (20.0 * (rsu - 6.7)).clip(0.0, 100.0)
    rs_cat_tailorx = np.where(rs_score >= 26.0, "High", np.where(rs_score >= 16.0, "Intermediate", "Low"))
    rs_bin_tailorx = (rs_score >= 26.0).astype(int)
    rs_cat_trad = np.where(rs_score >= 31.0, "High", np.where(rs_score >= 18.0, "Intermediate", "Low"))
    rs_bin_trad = (rs_score >= 31.0).astype(int)

    # 2. 70-Gene MammaPrint (van 't Veer 2002; genefu::gene70 official -0.30 cutoff)
    g70 = sigs["g70"]
    g70_cols, g70_prof = [], []
    for _, r in g70.iterrows():
        sym = e2s.get(int(r["EntrezGene.ID"]), str(r["HUGO.gene.symbol"]).upper())
        if sym in Z.columns:
            g70_cols.append(sym)
            g70_prof.append(float(r["average.good.prognosis.profile"]))
    g70_prof = np.asarray(g70_prof, dtype=float)
    Z70 = Z[g70_cols].values.astype(float)
    # Vectorized Spearman rank correlation (1000x faster, identical to scipy.stats.spearmanr!)
    if np.all(np.isfinite(Z70)) and np.all(np.isfinite(g70_prof)):
        R_x = stats.rankdata(Z70, axis=1)
        r_y = stats.rankdata(g70_prof)
        R_xc = R_x - R_x.mean(axis=1, keepdims=True)
        r_yc = r_y - r_y.mean()
        denom = np.linalg.norm(R_xc, axis=1) * (np.linalg.norm(r_yc) + 1e-12)
        mp_score = -(R_xc @ r_yc) / np.maximum(denom, 1e-12)
    else:
        mp_score = np.full(n, np.nan)
        for i in range(n):
            row = Z70[i]
            ok = np.isfinite(row) & np.isfinite(g70_prof)
            if ok.sum() >= 10:
                mp_score[i] = -float(stats.spearmanr(row[ok], g70_prof[ok])[0])
    mp_bin = (mp_score >= mp_cutoff).astype(int)
    mp_cat = np.where(mp_bin == 1, "High", "Low")

    # 3. 50-Gene PAM50 ROR-S & ROR-PT (Parker et al., JCO 2009; genefu::rorS <29 / 29-52 / >=53)
    p50_cent = sigs["p50_cent"].copy()
    p50_cent.index = p50_cent.index.astype(str).str.upper()
    p50_g = [g for g in p50_cent.index if g in Z.columns]
    C50 = p50_cent.loc[p50_g, ["Basal", "Her2", "LumA", "LumB", "Normal"]].values
    X50 = Z[p50_g].values.astype(float)
    if np.all(np.isfinite(X50)):
        Xc = X50 - X50.mean(axis=1, keepdims=True)
        Xn = np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9
        Cc = C50 - C50.mean(axis=0, keepdims=True)
        Cn = np.linalg.norm(Cc, axis=0, keepdims=True) + 1e-9
        cors = (Xc / Xn) @ (Cc / Cn)
    else:
        cors = np.zeros((n, 5), dtype=float)
        for i in range(n):
            row = X50[i]
            ok = np.isfinite(row)
            if ok.sum() >= 15:
                rc = row[ok] - np.mean(row[ok])
                rn = np.linalg.norm(rc) + 1e-9
                for k in range(5):
                    ck = C50[ok, k] - np.mean(C50[ok, k])
                    cors[i, k] = float(np.dot(rc, ck) / (rn * (np.linalg.norm(ck) + 1e-9)))
    sub_names = ["Basal", "Her2", "LumA", "LumB", "Normal"]
    pam50_sub = np.array([sub_names[int(np.argmax(cors[i]))] for i in range(n)])
    ror_raw = 0.05 * cors[:, 0] + 0.12 * cors[:, 1] - 0.34 * cors[:, 2] + 0.23 * cors[:, 3]
    if ror_q is None:
        ror_q = (float(np.nanpercentile(ror_raw, 2.5)), float(np.nanpercentile(ror_raw, 97.5)))
    ror_score = np.clip((ror_raw - ror_q[0]) / max(ror_q[1] - ror_q[0], 1e-6) * 100.0, 0.0, 100.0)
    ror_cat = np.where(ror_score >= 53.0, "High", np.where(ror_score >= 29.0, "Intermediate", "Low"))
    ror_bin = (ror_score >= 53.0).astype(int)

    sz = pd.to_numeric(meta.get("size_cm"), errors="coerce").reindex(idx)
    t_gt2 = (sz > 2.0).astype(float).where(sz.notna(), np.nan)
    ror_pt_raw = ror_raw + 0.12 * t_gt2.fillna(0.0).values
    ror_pt = np.where(t_gt2.notna(), np.clip((ror_pt_raw - ror_q[0]) / max(ror_q[1] - ror_q[0], 1e-6) * 100.0, 0.0, 100.0), np.nan)
    ror_pt_bin = np.where(np.isfinite(ror_pt), (ror_pt >= 53.0).astype(float), np.nan)

    # 4. 12-Gene EndoPredict EP & EPclin (Filipits et al., CCR 2011; commutable Filipits w/a weights)
    ep8 = sigs["ep8"]
    ep_syms = list(ep8["symbol"].str.upper())
    eff_w = ep8["weight"].values / ep8["a"].values
    ep_lin = Z[ep_syms].values @ eff_w
    if ep_ref is None:
        ep_ref = (float(np.nanmean(ep_lin)), float(np.nanstd(ep_lin, ddof=1)))
    ep_score = np.clip(6.0 + 2.5 * ((ep_lin - ep_ref[0]) / max(ep_ref[1], 1e-4)), 0.0, 15.0)
    ep_bin = (ep_score >= 5.0).astype(int)
    ep_cat = np.where(ep_bin == 1, "High", "Low")

    nd = pd.to_numeric(meta.get("node_pos"), errors="coerce").reindex(idx)
    t_code = np.where(sz <= 1.0, 1.0, np.where(sz <= 2.0, 2.0, np.where(sz <= 5.0, 3.0, np.where(sz > 5.0, 4.0, np.nan))))
    n_code = np.where(nd == 0.0, 1.0, np.where(nd == 1.0, 2.0, np.nan))
    epclin_score = np.where(np.isfinite(t_code) & np.isfinite(n_code), 0.35 * t_code + 0.64 * n_code + 0.28 * ep_score, np.nan)
    epclin_bin = np.where(np.isfinite(epclin_score), (epclin_score >= 3.3).astype(float), np.nan)

    # 5 biological axes (strictly from commutable Z)
    out = pd.DataFrame({
        "rs_score": rs_score, "rs_cat_tailorx": rs_cat_tailorx, "rs_bin_tailorx": rs_bin_tailorx,
        "rs_cat_trad": rs_cat_trad, "rs_bin_trad": rs_bin_trad,
        "mp_score": mp_score, "mp_bin": mp_bin, "mp_cat": mp_cat,
        "ror_score": ror_score, "ror_raw": ror_raw, "ror_cat": ror_cat, "ror_bin": ror_bin,
        "ror_pt_score": ror_pt, "ror_pt_bin": ror_pt_bin, "pam50_sub": pam50_sub,
        "ep_score": ep_score, "ep_bin": ep_bin, "ep_cat": ep_cat,
        "epclin_score": epclin_score, "epclin_bin": epclin_bin,
        "mod_prolif": Z[[g for g in ["MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2", "UBE2C"] if g in Z.columns]].mean(axis=1),
        "mod_er": Z[[g for g in ["ESR1", "PGR", "BCL2", "SCUBE2", "FOXA1", "GATA3"] if g in Z.columns]].mean(axis=1),
        "mod_her2_inv": Z[[g for g in ["ERBB2", "GRB7", "MMP11", "CTSL2"] if g in Z.columns]].mean(axis=1),
        "mod_immune": Z[[g for g in ["PTPRC", "CD3D", "STAT1", "CXCL9"] if g in Z.columns]].mean(axis=1),
        "mod_stroma": Z[[g for g in ["COL1A1", "FAP", "FN1"] if g in Z.columns]].mean(axis=1),
    }, index=idx)
    return out, ror_q, ep_ref


def compute_4_assays_naive_genefu(expr_raw: pd.DataFrame, meta: pd.DataFrame, sigs: dict, e2s: dict):
    """Exact verbatim bhklab/genefu cohort-dependent formulas (Naive Cohort-Centering comparator!)."""
    idx = expr_raw.index
    n = len(idx)

    # 1. genefu::oncotypedx(do.scaling=TRUE) -> cohort min-max [0, 15]
    o_genes = list(sigs["o16"]["symbol"].str.upper())
    Xo = {}
    for g in o_genes:
        if g in expr_raw.columns:
            col = expr_raw[g].astype(float)
            mn, mx = np.nanmin(col.values), np.nanmax(col.values)
            Xo[g] = ((col - mn) / max(mx - mn, 1e-6)) * 15.0
        else:
            Xo[g] = pd.Series(7.5, index=idx)
    Xo = pd.DataFrame(Xo, index=idx)
    grb7 = (0.9 * Xo["GRB7"] + 0.1 * Xo["ERBB2"]).clip(lower=8.0)
    er = (0.8 * Xo["ESR1"] + 1.2 * Xo["PGR"] + Xo["BCL2"] + Xo["SCUBE2"]) / 4.0
    prolif = ((Xo["BIRC5"] + Xo["MKI67"] + Xo["MYBL2"] + Xo["CCNB1"] + Xo["AURKA"]) / 5.0).clip(lower=6.5)
    inv = (Xo["CTSL2"] + Xo["MMP11"]) / 2.0
    rsu = 0.47 * grb7 - 0.34 * er + 1.04 * prolif + 0.10 * inv + 0.05 * Xo["CD68"] - 0.08 * Xo["GSTM1"] - 0.07 * Xo["BAG1"]
    rs_score = (20.0 * (rsu - 6.7)).clip(0.0, 100.0)

    # 2. genefu::gene70(std="scale") -> cohort z-score & official -0.30 cutoff
    Z_coh = (expr_raw - expr_raw.mean()) / expr_raw.std(ddof=1).clip(lower=1e-4)
    g70 = sigs["g70"]
    g70_cols, g70_prof = [], []
    for _, r in g70.iterrows():
        sym = e2s.get(int(r["EntrezGene.ID"]), str(r["HUGO.gene.symbol"]).upper())
        if sym in Z_coh.columns:
            g70_cols.append(sym)
            g70_prof.append(float(r["average.good.prognosis.profile"]))
    g70_prof = np.asarray(g70_prof, dtype=float)
    Z70 = Z_coh[g70_cols].values.astype(float)
    if np.all(np.isfinite(Z70)) and np.all(np.isfinite(g70_prof)):
        R_x = stats.rankdata(Z70, axis=1)
        r_y = stats.rankdata(g70_prof)
        R_xc = R_x - R_x.mean(axis=1, keepdims=True)
        r_yc = r_y - r_y.mean()
        denom = np.linalg.norm(R_xc, axis=1) * (np.linalg.norm(r_yc) + 1e-12)
        mp_score = -(R_xc @ r_yc) / np.maximum(denom, 1e-12)
    else:
        mp_score = np.array([-float(stats.spearmanr(Z70[i], g70_prof, nan_policy="omit")[0]) for i in range(n)])

    # 3. genefu::rorS -> cohort median-centered PAM50 + cohort 2.5%-97.5% quantiles
    p50_cent = sigs["p50_cent"].copy()
    p50_cent.index = p50_cent.index.astype(str).str.upper()
    p50_g = [g for g in p50_cent.index if g in expr_raw.columns]
    C50 = p50_cent.loc[p50_g, ["Basal", "Her2", "LumA", "LumB", "Normal"]].values
    X50 = (expr_raw[p50_g] - expr_raw[p50_g].median()).values.astype(float)
    if np.all(np.isfinite(X50)):
        Xc = X50 - X50.mean(axis=1, keepdims=True)
        Xn = np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9
        Cc = C50 - C50.mean(axis=0, keepdims=True)
        Cn = np.linalg.norm(Cc, axis=0, keepdims=True) + 1e-9
        cors = (Xc / Xn) @ (Cc / Cn)
    else:
        cors = np.zeros((n, 5), dtype=float)
        for i in range(n):
            row = X50[i]
            ok = np.isfinite(row)
            rc = row[ok] - np.mean(row[ok])
            rn = np.linalg.norm(rc) + 1e-9
            for k in range(5):
                ck = C50[ok, k] - np.mean(C50[ok, k])
                cors[i, k] = float(np.dot(rc, ck) / (rn * (np.linalg.norm(ck) + 1e-9)))
    sub_names = ["Basal", "Her2", "LumA", "LumB", "Normal"]
    pam50_sub = np.array([sub_names[int(np.argmax(cors[i]))] for i in range(n)])
    ror_raw = 0.05 * cors[:, 0] + 0.12 * cors[:, 1] - 0.34 * cors[:, 2] + 0.23 * cors[:, 3]
    q025, q975 = float(np.nanpercentile(ror_raw, 2.5)), float(np.nanpercentile(ror_raw, 97.5))
    ror_score = np.clip((ror_raw - q025) / max(q975 - q025, 1e-6) * 100.0, 0.0, 100.0)

    # 4. genefu::endoPredict(do.mapping=TRUE) -> cohort 2.5%-97.5% stretch to [6, 14]
    ep8 = sigs["ep8"]
    ep_syms = list(ep8["symbol"].str.upper())
    X_ep = {}
    for g in ep_syms:
        col = expr_raw[g].astype(float)
        qg1, qg2 = np.nanpercentile(col.values, 2.5), np.nanpercentile(col.values, 97.5)
        X_ep[g] = (((col - qg1) / max(qg2 - qg1, 1e-6)) * 8.0 + 6.0).clip(1.0, 15.0)
    X_ep = pd.DataFrame(X_ep, index=idx)
    X_ep_c = X_ep.sub(X_ep.mean(axis=1), axis=0) + np.log2(500.0)
    X_ep_t = (X_ep_c[ep_syms].values - ep8["b"].values[None, :]) / ep8["a"].values[None, :]
    ep_raw = (X_ep_t @ ep8["weight"].values) - 2.63
    ep_score = np.clip(1.5 * ep_raw + 18.95, 0.0, 15.0)

    return pd.DataFrame({
        "rs_score": rs_score,
        "rs_cat_tailorx": np.where(rs_score >= 26.0, "High", np.where(rs_score >= 16.0, "Intermediate", "Low")),
        "rs_bin_tailorx": (rs_score >= 26.0).astype(int),
        "rs_cat_trad": np.where(rs_score >= 31.0, "High", np.where(rs_score >= 18.0, "Intermediate", "Low")),
        "rs_bin_trad": (rs_score >= 31.0).astype(int),
        "mp_score": mp_score,
        "mp_bin": (mp_score >= -0.30).astype(int),
        "mp_cat": np.where(mp_score >= -0.30, "High", "Low"),
        "ror_score": ror_score,
        "ror_cat": np.where(ror_score >= 53.0, "High", np.where(ror_score >= 29.0, "Intermediate", "Low")),
        "ror_bin": (ror_score >= 53.0).astype(int),
        "pam50_sub": pam50_sub,
        "ep_score": ep_score,
        "ep_bin": (ep_score >= 5.0).astype(int),
        "ep_cat": np.where(ep_score >= 5.0, "High", "Low"),
    }, index=idx)
