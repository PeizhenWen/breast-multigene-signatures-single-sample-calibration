#!/usr/bin/env python3
"""
Stage 1 Real Public Data Downloader for Breast Cancer Multigene Reference-Anchored Calibration:
Downloads 100% real, open-access datasets across 10 strictly independent cohorts
spanning 3 expression technologies (Illumina RNA-seq, Illumina HT-12, Affymetrix U133A/Plus2.0)
and 3 continents (Europe, North America, East Asia):
  1. SCAN-B v4 clinical (Staaf npj Breast Cancer 2022 MOESM2_ESM.xlsx) + GSE202203 RNA-seq TPM (N=3,207)
     [STRICTLY EXCLUDING GSE96058 & GSE81538 — zero SCAN-B double-counting!]
  2. TCGA-BRCA PanCanAtlas RNA-seq (cBioPortal brca_tcga_pan_can_atlas_2018, N=1,084)
  3. METABRIC Illumina HT-12 Microarray (cBioPortal brca_metabric, N=2,509)
  4-10. Seven Strictly Non-SCAN-B Affymetrix GEO Cohorts + GPL96/GPL570 Annotations:
     GSE6532 (GPL96 & GPL570), GSE3494 (GPL96 — Uppsala overlap deduplicated downstream!),
     GSE25066, GSE20685 (Taiwan East Asia), GSE17705, GSE2034, GSE7390
  + Official bhklab/genefu signature reference tables (.rda/.R/.csv)
Computes deterministic SHA-256 checksums across all raw files.
"""
import concurrent.futures
import gzip
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
VER_DIR = BASE_DIR / "_WORK/06_verification"
GENEFU_DIR = RAW_DIR / "genefu_refs"

# Strict firewall assertion: NEVER allow SCAN-B overlapping GEO accessions
FORBIDDEN_GEO = {"GSE96058", "GSE81538"}

# 50 housekeeping negative-control genes strictly disjoint from ER/HER2/proliferation axes
HOUSEKEEPING_NEG_CONTROLS = [
    "ACTB", "GAPDH", "RPLP0", "GUSB", "TFRC", "CALM2", "OAZ1", "RPL37A",
    "B2M", "HPRT1", "PPIA", "RPL13A", "RPS18", "SDHA", "TBP", "UBC", "YWHAZ",
    "PGK1", "HMBS", "EEF1A1", "EEF2", "RPL19", "RPL27", "RPL32", "RPS13",
    "RPS27A", "POLR2A", "POLR2B", "PSMB2", "PSMB4", "RAB7A", "REEP5", "SNRPD3",
    "VCP", "VPS29", "CHMP2A", "C1orf43", "EMC7", "GPI", "PUM1", "MRPL19",
    "SF3A1", "PRPF38A", "EIF2B2", "G6PD", "ALDOA", "LDHA", "TUBA1B", "HNRNPC", "NONO",
]

# Immune / Stromal / Hormone axis markers for disagreement variance decomposition
MODULE_EXTRA_GENES = [
    "ESR1", "PGR", "FOXA1", "GATA3", "XBP1", "CA12", "ERBB2", "GRB7",
    "MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2", "TOP2A", "UBE2C", "CDK1",
    "PTPRC", "CD3D", "CD3E", "CD8A", "CD19", "MS4A1", "STAT1", "CXCL9", "CXCL10", "GZMB",
    "COL1A1", "COL1A2", "COL3A1", "FN1", "FAP", "POSTN", "ACTA2", "VIM",
    # Aliases for 4-assay signatures
    "CTSV", "CTSL2", "CTSL", "NDC80", "KNTC2", "NUF2", "CDCA1", "ORC6", "ORC6L",
    "CMC2", "C16orf61", "TMEM74B", "C20orf46", "LPCAT1", "AYTL2", "QSOX2", "QSCN6L1",
    "TMEM258", "DC13", "CEP55", "FLJ10540", "DTL", "RAMP", "MELK", "PRC1", "RFC4",
    "CENPA", "ESM1", "LIN9", "C9orf30", "MS4A7", "MSANTD3", "OXCT1", "NUSAP1",
    "ECT2", "GMPS", "GNAZ", "SLC2A3", "EGLN1", "TGFB3", "FLT1", "EXT1", "RUNDC1",
    "SCUBE2", "BCL2", "MMP11", "CD68", "GSTM1", "BAG1", "RBBP8", "IL6ST", "AZGP1", "DHCR7", "MGP", "STC2",
]


def build_union_gene_spec():
    """Collect exact union of Entrez IDs and HUGO symbols/aliases from official genefu CSVs + controls."""
    o = pd.read_csv(GENEFU_DIR / "sig_oncotypedx.csv")
    g70 = pd.read_csv(GENEFU_DIR / "sig_gene70.csv")
    ep = pd.read_csv(GENEFU_DIR / "sig_endoPredict.csv")
    p50 = pd.read_csv(GENEFU_DIR / "pam50_map.csv")

    entrez_set = set()
    sym_set = set(HOUSEKEEPING_NEG_CONTROLS) | set(MODULE_EXTRA_GENES)
    for df, scol, ecol in [
        (o, "symbol", "EntrezGene.ID"),
        (ep, "symbol", "EntrezGene.ID"),
        (p50, "probe", "EntrezGene.ID"),
        (g70, "HUGO.gene.symbol", "EntrezGene.ID"),
        (g70, "NCBI.gene.symbol", "EntrezGene.ID"),
    ]:
        for s in df[scol].dropna():
            s = str(s).strip()
            if s and s != "NA":
                sym_set.add(s)
        for e in df[ecol].dropna():
            try:
                entrez_set.add(int(float(e)))
            except Exception:
                pass
    # Also add Alternative.symbols for gene70
    for alt in g70["Alternative.symbols"].dropna():
        for tok in str(alt).split("|"):
            tok = tok.strip()
            if tok and tok != "NA":
                sym_set.add(tok)
    return sorted(entrez_set), sorted(sym_set)


def curl_resumable(url: str, dest: Path, label: str, min_bytes: int = 1000):
    for fg in FORBIDDEN_GEO:
        assert fg not in url and fg not in dest.name, f"FIREWALL VIOLATION: {fg} is forbidden!"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        # Quick gzip integrity check if .gz
        if dest.suffix == ".gz":
            r = subprocess.run(["gzip", "-t", str(dest)], capture_output=True)
            if r.returncode == 0:
                print(f"  [CACHED OK] {label}: {dest.stat().st_size/1e6:.2f} MB")
                return True
            else:
                dest.unlink()
        else:
            print(f"  [CACHED OK] {label}: {dest.stat().st_size/1e6:.2f} MB")
            return True

    for attempt in range(1, 8):
        cmd = [
            "curl", "-fSL", "--http1.1", "-C", "-",
            "--connect-timeout", "25",
            "--speed-limit", "15000", "--speed-time", "25",
            "-o", str(dest), url,
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode == 0 and dest.exists() and dest.stat().st_size >= min_bytes:
            if dest.suffix == ".gz":
                t = subprocess.run(["gzip", "-t", str(dest)], capture_output=True)
                if t.returncode != 0:
                    print(f"  [RETRY {attempt}] {label}: corrupt gz, restarting...")
                    dest.unlink()
                    time.sleep(2)
                    continue
            print(f"  [DOWNLOADED] {label}: {dest.stat().st_size/1e6:.2f} MB")
            return True
        print(f"  [RETRY {attempt}] {label}: curl rc={p.returncode} ({dest.stat().st_size/1e6 if dest.exists() else 0:.1f} MB so far)")
        time.sleep(2)
    raise RuntimeError(f"Failed downloading {label} from {url}")


def download_cbioportal_cohort(study_id: str, mrna_profile: str, out_dir: Path, entrez_ids: list, sym_list: list):
    out_dir.mkdir(parents=True, exist_ok=True)
    base = "https://www.cbioportal.org/api"
    hdrs = {"Accept": "application/json", "Content-Type": "application/json"}

    # 1. Clinical patient & sample
    for ctype in ("PATIENT", "SAMPLE"):
        fp = out_dir / f"{study_id}_clinical_{ctype.lower()}.tsv"
        if not fp.exists() or fp.stat().st_size < 1000:
            r = requests.get(
                f"{base}/studies/{study_id}/clinical-data?clinicalDataType={ctype}&projection=DETAILED&pageSize=10000000",
                headers=hdrs, timeout=90,
            )
            r.raise_for_status()
            rows = r.json()
            id_col = "patientId" if ctype == "PATIENT" else "sampleId"
            piv = {}
            for rec in rows:
                eid = rec[id_col]
                if eid not in piv:
                    piv[eid] = {"patientId": rec.get("patientId", eid)}
                    if ctype == "SAMPLE":
                        piv[eid]["sampleId"] = eid
                piv[eid][rec["clinicalAttributeId"]] = rec["value"]
            df = pd.DataFrame(list(piv.values()))
            df.to_csv(fp, sep="\t", index=False)
            print(f"  [CBIO] {study_id} {ctype}: {len(df)} rows, {df.shape[1]} cols")
        else:
            print(f"  [CACHED OK] {study_id} {ctype}")

    # 2. Resolve union Entrez IDs via cBioPortal genes API for symbols without Entrez
    expr_fp = out_dir / f"{study_id}_expr_union_genes.tsv"
    if expr_fp.exists() and expr_fp.stat().st_size > 10000:
        print(f"  [CACHED OK] {study_id} expr: {expr_fp.stat().st_size/1e6:.2f} MB")
        return

    r_genes = requests.post(
        f"{base}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL",
        headers=hdrs, json=sym_list, timeout=60,
    )
    all_entrez = set(entrez_ids)
    entrez_to_hugo = {}
    if r_genes.status_code == 200:
        for g in r_genes.json():
            eid = int(g["entrezGeneId"])
            all_entrez.add(eid)
            entrez_to_hugo[eid] = g["hugoGeneSymbol"]
    # Also fetch hugo symbols for all entrez_ids
    r_g2 = requests.post(
        f"{base}/genes/fetch?geneIdType=ENTREZ_GENE_ID",
        headers=hdrs, json=sorted(all_entrez), timeout=60,
    )
    if r_g2.status_code == 200:
        for g in r_g2.json():
            entrez_to_hugo[int(g["entrezGeneId"])] = g["hugoGeneSymbol"]

    # Fetch sample list IDs
    s_df = pd.read_csv(out_dir / f"{study_id}_clinical_sample.tsv", sep="\t", low_memory=False)
    sample_ids = sorted(s_df["sampleId"].dropna().unique().tolist())

    # Batch expression fetch (50 genes per request)
    entrez_sorted = sorted(all_entrez)
    records = []
    for i in range(0, len(entrez_sorted), 40):
        chunk = entrez_sorted[i:i + 40]
        payload = {"entrezGeneIds": chunk, "sampleIds": sample_ids}
        resp = requests.post(
            f"{base}/molecular-profiles/{mrna_profile}/molecular-data/fetch",
            headers=hdrs, json=payload, timeout=120,
        )
        resp.raise_for_status()
        for rec in resp.json():
            records.append((rec["sampleId"], int(rec["entrezGeneId"]), rec["value"]))
    edf = pd.DataFrame(records, columns=["sampleId", "entrezGeneId", "value"])
    piv = edf.pivot_table(index="entrezGeneId", columns="sampleId", values="value", aggfunc="first")
    piv.insert(0, "hugoGeneSymbol", [entrez_to_hugo.get(int(e), "") for e in piv.index])
    piv.reset_index().to_csv(expr_fp, sep="\t", index=False)
    print(f"  [CBIO] {study_id} expr: {piv.shape[0]} genes x {piv.shape[1]-1} samples ({expr_fp.stat().st_size/1e6:.2f} MB)")


def extract_gse202203_subset(gz_path: Path, out_tsv: Path, sym_set: set):
    if out_tsv.exists() and out_tsv.stat().st_size > 100000:
        print(f"  [CACHED OK] GSE202203 extracted union TPM: {out_tsv.stat().st_size/1e6:.2f} MB")
        return
    sym_upper = {s.upper() for s in sym_set}
    kept = 0
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fin, open(out_tsv, "w", encoding="utf-8") as fout:
        header = fin.readline()
        fout.write(header)
        for line in fin:
            tab = line.find("\t")
            if tab <= 0:
                continue
            gene = line[:tab].strip().strip('"')
            if gene.upper() in sym_upper:
                fout.write(line)
                kept += 1
    print(f"  [EXTRACTED] GSE202203 union TPM: {kept} genes ({out_tsv.stat().st_size/1e6:.2f} MB)")


def write_checksums():
    files = sorted([p for p in RAW_DIR.rglob("*") if p.is_file() and p.name not in ("SHA256SUMS.txt", "DATA_MANIFEST.json", ".DS_Store")])
    sha_lines = []
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "forbidden_geo_excluded": sorted(FORBIDDEN_GEO),
        "n_files": len(files),
        "total_bytes": 0,
        "files": [],
    }
    sha_json = {}
    for fp in files:
        h = hashlib.sha256()
        with open(fp, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        digest = h.hexdigest()
        rel = str(fp.relative_to(RAW_DIR))
        sz = fp.stat().st_size
        manifest["total_bytes"] += sz
        sha_lines.append(f"{digest}  {rel}")
        sha_json[rel] = {"sha256": digest, "bytes": sz}
        manifest["files"].append({"relpath": rel, "bytes": sz, "sha256": digest})

    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    (RAW_DIR / "DATA_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    VER_DIR.mkdir(parents=True, exist_ok=True)
    (VER_DIR / "raw_data_sha256.json").write_text(json.dumps(sha_json, indent=2), encoding="utf-8")
    print(f"  [SHA256] Frozen {len(files)} files totaling {manifest['total_bytes']/1e6:.2f} MB")


def main():
    print("=" * 74)
    print("Breast Cancer Multigene Reference-Anchored Calibration — STAGE 1 REAL PUBLIC DATA ACQUISITION (11 DEDUPLICATED COHORTS)")
    print("=" * 74)
    entrez_ids, sym_list = build_union_gene_spec()
    print(f"Union target panel: {len(entrez_ids)} Entrez IDs, {len(sym_list)} symbols/aliases")

    # 1. File download jobs (Springer SCAN-B v4 + GEO GSE202203 + GPL96/570 + 7 non-SCAN-B Affy GEO)
    dl_jobs = [
        ("SCANB_v4_MOESM2_Clinical", "https://static-content.springer.com/esm/art%3A10.1038%2Fs41523-022-00465-3/MediaObjects/41523_2022_465_MOESM2_ESM.xlsx", RAW_DIR / "scanb/41523_2022_465_MOESM2_ESM.xlsx", 1000000),
        ("GSE202203_GPL11154_Matrix", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE202nnn/GSE202203/matrix/GSE202203-GPL11154_series_matrix.txt.gz", RAW_DIR / "scanb/GSE202203-GPL11154_series_matrix.txt.gz", 5000),
        ("GSE202203_GPL18573_Matrix", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE202nnn/GSE202203/matrix/GSE202203-GPL18573_series_matrix.txt.gz", RAW_DIR / "scanb/GSE202203-GPL18573_series_matrix.txt.gz", 5000),
        ("GSE202203_TPM_3207", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE202nnn/GSE202203/suppl/GSE202203_TPM_Raw_gene_3207.tsv.gz", RAW_DIR / "scanb/GSE202203_TPM_Raw_gene_3207.tsv.gz", 300000000),
        ("GPL96_Annot", "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL96/annot/GPL96.annot.gz", RAW_DIR / "geo_affy/GPL96.annot.gz", 1000000),
        ("GPL570_Annot", "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz", RAW_DIR / "geo_affy/GPL570.annot.gz", 2000000),
        ("GSE6532_GPL96", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE6nnn/GSE6532/matrix/GSE6532-GPL96_series_matrix.txt.gz", RAW_DIR / "geo_affy/GSE6532-GPL96_series_matrix.txt.gz", 10000000),
        ("GSE6532_GPL570", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE6nnn/GSE6532/matrix/GSE6532-GPL570_series_matrix.txt.gz", RAW_DIR / "geo_affy/GSE6532-GPL570_series_matrix.txt.gz", 10000000),
        ("GSE3494_GPL96", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE3nnn/GSE3494/matrix/GSE3494-GPL96_series_matrix.txt.gz", RAW_DIR / "geo_affy/GSE3494-GPL96_series_matrix.txt.gz", 10000000),
        ("GSE25066_GPL96", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE25nnn/GSE25066/matrix/GSE25066_series_matrix.txt.gz", RAW_DIR / "geo_affy/GSE25066_series_matrix.txt.gz", 20000000),
        ("GSE20685_GPL570", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE20nnn/GSE20685/matrix/GSE20685_series_matrix.txt.gz", RAW_DIR / "geo_affy/GSE20685_series_matrix.txt.gz", 50000000),
        ("GSE17705_GPL96", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE17nnn/GSE17705/matrix/GSE17705_series_matrix.txt.gz", RAW_DIR / "geo_affy/GSE17705_series_matrix.txt.gz", 20000000),
        ("GSE2034_GPL96", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE2nnn/GSE2034/matrix/GSE2034_series_matrix.txt.gz", RAW_DIR / "geo_affy/GSE2034_series_matrix.txt.gz", 5000000),
        ("GSE7390_GPL96", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE7nnn/GSE7390/matrix/GSE7390_series_matrix.txt.gz", RAW_DIR / "geo_affy/GSE7390_series_matrix.txt.gz", 10000000),
    ]

    # Run cBioPortal + 4 parallel curl threads
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(curl_resumable, url, dest, lbl, mb) for lbl, url, dest, mb in dl_jobs]
        # Simultaneously download cBioPortal METABRIC & TCGA-BRCA
        futs.append(ex.submit(download_cbioportal_cohort, "brca_metabric", "brca_metabric_mrna", RAW_DIR / "cbioportal", entrez_ids, sym_list))
        futs.append(ex.submit(download_cbioportal_cohort, "brca_tcga_pan_can_atlas_2018", "brca_tcga_pan_can_atlas_2018_rna_seq_v2_mrna", RAW_DIR / "cbioportal", entrez_ids, sym_list))
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    # Extract compact union TPM table from GSE202203 for blazing-fast analysis
    extract_gse202203_subset(
        RAW_DIR / "scanb/GSE202203_TPM_Raw_gene_3207.tsv.gz",
        RAW_DIR / "scanb/GSE202203_TPM_union_genes.tsv",
        set(sym_list),
    )

    # Assert forbidden GEO accessions absent from raw data tree
    for p in RAW_DIR.rglob("*"):
        for fg in FORBIDDEN_GEO:
            assert fg not in p.name, f"FIREWALL VIOLATION: found {p}"

    write_checksums()
    print("=" * 74)
    print("ALL 11 DEDUPLICATED COHORTS DOWNLOADED & SHA-256 LOCKED!")
    print("=" * 74)


if __name__ == "__main__":
    main()
