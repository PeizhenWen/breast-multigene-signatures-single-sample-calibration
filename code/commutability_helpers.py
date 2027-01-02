#!/usr/bin/env python3
"""
Breast Cancer Multigene Calibration Zero-Leakage Helpers:
  1) In-fold Affymetrix probe selection for GSE25066 GroupKFold (eliminates P0.1 probe-variance leakage)
  2) Exact GSE202203 <-> SCANB.9206 assay-level linkage (3,172 exact matches, 35 unresolved; P0.4)
  3) I-SPY2 alias restoration (CTSL2<-CTSV, KNTC2<-NDC80, CDCA1<-NUF2, ORC6L<-ORC6; P0.5)
  4) Paired patient-level bootstrap differences (B=2,000; RA-SSC minus cohort-centered comparator; P1-5)
  5) Bland-Altman magnitude-quartile proportional bias & heteroscedasticity audit (P1-2)
  6) Bootstrap 95% CI for I-SPY2 clinical MP2 vs MP1 ROC AUC (B=2,000; P1-7)
"""
import gzip
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score


def extract_gse202203_assay_map(raw_scanb_dir: Path) -> dict:
    """Map GSE202203 Sample ID (e.g., S000001) -> exact assay stem (e.g., S000001.l.r.m.c.lib.g.k2.a)."""
    s2assay = {}
    for fn in ["GSE202203-GPL11154_series_matrix.txt.gz", "GSE202203-GPL18573_series_matrix.txt.gz"]:
        titles, exts = [], []
        with gzip.open(raw_scanb_dir / fn, "rt", errors="ignore") as f:
            for line in f:
                if line.startswith("!Sample_title"):
                    titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!Sample_characteristics_ch1") and "scanb external id:" in line.lower():
                    exts = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!series_matrix_table_begin"):
                    break
        for t, ex in zip(titles, exts):
            if ":" in ex:
                val = ex.split(":", 1)[1].strip()
                parts = val.split(".", 2)
                if len(parts) == 3:
                    s2assay[t] = parts[2]
    return s2assay


def restore_ispy2_aliases(ispy_expr: pd.DataFrame, raw_ispy2_gz: Path, sigs: dict, e2s: dict, hk_genes: list):
    """Restore 4 recoverable HGNC aliases (CTSL2<-CTSV, KNTC2<-NDC80, CDCA1<-NUF2, ORC6L<-ORC6)
    directly from raw GSE194040 gene-level matrix and audit exact gene coverage."""
    alias_pairs = {"CTSL2": "CTSV", "KNTC2": "NDC80", "CDCA1": "NUF2", "ORC6L": "ORC6"}
    need_raw = {raw_sym: target_sym for target_sym, raw_sym in alias_pairs.items() if target_sym not in ispy_expr.columns}
    restored = []
    if need_raw:
        cols_keep = list(ispy_expr.index)
        found = {}
        with gzip.open(raw_ispy2_gz, "rt", errors="ignore") as f:
            hdr = [h.strip().strip('"') for h in f.readline().rstrip("\n").split("\t")]
            for line in f:
                tab = line.find("\t")
                if tab < 0:
                    continue
                g = line[:tab].strip().strip('"').upper()
                if g in need_raw:
                    vals = [float(v) if v not in ("", "NA", "NaN", "null") else np.nan for v in line[tab + 1 :].rstrip("\n").split("\t")]
                    sample_cols = hdr[1:] if len(hdr) == len(vals) + 1 else hdr[: len(vals)]
                    s = pd.Series(vals, index=sample_cols)
                    found[need_raw[g]] = s.reindex(cols_keep).values
                    restored.append(f"{need_raw[g]}<-{g}")
        ispy_expr = ispy_expr.copy()
        for k, v in found.items():
            ispy_expr[k] = v

    # Exact mapped coverage audit matching compute_4_assays_from_Z
    cols_set = set(ispy_expr.columns.str.upper())
    pam50_cov = sum(1 for g in sigs["p50_cent"].index.astype(str).str.upper() if g in cols_set)
    rs_cov = sum(1 for g in sigs["o16"]["symbol"].str.upper() if g in cols_set)
    ep_cov = sum(1 for g in sigs["ep8"]["symbol"].str.upper() if g in cols_set)
    hk_cov = sum(1 for g in hk_genes if g.upper() in cols_set)
    mp_cov = sum(1 for _, r in sigs["g70"].iterrows()
                 if e2s.get(int(r["EntrezGene.ID"]), str(r["HUGO.gene.symbol"]).upper()) in cols_set)
    coverage = {
        "aliases_restored": sorted(restored),
        "pam50_mapped": f"{pam50_cov}/50",
        "rs_target_mapped": f"{rs_cov}/16",
        "ep_target_mapped": f"{ep_cov}/8",
        "mp_mapped": f"{mp_cov}/{len(sigs['g70'])}",
        "hk_mapped": f"{hk_cov}/{len(hk_genes)}",
    }
    return ispy_expr, coverage


def run_gse25066_infold_probe_groupkfold(raw_dir: Path, cl, sigs: dict, e2s: dict, meta_25: pd.DataFrame,
                                         fit_fn, score_fn, n_splits: int = 5):
    """Eliminates P0.1 Affymetrix probe-variance leakage in GSE25066:
    reads raw GPL96 probe intensities once, then selects max-variance probes strictly
    INSIDE each training fold (for non-forced probes) before fitting & applying the frozen bundle."""
    p2e96, p2s96 = cl.parse_gpl_annot(raw_dir / "geo_affy/GPL96.annot.gz")
    target_syms = (set(sigs["p50_cent"].index.str.upper()) | set(sigs["o16"]["symbol"].str.upper()) |
                   set(sigs["ep8"]["symbol"].str.upper()) | set(g.upper() for g in cl.HK_GENES))
    target_entrez = {int(x) for x in sigs["g70"]["EntrezGene.ID"].dropna()}

    forced = {}
    for _, r in sigs["o16"].iterrows():
        if pd.notna(r["probe.affy"]):
            forced[str(r["probe.affy"]).strip()] = str(r["symbol"]).upper()
    for _, r in sigs["ep8"].iterrows():
        if pd.notna(r["probe.affy"]):
            forced[str(r["probe.affy"]).strip()] = str(r["symbol"]).upper()

    want_probes = set(forced.keys())
    probe_cand_sym = {}
    for pr, ents in p2e96.items():
        for e in ents:
            if e in target_entrez:
                want_probes.add(pr)
                probe_cand_sym[pr] = e2s.get(e, p2s96.get(pr, ""))
                break
    for pr, sy in p2s96.items():
        if sy in target_syms:
            want_probes.add(pr)
            probe_cand_sym.setdefault(pr, sy)

    gsm, expr_rows, hdr = [], {}, None
    with gzip.open(raw_dir / "geo_affy/GSE25066_series_matrix.txt.gz", "rt", encoding="utf-8", errors="ignore") as f:
        in_tab = False
        for ln in f:
            if ln.startswith("!Sample_geo_accession"):
                gsm = [x.strip().strip('"') for x in ln.rstrip("\n").split("\t")[1:]]
            elif ln.startswith("!series_matrix_table_begin"):
                in_tab = True; continue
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
                    expr_rows[pid] = [float(x) if x not in ("", "NA", "null", "NULL") else np.nan for x in parts]

    raw_df = pd.DataFrame(expr_rows, index=hdr[: len(gsm)]).reindex(meta_25.index)
    if np.nanpercentile(raw_df.values, 99) > 50.0:
        raw_df = np.log2(raw_df.clip(lower=1.0))

    cand_groups = {}
    forced_syms = set(forced.values())
    for pr in raw_df.columns:
        sym = probe_cand_sym.get(pr)
        if sym and sym not in forced_syms:
            cand_groups.setdefault(sym, []).append(pr)

    def collapse_with_train_probes(tr_df, te_df):
        tr_cols, te_cols, sel = {}, {}, {}
        for pr, sym in forced.items():
            if pr in tr_df.columns:
                tr_cols[sym] = tr_df[pr].values
                te_cols[sym] = te_df[pr].values
                sel[sym] = pr
        for sym, plist in cand_groups.items():
            if len(plist) == 1:
                best_p = plist[0]
            else:
                best_p = plist[int(np.argmax([np.nanvar(tr_df[p].values) for p in plist]))]
            tr_cols[sym] = tr_df[best_p].values
            te_cols[sym] = te_df[best_p].values
            sel[sym] = best_p
        return pd.DataFrame(tr_cols, index=tr_df.index), pd.DataFrame(te_cols, index=te_df.index), sel

    groups = meta_25.index.astype(str).values
    gkf = GroupKFold(n_splits=n_splits)
    z_parts, sc_parts = [], []
    fold_probe_maps = []
    for k, (tr_i, te_i) in enumerate(gkf.split(np.zeros(len(meta_25)), groups=groups)):
        assert len(set(groups[tr_i]) & set(groups[te_i])) == 0
        e_tr, e_te, sel_k = collapse_with_train_probes(raw_df.iloc[tr_i], raw_df.iloc[te_i])
        fold_probe_maps.append(sel_k)
        b_k = fit_fn(e_tr, meta_25.iloc[tr_i], sigs, e2s)
        z_te, sc_te = score_fn(e_te, meta_25.iloc[te_i], b_k, sigs, e2s)
        z_parts.append(z_te); sc_parts.append(sc_te)

    # Full GSE25066 bundle (only used for zero-shot transfer to the 6 OTHER external Affymetrix cohorts)
    e_full, _, full_sel = collapse_with_train_probes(raw_df, raw_df)
    full_bundle = fit_fn(e_full, meta_25, sigs, e2s)
    changed_genes = sorted({g for m in fold_probe_maps for g, p in m.items() if p != full_sel.get(g)})
    print(f"  [GSE25066 In-Fold Probe Audit] Zero probe-variance leakage across 5 folds; fold-varying probes repaired: {changed_genes}")
    return (pd.concat(z_parts).reindex(meta_25.index),
            pd.concat(sc_parts).reindex(meta_25.index),
            full_bundle,
            {"in_fold_probe_selection": True, "genes_repaired_vs_full_matrix": changed_genes})


def paired_bootstrap_diffs(df_te: pd.DataFrame, df_te_er: pd.DataFrame, fast_kappa_fn, ccc_fn, rng, n_boot=2000) -> dict:
    """2,000-replicate paired patient bootstrap differences: Frozen RA-SSC minus cohort-centered Pearson comparator."""
    def boot_dkappa(s_ra, s_nv, s_ref):
        m = pd.notna(s_ra) & pd.notna(s_nv) & pd.notna(s_ref)
        ra, nv, rf = np.asarray(s_ra[m]), np.asarray(s_nv[m]), np.asarray(s_ref[m])
        cats = sorted(set(ra.tolist()) | set(nv.tolist()) | set(rf.tolist()), key=str)
        cm = {c: i for i, c in enumerate(cats)}; k = len(cats)
        ri = np.array([cm[x] for x in ra], dtype=np.int32)
        ni = np.array([cm[x] for x in nv], dtype=np.int32)
        fi = np.array([cm[x] for x in rf], dtype=np.int32)
        n = len(fi)
        obs = fast_kappa_fn(ri, fi, k) - fast_kappa_fn(ni, fi, k)
        ds = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            ds[i] = fast_kappa_fn(ri[idx], fi[idx], k) - fast_kappa_fn(ni[idx], fi[idx], k)
        return {"n": int(n), "diff": round(float(obs), 3),
                "ci95": [round(float(np.percentile(ds, 2.5)), 3), round(float(np.percentile(ds, 97.5)), 3)]}

    # Continuous ROR CCC paired difference
    mc = np.isfinite(df_te_er["ra_ror"].values) & np.isfinite(df_te_er["nv_ror"].values) & np.isfinite(df_te_er["ssp_ror_num"].values)
    xr = df_te_er["ra_ror"].values[mc]; xn = df_te_er["nv_ror"].values[mc]; xf = df_te_er["ssp_ror_num"].values[mc]
    obs_dccc = ccc_fn(xr, xf) - ccc_fn(xn, xf)
    dccc = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(xf), size=len(xf))
        dccc[i] = ccc_fn(xr[idx], xf[idx]) - ccc_fn(xn[idx], xf[idx])

    return {
        "n_boot": int(n_boot),
        "RA_SSC_minus_CohortCentered_SSP_PAM50_kappa": boot_dkappa(df_te["ra_pam50"], df_te["nv_pam50"], df_te["ssp_pam50"]),
        "RA_SSC_minus_CohortCentered_AIMS_PAM50_kappa": boot_dkappa(df_te["ra_pam50"], df_te["nv_pam50"], df_te["aims_sub"]),
        "RA_SSC_minus_CohortCentered_ROR_bin_kappa": boot_dkappa(df_te_er["ra_ror_bin"], df_te_er["nv_ror_bin"], df_te_er["ssp_ror_bin"]),
        "RA_SSC_minus_CohortCentered_ROR_cont_CCC": {
            "n": int(len(xf)), "diff": round(float(obs_dccc), 4),
            "ci95": [round(float(np.percentile(dccc, 2.5)), 4), round(float(np.percentile(dccc, 97.5)), 4)],
        },
    }


def bland_altman_quartiles(x, y) -> list:
    """Examine magnitude-dependent proportional bias & heteroscedasticity across mean-score quartiles."""
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = np.asarray(x[m], dtype=float), np.asarray(y[m], dtype=float)
    avg = 0.5 * (xv + yv)
    diff = xv - yv
    q_bins = pd.qcut(avg, q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
    out = []
    for ql in ["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]:
        sel = (q_bins == ql)
        d = diff[sel]
        out.append({
            "quartile": ql, "n": int(sel.sum()),
            "mean_ror_range": [round(float(avg[sel].min()), 1), round(float(avg[sel].max()), 1)],
            "mean_bias": round(float(np.mean(d)), 2),
            "sd_diff": round(float(np.std(d, ddof=1)), 2),
        })
    return out


def bootstrap_auc(y_true, y_score, rng, n_boot=2000) -> dict:
    m = pd.notna(y_true) & np.isfinite(y_score)
    yt = np.asarray(y_true[m], dtype=int); ys = np.asarray(y_score[m], dtype=float)
    auc = float(roc_auc_score(yt, ys))
    vals = []
    n = len(yt)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(yt[idx])) < 2:
            continue
        vals.append(float(roc_auc_score(yt[idx], ys[idx])))
    return {
        "n": int(n), "n_mp2": int((yt == 1).sum()), "n_mp1": int((yt == 0).sum()),
        "auc": round(auc, 4),
        "ci95": [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)],
    }
