#!/usr/bin/env python3
"""
Replicates, Nodal, and Survival Sensitivity Audit Script for Breast Cancer Multigene Calibration Audit.
Read-only over raw data & frozen snapshots; writes _WORK/03_results/replicates_survival_audit_metrics.json.
"""
import json, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from lifelines.utils import concordance_index
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
RAW  = ROOT / "raw_data"
RES  = ROOT / "results"
V32 = RES
sys.path.insert(0, str(CODE))

import cohort_loaders_and_assays as cl
import commutability_helpers as helpers

spec = importlib.util.spec_from_file_location("p02e", str(CODE / "02e_zero_leakage_pipeline.py"))
p02e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p02e)

RNG = np.random.default_rng(20261226)

def cohen_kappa(a, b):
    a = np.asarray(a, dtype=int); b = np.asarray(b, dtype=int)
    p0 = (a == b).mean()
    pe = sum(((a == c).mean() * (b == c).mean()) for c in np.unique(np.concatenate([a, b])))
    return float((p0 - pe) / max(1.0 - pe, 1e-12))

def boot_bin_metrics(a, b, n_boot=2000):
    a = np.asarray(a, dtype=int); b = np.asarray(b, dtype=int); n = len(a)
    ag = float((a == b).mean() * 100.0)
    kp = cohen_kappa(a, b)
    ags, kps = [], []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        ags.append(float((a[idx] == b[idx]).mean() * 100.0))
        kps.append(cohen_kappa(a[idx], b[idx]))
    return {
        "n": int(n),
        "agree_pct": round(ag, 2),
        "agree_ci95": [round(float(np.percentile(ags, 2.5)), 2), round(float(np.percentile(ags, 97.5)), 2)],
        "kappa": round(kp, 3),
        "kappa_ci95": [round(float(np.percentile(kps, 2.5)), 3), round(float(np.percentile(kps, 97.5)), 3)],
        "n_a0_b1": int(((a == 0) & (b == 1)).sum()),
        "n_a1_b0": int(((a == 1) & (b == 0)).sum()),
    }

def stratified_c_index(df, score_col):
    """Within-cohort comparable pairs only (sum of concordant + 0.5*tied / sum of comparable pairs)."""
    num = 0.0; den = 0.0
    per_coh = {}
    for cname, g in df.groupby("cohort"):
        g = g.dropna(subset=["drfs_years", "drfs_event", score_col])
        g = g[g["drfs_years"] > 0]
        if len(g) < 2 or g["drfs_event"].sum() == 0:
            continue
        t = g["drfs_years"].values
        e = g["drfs_event"].values.astype(int)
        s = g[score_col].values  # higher score = higher risk
        # Exact pair count via O(n^2) or lifelines? Cohorts have <=1100 rows, vectorized check is <0.02s
        # Use lifelines concordance_index per cohort + exact comparable pair count via sorting
        ci = float(concordance_index(t, -s, e))
        # Count comparable pairs exactly:
        order = np.argsort(t)
        ts, es, ss = t[order], e[order], s[order]
        # Pair (i,j) comparable if e[i]==1 and t[i] < t[j] (or t[i]==t[j] & e[j]==0)
        comp = 0
        for i in range(len(ts)):
            if es[i] == 1:
                comp += int(np.sum((ts > ts[i]) | ((ts == ts[i]) & (es == 0))))
        num += ci * comp
        den += comp
        per_coh[cname] = {"n": int(len(g)), "events": int(e.sum()), "comparable_pairs": int(comp), "c_index": round(ci, 4)}
    return round(float(num / den), 4) if den > 0 else None, per_coh

def boot_c_index(df, score_col, n_boot=1000):
    t = df["drfs_years"].values
    e = df["drfs_event"].values.astype(int)
    s = df[score_col].values
    n = len(df)
    pt = float(concordance_index(t, -s, e))
    vals = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        if e[idx].sum() == 0:
            continue
        vals.append(float(concordance_index(t[idx], -s[idx], e[idx])))
    return {
        "pooled_c": round(pt, 4),
        "pooled_ci95": [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)],
    }

def boot_strat_c_index(df, score_col, n_boot=500):
    # Stratified bootstrap within each cohort
    groups = {c: g.reset_index(drop=True) for c, g in df.groupby("cohort")}
    pt, per_coh = stratified_c_index(df, score_col)
    vals = []
    for _ in range(n_boot):
        parts = []
        for c, g in groups.items():
            idx = RNG.integers(0, len(g), len(g))
            parts.append(g.iloc[idx])
        dfb = pd.concat(parts, ignore_index=True)
        # Fast within-cohort weighted average using precomputed lifelines
        num = 0.0; den = 0.0
        for c, gb in dfb.groupby("cohort"):
            tb = gb["drfs_years"].values; eb = gb["drfs_event"].values.astype(int); sb = gb[score_col].values
            if eb.sum() == 0:
                continue
            ci = float(concordance_index(tb, -sb, eb))
            # approximate weight by n_events * n_at_risk? No, exact comparable pairs via searchsorted!
            ord_i = np.argsort(tb)
            ts, es = tb[ord_i], eb[ord_i]
            # strictly greater t:
            ev_t = ts[es == 1]
            # count of ts > ev_t[k] plus (ts == ev_t[k] and es == 0)
            gt = len(ts) - np.searchsorted(ts, ev_t, side="right")
            # ties with censored
            lo = np.searchsorted(ts, ev_t, side="left")
            hi = np.searchsorted(ts, ev_t, side="right")
            eq_cens = np.array([np.sum(es[l:h] == 0) for l, h in zip(lo, hi)])
            comp = int(np.sum(gt + eq_cens))
            num += ci * comp; den += comp
        if den > 0:
            vals.append(num / den)
    return {
        "stratified_c": pt,
        "stratified_ci95": [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)],
        "per_cohort": per_coh,
    }

def main():
    out = {}
    # Load 10 core cohorts & exact 02e leak-free pooled_ra
    cohorts, sigs, e2s, dedup_audit, uppsala_pairs = cl.load_all_10_cohorts()
    sb_9206 = pd.read_excel(RAW / "scanb/41523_2022_465_MOESM2_ESM.xlsx", sheet_name="SCANB.9206")
    sb_meta = cohorts["SCAN-B"]["meta"].copy()
    sb_expr = cohorts["SCAN-B"]["expr"].copy()
    sb_map = sb_9206.drop_duplicates("Sample").set_index("Sample")
    sb_meta["scanb_patient_id"] = sb_map.reindex(sb_meta.index)["Patient"].astype(str)

    _, sc_sb_gkf, _, _ = p02e.run_strict_groupkfold(sb_expr, sb_meta, sb_meta["scanb_patient_id"], sigs, e2s, n_splits=5)
    _, sc_tc_gkf, _, _ = p02e.run_strict_groupkfold(cohorts["TCGA-BRCA"]["expr"], cohorts["TCGA-BRCA"]["meta"], pd.Series(cohorts["TCGA-BRCA"]["meta"].index, index=cohorts["TCGA-BRCA"]["meta"].index), sigs, e2s, n_splits=5)
    _, sc_mb_gkf, _, _ = p02e.run_strict_groupkfold(cohorts["METABRIC"]["expr"], cohorts["METABRIC"]["meta"], pd.Series(cohorts["METABRIC"]["meta"].index, index=cohorts["METABRIC"]["meta"].index), sigs, e2s, n_splits=5)
    _, sc_25_gkf, bundle_aff_full, _ = helpers.run_gse25066_infold_probe_groupkfold(
        RAW, cl, sigs, e2s, cohorts["GSE25066"]["meta"], p02e.fit_frozen_bundle, p02e.score_with_frozen_bundle, n_splits=5
    )

    all_ra_rows = []
    rec_audit = []
    for cname, d in cohorts.items():
        m = sb_meta.copy() if cname == "SCAN-B" else d["meta"].copy()
        e = d["expr"].copy()
        if cname == "SCAN-B": sc_ra = sc_sb_gkf
        elif cname == "TCGA-BRCA": sc_ra = sc_tc_gkf
        elif cname == "METABRIC": sc_ra = sc_mb_gkf
        elif cname == "GSE25066": sc_ra = sc_25_gkf
        else: _, sc_ra = p02e.score_with_frozen_bundle(e, m, bundle_aff_full, sigs, e2s)
        all_ra_rows.append(pd.concat([m, sc_ra], axis=1))

        # Receptor & gene coverage audit
        p50_g = [g for g in sigs["p50_cent"].index.astype(str).str.upper() if g in e.columns]
        rs_g = [g for g in sigs["o16"]["symbol"].str.upper() if g in e.columns]
        ep_g = [g for g in sigs["ep8"]["symbol"].str.upper() if g in e.columns]
        mp_g = [e2s.get(int(r["EntrezGene.ID"]), str(r["HUGO.gene.symbol"]).upper()) for _, r in sigs["g70"].iterrows()]
        mp_cov = sum(1 for g in mp_g if g in e.columns)
        hk_cov = sum(1 for g in cl.HK_GENES if g in e.columns)
        rec_audit.append({
            "cohort": cname, "n": int(len(m)),
            "er_source": str(m["er_source"].iloc[0]),
            "er_pos": int((m["er_pos"] == 1).sum()),
            "er_neg": int((m["er_pos"] == 0).sum()),
            "er_na": int(m["er_pos"].isna().sum()),
            "her2_pos": int((m["her2_pos"] == 1).sum()),
            "her2_neg": int((m["her2_pos"] == 0).sum()),
            "her2_na": int(m["her2_pos"].isna().sum()),
            "er_her2neg": int(((m["er_pos"] == 1) & (m["her2_pos"] == 0)).sum()),
            "pam50_cov": f"{len(p50_g)}/50", "rs_cov": f"{len(rs_g)}/16",
            "ep_cov": f"{len(ep_g)}/8", "mp_cov": f"{mp_cov}/52", "hk_cov": f"{hk_cov}/50",
        })
    out["receptor_and_coverage_audit"] = rec_audit

    pooled_ra = pd.concat(all_ra_rows, axis=0)
    er_ra = pooled_ra[(pooled_ra["er_pos"] == 1) & (pooled_ra["her2_pos"] == 0)].copy()

    # Audit-01: Exact RS-ROR extreme reversal vs binary disagreement
    n_tot = len(er_ra)
    rev_rs_lo_ror_hi = int(((er_ra["rs_cat_tailorx"] == "Low") & (er_ra["ror_cat"] == "High")).sum())
    rev_rs_hi_ror_lo = int(((er_ra["rs_cat_tailorx"] == "High") & (er_ra["ror_cat"] == "Low")).sum())
    rev_tot = rev_rs_lo_ror_hi + rev_rs_hi_ror_lo
    bin_rs_hi_ror_lo = int(((er_ra["rs_bin_tailorx"] == 1) & (er_ra["ror_bin"] == 0)).sum())
    bin_rs_lo_ror_hi = int(((er_ra["rs_bin_tailorx"] == 0) & (er_ra["ror_bin"] == 1)).sum())
    bin_disc = bin_rs_hi_ror_lo + bin_rs_lo_ror_hi
    out["audit_rs_ror_reversals"] = {
        "n_er_her2neg": n_tot,
        "extreme_definition": "RS Low (<16) with ROR High (>=53), or RS High (>=26) with ROR Low (<29)",
        "rs_low_lt16_and_ror_high_ge53": rev_rs_lo_ror_hi,
        "rs_high_ge26_and_ror_low_lt29": rev_rs_hi_ror_lo,
        "extreme_total": rev_tot,
        "extreme_pct": round(rev_tot / n_tot * 100.0, 2),
        "binary_definition": "RS >= 26 vs ROR >= 53",
        "bin_rs_hi_ror_nonhi": bin_rs_hi_ror_lo,
        "bin_rs_nonhi_ror_hi": bin_rs_lo_ror_hi,
        "binary_discordant_total": bin_disc,
        "binary_discordant_pct": round(bin_disc / n_tot * 100.0, 2),
        "binary_agree_pct": round((n_tot - bin_disc) / n_tot * 100.0, 2),
    }

    # Audit-02: Nodal & tumor-size decomposition on SCAN-B ER+/HER2- Official Test
    df_ror = pd.read_csv(V32 / "scanb_test_ror_diagnostic.csv")
    df_ror["ra_hi"] = (df_ror["ra_ror"] >= 53).astype(int)
    df_ror["iso_hi"] = (df_ror["ra_ror_iso"] >= 53).astype(int)
    df_ror["t0_hi"] = (df_ror["ssp_ror_num"] >= 53).astype(int)
    ln_pos = df_ror[(df_ror["ln_status"] == 1) & df_ror["ssp_ror_bin"].notna()].copy()
    ln_neg = df_ror[(df_ror["ln_status"] == 0) & df_ror["ssp_ror_bin"].notna()].copy()
    disc_ln_pos = ln_pos[(ln_pos["ra_hi"] == 0) & (ln_pos["ssp_ror_bin"] == 1)]
    out["audit_nodal_decomp"] = {
        "ln_pos_n": int(len(ln_pos)),
        "ln_pos_uncal_discordant_ra0_ssp1": int(len(disc_ln_pos)),
        "ln_pos_uncal_discordant_ra1_ssp0": int(((ln_pos["ra_hi"] == 1) & (ln_pos["ssp_ror_bin"] == 0)).sum()),
        "ln_pos_among_216_t0_already_ge53": int((disc_ln_pos["t0_hi"] == 1).sum()),
        "ln_pos_among_216_t0_lt53_clinical_uplift": int((disc_ln_pos["t0_hi"] == 0).sum()),
        "ln_pos_among_107_size_gt20mm": int(((disc_ln_pos["t0_hi"] == 0) & (disc_ln_pos["size_mm"] > 20)).sum()),
        "ln_pos_among_107_size_le20mm": int(((disc_ln_pos["t0_hi"] == 0) & (disc_ln_pos["size_mm"] <= 20)).sum()),
        "ln_pos_iso_vs_ssp_bin": boot_bin_metrics(ln_pos["iso_hi"], ln_pos["ssp_ror_bin"].astype(int)),
        "ln_pos_uncal_vs_t0_ge53": boot_bin_metrics(ln_pos["ra_hi"], ln_pos["t0_hi"]),
        "ln_pos_iso_vs_t0_ge53": boot_bin_metrics(ln_pos["iso_hi"], ln_pos["t0_hi"]),
        "ln_neg_n": int(len(ln_neg)),
        "ln_neg_size_le20_n": int((ln_neg["size_mm"] <= 20).sum()),
        "ln_neg_size_gt20_n": int((ln_neg["size_mm"] > 20).sum()),
        "ln_neg_t0_ge53_but_ssp_nonhigh": int(((ln_neg["t0_hi"] == 1) & (ln_neg["ssp_ror_bin"] == 0)).sum()),
    }

    # Audit-03: Fixed sspbc reference strata (same patients across all 3 models) + own-mean bounds
    fixed_defs = [
        ("Fixed_Q1_ssp5", df_ror["ssp_ror_num"] == 5),
        ("Fixed_Q2_ssp10_30", (df_ror["ssp_ror_num"] >= 10) & (df_ror["ssp_ror_num"] <= 30)),
        ("Fixed_Q3_ssp35_55", (df_ror["ssp_ror_num"] >= 35) & (df_ror["ssp_ror_num"] <= 55)),
        ("Fixed_Q4_ssp60_90", df_ror["ssp_ror_num"] >= 60),
        ("Boundary_ssp40_65", (df_ror["ssp_ror_num"] >= 40) & (df_ror["ssp_ror_num"] <= 65)),
        ("Boundary_ssp45_60", (df_ror["ssp_ror_num"] >= 45) & (df_ror["ssp_ror_num"] <= 60)),
    ]
    fixed_res = {}
    for k, mk in fixed_defs:
        sub = df_ror.loc[mk]
        bu = float((sub["ra_ror"] - sub["ssp_ror_num"]).mean())
        bl = float((sub["ra_ror_lin"] - sub["ssp_ror_num"]).mean())
        bi = float((sub["ra_ror_iso"] - sub["ssp_ror_num"]).mean())
        fixed_res[k] = {
            "n": int(len(sub)),
            "uncal_bias": round(bu, 2), "lin_bias": round(bl, 2), "iso_bias": round(bi, 2),
            "abs_bias_reduction_pct": round((1.0 - abs(bi) / abs(bu)) * 100.0, 1) if abs(bu) > 0 else None,
        }
    own_bounds = {}
    for nm, col in [("uncal", "ra_ror"), ("linear", "ra_ror_lin"), ("isotonic", "ra_ror_iso")]:
        m = 0.5 * (df_ror[col] + df_ror["ssp_ror_num"])
        d = df_ror[col] - df_ror["ssp_ror_num"]
        q = pd.qcut(m, 4, labels=["Q1", "Q2", "Q3", "Q4"])
        own_bounds[nm] = {}
        for ql in ["Q1", "Q2", "Q3", "Q4"]:
            mk = (q == ql)
            own_bounds[nm][ql] = {
                "n": int(mk.sum()),
                "own_mean_range": [round(float(m[mk].min()), 2), round(float(m[mk].max()), 2)],
                "bias": round(float(d[mk].mean()), 2),
            }
    out["audit_fixed_and_own_quartiles"] = {"fixed_ssp_strata": fixed_res, "own_mean_quartiles": own_bounds}

    # Audit-08: Exact survival audit (cohort breakdown, pooled C + 95% CI, cohort-stratified C + 95% CI)
    et_only = er_ra[(er_ra["et_only"] == 1) & er_ra["drfs_years"].notna() & er_ra["drfs_event"].notna()].copy()
    et_only = et_only[et_only["drfs_years"] > 0]
    surv_res = {
        "n_total": int(len(et_only)),
        "events_total": int(et_only["drfs_event"].sum()),
        "median_followup_years": round(float(et_only["drfs_years"].median()), 2),
        "iqr_followup_years": [round(float(et_only["drfs_years"].quantile(0.25)), 2), round(float(et_only["drfs_years"].quantile(0.75)), 2)],
        "cohorts": {},
        "signatures": {},
    }
    ep_types = {
        "SCAN-B": "DRFi (distant recurrence-free interval, days/365.25)",
        "METABRIC": "RFS (relapse-free survival, months/12)",
        "GSE6532": "DMFS (distant metastasis-free survival, days/365.25)",
        "GSE3494": "RFS (relapse-free survival, days/365.25)",
        "GSE17705": "DRFS (distant relapse-free survival, years)",
    }
    for c, g in et_only.groupby("cohort"):
        surv_res["cohorts"][c] = {
            "n": int(len(g)), "events": int(g["drfs_event"].sum()),
            "median_fu_yr": round(float(g["drfs_years"].median()), 2),
            "endpoint": ep_types.get(c, "DRFS/RFS"),
        }
    for nm, col in [("RS", "rs_score"), ("ROR", "ror_score"), ("MP", "mp_score"), ("EP", "ep_score")]:
        b_pool = boot_c_index(et_only, col, n_boot=1000)
        b_strat = boot_strat_c_index(et_only, col, n_boot=500)
        surv_res["signatures"][nm] = {**b_pool, **b_strat}
    out["audit_survival_audit"] = surv_res

    # Audit-09: SCANB.9206 multi-specimen vs technical re-assay only
    pt_rows = sb_9206.groupby("Patient").size()
    pt_specs = sb_9206.groupby("Patient")["Sample"].nunique()
    multi_assay_pts = pt_rows[pt_rows >= 2].index
    multi_spec_pts = pt_specs[pt_specs >= 2].index
    tech_only_pts = multi_assay_pts.difference(multi_spec_pts)
    sb_9206["ror_num"] = pd.to_numeric(sb_9206["SSP.ROR.asT0"].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
    sb_9206["ror_bin"] = sb_9206["SSP.ROR.risk.cat"].map({"Low": 0, "Intermediate": 0, "High": 1})
    rep_res = {}
    for label, pts in [("all_multi_assay", multi_assay_pts), ("multi_specimen", multi_spec_pts), ("technical_reassay_only", tech_only_pts)]:
        sub = sb_9206[sb_9206["Patient"].isin(pts)]
        pam_ok, ror_ok, rngs = [], [], []
        for pid, g in sub.groupby("Patient"):
            if g["SSP.PAM50"].notna().sum() >= 2:
                pam_ok.append(int(g["SSP.PAM50"].dropna().nunique() == 1))
            if g["ror_bin"].notna().sum() >= 2:
                ror_ok.append(int(g["ror_bin"].dropna().nunique() == 1))
            rn = g["ror_num"].dropna()
            if len(rn) >= 2:
                rngs.append(float(rn.max() - rn.min()))
        rep_res[label] = {
            "n_patients": int(len(pts)),
            "pam50_match": int(sum(pam_ok)), "pam50_eval": int(len(pam_ok)), "pam50_pct": round(sum(pam_ok)/len(pam_ok)*100.0, 1),
            "ror_bin_match": int(sum(ror_ok)), "ror_bin_eval": int(len(ror_ok)), "ror_bin_pct": round(sum(ror_ok)/len(ror_ok)*100.0, 1),
            "ror_range_median": round(float(np.median(rngs)), 1),
            "ror_range_iqr": [round(float(np.percentile(rngs, 25)), 1), round(float(np.percentile(rngs, 75)), 1)],
        }
    out["audit_scanb_replicates"] = rep_res

    # Audit-10: Minor numerical verifications
    diff_u = df_ror["ra_ror"] - df_ror["ssp_ror_num"]
    lumb_share = float(diff_u[df_ror["ssp_pam50"] == "LumB"].sum() / diff_u.sum() * 100.0)
    p_mp_ror = float(binomtest(1127, 1222, 0.5).pvalue)
    out["audit_minor_numerics"] = {
        "lumb_share_of_net_offset_pct": round(lumb_share, 2),
        "luma_share_of_net_offset_pct": round(float(diff_u[df_ror["ssp_pam50"] == "LumA"].sum() / diff_u.sum() * 100.0), 2),
        "luminal_intersection_rule": "Both official sspbc and frozen RA-SSC assigned LumA or LumB (1,339/1,586; excludes 4 sspbc-LumA tumors called Normal by RA-SSC out of 1,343 sspbc LumA+LumB)",
        "mp_vs_ror_exact_p": p_mp_ror,
        "mp_vs_ror_exact_p_fmt": f"{p_mp_ror:.2e}",
    }

    out_path = RES / "replicates_survival_audit_metrics.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("WROTE:", out_path)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
