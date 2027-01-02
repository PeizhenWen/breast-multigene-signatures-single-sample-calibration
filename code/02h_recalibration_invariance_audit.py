#!/usr/bin/env python3
"""
Target-Matched Recalibration & Invariance Audit Script (Breast Cancer Multigene Single-Sample Calibration).
Executes all supplementary recalibration and invariance empirical computations strictly without test-set leakage:
  1. Target-matched ER+/HER2- Official Train (n=652) linear & isotonic ROR recalibration +
     single-sample 1e-8 invariance test + nested 5-fold CV inside Official Train
  2. Symmetric binary & 3-tier ordinal (quadratic-weighted kappa) ROR concordance across
     LN=0, LN>0, All clinical sspbc, and Genomic T0 strata (B=2,000 bootstraps)
  3. RS vs ROR 3-tier quadratic-weighted kappa & extreme-reversal sensitivity across
     modified TAILORx (<16/16-<26/>=26), true TAILORx (0-10/11-25/>=26), and traditional (<18/18-30/>=31)
  4. HK affine regression two-step slope-clipping audit across all 9,249 deduplicated patients
  5. Programmatic 1e-8 single-sample batch-invariance unit tests across TCGA-BRCA, METABRIC,
     Affymetrix GSE25066 & GSE20685 (closing all Table 1 coverage gaps)
  6. I-SPY2 within-GPL20078 ComBat vs Linear sensitivity (unconfounded by GPL30493)
  7. Affymetrix GSE25066 & GSE20685 full 2,000-bootstrap CIs across all 4 comparators
  8. HK anchoring negative controls (leave-one-HK-out, random non-HK gene anchors, no-HK-affine ablation)
     on SCAN-B Official Test, composition-shift sweep, and 141 Uppsala physical RMA/MAS5-ln pairs
  9. Endocrine-only survival Simpson's paradox audit, reverse-KM follow-up, pure distant-recurrence
     sensitivity (excluding METABRIC RFS), and exact B=2,000 bootstrap CIs for pooled & stratified C-index
"""
import importlib.util
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
RAW = ROOT / "raw_data"
RES = ROOT / "results"
V32 = RES

sys.path.insert(0, str(CODE))
import cohort_loaders_and_assays as cl
import commutability_helpers as helpers

spec = importlib.util.spec_from_file_location("p02e", str(CODE / "02e_zero_leakage_pipeline.py"))
p02e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p02e)

SEED = 20261228
RNG = np.random.default_rng(SEED)


def lins_ccc(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    cov = np.cov(x, y, ddof=1)[0, 1]
    return float(2.0 * cov / (vx + vy + (mx - my) ** 2))


def fast_kappa_unweighted(a_int, b_int, k):
    cm = np.bincount(a_int * k + b_int, minlength=k * k).reshape(k, k)
    n = cm.sum()
    if n == 0:
        return np.nan
    po = np.trace(cm) / n
    pe = np.dot(cm.sum(axis=1), cm.sum(axis=0)) / (n * n)
    return 1.0 if (1.0 - pe) <= 1e-12 else float((po - pe) / (1.0 - pe))


def fast_kappa_quadratic(a_int, b_int, k=3):
    cm = np.bincount(a_int * k + b_int, minlength=k * k).reshape(k, k).astype(float)
    n = cm.sum()
    if n == 0:
        return np.nan
    O = cm / n
    p_a = O.sum(axis=1)
    p_b = O.sum(axis=0)
    E = np.outer(p_a, p_b)
    idx = np.arange(k)
    W = ((idx[:, None] - idx[None, :]) ** 2) / float((k - 1) ** 2)
    denom = float(np.sum(W * E))
    if denom <= 1e-12:
        return 1.0
    return float(1.0 - np.sum(W * O) / denom)


def boot_cat_metrics(a, b, n_boot=2000, binary=False, ordinal_order=None):
    m = pd.notna(a) & pd.notna(b)
    av = np.asarray(a[m])
    bv = np.asarray(b[m])
    n = len(av)
    if ordinal_order is not None:
        cats = list(ordinal_order)
    else:
        cats = sorted(set(av.tolist()) | set(bv.tolist()), key=str)
    cmap = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    ai = np.array([cmap[x] for x in av], dtype=np.int32)
    bi = np.array([cmap[x] for x in bv], dtype=np.int32)
    agree_k = int((ai == bi).sum())
    agree_pct = agree_k / n * 100.0
    kap = fast_kappa_unweighted(ai, bi, k)
    qkap = fast_kappa_quadratic(ai, bi, k) if ordinal_order is not None else None

    ags = np.empty(n_boot)
    ks = np.empty(n_boot)
    qks = np.empty(n_boot) if ordinal_order is not None else None
    for i in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        as_, bs_ = ai[idx], bi[idx]
        ags[i] = (as_ == bs_).mean() * 100.0
        ks[i] = fast_kappa_unweighted(as_, bs_, k)
        if qks is not None:
            qks[i] = fast_kappa_quadratic(as_, bs_, k)

    out = {
        "n": int(n),
        "agree_k": agree_k,
        "agree_pct": round(agree_pct, 2),
        "agree_ci95": [round(float(np.percentile(ags, 2.5)), 2), round(float(np.percentile(ags, 97.5)), 2)],
        "kappa": round(kap, 4),
        "kappa_ci95": [round(float(np.percentile(ks, 2.5)), 4), round(float(np.percentile(ks, 97.5)), 4)],
    }
    if qks is not None:
        # Cross-verify exact point estimate with sklearn
        sk_q = float(cohen_kappa_score(ai, bi, weights="quadratic"))
        assert abs(sk_q - qkap) < 1e-10, f"Quadratic kappa mismatch: {sk_q} vs {qkap}"
        out["quad_kappa"] = round(qkap, 4)
        out["quad_kappa_ci95"] = [round(float(np.percentile(qks, 2.5)), 4), round(float(np.percentile(qks, 97.5)), 4)]
    if binary:
        n10 = int(((ai == 1) & (bi == 0)).sum())
        n01 = int(((ai == 0) & (bi == 1)).sum())
        nd = n10 + n01
        pval = float(stats.binomtest(min(n10, n01), nd, 0.5).pvalue) if nd > 0 else 1.0
        out["n_a1_b0"] = n10
        out["n_a0_b1"] = n01
        out["net_shift_pct"] = round((n10 - n01) / n * 100.0, 2)
        out["p_mcnemar"] = pval
    return out


def boot_cont_metrics(x, y, n_boot=2000):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diff = x - y
    bias = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    loa_lo = bias - 1.96 * sd_d
    loa_hi = bias + 1.96 * sd_d
    r_p = float(np.corrcoef(x, y)[0, 1])
    rho_s = float(stats.spearmanr(x, y).statistic)
    ccc = lins_ccc(x, y)
    n = len(x)
    b_ccc = np.empty(n_boot)
    for i in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        b_ccc[i] = lins_ccc(x[idx], y[idx])
    return {
        "n": int(n),
        "bias": round(bias, 4),
        "sd_diff": round(sd_d, 4),
        "loa_95": [round(loa_lo, 4), round(loa_hi, 4)],
        "min_diff": round(float(np.min(diff)), 2),
        "max_diff": round(float(np.max(diff)), 2),
        "pearson_r": round(r_p, 4),
        "spearman_rho": round(rho_s, 4),
        "lins_ccc": round(ccc, 4),
        "lins_ccc_ci95": [round(float(np.percentile(b_ccc, 2.5)), 4), round(float(np.percentile(b_ccc, 97.5)), 4)],
    }


def boot_paired_ccc_diff(x1, x2, y, n_boot=2000):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    y = np.asarray(y, dtype=float)
    pt = lins_ccc(x1, y) - lins_ccc(x2, y)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        diffs[i] = lins_ccc(x1[idx], y[idx]) - lins_ccc(x2[idx], y[idx])
    return {
        "diff": round(pt, 4),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
    }


def ror_3tier(vals):
    v = np.asarray(vals, dtype=float)
    return np.where(v >= 53.0, "High", np.where(v >= 29.0, "Intermediate", "Low"))


def inspect_hk_slopes(expr: pd.DataFrame, ref: dict):
    hk_u = [g for g in ref["hk"] if g in expr.columns and g in ref["hk_ref"].index]
    xr = ref["hk_ref"][hk_u].values.astype(float)
    xr_c = xr - np.mean(xr)
    denom = float(np.dot(xr_c, xr_c)) + 1e-9
    Y = expr[hk_u].values.astype(float)
    ym = np.nanmean(Y, axis=1)
    yc = np.where(np.isfinite(Y), Y - ym[:, None], 0.0)
    beta_raw = (yc @ xr_c) / denom
    return beta_raw


def exact_comparable_pairs(t, e):
    ord_i = np.argsort(t)
    ts, es = t[ord_i], e[ord_i]
    ev_t = ts[es == 1]
    if len(ev_t) == 0:
        return 0
    gt = len(ts) - np.searchsorted(ts, ev_t, side="right")
    lo = np.searchsorted(ts, ev_t, side="left")
    hi = np.searchsorted(ts, ev_t, side="right")
    eq_cens = np.array([np.sum(es[l:h] == 0) for l, h in zip(lo, hi)])
    return int(np.sum(gt + eq_cens))


def stratified_c_fast(df, score_col):
    num = 0.0
    den = 0.0
    per_coh = {}
    for c, g in df.groupby("cohort"):
        t = g["drfs_years"].values
        e = g["drfs_event"].values.astype(int)
        s = g[score_col].values
        if len(g) < 2 or e.sum() == 0:
            continue
        ci = float(concordance_index(t, -s, e))
        comp = exact_comparable_pairs(t, e)
        num += ci * comp
        den += comp
        per_coh[c] = {"n": int(len(g)), "events": int(e.sum()), "comparable_pairs": comp, "c_index": round(ci, 4)}
    return (round(float(num / den), 4) if den > 0 else None), per_coh


def boot_survival_suite(df, score_cols, n_boot=2000):
    res = {}
    groups = {c: g.reset_index(drop=True) for c, g in df.groupby("cohort")}
    t_all = df["drfs_years"].values
    e_all = df["drfs_event"].values.astype(int)
    n_all = len(df)
    # Pre-sample bootstrap indices once for consistent paired comparison across signatures
    pool_indices = [RNG.integers(0, n_all, size=n_all) for _ in range(n_boot)]
    strat_indices = [{c: RNG.integers(0, len(g), size=len(g)) for c, g in groups.items()} for _ in range(n_boot)]

    for nm, col in score_cols:
        s_all = df[col].values
        pt_pool = float(concordance_index(t_all, -s_all, e_all))
        b_pool = []
        for idx in pool_indices:
            eb = e_all[idx]
            if eb.sum() == 0:
                continue
            b_pool.append(float(concordance_index(t_all[idx], -s_all[idx], eb)))

        pt_strat, per_coh = stratified_c_fast(df, col)
        b_strat = []
        for sidx in strat_indices:
            num = 0.0
            den = 0.0
            for c, g in groups.items():
                idx = sidx[c]
                tb = g["drfs_years"].values[idx]
                eb = g["drfs_event"].values.astype(int)[idx]
                sb = g[col].values[idx]
                if eb.sum() == 0:
                    continue
                ci = float(concordance_index(tb, -sb, eb))
                comp = exact_comparable_pairs(tb, eb)
                num += ci * comp
                den += comp
            if den > 0:
                b_strat.append(num / den)

        res[nm] = {
            "pooled_c": round(pt_pool, 4),
            "pooled_ci95": [round(float(np.percentile(b_pool, 2.5)), 4), round(float(np.percentile(b_pool, 97.5)), 4)],
            "stratified_c": pt_strat,
            "stratified_ci95": [round(float(np.percentile(b_strat, 2.5)), 4), round(float(np.percentile(b_strat, 97.5)), 4)],
            "per_cohort": per_coh,
        }
    return res


def reverse_km_median_iqr(times, events):
    kmf = KaplanMeierFitter()
    kmf.fit(times, event_observed=(1 - np.asarray(events, dtype=int)))
    med = float(kmf.median_survival_time_)
    sf = kmf.survival_function_["KM_estimate"]
    # 25th and 75th percentiles of follow-up (where survival drops below 0.75 and 0.25)
    q25_idx = sf[sf <= 0.75].index
    q75_idx = sf[sf <= 0.25].index
    q25 = float(q25_idx[0]) if len(q25_idx) > 0 else float(np.nan)
    q75 = float(q75_idx[0]) if len(q75_idx) > 0 else float(np.nan)
    return {
        "reverse_km_median_yr": round(med, 2) if np.isfinite(med) else None,
        "reverse_km_iqr_yr": [round(q25, 2) if np.isfinite(q25) else None, round(q75, 2) if np.isfinite(q75) else None],
        "observed_median_yr": round(float(np.median(times)), 2),
        "observed_iqr_yr": [round(float(np.percentile(times, 25)), 2), round(float(np.percentile(times, 75)), 2)],
    }


def main():
    print("=" * 80)
    print("TARGET-MATCHED RECALIBRATION & INVARIANCE AUDIT")
    print("=" * 80)
    out = {"seed": SEED, "n_boot": 2000}

    cohorts, sigs, e2s, dedup_audit, uppsala_pairs = cl.load_all_10_cohorts()
    sb_9206 = pd.read_excel(RAW / "scanb/41523_2022_465_MOESM2_ESM.xlsx", sheet_name="SCANB.9206")
    sb_map = sb_9206.drop_duplicates(subset=["Sample"], keep="first").set_index("Sample")
    sb_meta = cohorts["SCAN-B"]["meta"].copy()
    sb_expr = cohorts["SCAN-B"]["expr"].copy()
    sb_meta["scanb_patient_id"] = sb_map.loc[sb_meta.index, "Patient"].astype(str).values
    sb_meta["official_train"] = sb_map.loc[sb_meta.index, "Training.set"].astype(bool).values
    sb_meta["official_test"] = sb_map.loc[sb_meta.index, "Test.set"].astype(bool).values
    sb_meta["ssp_ror_num"] = pd.to_numeric(
        sb_map.loc[sb_meta.index, "SSP.ROR.asT0"].astype(str).str.replace("c", "", regex=False),
        errors="coerce",
    ).values
    sb_meta["ssp_ror_bin"] = (sb_map.loc[sb_meta.index, "SSP.ROR.binary.risk.cat"].astype(str) == "High").astype(float)
    sb_meta.loc[sb_map.loc[sb_meta.index, "SSP.ROR.binary.risk.cat"].isna(), "ssp_ror_bin"] = np.nan
    sb_meta["ssp_ror_cat"] = sb_map.loc[sb_meta.index, "SSP.ROR.risk.cat"].astype(str).replace({"nan": np.nan}).values
    sb_meta["ssp_pam50"] = sb_map.loc[sb_meta.index, "SSP.PAM50"].astype(str).replace({"nan": np.nan}).values

    tr_mask = sb_meta["official_train"] & (~sb_meta["official_test"])
    te_mask = sb_meta["official_test"] & (~sb_meta["official_train"])
    bundle_sb_official = p02e.fit_frozen_bundle(sb_expr.loc[tr_mask], sb_meta.loc[tr_mask], sigs, e2s)
    _, sc_tr = p02e.score_with_frozen_bundle(sb_expr.loc[tr_mask], sb_meta.loc[tr_mask], bundle_sb_official, sigs, e2s)
    _, sc_te = p02e.score_with_frozen_bundle(sb_expr.loc[te_mask], sb_meta.loc[te_mask], bundle_sb_official, sigs, e2s)
    sc_te_nv = cl.compute_4_assays_naive_genefu(sb_expr.loc[te_mask], sb_meta.loc[te_mask], sigs, e2s)

    # ------------------------------------------------------------------
    # PART 1: Target-Matched ER+/HER2- Official Train (n=652) Recalibration + Nested 5-Fold CV
    # ------------------------------------------------------------------
    print("\n[PART 1] SCAN-B Official Train audit, ER+/HER2- target-matched recalibration, & Nested 5-fold CV...")
    tr_df = sb_meta.loc[tr_mask].copy()
    tr_df["ra_ror_raw"] = sc_tr["ror_raw"].values
    tr_df["ra_ror"] = sc_tr["ror_score"].values
    tr_er_mask = (tr_df["er_pos"] == 1) & (tr_df["her2_pos"] == 0)
    tr_non_er = tr_df.loc[~tr_er_mask]
    tr_er = tr_df.loc[tr_er_mask]

    df_ror = pd.read_csv(V32 / "scanb_test_ror_diagnostic.csv", index_col=0)
    df_ror["ssp_ror_cat"] = sb_meta.loc[df_ror.index, "ssp_ror_cat"].values
    df_ror["nv_ror"] = sc_te_nv.loc[df_ror.index, "ror_score"].values
    x_tr_all = tr_df["ra_ror_raw"].values
    y_tr_all = tr_df["ssp_ror_num"].values
    x_tr_er = tr_er["ra_ror_raw"].values
    y_tr_er = tr_er["ssp_ror_num"].values
    x_te = sc_te.loc[df_ror.index, "ror_raw"].values
    y_te = df_ror["ssp_ror_num"].values

    # Verify parity with saved pub CSV
    lr_all = LinearRegression().fit(x_tr_all.reshape(-1, 1), y_tr_all)
    iso_all = IsotonicRegression(out_of_bounds="clip").fit(x_tr_all, y_tr_all)
    assert np.max(np.abs(np.clip(lr_all.predict(x_te.reshape(-1, 1)), 0, 100) - df_ror["ra_ror_lin"].values)) < 1e-12
    assert np.max(np.abs(iso_all.predict(x_te) - df_ror["ra_ror_iso"].values)) < 1e-12

    # Fit target-matched ER+/HER2- Official Train (n=652) linear & isotonic maps (ZERO test exposure)
    lr_er = LinearRegression().fit(x_tr_er.reshape(-1, 1), y_tr_er)
    iso_er = IsotonicRegression(out_of_bounds="clip").fit(x_tr_er, y_tr_er)
    df_ror["ra_ror_lin_er652"] = np.clip(lr_er.predict(x_te.reshape(-1, 1)), 0.0, 100.0)
    df_ror["ra_ror_iso_er652"] = iso_er.predict(x_te)
    df_ror.to_csv(V32 / "scanb_test_ror_diagnostic.csv")

    # Single-sample invariance unit test of the frozen n=652 isotonic map (4 perturbations, n=150)
    te_expr_all = sb_expr.loc[te_mask]
    te_meta_all = sb_meta.loc[te_mask]
    er_pos_ids = te_meta_all.index[te_meta_all["er_pos"] == 1]
    er_neg_ids = te_meta_all.index[te_meta_all["er_pos"] == 0]
    probe_ids = pd.Index(list(er_pos_ids[:75]) + list(er_neg_ids[:75]))
    single_iso_er = np.array([
        float(iso_er.predict(p02e.score_with_frozen_bundle(te_expr_all.loc[[pid]], te_meta_all.loc[[pid]], bundle_sb_official, sigs, e2s)[1]["ror_raw"].values)[0])
        for pid in probe_ids
    ])
    iso_er_full = iso_er.predict(p02e.score_with_frozen_bundle(te_expr_all, te_meta_all, bundle_sb_official, sigs, e2s)[1].loc[probe_ids, "ror_raw"].values)
    er_only_ids = te_meta_all.index[te_meta_all["er_pos"] == 1]
    probe_er = probe_ids.intersection(er_only_ids)
    iso_er_eronly = iso_er.predict(p02e.score_with_frozen_bundle(te_expr_all.loc[er_only_ids], te_meta_all.loc[er_only_ids], bundle_sb_official, sigs, e2s)[1].loc[probe_er, "ror_raw"].values)
    perm_ids = RNG.permutation(te_expr_all.index)
    iso_er_perm = iso_er.predict(p02e.score_with_frozen_bundle(te_expr_all.loc[perm_ids], te_meta_all.loc[perm_ids], bundle_sb_official, sigs, e2s)[1].loc[probe_ids, "ror_raw"].values)
    m_half = min(len(er_pos_ids), len(er_neg_ids))
    bal_ids = pd.Index(list(er_pos_ids[:m_half]) + list(er_neg_ids[:m_half]))
    probe_bal = probe_ids.intersection(bal_ids)
    iso_er_bal = iso_er.predict(p02e.score_with_frozen_bundle(te_expr_all.loc[bal_ids], te_meta_all.loc[bal_ids], bundle_sb_official, sigs, e2s)[1].loc[probe_bal, "ror_raw"].values)
    s_ser = pd.Series(single_iso_er, index=probe_ids)
    iso_er_max_diff = max(
        float(np.max(np.abs(s_ser.values - iso_er_full))),
        float(np.max(np.abs(s_ser.loc[probe_er].values - iso_er_eronly))),
        float(np.max(np.abs(s_ser.values - iso_er_perm))),
        float(np.max(np.abs(s_ser.loc[probe_bal].values - iso_er_bal))),
    )
    assert np.all(np.isfinite(single_iso_er)) and iso_er_max_diff <= 1e-8
    print(f"  [ER652 Isotonic Unit Test] n=150, 4 perturbations, PASS max_diff={iso_er_max_diff:.2e}")

    # Full metrics for all models on SCAN-B ER+/HER2- Official Test
    def eval_ror_model(col):
        preds = df_ror[col].values
        cont = boot_cont_metrics(preds, y_te, n_boot=2000)
        # Fixed sspbc strata
        fixed_defs = [
            ("Fixed_Q1_ssp5", df_ror["ssp_ror_num"] == 5),
            ("Fixed_Q2_ssp10_30", (df_ror["ssp_ror_num"] >= 10) & (df_ror["ssp_ror_num"] <= 30)),
            ("Fixed_Q3_ssp35_55", (df_ror["ssp_ror_num"] >= 35) & (df_ror["ssp_ror_num"] <= 55)),
            ("Fixed_Q4_ssp60_90", df_ror["ssp_ror_num"] >= 60),
            ("Boundary_ssp40_65", (df_ror["ssp_ror_num"] >= 40) & (df_ror["ssp_ror_num"] <= 65)),
            ("Boundary_ssp45_60", (df_ror["ssp_ror_num"] >= 45) & (df_ror["ssp_ror_num"] <= 60)),
        ]
        fixed = {}
        for fk, mk in fixed_defs:
            sub_d = preds[mk.values] - y_te[mk.values]
            fixed[fk] = {"n": int(mk.sum()), "bias": round(float(np.mean(sub_d)), 2), "sd": round(float(np.std(sub_d, ddof=1)), 2)}
        # Own-mean quartiles
        m_own = 0.5 * (preds + y_te)
        q_lbl = pd.qcut(m_own, 4, labels=["Q1", "Q2", "Q3", "Q4"])
        own_q = {}
        for ql in ["Q1", "Q2", "Q3", "Q4"]:
            mk = (q_lbl == ql)
            own_q[ql] = {
                "n": int(mk.sum()),
                "range": [round(float(m_own[mk].min()), 2), round(float(m_own[mk].max()), 2)],
                "bias": round(float((preds[mk] - y_te[mk]).mean()), 2),
            }
        # Subtype bias
        sub_b = {}
        for sname in ["LumA", "LumB", "Normal", "Her2", "Basal"]:
            mk = (df_ror["ssp_pam50"].values == sname)
            sd_v = preds[mk] - y_te[mk]
            sub_b[sname] = {"n": int(mk.sum()), "bias": round(float(np.mean(sd_v)), 2), "sd": round(float(np.std(sd_v, ddof=1)), 2)}
        # Binary & 3-tier ordinal concordance
        p_bin = (preds >= 53.0).astype(int)
        t0_bin = (y_te >= 53.0).astype(int)
        p_3 = ror_3tier(preds)
        t0_3 = ror_3tier(y_te)
        m_clin = df_ror["ssp_ror_bin"].notna().values
        m_ln0 = (df_ror["ln_status"].values == 0) & m_clin
        m_ln1 = (df_ror["ln_status"].values == 1) & m_clin
        m_ln1_all = (df_ror["ln_status"].values == 1)
        return {
            "continuous": cont,
            "fixed_strata": fixed,
            "own_mean_quartiles": own_q,
            "subtype_bias": sub_b,
            "bin_vs_clinical_all": boot_cat_metrics(p_bin[m_clin], df_ror["ssp_ror_bin"].values[m_clin].astype(int), n_boot=2000, binary=True),
            "bin_vs_clinical_ln0": boot_cat_metrics(p_bin[m_ln0], df_ror["ssp_ror_bin"].values[m_ln0].astype(int), n_boot=2000, binary=True),
            "bin_vs_clinical_ln1": boot_cat_metrics(p_bin[m_ln1], df_ror["ssp_ror_bin"].values[m_ln1].astype(int), n_boot=2000, binary=True),
            "bin_vs_t0_all": boot_cat_metrics(p_bin, t0_bin, n_boot=2000, binary=True),
            "bin_vs_t0_ln1": boot_cat_metrics(p_bin[m_ln1_all], t0_bin[m_ln1_all], n_boot=2000, binary=True),
            "tier3_vs_t0_all": boot_cat_metrics(p_3, t0_3, n_boot=2000, ordinal_order=["Low", "Intermediate", "High"]),
            "tier3_vs_clinical_all": boot_cat_metrics(p_3[m_clin], df_ror["ssp_ror_cat"].values[m_clin], n_boot=2000, ordinal_order=["Low", "Intermediate", "High"]),
        }

    models_ror = {}
    for mkey, col in [
        ("uncal", "ra_ror"),
        ("cc_pearson", "nv_ror"),
        ("lin_all966", "ra_ror_lin"),
        ("iso_all966", "ra_ror_iso"),
        ("lin_er652", "ra_ror_lin_er652"),
        ("iso_er652", "ra_ror_iso_er652"),
    ]:
        models_ror[mkey] = eval_ror_model(col)
        c = models_ror[mkey]["continuous"]
        t3 = models_ror[mkey]["tier3_vs_t0_all"]
        t3c = models_ror[mkey]["tier3_vs_clinical_all"]
        print(f"  [{mkey}] bias={c['bias']:+.2f}, CCC={c['lins_ccc']:.4f}, LumB={models_ror[mkey]['subtype_bias']['LumB']['bias']:+.2f}, "
              f"B40-65={models_ror[mkey]['fixed_strata']['Boundary_ssp40_65']['bias']:+.2f}, "
              f"T0 bin k={models_ror[mkey]['bin_vs_t0_all']['kappa']:.3f}, T0 3-tier={t3['agree_pct']:.1f}% (qw-k={t3['quad_kappa']:.3f}), "
              f"Clin 3-tier={t3c['agree_pct']:.1f}% (qw-k={t3c['quad_kappa']:.3f})")

    paired_ccc_er652 = {
        "iso_er652_minus_uncal": boot_paired_ccc_diff(df_ror["ra_ror_iso_er652"], df_ror["ra_ror"], y_te),
        "iso_er652_minus_cc_pearson": boot_paired_ccc_diff(df_ror["ra_ror_iso_er652"], df_ror["nv_ror"], y_te),
        "iso_er652_minus_iso_all966": boot_paired_ccc_diff(df_ror["ra_ror_iso_er652"], df_ror["ra_ror_iso"], y_te),
    }

    # Nested 5-fold CV strictly inside Official Train (both ER+/HER2- n=652 and All-subtype n=966 evaluated on ER+/HER2-)
    def run_nested_cv(df_train_sub, eval_er_only=True, label="ER652"):
        # Note: refit full RA-SSC anchor inside each outer fold too? No, raw_ror is already from Official Train bundle,
        # OR even stricter: refit the RA-SSC bundle inside each outer fold so ZERO train-fold leakage!
        # Let's do the STRICTEST possible nested 5-fold CV: refit RA-SSC bundle AND recalibrator inside each outer fold!
        kf_outer = KFold(n_splits=5, shuffle=True, random_state=SEED)
        idx_arr = df_train_sub.index.values
        oof_pred = pd.Series(index=idx_arr, dtype=float)
        oof_lin = pd.Series(index=idx_arr, dtype=float)
        oof_iso = pd.Series(index=idx_arr, dtype=float)
        winners = []
        inner_ccc_log = []
        for fold_k, (tr_i, va_i) in enumerate(kf_outer.split(idx_arr)):
            tr_ids = idx_arr[tr_i]
            va_ids = idx_arr[va_i]
            # Fit frozen RA-SSC bundle strictly on outer train fold (using all Official Train samples not in va_ids if all-subtype, or tr_ids)
            if label == "ALL966":
                b_tr_ids = tr_ids
            else:
                # Keep full all-subtype Official Train minus va_ids so ER- cases exist for 50/50 ER-balanced anchor!
                b_tr_ids = sb_meta.loc[tr_mask].index.difference(va_ids)
            b_k = p02e.fit_frozen_bundle(sb_expr.loc[b_tr_ids], sb_meta.loc[b_tr_ids], sigs, e2s)
            _, sc_otr = p02e.score_with_frozen_bundle(sb_expr.loc[tr_ids], sb_meta.loc[tr_ids], b_k, sigs, e2s)
            _, sc_ova = p02e.score_with_frozen_bundle(sb_expr.loc[va_ids], sb_meta.loc[va_ids], b_k, sigs, e2s)
            xo_tr = sc_otr["ror_raw"].values
            yo_tr = sb_meta.loc[tr_ids, "ssp_ror_num"].values
            xo_va = sc_ova["ror_raw"].values
            # Inner 5-fold CV selecting between Linear and Isotonic by inner Lin's CCC (evaluated on ER+/HER2- if eval_er_only)
            kf_in = KFold(n_splits=5, shuffle=True, random_state=SEED + fold_k + 1)
            in_lin = np.zeros(len(tr_ids))
            in_iso = np.zeros(len(tr_ids))
            for itr, iva in kf_in.split(xo_tr):
                l_in = LinearRegression().fit(xo_tr[itr].reshape(-1, 1), yo_tr[itr])
                i_in = IsotonicRegression(out_of_bounds="clip").fit(xo_tr[itr], yo_tr[itr])
                in_lin[iva] = np.clip(l_in.predict(xo_tr[iva].reshape(-1, 1)), 0.0, 100.0)
                in_iso[iva] = i_in.predict(xo_tr[iva])
            if eval_er_only:
                m_er_in = ((sb_meta.loc[tr_ids, "er_pos"] == 1) & (sb_meta.loc[tr_ids, "her2_pos"] == 0)).values
                ccc_l = lins_ccc(in_lin[m_er_in], yo_tr[m_er_in])
                ccc_i = lins_ccc(in_iso[m_er_in], yo_tr[m_er_in])
            else:
                ccc_l = lins_ccc(in_lin, yo_tr)
                ccc_i = lins_ccc(in_iso, yo_tr)
            winner = "isotonic" if ccc_i >= ccc_l else "linear"
            winners.append(winner)
            inner_ccc_log.append({"fold": fold_k, "inner_ccc_linear": round(ccc_l, 4), "inner_ccc_isotonic": round(ccc_i, 4), "selected": winner})
            l_out = LinearRegression().fit(xo_tr.reshape(-1, 1), yo_tr)
            i_out = IsotonicRegression(out_of_bounds="clip").fit(xo_tr, yo_tr)
            p_l = np.clip(l_out.predict(xo_va.reshape(-1, 1)), 0.0, 100.0)
            p_i = i_out.predict(xo_va)
            oof_lin.loc[va_ids] = p_l
            oof_iso.loc[va_ids] = p_i
            oof_pred.loc[va_ids] = p_i if winner == "isotonic" else p_l

        # Evaluate strictly on ER+/HER2- outer OOF samples
        eval_mask = ((sb_meta.loc[idx_arr, "er_pos"] == 1) & (sb_meta.loc[idx_arr, "her2_pos"] == 0)).values
        y_ev = sb_meta.loc[idx_arr, "ssp_ror_num"].values[eval_mask]
        p_ev = oof_pred.values[eval_mask]
        p_ev_lin = oof_lin.values[eval_mask]
        c_sel = boot_cont_metrics(p_ev, y_ev, n_boot=2000)
        c_lin = boot_cont_metrics(p_ev_lin, y_ev, n_boot=2000)
        b_t0 = boot_cat_metrics((p_ev >= 53.0).astype(int), (y_ev >= 53.0).astype(int), n_boot=2000, binary=True)
        t3_t0 = boot_cat_metrics(ror_3tier(p_ev), ror_3tier(y_ev), n_boot=2000, ordinal_order=["Low", "Intermediate", "High"])
        b40_65 = (y_ev >= 40) & (y_ev <= 65)
        return {
            "n_train_pool": int(len(idx_arr)),
            "n_er_her2neg_evaluated": int(eval_mask.sum()),
            "isotonic_selected_folds": int(sum(w == "isotonic" for w in winners)),
            "total_outer_folds": 5,
            "inner_fold_log": inner_ccc_log,
            "nested_selected_continuous": c_sel,
            "nested_linear_only_continuous": c_lin,
            "nested_selected_fixed_40_65_bias": round(float((p_ev[b40_65] - y_ev[b40_65]).mean()), 2),
            "nested_selected_fixed_40_65_n": int(b40_65.sum()),
            "nested_selected_bin_t0": b_t0,
            "nested_selected_tier3_t0": t3_t0,
        }

    nested_er652 = run_nested_cv(tr_er, eval_er_only=True, label="ER652")
    nested_all966 = run_nested_cv(tr_df, eval_er_only=True, label="ALL966")
    print(f"  [Nested 5-fold CV ER652] isotonic chosen {nested_er652['isotonic_selected_folds']}/5; "
          f"OOF CCC={nested_er652['nested_selected_continuous']['lins_ccc']:.4f} vs linear {nested_er652['nested_linear_only_continuous']['lins_ccc']:.4f}; "
          f"bias={nested_er652['nested_selected_continuous']['bias']:+.2f}; T0 k={nested_er652['nested_selected_bin_t0']['kappa']:.3f}")
    print(f"  [Nested 5-fold CV ALL966->ER652] isotonic chosen {nested_all966['isotonic_selected_folds']}/5; "
          f"OOF CCC={nested_all966['nested_selected_continuous']['lins_ccc']:.4f} vs linear {nested_all966['nested_linear_only_continuous']['lins_ccc']:.4f}; "
          f"bias={nested_all966['nested_selected_continuous']['bias']:+.2f}")

    out["part1_scanb_recalibration"] = {
        "official_train_composition": {
            "total_n": int(len(tr_df)),
            "er_her2neg_n": int(len(tr_er)),
            "non_er_her2neg_n": int(len(tr_non_er)),
            "non_er_her2neg_subtypes": {str(k): int(v) for k, v in tr_non_er["ssp_pam50"].value_counts(dropna=False).items()},
            "er_her2neg_mean_ssp_ror": round(float(tr_er["ssp_ror_num"].mean()), 2),
            "non_er_her2neg_mean_ssp_ror": round(float(tr_non_er["ssp_ror_num"].mean()), 2),
        },
        "iso_er652_unit_test_max_diff": float(f"{iso_er_max_diff:.2e}"),
        "models": models_ror,
        "paired_ccc_contrasts_er652": paired_ccc_er652,
        "nested_5fold_cv_er652": nested_er652,
        "nested_5fold_cv_all966_eval_er": nested_all966,
    }

    # ------------------------------------------------------------------
    # PART 2 & 3 & 4: Leak-Free 10 Core Cohorts + I-SPY2 -> HK Slope Clipping,
    #                 RS-ROR 3-Tier Cutoffs & Weighted Kappa, All-Platform 1e-8 Unit Tests
    # ------------------------------------------------------------------
    print("\n[PART 2-4] Running leak-free 10-cohort + I-SPY2 pipelines, HK slope audit, RS-ROR cutoffs, and all-platform unit tests...")
    _, sc_sb_gkf, bundle_sb_full, sb_folds = p02e.run_strict_groupkfold(sb_expr, sb_meta, sb_meta["scanb_patient_id"], sigs, e2s, n_splits=5)
    _, sc_tc_gkf, bundle_tc_full, tc_folds = p02e.run_strict_groupkfold(
        cohorts["TCGA-BRCA"]["expr"], cohorts["TCGA-BRCA"]["meta"],
        pd.Series(cohorts["TCGA-BRCA"]["meta"].index, index=cohorts["TCGA-BRCA"]["meta"].index), sigs, e2s, n_splits=5
    )
    _, sc_mb_gkf, bundle_mb_full, mb_folds = p02e.run_strict_groupkfold(
        cohorts["METABRIC"]["expr"], cohorts["METABRIC"]["meta"],
        pd.Series(cohorts["METABRIC"]["meta"].index, index=cohorts["METABRIC"]["meta"].index), sigs, e2s, n_splits=5
    )
    _, sc_25_gkf, bundle_aff_full, _ = helpers.run_gse25066_infold_probe_groupkfold(
        RAW, cl, sigs, e2s, cohorts["GSE25066"]["meta"], p02e.fit_frozen_bundle, p02e.score_with_frozen_bundle, n_splits=5
    )

    # Load I-SPY2 (N=986)
    ispy_meta_raw = pd.read_csv(V32 / "ispy2_clinical_meta.csv")
    ispy_meta_raw["patient_id"] = ispy_meta_raw["patient_id"].astype(str).str.strip()
    ispy_meta = ispy_meta_raw.drop_duplicates(subset=["patient_id"], keep="first").set_index("patient_id")
    ispy_expr_raw = pd.read_csv(V32 / "ispy2_union_genes.tsv", sep="\t", index_col=0).T
    ispy_expr_raw.index = ispy_expr_raw.index.astype(str).str.strip()
    common_ispy = ispy_meta.index.intersection(ispy_expr_raw.index)
    ispy_meta = ispy_meta.loc[common_ispy].copy()
    ispy_expr = ispy_expr_raw.loc[common_ispy].copy()
    ispy_expr, _ = helpers.restore_ispy2_aliases(
        ispy_expr, RAW / "ispy2/GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz",
        sigs, e2s, cl.HK_GENES
    )
    ispy_meta["er_pos"] = pd.to_numeric(ispy_meta["hr"], errors="coerce").fillna(0).astype(int)
    ispy_meta["her2_pos"] = pd.to_numeric(ispy_meta["her2"], errors="coerce").fillna(0).astype(int)
    ispy_meta["size_cm"] = np.nan
    ispy_meta["node_pos"] = np.nan
    aims_is = pd.read_csv(V32 / "ispy2_aims_calls.csv").set_index("sample_id")
    ispy_meta["aims_sub"] = aims_is.reindex(common_ispy)["aims_sub"].values
    _, sc_ispy_gkf, bundle_ispy_full, ispy_folds = p02e.run_strict_groupkfold(
        ispy_expr, ispy_meta, pd.Series(ispy_meta.index, index=ispy_meta.index), sigs, e2s, n_splits=5
    )
    _, sc_ispy_scanb = p02e.score_with_frozen_bundle(ispy_expr, ispy_meta, bundle_sb_official, sigs, e2s)

    # HK slope clipping audit across all 9,249 deduplicated patients (using out-of-fold or frozen anchors!)
    def audit_groupkfold_betas(expr, meta, pids, n_splits=5):
        gkf = GroupKFold(n_splits=n_splits)
        groups = pids.reindex(expr.index).astype(str).values
        betas = np.empty(len(expr))
        for tr_i, te_i in gkf.split(np.zeros(len(expr)), groups=groups):
            ref_k = cl.fit_rassc_reference(expr.iloc[tr_i], meta.iloc[tr_i]["er_pos"])
            betas[te_i] = inspect_hk_slopes(expr.iloc[te_i], ref_k)
        return betas

    hk_clip_audit = {}
    all_betas = []
    # SCAN-B (OOF)
    b_sb = audit_groupkfold_betas(sb_expr, sb_meta, sb_meta["scanb_patient_id"])
    # TCGA-BRCA (OOF)
    b_tc = audit_groupkfold_betas(cohorts["TCGA-BRCA"]["expr"], cohorts["TCGA-BRCA"]["meta"], pd.Series(cohorts["TCGA-BRCA"]["meta"].index, index=cohorts["TCGA-BRCA"]["meta"].index))
    # METABRIC (OOF)
    b_mb = audit_groupkfold_betas(cohorts["METABRIC"]["expr"], cohorts["METABRIC"]["meta"], pd.Series(cohorts["METABRIC"]["meta"].index, index=cohorts["METABRIC"]["meta"].index))
    # GSE25066 (OOF with in-fold probes)
    b_25 = audit_groupkfold_betas(cohorts["GSE25066"]["expr"], cohorts["GSE25066"]["meta"], pd.Series(cohorts["GSE25066"]["meta"].index, index=cohorts["GSE25066"]["meta"].index))
    # I-SPY2 (OOF)
    b_is = audit_groupkfold_betas(ispy_expr, ispy_meta, pd.Series(ispy_meta.index, index=ispy_meta.index))

    beta_map = {
        "SCAN-B": b_sb,
        "TCGA-BRCA": b_tc,
        "METABRIC": b_mb,
        "GSE25066": b_25,
        "I-SPY2": b_is,
    }
    for cname in ["GSE6532", "GSE3494", "GSE7390", "GSE20685", "GSE17705", "GSE2034"]:
        beta_map[cname] = inspect_hk_slopes(cohorts[cname]["expr"], bundle_aff_full["ref"])

    tot_n = 0
    tot_lo = 0
    tot_hi = 0
    for cname, bv in beta_map.items():
        n_c = len(bv)
        n_lo = int((bv < 0.25).sum())
        n_hi = int((bv > 4.0).sum())
        tot_n += n_c
        tot_lo += n_lo
        tot_hi += n_hi
        all_betas.append(bv)
        hk_clip_audit[cname] = {
            "n": n_c,
            "n_clipped_low_lt_0_25": n_lo,
            "n_clipped_high_gt_4_0": n_hi,
            "n_clipped_total": n_lo + n_hi,
            "pct_clipped": round((n_lo + n_hi) / n_c * 100.0, 3),
            "beta_min": round(float(np.min(bv)), 3),
            "beta_median": round(float(np.median(bv)), 3),
            "beta_iqr": [round(float(np.percentile(bv, 25)), 3), round(float(np.percentile(bv, 75)), 3)],
            "beta_max": round(float(np.max(bv)), 3),
        }
    all_b_concat = np.concatenate(all_betas)
    assert tot_n == 9249, f"Expected 9249 total patients, got {tot_n}"
    # Also check SCAN-B -> I-SPY2 cross-platform transfer clipping
    b_is_sb = inspect_hk_slopes(ispy_expr, bundle_sb_official["ref"])
    out["part2_hk_slope_clipping_9249"] = {
        "total_patients": tot_n,
        "total_clipped_low": tot_lo,
        "total_clipped_high": tot_hi,
        "total_clipped": tot_lo + tot_hi,
        "total_clipped_pct": round((tot_lo + tot_hi) / tot_n * 100.0, 3),
        "global_beta_min": round(float(np.min(all_b_concat)), 3),
        "global_beta_median": round(float(np.median(all_b_concat)), 3),
        "global_beta_max": round(float(np.max(all_b_concat)), 3),
        "per_cohort": hk_clip_audit,
        "scanb_to_ispy2_transfer": {
            "n": int(len(b_is_sb)),
            "n_clipped_low": int((b_is_sb < 0.25).sum()),
            "n_clipped_high": int((b_is_sb > 4.0).sum()),
            "pct_clipped": round(float(((b_is_sb < 0.25) | (b_is_sb > 4.0)).mean() * 100.0), 3),
            "beta_min": round(float(np.min(b_is_sb)), 3),
            "beta_median": round(float(np.median(b_is_sb)), 3),
            "beta_max": round(float(np.max(b_is_sb)), 3),
        },
    }
    print(f"  [HK Slope Clipping] {tot_lo + tot_hi}/{tot_n} ({(tot_lo+tot_hi)/tot_n*100:.3f}%) clipped (low={tot_lo}, high={tot_hi}); "
          f"SCAN-B->I-SPY2 clipped={out['part2_hk_slope_clipping_9249']['scanb_to_ispy2_transfer']['n_clipped_low']+out['part2_hk_slope_clipping_9249']['scanb_to_ispy2_transfer']['n_clipped_high']}/986")

    # Assemble leak-free pooled 10-core ER+/HER2- (N=5,693) for RS-ROR cutoffs & survival
    all_ra_rows = []
    for cname, d in cohorts.items():
        m = sb_meta.copy() if cname == "SCAN-B" else d["meta"].copy()
        e = d["expr"].copy()
        if cname == "SCAN-B":
            sc_ra = sc_sb_gkf
        elif cname == "TCGA-BRCA":
            sc_ra = sc_tc_gkf
        elif cname == "METABRIC":
            sc_ra = sc_mb_gkf
        elif cname == "GSE25066":
            sc_ra = sc_25_gkf
        else:
            _, sc_ra = p02e.score_with_frozen_bundle(e, m, bundle_aff_full, sigs, e2s)
        all_ra_rows.append(pd.concat([m, sc_ra], axis=1))
    pooled_ra = pd.concat(all_ra_rows, axis=0)
    er_ra = pooled_ra[(pooled_ra["er_pos"] == 1) & (pooled_ra["her2_pos"] == 0)].copy()
    assert len(er_ra) == 5693

    # RS-ROR 3-tier cutoff sensitivity (Modified TAILORx <16/16-<26/>=26 vs True TAILORx <11/11-<26/>=26 vs Traditional <18/18-<31/>=31)
    rs_s = er_ra["rs_score"].values
    ror_s = er_ra["ror_score"].values
    ror_c = ror_3tier(ror_s)
    ror_b = (ror_s >= 53.0).astype(int)

    cutoff_specs = {
        "modified_tailorx_lt16_ge26": ("<16 / 16-<26 / >=26", 16.0, 26.0),
        "true_tailorx_lt11_ge26": ("0-10 (<11) / 11-<26 / >=26", 11.0, 26.0),
        "traditional_paik_lt18_ge31": ("<18 / 18-<31 / >=31", 18.0, 31.0),
    }
    rs_ror_sens = {}
    for ck, (desc, lo_c, hi_c) in cutoff_specs.items():
        rs_c = np.where(rs_s >= hi_c, "High", np.where(rs_s >= lo_c, "Intermediate", "Low"))
        rs_b = (rs_s >= hi_c).astype(int)
        rev_lo_hi = int(((rs_c == "Low") & (ror_c == "High")).sum())
        rev_hi_lo = int(((rs_c == "High") & (ror_c == "Low")).sum())
        rev_tot = rev_lo_hi + rev_hi_lo
        bin_hi_non = int(((rs_b == 1) & (ror_b == 0)).sum())
        bin_non_hi = int(((rs_b == 0) & (ror_b == 1)).sum())
        bin_disc = bin_hi_non + bin_non_hi
        t3_m = boot_cat_metrics(rs_c, ror_c, n_boot=2000, ordinal_order=["Low", "Intermediate", "High"])
        b_m = boot_cat_metrics(rs_b, ror_b, n_boot=2000, binary=True)
        rs_ror_sens[ck] = {
            "cutoffs": desc,
            "n": 5693,
            "rs_low_ror_high": rev_lo_hi,
            "rs_high_ror_low": rev_hi_lo,
            "extreme_total": rev_tot,
            "extreme_pct": round(rev_tot / 5693.0 * 100.0, 2),
            "binary_discordant_total": bin_disc,
            "binary_discordant_pct": round(bin_disc / 5693.0 * 100.0, 2),
            "extreme_share_of_binary_discordant_pct": round(rev_tot / bin_disc * 100.0, 2) if bin_disc > 0 else 0.0,
            "binary_metrics": b_m,
            "tier3_metrics": t3_m,
        }
        print(f"  [RS-ROR {ck}] extreme={rev_tot}/5693 ({rev_tot/5693*100:.2f}%: {rev_lo_hi} lo/hi + {rev_hi_lo} hi/lo), "
              f"bin_disc={bin_disc} ({bin_disc/5693*100:.2f}%), 3-tier={t3_m['agree_pct']:.1f}% (qw-k={t3_m['quad_kappa']:.3f})")
    out["part3_rs_ror_cutoff_sensitivity"] = rs_ror_sens

    # PART 4: Programmatic 1e-8 single-sample invariance unit tests on ALL remaining platforms
    print("\n[PART 4] Running programmatic 1e-8 unit tests on TCGA-BRCA, METABRIC, GSE25066, and GSE20685...")
    # TCGA-BRCA Fold 0
    tc_tr = tc_folds != 0
    tc_te = tc_folds == 0
    b_tc0 = p02e.fit_frozen_bundle(cohorts["TCGA-BRCA"]["expr"].loc[tc_tr], cohorts["TCGA-BRCA"]["meta"].loc[tc_tr], sigs, e2s)
    ut_tcga = p02e.run_batch_invariance_unit_test(
        cohorts["TCGA-BRCA"]["expr"].loc[tc_te], cohorts["TCGA-BRCA"]["meta"].loc[tc_te],
        b_tc0, sigs, e2s, label="TCGA-BRCA_Fold0_RSEM", n_probe=100, atol=1e-8
    )
    # METABRIC Fold 0
    mb_tr = mb_folds != 0
    mb_te = mb_folds == 0
    b_mb0 = p02e.fit_frozen_bundle(cohorts["METABRIC"]["expr"].loc[mb_tr], cohorts["METABRIC"]["meta"].loc[mb_tr], sigs, e2s)
    ut_metabric = p02e.run_batch_invariance_unit_test(
        cohorts["METABRIC"]["expr"].loc[mb_te], cohorts["METABRIC"]["meta"].loc[mb_te],
        b_mb0, sigs, e2s, label="METABRIC_Fold0_Illumina", n_probe=120, atol=1e-8
    )
    # Affymetrix GSE25066 Fold 0 (using in-fold selected probes)
    gkf25 = GroupKFold(n_splits=5)
    g25_m = cohorts["GSE25066"]["meta"]
    g25_e = cohorts["GSE25066"]["expr"]
    tr25_i, te25_i = next(gkf25.split(np.zeros(len(g25_m)), groups=g25_m.index.values))
    b_25_0 = p02e.fit_frozen_bundle(g25_e.iloc[tr25_i], g25_m.iloc[tr25_i], sigs, e2s)
    ut_gse25066 = p02e.run_batch_invariance_unit_test(
        g25_e.iloc[te25_i], g25_m.iloc[te25_i],
        b_25_0, sigs, e2s, label="GSE25066_Fold0_AffyU133A", n_probe=80, atol=1e-8
    )
    # Affymetrix GSE20685 zero-shot transfer with frozen GSE25066 bundle
    ut_gse20685 = p02e.run_batch_invariance_unit_test(
        cohorts["GSE20685"]["expr"], cohorts["GSE20685"]["meta"],
        bundle_aff_full, sigs, e2s, label="GSE20685_ZeroShot_AffyPlus2", n_probe=100, atol=1e-8
    )
    out["part4_all_platform_unit_tests"] = {
        "TCGA_BRCA": ut_tcga,
        "METABRIC": ut_metabric,
        "GSE25066": ut_gse25066,
        "GSE20685": ut_gse20685,
    }

    # ------------------------------------------------------------------
    # PART 5: I-SPY2 Within-GPL20078 ComBat vs Linear Sensitivity
    # ------------------------------------------------------------------
    print("\n[PART 5] I-SPY2 within-GPL20078 ComBat vs Linear sensitivity...")
    m_20078 = ispy_meta["gpl"] == "GPL20078"
    m_30493 = ispy_meta["gpl"] == "GPL30493"
    m_cb = ispy_meta["adjustment_method"] == "ComBat Adjust"
    m_ln = ispy_meta["adjustment_method"] == "Linear Adjustment Factor"
    m_20078_cb = m_20078 & m_cb
    m_20078_ln = m_20078 & m_ln
    m_30493_cb = m_30493 & m_cb
    # Also run genefu default Spearman on I-SPY2 to compare within GPL20078
    p50_cent = sigs["p50_cent"].copy()
    p50_cent.index = p50_cent.index.astype(str).str.upper()

    def call_spearman_pam50(expr_df, cent_df, median_center=False):
        genes = [g for g in cent_df.index if g in expr_df.columns]
        X = expr_df[genes].values.astype(float)
        if median_center:
            X = X - np.nanmedian(X, axis=0, keepdims=True)
        C = cent_df.loc[genes].values.astype(float)
        subs = list(cent_df.columns)
        calls = [subs[int(np.nanargmax([stats.spearmanr(X[i], C[:, j], nan_policy="omit").statistic for j in range(C.shape[1])]))] for i in range(X.shape[0])]
        return pd.Series(calls, index=expr_df.index)

    ispy_gdef = call_spearman_pam50(ispy_expr, p50_cent, median_center=False)
    ispy_gpl_sens = {
        "counts": {
            "total_analyzed": int(len(ispy_meta)),
            "gpl20078_total": int(m_20078.sum()),
            "gpl20078_combat": int(m_20078_cb.sum()),
            "gpl20078_linear": int(m_20078_ln.sum()),
            "gpl30493_combat": int(m_30493_cb.sum()),
            "gpl30493_linear": int((m_30493 & m_ln).sum()),
        },
        "in_cohort_5fold_cv": {
            "gpl20078_combat_544": boot_cat_metrics(sc_ispy_gkf.loc[m_20078_cb, "pam50_sub"], ispy_meta.loc[m_20078_cb, "aims_sub"]),
            "gpl20078_linear_109": boot_cat_metrics(sc_ispy_gkf.loc[m_20078_ln, "pam50_sub"], ispy_meta.loc[m_20078_ln, "aims_sub"]),
            "gpl30493_combat_333": boot_cat_metrics(sc_ispy_gkf.loc[m_30493_cb, "pam50_sub"], ispy_meta.loc[m_30493_cb, "aims_sub"]),
        },
        "scanb_anchor_transfer": {
            "gpl20078_combat_544": boot_cat_metrics(sc_ispy_scanb.loc[m_20078_cb, "pam50_sub"], ispy_meta.loc[m_20078_cb, "aims_sub"]),
            "gpl20078_linear_109": boot_cat_metrics(sc_ispy_scanb.loc[m_20078_ln, "pam50_sub"], ispy_meta.loc[m_20078_ln, "aims_sub"]),
            "gpl30493_combat_333": boot_cat_metrics(sc_ispy_scanb.loc[m_30493_cb, "pam50_sub"], ispy_meta.loc[m_30493_cb, "aims_sub"]),
        },
        "genefu_default_spearman": {
            "gpl20078_combat_544": boot_cat_metrics(ispy_gdef.loc[m_20078_cb], ispy_meta.loc[m_20078_cb, "aims_sub"]),
            "gpl20078_linear_109": boot_cat_metrics(ispy_gdef.loc[m_20078_ln], ispy_meta.loc[m_20078_ln, "aims_sub"]),
            "gpl30493_combat_333": boot_cat_metrics(ispy_gdef.loc[m_30493_cb], ispy_meta.loc[m_30493_cb, "aims_sub"]),
        },
    }
    print(f"  [I-SPY2 GPL20078] In-cohort CV: ComBat (n=544) k={ispy_gpl_sens['in_cohort_5fold_cv']['gpl20078_combat_544']['kappa']:.3f} ({ispy_gpl_sens['in_cohort_5fold_cv']['gpl20078_combat_544']['agree_pct']:.1f}%) "
          f"vs Linear (n=109) k={ispy_gpl_sens['in_cohort_5fold_cv']['gpl20078_linear_109']['kappa']:.3f} ({ispy_gpl_sens['in_cohort_5fold_cv']['gpl20078_linear_109']['agree_pct']:.1f}%) "
          f"| GPL30493 ComBat (n=333) k={ispy_gpl_sens['in_cohort_5fold_cv']['gpl30493_combat_333']['kappa']:.3f}")
    print(f"  [I-SPY2 GPL20078] SCAN-B anchor: ComBat (n=544) k={ispy_gpl_sens['scanb_anchor_transfer']['gpl20078_combat_544']['kappa']:.3f} "
          f"vs Linear (n=109) k={ispy_gpl_sens['scanb_anchor_transfer']['gpl20078_linear_109']['kappa']:.3f} "
          f"| GPL30493 ComBat (n=333) k={ispy_gpl_sens['scanb_anchor_transfer']['gpl30493_combat_333']['kappa']:.3f}")
    out["part5_ispy2_within_gpl20078"] = ispy_gpl_sens

    # ------------------------------------------------------------------
    # PART 6: Affymetrix Full 2,000-Bootstrap CIs across all 4 comparators
    # ------------------------------------------------------------------
    print("\n[PART 6] Affymetrix GSE25066 & GSE20685 exact counts & 2,000-bootstrap CIs across all 4 comparators...")
    aims_25 = pd.read_csv(V32 / "gse25066_aims_calls.csv").set_index("sample_id")
    aims_20 = pd.read_csv(V32 / "gse20685_aims_calls.csv").set_index("sample_id")
    nv_25 = cl.compute_4_assays_naive_genefu(cohorts["GSE25066"]["expr"], cohorts["GSE25066"]["meta"], sigs, e2s)
    nv_20 = cl.compute_4_assays_naive_genefu(cohorts["GSE20685"]["expr"], cohorts["GSE20685"]["meta"], sigs, e2s)
    _, ra_20 = p02e.score_with_frozen_bundle(cohorts["GSE20685"]["expr"], cohorts["GSE20685"]["meta"], bundle_aff_full, sigs, e2s)
    sp_def_25 = call_spearman_pam50(cohorts["GSE25066"]["expr"], p50_cent, median_center=False)
    sp_med_25 = call_spearman_pam50(cohorts["GSE25066"]["expr"], p50_cent, median_center=True)
    sp_def_20 = call_spearman_pam50(cohorts["GSE20685"]["expr"], p50_cent, median_center=False)
    sp_med_20 = call_spearman_pam50(cohorts["GSE20685"]["expr"], p50_cent, median_center=True)
    a25 = aims_25.reindex(cohorts["GSE25066"]["expr"].index)["aims_sub"]
    a20 = aims_20.reindex(cohorts["GSE20685"]["expr"].index)["aims_sub"]
    out["part6_affymetrix_full_cis"] = {
        "GSE25066": {
            "RA_SSC": boot_cat_metrics(sc_25_gkf["pam50_sub"], a25),
            "CC_Pearson": boot_cat_metrics(nv_25["pam50_sub"], a25),
            "MedCent_Spearman": boot_cat_metrics(sp_med_25, a25),
            "Genefu_Default_Spearman": boot_cat_metrics(sp_def_25, a25),
        },
        "GSE20685": {
            "RA_SSC": boot_cat_metrics(ra_20["pam50_sub"], a20),
            "CC_Pearson": boot_cat_metrics(nv_20["pam50_sub"], a20),
            "MedCent_Spearman": boot_cat_metrics(sp_med_20, a20),
            "Genefu_Default_Spearman": boot_cat_metrics(sp_def_20, a20),
        },
    }
    for coh_k, d_c in out["part6_affymetrix_full_cis"].items():
        for mk, mv in d_c.items():
            print(f"  [{coh_k} {mk}] {mv['agree_k']}/{mv['n']} ({mv['agree_pct']:.1f}%, CI {mv['agree_ci95']}), k={mv['kappa']:.3f} (CI {mv['kappa_ci95']})")

    # ------------------------------------------------------------------
    # PART 7: HK Anchoring Negative Controls (Leave-One-HK-Out, Random-Gene Anchor, No-HK-Affine Ablation)
    # ------------------------------------------------------------------
    print("\n[PART 7] HK anchoring negative controls (leave-one-HK-out, random non-HK gene anchors, no-HK ablation)...")
    present_hk_sb = [g for g in cl.HK_GENES if g in sb_expr.columns]
    non_hk_genes_sb = [g for g in sb_expr.columns if g not in set(cl.HK_GENES)]
    sb_tr_expr = sb_expr.loc[tr_mask]
    sb_tr_meta = sb_meta.loc[tr_mask]
    sb_te_expr = sb_expr.loc[te_mask]
    sb_te_meta = sb_meta.loc[te_mask]
    te_er_idx = df_ror.index

    def eval_custom_hk_scanb(hk_list):
        if hk_list is None:
            # No-HK-affine ablation: frozen 50/50 ER-balanced gene medians & SDs ONLY (alpha=0, beta=1)
            er_a = sb_tr_meta["er_pos"]
            p_idx = er_a[er_a == 1].index
            n_idx = er_a[er_a == 0].index
            bal_med = 0.5 * sb_tr_expr.loc[p_idx].median() + 0.5 * sb_tr_expr.loc[n_idx].median()
            bal_sd = np.sqrt(0.5 * sb_tr_expr.loc[p_idx].var(ddof=1) + 0.5 * sb_tr_expr.loc[n_idx].var(ddof=1)).clip(lower=0.15)
            z_tr = sb_tr_expr.sub(bal_med, axis=1).div(bal_sd, axis=1)
            _, ror_q, ep_ref = cl.compute_4_assays_from_Z(z_tr, sb_tr_meta, sigs, e2s, ror_q=None, ep_ref=None)
            z_te = sb_te_expr.sub(bal_med, axis=1).div(bal_sd, axis=1)
            sc_t, _, _ = cl.compute_4_assays_from_Z(z_te, sb_te_meta, sigs, e2s, ror_q=ror_q, ep_ref=ep_ref)
        else:
            ref_h = cl.fit_rassc_reference(sb_tr_expr, sb_tr_meta["er_pos"], hk_genes=hk_list)
            z_tr = cl.apply_rassc(sb_tr_expr, ref_h)
            _, ror_q, ep_ref = cl.compute_4_assays_from_Z(z_tr, sb_tr_meta, sigs, e2s, ror_q=None, ep_ref=None)
            z_te = cl.apply_rassc(sb_te_expr, ref_h)
            sc_t, _, _ = cl.compute_4_assays_from_Z(z_te, sb_te_meta, sigs, e2s, ror_q=ror_q, ep_ref=ep_ref)
        pam_ag = float((sc_t["pam50_sub"].values == sb_te_meta["ssp_pam50"].values).mean() * 100.0)
        pam_k = float(cohen_kappa_score(sc_t["pam50_sub"].values, sb_te_meta["ssp_pam50"].values))
        ror_ccc = lins_ccc(sc_t.loc[te_er_idx, "ror_score"].values, y_te)
        ror_bias = float((sc_t.loc[te_er_idx, "ror_score"].values - y_te).mean())
        return {"pam50_agree_pct": round(pam_ag, 2), "pam50_kappa": round(pam_k, 4), "ror_ccc": round(ror_ccc, 4), "ror_bias": round(ror_bias, 2)}

    # Also evaluate on 141 Uppsala physical RMA (GSE6532) vs MAS5-ln (GSE3494) pairs!
    up_rma = uppsala_pairs["expr_rma_gse6532"]
    up_mas = uppsala_pairs["expr_mas5_gse3494"]
    up_meta = uppsala_pairs["meta_gse6532"]
    g25_e = cohorts["GSE25066"]["expr"]
    g25_m = cohorts["GSE25066"]["meta"]
    present_hk_aff = [g for g in cl.HK_GENES if g in g25_e.columns and g in up_rma.columns and g in up_mas.columns]
    non_hk_aff = [g for g in g25_e.columns if g not in set(cl.HK_GENES) and g in up_rma.columns and g in up_mas.columns]

    def eval_custom_hk_uppsala(hk_list):
        if hk_list is None:
            er_a = g25_m["er_pos"]
            p_idx = er_a[er_a == 1].index
            n_idx = er_a[er_a == 0].index
            bal_med = 0.5 * g25_e.loc[p_idx].median() + 0.5 * g25_e.loc[n_idx].median()
            bal_sd = np.sqrt(0.5 * g25_e.loc[p_idx].var(ddof=1) + 0.5 * g25_e.loc[n_idx].var(ddof=1)).clip(lower=0.15)
            z_tr = g25_e.sub(bal_med, axis=1).div(bal_sd, axis=1)
            _, ror_q, ep_ref = cl.compute_4_assays_from_Z(z_tr, g25_m, sigs, e2s, ror_q=None, ep_ref=None)
            cmn_r = [g for g in up_rma.columns if g in bal_med.index]
            cmn_m = [g for g in up_mas.columns if g in bal_med.index]
            sc_r, _, _ = cl.compute_4_assays_from_Z(up_rma[cmn_r].sub(bal_med[cmn_r], axis=1).div(bal_sd[cmn_r], axis=1), up_meta, sigs, e2s, ror_q=ror_q, ep_ref=ep_ref)
            sc_m, _, _ = cl.compute_4_assays_from_Z(up_mas[cmn_m].sub(bal_med[cmn_m], axis=1).div(bal_sd[cmn_m], axis=1), up_meta, sigs, e2s, ror_q=ror_q, ep_ref=ep_ref)
        else:
            ref_h = cl.fit_rassc_reference(g25_e, g25_m["er_pos"], hk_genes=hk_list)
            z_tr = cl.apply_rassc(g25_e, ref_h)
            _, ror_q, ep_ref = cl.compute_4_assays_from_Z(z_tr, g25_m, sigs, e2s, ror_q=None, ep_ref=None)
            sc_r, _, _ = cl.compute_4_assays_from_Z(cl.apply_rassc(up_rma, ref_h), up_meta, sigs, e2s, ror_q=ror_q, ep_ref=ep_ref)
            sc_m, _, _ = cl.compute_4_assays_from_Z(cl.apply_rassc(up_mas, ref_h), up_meta, sigs, e2s, ror_q=ror_q, ep_ref=ep_ref)
        pam_ag = float((sc_r["pam50_sub"].values == sc_m["pam50_sub"].values).mean() * 100.0)
        pam_k = float(cohen_kappa_score(sc_r["pam50_sub"].values, sc_m["pam50_sub"].values))
        ror_ccc = lins_ccc(sc_r["ror_score"].values, sc_m["ror_score"].values)
        ror_bias = float((sc_r["ror_score"].values - sc_m["ror_score"].values).mean())
        return {"pam50_agree_pct": round(pam_ag, 2), "pam50_kappa": round(pam_k, 4), "ror_ccc": round(ror_ccc, 4), "ror_bias": round(ror_bias, 2)}

    sb_full_hk = eval_custom_hk_scanb(present_hk_sb)
    sb_no_hk = eval_custom_hk_scanb(None)
    sb_loho = [eval_custom_hk_scanb([g for g in present_hk_sb if g != drop_g]) for drop_g in present_hk_sb]
    sb_rand = [eval_custom_hk_scanb(list(RNG.choice(non_hk_genes_sb, size=len(present_hk_sb), replace=False))) for _ in range(30)]

    up_full_hk = eval_custom_hk_uppsala(present_hk_aff)
    up_no_hk = eval_custom_hk_uppsala(None)
    up_loho = [eval_custom_hk_uppsala([g for g in present_hk_aff if g != drop_g]) for drop_g in present_hk_aff]
    up_rand = [eval_custom_hk_uppsala(list(RNG.choice(non_hk_aff, size=min(len(present_hk_aff), len(non_hk_aff)), replace=False))) for _ in range(30)]

    def summ_list(lst):
        out_s = {}
        for k in ["pam50_agree_pct", "pam50_kappa", "ror_ccc", "ror_bias"]:
            vals = [x[k] for x in lst]
            out_s[k] = {
                "min": round(float(np.min(vals)), 4),
                "median": round(float(np.median(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "iqr": [round(float(np.percentile(vals, 25)), 4), round(float(np.percentile(vals, 75)), 4)],
            }
        return out_s

    out["part7_hk_negative_controls"] = {
        "scanb_official_test": {
            "n_hk_present": len(present_hk_sb),
            "n_non_hk_pool": len(non_hk_genes_sb),
            "full_hk_anchor": sb_full_hk,
            "no_hk_affine_ablation": sb_no_hk,
            "leave_one_hk_out_49": summ_list(sb_loho),
            "random_non_hk_anchor_30draws": summ_list(sb_rand),
        },
        "uppsala_141_rma_vs_mas5": {
            "n_hk_present": len(present_hk_aff),
            "n_non_hk_pool": len(non_hk_aff),
            "full_hk_anchor": up_full_hk,
            "no_hk_affine_ablation": up_no_hk,
            "leave_one_hk_out_44": summ_list(up_loho),
            "random_non_hk_anchor_30draws": summ_list(up_rand),
        },
    }
    print(f"  [HK Controls SCAN-B] Full HK: PAM50 k={sb_full_hk['pam50_kappa']:.4f}, ROR CCC={sb_full_hk['ror_ccc']:.4f} | "
          f"LOHO(49): k=[{out['part7_hk_negative_controls']['scanb_official_test']['leave_one_hk_out_49']['pam50_kappa']['min']:.4f}, {out['part7_hk_negative_controls']['scanb_official_test']['leave_one_hk_out_49']['pam50_kappa']['max']:.4f}] | "
          f"Random(30): med k={out['part7_hk_negative_controls']['scanb_official_test']['random_non_hk_anchor_30draws']['pam50_kappa']['median']:.4f} | "
          f"No-HK: k={sb_no_hk['pam50_kappa']:.4f}, CCC={sb_no_hk['ror_ccc']:.4f}")
    print(f"  [HK Controls Uppsala 141] Full HK: PAM50 k={up_full_hk['pam50_kappa']:.4f}, ROR bias={up_full_hk['ror_bias']:+.2f}, CCC={up_full_hk['ror_ccc']:.4f} | "
          f"No-HK: PAM50 k={up_no_hk['pam50_kappa']:.4f}, ROR bias={up_no_hk['ror_bias']:+.2f}, CCC={up_no_hk['ror_ccc']:.4f} | "
          f"Random(30): med PAM50 k={out['part7_hk_negative_controls']['uppsala_141_rma_vs_mas5']['random_non_hk_anchor_30draws']['pam50_kappa']['median']:.4f}, med CCC={out['part7_hk_negative_controls']['uppsala_141_rma_vs_mas5']['random_non_hk_anchor_30draws']['ror_ccc']['median']:.4f}")

    # ------------------------------------------------------------------
    # PART 8: Survival Simpson's Paradox Audit, Reverse-KM Follow-Up, Pure Distant-Recurrence Sensitivity (B=2,000)
    # ------------------------------------------------------------------
    print("\n[PART 8] Survival Simpson's paradox audit, reverse-KM follow-up, & pure distant-recurrence sensitivity (B=2,000)...")
    et_only = er_ra[(er_ra["et_only"] == 1) & er_ra["drfs_years"].notna() & er_ra["drfs_event"].notna()].copy()
    et_only = et_only[et_only["drfs_years"] > 0].copy()
    et_distant = et_only[et_only["cohort"] != "METABRIC"].copy()

    sig_cols = [("RS", "rs_score"), ("ROR", "ror_score"), ("MP", "mp_score"), ("EP", "ep_score")]
    surv_4coh = boot_survival_suite(et_only, sig_cols, n_boot=2000)
    surv_dist = boot_survival_suite(et_distant, sig_cols, n_boot=2000)

    # Cohort score means & event rates (explaining Simpson's paradox reversal for EP!)
    coh_profile = {}
    for c, g in et_only.groupby("cohort"):
        fu = reverse_km_median_iqr(g["drfs_years"].values, g["drfs_event"].values)
        coh_profile[c] = {
            "n": int(len(g)),
            "events": int(g["drfs_event"].sum()),
            "event_rate_pct": round(float(g["drfs_event"].mean() * 100.0), 1),
            **fu,
            "score_means": {nm: round(float(g[col].mean()), 2) for nm, col in sig_cols},
            "score_sds": {nm: round(float(g[col].std(ddof=1)), 2) for nm, col in sig_cols},
        }
    overall_fu = reverse_km_median_iqr(et_only["drfs_years"].values, et_only["drfs_event"].values)
    dist_fu = reverse_km_median_iqr(et_distant["drfs_years"].values, et_distant["drfs_event"].values)

    out["part8_survival_simpson_and_distant"] = {
        "all_4_cohorts": {
            "n_total": int(len(et_only)),
            "events_total": int(et_only["drfs_event"].sum()),
            "followup": overall_fu,
            "cohorts": coh_profile,
            "signatures": surv_4coh,
        },
        "pure_distant_3_cohorts_excl_metabric": {
            "n_total": int(len(et_distant)),
            "events_total": int(et_distant["drfs_event"].sum()),
            "followup": dist_fu,
            "signatures": surv_dist,
        },
    }
    print(f"  [Survival 4-coh n={len(et_only)}, ev={int(et_only['drfs_event'].sum())}] obs_med_fu={overall_fu['observed_median_yr']}y, revKM_med_fu={overall_fu['reverse_km_median_yr']}y")
    for nm, _ in sig_cols:
        s4 = surv_4coh[nm]
        sd_ = surv_dist[nm]
        print(f"    {nm}: 4-coh pooled={s4['pooled_c']:.3f} {s4['pooled_ci95']} | strat={s4['stratified_c']:.3f} {s4['stratified_ci95']} || "
              f"Distant-only (n={len(et_distant)}, ev={int(et_distant['drfs_event'].sum())}) pooled={sd_['pooled_c']:.3f} {sd_['pooled_ci95']} | strat={sd_['stratified_c']:.3f} {sd_['stratified_ci95']}")
    print("  [Cohort score means & event rates]:")
    for c, cp in coh_profile.items():
        print(f"    {c}: n={cp['n']}, ev={cp['events']} ({cp['event_rate_pct']}%), means={cp['score_means']}")

    out_path = RES / "recalibration_invariance_audit_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSAVED: {out_path}")


if __name__ == "__main__":
    main()
