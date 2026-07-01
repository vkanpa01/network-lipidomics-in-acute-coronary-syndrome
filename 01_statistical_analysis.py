#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_stat_analyses.py  — Statistical analyses for ACS (CAD=1) vs CCS (CAD=0)

What this script does
---------------------
1) Univariate ACS vs CCS for -omics
   - Welch t-test (fallback: Mann–Whitney), Hedges' g, BH–FDR per layer

2) Covariate-adjusted effects (per feature)
   - Logistic GLM (Binomial) with HC3 robust SE, OR per 1 SD, BH–FDR
   - Two specs: minimal (age/sex if present) and full (clinical block + batch/site if present)

3) Clinical phenogroups (unsupervised)
   - Scale continuous, one-hot categoricals
   - k selection via silhouette across k=2..8
   - Clustering: k-medoids if sklearn_extra is available, else k-means
   - Outputs cluster membership, cluster x ACS/CCS crosstab (+ χ² / Cramér’s V)
 
4) Outcomes analysis
   - Detect outcome columns (death, bleeding, repeat_revascularization, other)
   - Build any_event
   - Robust GLM: outcome ~ ACS + covariates (full); OR (ACS effect), CI, p, q

5) Differential correlations & network differences
   - Residualize selected features on covariates (full)
   - Spearman rho inside ACS and inside CCS; Fisher r-to-z difference; BH–FDR
   - Optionally fit Graphical Lasso networks per group (if sklearn available) and
     report degree and edge overlap deltas

I/O
---
Inputs:
  --in_csv  (default: input/ACS_dataset.csv)
  --outdir  (default: 01_statistical_analysis_results)
  --max_diffcorr_features (default: 300) cap feature count for corr tests
  --max_pairs (default: 50000) cap number of tested feature pairs
  --random_seed (default: 42)

Outputs (TSV/JSON) in outdir, including:
  - univar_lipids.tsv, univar_mirnas.tsv
  - adj_univar_lipids_minimal.tsv / _full.tsv
  - adj_univar_mirnas_minimal.tsv / _full.tsv
  - clinical_clusters.tsv, clinical_cluster_crosstab.tsv
  - outcomes_association.tsv
  - diffcorr_pairs.tsv
  - (optional) edges_ACS.tsv, edges_CCS.tsv, node_degree_delta.tsv
  - manifest.json (run summary)

Dependencies: numpy, pandas, scipy, statsmodels.
Optional: scikit-learn (for clustering metrics & Graphical Lasso), sklearn-extra (k-medoids).
"""

import argparse, os, warnings, json, math
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

# Optional imports
try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score
    from sklearn.cluster import KMeans
    SKL_OK = True
except Exception:
    SKL_OK = False

try:
    from sklearn_extra.cluster import KMedoids
    SKL_XTRA_OK = True
except Exception:
    SKL_XTRA_OK = False

try:
    from sklearn.covariance import GraphicalLassoCV
    GLASSO_OK = True
except Exception:
    GLASSO_OK = False

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------- Utils ---------------------------------

def ensure_outdir(path):
    os.makedirs(path, exist_ok=True)

def save_tsv(df, path):
    df.to_csv(path, sep="\t", index=False)

def log(msg):
    print(msg, flush=True)

def hedges_g(x, y):
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    sx2 = np.var(x, ddof=1)
    sy2 = np.var(y, ddof=1)
    sp = np.sqrt(((nx-1)*sx2 + (ny-1)*sy2) / (nx + ny - 2)) if (nx+ny-2) > 0 else np.nan
    if sp == 0 or np.isnan(sp):
        return np.nan
    d = (np.mean(x) - np.mean(y)) / sp
    J = 1 - (3 / (4*(nx+ny) - 9)) if (nx+ny) > 3 else 1.0
    return d * J

def standardize_series(s):
    m = np.nanmean(s)
    sd = np.nanstd(s, ddof=0)
    if sd == 0 or np.isnan(sd):
        return s * 0.0
    return (s - m) / sd

def winsorize_series(s, lower=0.01, upper=0.99):
    a, b = np.nanquantile(s, [lower, upper])
    return np.clip(s, a, b)

def add_fdr(df, alpha=0.10):
    df = df.copy()
    if "p_value" not in df: 
        return df
    mask = df["p_value"].notna()
    pvals = df.loc[mask, "p_value"].values
    if len(pvals):
        rej, q, *_ = multipletests(pvals, alpha=alpha, method="fdr_bh")
        df.loc[mask, "q_value"] = q
        df.loc[mask, "reject_q"] = rej
    return df

def cramers_v(confusion):
    # confusion: 2D contingency table as ndarray
    chi2 = stats.chi2_contingency(confusion, correction=False)[0]
    n = confusion.sum()
    r, k = confusion.shape
    return np.sqrt(chi2 / (n * (min(k-1, r-1)))) if n > 0 else np.nan

# ---------------------- Column identification -----------------------

def identify_columns(df):
    omics_cols = list(df.columns[42:-1])
    mirna_cols = [c for c in omics_cols if str(c).startswith("hsa")]
    lipid_cols = [c for c in omics_cols if c not in mirna_cols]

    clinical_cols = list(df.columns[5:38])

    # Outcomes (case-insensitive)
    canonical = {"death":"death", "bleeding":"bleeding",
                 "repeat_revascularization":"repeat_revascularization", "revascularization":"repeat_revascularization",
                 "other":"other"}
    outcome_cols = []
    for c in df.columns:
        key = str(c).strip().lower()
        if key in canonical:
            outcome_cols.append(c)
    outcome_cols = list(dict.fromkeys(outcome_cols))  # unique preserve order
    return lipid_cols, mirna_cols, clinical_cols, outcome_cols

# ------------------ Preprocess (analysis-only) ----------------------

def preprocess_basic(df, lipid_cols, mirna_cols, clip=True, log1p=True, drop_missing_feature_thresh=0.3):
    work = df.copy()
    feature_cols = lipid_cols + mirna_cols
    miss = work[feature_cols].isna().mean()
    keep = miss[miss <= drop_missing_feature_thresh].index.tolist()
    dropped = [c for c in feature_cols if c not in keep]

    X = work[keep].copy()
    for c in keep:
        s = X[c].astype(float)
        if clip:
            s = winsorize_series(s, 0.01, 0.99)
        if log1p and (np.nanmin(s) >= 0):
            s = np.log1p(s)
        X[c] = s

    work = pd.concat([work.drop(columns=feature_cols, errors='ignore'), X], axis=1)
    return work, keep, dropped

# --------------------- Univariate ACS vs CCS ------------------------

def univariate_group_tests(df, features, label_col="CAD"):
    records = []
    acs = df[label_col] == 1
    ccs = df[label_col] == 0
    for c in features:
        x = df.loc[acs, c].dropna()
        y = df.loc[ccs, c].dropna()
        if len(x) < 3 or len(y) < 3:
            t, p = (np.nan, np.nan)
        else:
            try:
                t, p = stats.ttest_ind(x, y, equal_var=False, nan_policy='omit')
            except Exception:
                _, p = stats.mannwhitneyu(x, y, alternative='two-sided')
                t = np.nan
        g = hedges_g(x, y)
        records.append(dict(feature=c,
                            mean_ACS=np.nanmean(x), sd_ACS=np.nanstd(x, ddof=1) if len(x)>1 else np.nan,
                            mean_CCS=np.nanmean(y), sd_CCS=np.nanstd(y, ddof=1) if len(y)>1 else np.nan,
                            t_stat=t, p_value=p, hedges_g=g,
                            n_ACS=len(x), n_CCS=len(y)))
    return pd.DataFrame(records).sort_values("p_value", na_position="last")

# ---------------- Covariate-adjusted per-feature GLMs ---------------

def covariate_adjusted_glm(df, features, label_col, covariate_cols, model_name="full"):
    recs = []
    cov = pd.get_dummies(df[covariate_cols].copy(), drop_first=True)
    for feat in features:
        z = standardize_series(df[feat].astype(float))
        tmp = pd.concat([df[label_col], z.rename("feature"), cov], axis=1).dropna()
        if tmp[label_col].nunique() < 2 or tmp.shape[0] < 10:
            recs.append(dict(feature=feat, n=tmp.shape[0], OR=np.nan, CI_low=np.nan, CI_high=np.nan,
                             coef=np.nan, se=np.nan, z=np.nan, p_value=np.nan))
            continue
        y = tmp[label_col].astype(int)
        X = sm.add_constant(tmp.drop(columns=[label_col]), has_constant='add')
        try:
            model = sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="HC3")
            coef = model.params.get("feature", np.nan)
            se = model.bse.get("feature", np.nan)
            zval = coef / se if (se not in [0, np.nan, 0.0]) else np.nan
            p = model.pvalues.get("feature", np.nan)
            OR = np.exp(coef) if pd.notna(coef) else np.nan
            CI_low = np.exp(coef - 1.96*se) if pd.notna(coef) and pd.notna(se) else np.nan
            CI_high = np.exp(coef + 1.96*se) if pd.notna(coef) and pd.notna(se) else np.nan
        except Exception:
            OR=CI_low=CI_high=coef=se=zval=p=np.nan
        recs.append(dict(feature=feat, n=tmp.shape[0], OR=OR, CI_low=CI_low, CI_high=CI_high,
                         coef=coef, se=se, z=zval, p_value=p))
    out = pd.DataFrame(recs).sort_values("p_value", na_position="last")
    out = add_fdr(out)
    out["model"] = model_name
    return out

# ------------------ Clinical phenogroups (unsupervised) --------------

def build_clinical_matrix(df, clinical_cols):
    if not clinical_cols:
        return None, None, None
    C = df[clinical_cols].copy()
    # Identify numeric vs categorical
    num_cols = [c for c in C.columns if pd.api.types.is_numeric_dtype(C[c])]
    cat_cols = [c for c in C.columns if c not in num_cols]

    # Scale numeric, one-hot cat
    parts = []
    if num_cols:
        if SKL_OK:
            scaler = StandardScaler()
            num_scaled = pd.DataFrame(scaler.fit_transform(C[num_cols]), columns=num_cols, index=C.index)
        else:
            # simple z-score
            num_scaled = (C[num_cols] - C[num_cols].mean()) / (C[num_cols].std(ddof=0).replace(0, np.nan))
        parts.append(num_scaled.fillna(0.0))
    if cat_cols:
        cats = pd.get_dummies(C[cat_cols].astype("category"), drop_first=True)
        parts.append(cats.fillna(0.0))

    if not parts:
        return None, None, None

    M = pd.concat(parts, axis=1)
    return M, num_cols, cat_cols

def pick_k_by_silhouette(X, k_min=2, k_max=8, random_state=42):
    if not SKL_OK:
        # fallback: fixed k=3
        return 3
    best_k, best_score = None, -1
    for k in range(k_min, k_max+1):
        if SKL_XTRA_OK:
            model = KMedoids(n_clusters=k, random_state=random_state, method="pam")
        else:
            model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(X)
        # silhouette requires >1 labels and <n unique
        if len(np.unique(labels)) < 2 or len(np.unique(labels)) == len(labels):
            continue
        try:
            score = silhouette_score(X, labels, metric="euclidean")
        except Exception:
            score = -1
        if score > best_score:
            best_k, best_score = k, score
    return best_k if best_k is not None else 3

def clinical_phenogroups(df, clinical_cols, label_col="CAD", random_state=42):
    X, num_cols, cat_cols = build_clinical_matrix(df, clinical_cols)
    if X is None:
        return None, None
    k = pick_k_by_silhouette(X, 2, 8, random_state)
    if SKL_XTRA_OK:
        model = KMedoids(n_clusters=k, random_state=random_state, method="pam")
    else:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    clusters = model.fit_predict(X)
    clabel = pd.Series(clusters, index=X.index, name="clinical_cluster")

    # Crosstab cluster x ACS/CCS
    tab = pd.crosstab(clabel, df[label_col])
    tab.index.name = "cluster"
    tab.columns = ["CCS(0)", "ACS(1)"] if 0 in tab.columns and 1 in tab.columns else tab.columns
    chi2, p, dof, _ = stats.chi2_contingency(tab.values, correction=False)
    cv = cramers_v(tab.values)
    meta = pd.DataFrame([{"k": k, "chi2": chi2, "p_value": p, "cramers_v": cv}])
    return clabel, (tab, meta)

# ---------------------- Outcomes analysis ---------------------------

def outcomes_block(df, label_col, covariate_cols, outcome_cols):
    results = []
    # any_event if any outcome columns
    any_event = None
    if len(outcome_cols):
        any_event = (df[outcome_cols].fillna(0).astype(float).round().astype(int).sum(axis=1) > 0).astype(int)

    cov = pd.get_dummies(df[covariate_cols].copy(), drop_first=True)

    def fit_one(out_name, y):
        tmp = pd.concat([y.rename("y"), df[label_col].rename("ACS"), cov], axis=1).dropna()
        if tmp["y"].nunique() < 2 or tmp.shape[0] < 10:
            return dict(outcome=out_name, n=tmp.shape[0], OR_ACS=np.nan, CI_low=np.nan, CI_high=np.nan,
                        coef=np.nan, se=np.nan, z=np.nan, p_value=np.nan)
        Y = tmp["y"].astype(int)
        X = sm.add_constant(tmp.drop(columns=["y"]), has_constant='add')
        try:
            model = sm.GLM(Y, X, family=sm.families.Binomial()).fit(cov_type="HC3")
            coef = model.params.get("ACS", np.nan); se = model.bse.get("ACS", np.nan)
            p = model.pvalues.get("ACS", np.nan); zval = coef/se if pd.notna(se) and se!=0 else np.nan
            OR = np.exp(coef) if pd.notna(coef) else np.nan
            CI_low = np.exp(coef - 1.96*se) if pd.notna(se) and pd.notna(coef) else np.nan
            CI_high = np.exp(coef + 1.96*se) if pd.notna(se) and pd.notna(coef) else np.nan
        except Exception:
            OR=CI_low=CI_high=coef=se=zval=p=np.nan
        return dict(outcome=out_name, n=tmp.shape[0], OR_ACS=OR, CI_low=CI_low,
                    CI_high=CI_high, coef=coef, se=se, z=zval, p_value=p)

    rows = []
    if any_event is not None:
        rows.append(fit_one("any_event", any_event))
    for oc in outcome_cols:
        y = df[oc].astype(float).round().astype(int)
        rows.append(fit_one(str(oc), y))

    out_df = pd.DataFrame(rows).sort_values("p_value", na_position="last")
    out_df = add_fdr(out_df)
    return out_df

# ---------------- Differential correlations & networks --------------

def residualize(y, covariates_df):
    df = pd.concat([y, covariates_df], axis=1).dropna()
    if df.shape[0] < 5:
        return pd.Series(index=y.index, dtype=float)
    Y = df.iloc[:, 0]
    X = sm.add_constant(df.iloc[:, 1:], has_constant='add')
    try:
        model = sm.OLS(Y, X, missing='drop').fit()
        resid = y.copy().astype(float)
        resid.loc[df.index] = model.resid
        return resid
    except Exception:
        return y - np.nanmean(y)

def spearman_fisher_z_test(r1, n1, r2, n2):
    r1 = np.clip(r1, -0.999999, 0.999999)
    r2 = np.clip(r2, -0.999999, 0.999999)
    z1 = np.arctanh(r1)
    z2 = np.arctanh(r2)
    se = np.sqrt(1/(n1-3) + 1/(n2-3)) if (n1>3 and n2>3) else np.nan
    if np.isnan(se) or se == 0:
        return np.nan, np.nan
    z = (z1 - z2) / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return z, p

def differential_correlations(df, features, label_col, covariate_cols, max_pairs=50000):
    cov = pd.get_dummies(df[covariate_cols].copy(), drop_first=True)

    # Residualize each feature
    resid = {}
    for feat in features:
        resid[feat] = residualize(df[feat].astype(float), cov)
    R = pd.DataFrame(resid)

    acs_idx = df[label_col] == 1
    ccs_idx = df[label_col] == 0

    feats = list(features)
    n = len(feats)

    # Compute Spearman matrices via ranking trick for speed
    def spearman_matrix(M):
        Mr = M.rank(axis=0, na_option='keep')
        Mr = Mr - Mr.mean(axis=0)
        Mr = Mr.fillna(0.0)
        covm = np.cov(Mr.values, rowvar=False)
        sd = np.sqrt(np.diag(covm))
        sd[sd==0] = np.nan
        denom = np.outer(sd, sd)
        Rho = covm / denom
        np.fill_diagonal(Rho, 1.0)
        return pd.DataFrame(Rho, index=feats, columns=feats)

    try:
        rho_acs = spearman_matrix(R.loc[acs_idx, feats])
        rho_ccs = spearman_matrix(R.loc[ccs_idx, feats])
    except Exception:
        rho_acs = R.loc[acs_idx, feats].corr(method="spearman")
        rho_ccs = R.loc[ccs_idx, feats].corr(method="spearman")

    # Prepare top triangle pairs with cap
    i_idx, j_idx = np.triu_indices(n, k=1)
    limit = min(len(i_idx), max_pairs)
    recs = []
    n1 = acs_idx.sum(); n2 = ccs_idx.sum()
    for k in range(limit):
        i, j = i_idx[k], j_idx[k]
        f1, f2 = feats[i], feats[j]
        r1 = rho_acs.iloc[i, j]; r2 = rho_ccs.iloc[i, j]
        z, p = spearman_fisher_z_test(r1, n1, r2, n2)
        recs.append(dict(f1=f1, f2=f2, r_ACS=r1, r_CCS=r2, z=z, p_value=p))
    out = pd.DataFrame(recs).sort_values("p_value", na_position="last")
    out = add_fdr(out)
    return out, rho_acs, rho_ccs

def graphical_lasso_edges(corr_df, alpha_auto=True):
    """Optional: estimate sparse networks via GraphicalLassoCV (if available)."""
    if not GLASSO_OK:
        return None, None
    # Convert correlation to covariance by setting unit variances
    C = corr_df.values
    # Guard: ensure finite
    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
    # GraphicalLassoCV expects raw data or covariance; we pass correlation as covariance proxy
    try:
        gl = GraphicalLassoCV()
        gl.fit(np.random.multivariate_normal(np.zeros(C.shape[0]), C + 1e-6*np.eye(C.shape[0]), size=1000))
        prec = gl.precision_
    except Exception:
        return None, None
    # Non-zero off-diagonals in precision => edges
    p = prec.shape[0]
    edges = []
    for i in range(p):
        for j in range(i+1, p):
            if abs(prec[i, j]) > 1e-12:
                edges.append((corr_df.index[i], corr_df.columns[j], float(prec[i, j])))
    # Degree
    degree = {}
    for a, b, w in edges:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    deg_df = pd.DataFrame({"node": list(degree.keys()), "degree": list(degree.values())})
    edges_df = pd.DataFrame(edges, columns=["u", "v", "weight"])
    return edges_df, deg_df

# ------------------------------ Main --------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=str, default="input/ACS_dataset.csv")
    ap.add_argument("--outdir", type=str, default="01_statistical_analysis_results")
    ap.add_argument("--max_diffcorr_features", type=int, default=300)
    ap.add_argument("--max_pairs", type=int, default=50000)
    ap.add_argument("--random_seed", type=int, default=42)
    args = ap.parse_args()

    np.random.seed(args.random_seed)
    ensure_outdir(args.outdir)

    # Load
    df = pd.read_csv(args.in_csv)

    # Map CAD label strings → {0,1}
    cad_raw = df["CAD"].astype(str).str.strip().str.upper()
    mapping = {"ACS":1, "ACUTE":1, "1":1, "TRUE":1, "YES":1,
               "CCS":0, "CHRONIC":0, "0":0, "FALSE":0, "NO":0}
    df["CAD"] = cad_raw.map(mapping)
    na_mask = df["CAD"].isna()
    if na_mask.any():
        df.loc[na_mask, "CAD"] = pd.to_numeric(cad_raw[na_mask], errors="coerce")
    df["CAD"] = pd.to_numeric(df["CAD"], errors="coerce").round().astype("Int64")

    # Identify columns
    lipid_cols, mirna_cols, clinical_cols, outcome_cols = identify_columns(df)

    # Preprocess (winsorize/log1p/filter by missingness)
    df_prep, kept_features, dropped_features = preprocess_basic(df, lipid_cols, mirna_cols)

    kept_miRNA = [c for c in kept_features if c in mirna_cols]
    kept_lipids = [c for c in kept_features if c in lipid_cols]

    # Manifest
    manifest = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "lipid_cols_detected": len(lipid_cols),
        "mirna_cols_detected": len(mirna_cols),
        "clinical_cols_detected": len(clinical_cols),
        "outcome_cols_present": outcome_cols,
        "n_features_kept": len(kept_features),
        "n_features_dropped_missing": len(dropped_features)
    }

    # ---------------- Univariate ----------------
    log("Univariate ACS vs CCS: lipids")
    uni_lip = add_fdr(univariate_group_tests(df_prep, kept_lipids, "CAD"))
    save_tsv(uni_lip, os.path.join(args.outdir, "univar_lipids.tsv"))

    log("Univariate ACS vs CCS: miRNAs")
    uni_mir = add_fdr(univariate_group_tests(df_prep, kept_miRNA, "CAD"))
    save_tsv(uni_mir, os.path.join(args.outdir, "univar_mirnas.tsv"))

    # ------------- Covariate-adjusted effects ----------------
    minimal_covs = [c for c in ["age","Age","AGE","gender","Gender","SEX","Sex"] if c in df.columns]
    if not minimal_covs:
        minimal_covs = clinical_cols[:1]  # fallback
    full_covs = clinical_cols.copy()
    for c in ["batch", "site", "Site", "Batch"]:
        if c in df.columns and c not in full_covs:
            full_covs.append(c)

    log("Covariate-adjusted GLMs (minimal): lipids")
    adj_lip_min = covariate_adjusted_glm(df_prep, kept_lipids, "CAD", minimal_covs, model_name="minimal")
    save_tsv(adj_lip_min, os.path.join(args.outdir, "adj_univar_lipids_minimal.tsv"))

    log("Covariate-adjusted GLMs (full): lipids")
    adj_lip_full = covariate_adjusted_glm(df_prep, kept_lipids, "CAD", full_covs, model_name="full")
    save_tsv(adj_lip_full, os.path.join(args.outdir, "adj_univar_lipids_full.tsv"))

    log("Covariate-adjusted GLMs (minimal): miRNAs")
    adj_mir_min = covariate_adjusted_glm(df_prep, kept_miRNA, "CAD", minimal_covs, model_name="minimal")
    save_tsv(adj_mir_min, os.path.join(args.outdir, "adj_univar_mirnas_minimal.tsv"))

    log("Covariate-adjusted GLMs (full): miRNAs")
    adj_mir_full = covariate_adjusted_glm(df_prep, kept_miRNA, "CAD", full_covs, model_name="full")
    save_tsv(adj_mir_full, os.path.join(args.outdir, "adj_univar_mirnas_full.tsv"))

    # ------------- Clinical phenogroups -----------------------
    log("Clinical phenogroups (unsupervised clustering on clinical traits)")
    clabel, cxt = clinical_phenogroups(df_prep, clinical_cols, label_col="CAD", random_state=args.random_seed)
    if clabel is not None:
        clusters_path = os.path.join(args.outdir, "clinical_clusters.tsv")
        save_tsv(pd.DataFrame({"ID": clabel.index, "clinical_cluster": clabel.values}), clusters_path)
        tab, meta = cxt
        save_tsv(tab.reset_index(), os.path.join(args.outdir, "clinical_cluster_crosstab.tsv"))
        save_tsv(meta, os.path.join(args.outdir, "clinical_cluster_stats.tsv"))
        manifest["clinical_clusters_k"] = int(meta["k"].iloc[0])
        manifest["clinical_clusters_cramers_v"] = float(meta["cramers_v"].iloc[0])

    # ------------- Outcomes analysis -------------------------
    if len(outcome_cols):
        log("Outcomes analysis (any_event + individual outcomes) ~ ACS + covariates")
        out_df = outcomes_block(df_prep, "CAD", full_covs, outcome_cols)
        save_tsv(out_df, os.path.join(args.outdir, "outcomes_association.tsv"))
        manifest["outcomes_modeled"] = out_df["outcome"].tolist()
    else:
        log("No outcome columns detected; skipping outcomes block.")

    # ------------- Differential correlations -----------------
    log("Differential correlations (residualized Spearman; Fisher r-to-z)")
    # Limit to top-variance features for tractability
    variances = df_prep[kept_features].var(axis=0, numeric_only=True).sort_values(ascending=False)
    topN = min(args.max_diffcorr_features, len(variances))
    diff_features = list(variances.index[:topN])

    diffcorr, rho_acs, rho_ccs = differential_correlations(
        df_prep, diff_features, "CAD", full_covs, max_pairs=args.max_pairs
    )
    save_tsv(diffcorr, os.path.join(args.outdir, "diffcorr_pairs.tsv"))

    # Optional: Graphical Lasso networks (if sklearn is available)
    if GLASSO_OK:
        log("Estimating Graphical Lasso networks (optional)")
        edges_ACS, deg_ACS = graphical_lasso_edges(rho_acs)
        edges_CCS, deg_CCS = graphical_lasso_edges(rho_ccs)
        if edges_ACS is not None and edges_CCS is not None:
            save_tsv(edges_ACS, os.path.join(args.outdir, "edges_ACS.tsv"))
            save_tsv(edges_CCS, os.path.join(args.outdir, "edges_CCS.tsv"))
            deg_ACS["group"] = "ACS"; deg_CCS["group"] = "CCS"
            deg_all = pd.concat([deg_ACS, deg_CCS], ignore_index=True)
            # Degree delta table
            deg_pivot = deg_all.pivot_table(index="node", columns="group", values="degree", fill_value=0)
            deg_pivot["degree_delta_ACS_minus_CCS"] = deg_pivot.get("ACS", 0) - deg_pivot.get("CCS", 0)
            deg_pivot = deg_pivot.reset_index()
            save_tsv(deg_pivot, os.path.join(args.outdir, "node_degree_delta.tsv"))
            manifest["graphical_lasso"] = True
        else:
            manifest["graphical_lasso"] = False
    else:
        manifest["graphical_lasso"] = False

    # ------------------- Save manifest -----------------------
    with open(os.path.join(args.outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    log("Done. Results written to: {}".format(args.outdir))


if __name__ == "__main__":
    main()
