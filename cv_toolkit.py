
"""
cv_toolkit.py — Stratified 5-fold CV with per-fold preprocessing, multi-model evaluation, and plotting.

Update: XGBoost is now fitted and evaluated OUTSIDE of sklearn.Pipeline (manual per-fold preprocessing),
while all sklearn models still use a Pipeline. This avoids Pipeline fit-check/tag issues with XGB.

Deliverables supported:
(A) DataFrame per model (6 rows × 7 metrics)
(B) Per-model ROC & PR plots with 5 fold lines each
(C) Comparison DataFrame (models × mean metrics)
(D) Comparison ROC & PR with median curve per model + variance cloud (IQR)
(E) Dict of fitted per-fold models per model name
"""

from __future__ import annotations
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

# --- NEW/UPDATED EXPORTS ------------------------------------------------------
__all__ = [
    # existing
    "compute_metrics_binary",
    "build_models_dict_sklearn_only",
    "evaluate_models_cv_sklearn",
    "evaluate_xgb_cv_separate",
    "evaluate_all_models_cv",
    "plot_roc_curves_per_model",
    "plot_pr_curves_per_model",
    "plot_comparison_clouds",
    # NEW
    "compute_pca",
    "plot_pca_scatter",
    "plot_pca_explained_variance",
    "compute_umap",
    "plot_umap_scatter",
    "evaluate_models_on_pcs",
    "collect_feature_importances",
]

# --- NEW IMPORTS --------------------------------------------------------------
from typing import Any
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance

# UMAP is optional
_UMAP_AVAILABLE = True
try:
    import umap  # umap-learn
except Exception as _ue:
    _UMAP_AVAILABLE = False
    _UMAP_IMPORT_ERROR = str(_ue)

# Optional XGBoost import flag
_XGB_AVAILABLE = True
try:
    from xgboost import XGBClassifier  # type: ignore
except Exception as _e:
    _XGB_AVAILABLE = False
    _XGB_IMPORT_ERROR = str(_e)

RANDOM_STATE_DEFAULT = 42

__all__ = [
    "compute_metrics_binary",
    "build_models_dict_sklearn_only",
    "evaluate_models_cv_sklearn",
    "evaluate_xgb_cv_separate",
    "evaluate_all_models_cv",
    "plot_roc_curves_per_model",
    "plot_pr_curves_per_model",
    "plot_comparison_clouds",
]


# -----------------------------
# Metrics
# -----------------------------
def compute_metrics_binary(y_true, y_pred, y_score) -> Dict[str, float]:
    """Compute binary classification metrics including specificity."""
    acc = accuracy_score(y_true, y_pred)
    try:
        auroc = roc_auc_score(y_true, y_score)
    except Exception:
        auroc = float("nan")
    try:
        auprc = average_precision_score(y_true, y_score)
    except Exception:
        auprc = float("nan")
    precision = precision_score(y_true, y_pred, zero_division=0)
    sensitivity = recall_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return {
        "accuracy": acc,
        "auroc": auroc,
        "auprc": auprc,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
    }


# -----------------------------
# SKLEARN models (no XGB)
# -----------------------------
def build_models_dict_sklearn_only(random_state: int = RANDOM_STATE_DEFAULT) -> Dict[str, object]:
    """Return sklearn-based models; XGB intentionally excluded here."""
    return {
        "LogisticRegression": LogisticRegression(
            random_state=random_state, max_iter=1000, solver="liblinear"
        ),
        "RandomForest": RandomForestClassifier(random_state=random_state),
        "DecisionTree": DecisionTreeClassifier(random_state=random_state),
        "AdaBoost": AdaBoostClassifier(random_state=random_state),
        "SVM": SVC(probability=True, random_state=random_state),
    }


def evaluate_models_cv_sklearn(
    X: pd.DataFrame,
    y: pd.Series,
    feature_sets: Optional[Dict[str, List[str]]] = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE_DEFAULT,
    models_override: Optional[Dict[str, object]] = None,
) -> Tuple[
    Dict[str, pd.DataFrame],
    Dict[str, List[Pipeline]],
    Dict[str, Dict[str, List[dict]]],
    pd.DataFrame,
    Dict[str, Dict[str, Dict[str, np.ndarray]]],
]:
    """Run stratified CV for sklearn models using Pipeline with per-fold preprocessing."""
    unique_labels = np.unique(y)
    if len(unique_labels) != 2:
        raise ValueError(f"Binary classification expected. Found labels: {unique_labels}")

    models = models_override or build_models_dict_sklearn_only(random_state=random_state)

    # Choose feature set
    if feature_sets is None:
        feature_sets = {"all_features": list(X.columns)}
    _, fs_cols = next(iter(feature_sets.items()))
    X_use = X[fs_cols].copy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    per_model_metrics_df: Dict[str, pd.DataFrame] = {}
    models_by_type: Dict[str, List[Pipeline]] = {}
    curves: Dict[str, Dict[str, List[dict]]] = {}
    mean_rows = {}
    median_and_bands: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    for mname, model in models.items():
        fold_metrics = []
        fold_models: List[Pipeline] = []
        roc_list = []
        pr_list = []

        for _, (train_idx, test_idx) in enumerate(skf.split(X_use, y), start=1):
            X_train, X_test = X_use.iloc[train_idx], X_use.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            pipe = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", model),
            ])
            pipe.fit(X_train, y_train)

            # scores
            if hasattr(pipe.named_steps["clf"], "predict_proba"):
                y_score = pipe.predict_proba(X_test)[:, 1]
            elif hasattr(pipe.named_steps["clf"], "decision_function"):
                y_score = pipe.decision_function(X_test)
            else:
                y_score = pipe.predict(X_test)
            y_pred = pipe.predict(X_test)

            metrics = compute_metrics_binary(y_test, y_pred, y_score)
            fold_metrics.append(metrics)

            fpr, tpr, _ = roc_curve(y_test, y_score)
            prec, rec, _ = precision_recall_curve(y_test, y_score)
            roc_list.append({"fpr": fpr, "tpr": tpr, "auc": metrics["auroc"]})
            pr_list.append({"recall": rec, "precision": prec, "ap": metrics["auprc"]})

            fold_models.append(pipe)

        # (A)
        metrics_df = pd.DataFrame(fold_metrics, index=[f"Fold{i}" for i in range(1, n_splits + 1)])
        metrics_mean = pd.DataFrame(metrics_df.mean(axis=0)).T
        metrics_mean.index = ["Mean"]
        metrics_df_full = pd.concat([metrics_df, metrics_mean], axis=0)
        per_model_metrics_df[mname] = metrics_df_full

        # (E)
        models_by_type[mname] = fold_models

        # (B)
        curves[mname] = {"roc": roc_list, "pr": pr_list}

        # (C helper)
        mean_rows[mname] = metrics_mean.iloc[0].to_dict()

        # (D bands)
        fpr_grid = np.linspace(0.0, 1.0, 201)
        tpr_interp = [np.interp(fpr_grid, item["fpr"], item["tpr"]) for item in roc_list]
        tpr_interp = np.vstack(tpr_interp)
        tpr_p25 = np.nanpercentile(tpr_interp, 25, axis=0)
        tpr_p50 = np.nanpercentile(tpr_interp, 50, axis=0)
        tpr_p75 = np.nanpercentile(tpr_interp, 75, axis=0)

        recall_grid = np.linspace(0.0, 1.0, 201)
        prec_interp = []
        for item in pr_list:
            rec = item["recall"]
            prec = item["precision"]
            order = np.argsort(rec)
            rec_sorted = rec[order]
            prec_sorted = prec[order]
            rec_unique, idx = np.unique(rec_sorted, return_index=True)
            prec_unique = prec_sorted[idx]
            prec_interp.append(np.interp(recall_grid, rec_unique, prec_unique))
        prec_interp = np.vstack(prec_interp)
        prec_p25 = np.nanpercentile(prec_interp, 25, axis=0)
        prec_p50 = np.nanpercentile(prec_interp, 50, axis=0)
        prec_p75 = np.nanpercentile(prec_interp, 75, axis=0)

        median_and_bands[mname] = {
            "roc": {"fpr": fpr_grid, "tpr_p25": tpr_p25, "tpr_p50": tpr_p50, "tpr_p75": tpr_p75},
            "pr": {"recall": recall_grid, "prec_p25": prec_p25, "prec_p50": prec_p50, "prec_p75": prec_p75},
        }

    comparison_df = pd.DataFrame.from_dict(mean_rows, orient="index")
    return per_model_metrics_df, models_by_type, curves, comparison_df, median_and_bands


# -----------------------------
# XGB handled OUTSIDE Pipeline
# -----------------------------
def evaluate_xgb_cv_separate(
    X: pd.DataFrame,
    y: pd.Series,
    feature_sets: Optional[Dict[str, List[str]]] = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE_DEFAULT,
    xgb_params: Optional[Dict] = None,
) -> Tuple[pd.DataFrame, List[object], Dict[str, List[dict]], Dict[str, Dict[str, np.ndarray]]]:
    """Run stratified CV for XGB with manual per-fold preprocessing (no sklearn.Pipeline).

    Returns:
        metrics_df_full: DataFrame with 5 fold rows + Mean row
        fitted_models: list of fitted XGBClassifier (one per fold)
        curves: {"roc": [...], "pr": [...]}
        bands: {"roc": {...}, "pr": {...}} for median + IQR clouds
    """
    if not _XGB_AVAILABLE:
        raise ImportError(f"XGBoost is not available. Import error: {_XGB_IMPORT_ERROR}")

    unique_labels = np.unique(y)
    if len(unique_labels) != 2:
        raise ValueError(f"Binary classification expected. Found labels: {unique_labels}")

    # feature set
    if feature_sets is None:
        feature_sets = {"all_features": list(X.columns)}
    _, fs_cols = next(iter(feature_sets.items()))
    X_use = X[fs_cols].copy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # XGB params
    params = dict(
        random_state=random_state,
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        tree_method="hist",
    )
    if xgb_params:
        params.update(xgb_params)

    fold_metrics = []
    fitted_models = []
    roc_list = []
    pr_list = []

    for _, (train_idx, test_idx) in enumerate(skf.split(X_use, y), start=1):
        X_train, X_test = X_use.iloc[train_idx], X_use.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Manual preprocessing
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()

        X_train_imp = imputer.fit_transform(X_train)
        X_test_imp = imputer.transform(X_test)

        X_train_scaled = scaler.fit_transform(X_train_imp)
        X_test_scaled = scaler.transform(X_test_imp)

        # Fit XGB directly
        clf = XGBClassifier(**params)  # type: ignore
        clf.fit(X_train_scaled, y_train)

        # Scores
        if hasattr(clf, "predict_proba"):
            y_score = clf.predict_proba(X_test_scaled)[:, 1]
        else:
            # fallback
            y_score = clf.predict(X_test_scaled)

        y_pred = clf.predict(X_test_scaled)

        # Metrics & curves
        metrics = compute_metrics_binary(y_test, y_pred, y_score)
        fold_metrics.append(metrics)

        fpr, tpr, _ = roc_curve(y_test, y_score)
        prec, rec, _ = precision_recall_curve(y_test, y_score)
        roc_list.append({"fpr": fpr, "tpr": tpr, "auc": metrics["auroc"]})
        pr_list.append({"recall": rec, "precision": prec, "ap": metrics["auprc"]})

        fitted_models.append(clf)

    metrics_df = pd.DataFrame(fold_metrics, index=[f"Fold{i}" for i in range(1, n_splits + 1)])
    metrics_mean = pd.DataFrame(metrics_df.mean(axis=0)).T
    metrics_mean.index = ["Mean"]
    metrics_df_full = pd.concat([metrics_df, metrics_mean], axis=0)

    # Bands
    fpr_grid = np.linspace(0.0, 1.0, 201)
    tpr_interp = [np.interp(fpr_grid, item["fpr"], item["tpr"]) for item in roc_list]
    tpr_interp = np.vstack(tpr_interp)
    tpr_p25 = np.nanpercentile(tpr_interp, 25, axis=0)
    tpr_p50 = np.nanpercentile(tpr_interp, 50, axis=0)
    tpr_p75 = np.nanpercentile(tpr_interp, 75, axis=0)

    recall_grid = np.linspace(0.0, 1.0, 201)
    prec_interp = []
    for item in pr_list:
        rec = item["recall"]
        prec = item["precision"]
        order = np.argsort(rec)
        rec_sorted = rec[order]
        prec_sorted = prec[order]
        rec_unique, idx = np.unique(rec_sorted, return_index=True)
        prec_unique = prec_sorted[idx]
        prec_interp.append(np.interp(recall_grid, rec_unique, prec_unique))
    prec_interp = np.vstack(prec_interp)
    prec_p25 = np.nanpercentile(prec_interp, 25, axis=0)
    prec_p50 = np.nanpercentile(prec_interp, 50, axis=0)
    prec_p75 = np.nanpercentile(prec_interp, 75, axis=0)

    bands = {
        "roc": {"fpr": fpr_grid, "tpr_p25": tpr_p25, "tpr_p50": tpr_p50, "tpr_p75": tpr_p75},
        "pr": {"recall": recall_grid, "prec_p25": prec_p25, "prec_p50": prec_p50, "prec_p75": prec_p75},
    }

    return metrics_df_full, fitted_models, {"roc": roc_list, "pr": pr_list}, bands


# -----------------------------
# Unified wrapper to evaluate sklearn models + XGB (separately)
# -----------------------------
def evaluate_all_models_cv(
    X: pd.DataFrame,
    y: pd.Series,
    feature_sets: Optional[Dict[str, List[str]]] = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE_DEFAULT,
    include_xgb: bool = True,
    xgb_params: Optional[Dict] = None,
):
    """Run sklearn models via pipeline AND (optionally) XGB outside pipeline, then merge outputs.
    Returns the same 5 objects as before:
      per_model_metrics_df, models_by_type, curves, comparison_df, median_and_bands
    """
    # 1) Sklearn models
    a_metrics, a_models, a_curves, a_compare, a_bands = evaluate_models_cv_sklearn(
        X, y, feature_sets, n_splits, random_state
    )

    per_model_metrics_df = dict(a_metrics)
    models_by_type = dict(a_models)
    curves = dict(a_curves)
    median_and_bands = dict(a_bands)

    # 2) XGB separately
    if include_xgb and _XGB_AVAILABLE:
        xgb_metrics, xgb_models, xgb_curves, xgb_bands = evaluate_xgb_cv_separate(
            X, y, feature_sets, n_splits, random_state, xgb_params
        )
        per_model_metrics_df["XGB"] = xgb_metrics
        models_by_type["XGB"] = xgb_models
        curves["XGB"] = xgb_curves
        median_and_bands["XGB"] = xgb_bands
    elif include_xgb and not _XGB_AVAILABLE:
        warnings.warn(f"XGBoost unavailable; skipping XGB. Import error: {_XGB_IMPORT_ERROR}")

    # 3) Comparison across whatever models are present
    compare_rows = {m: df.loc["Mean"].to_dict() for m, df in per_model_metrics_df.items()}
    comparison_df = pd.DataFrame.from_dict(compare_rows, orient="index")

    return per_model_metrics_df, models_by_type, curves, comparison_df, median_and_bands


# -----------------------------
# Plotting
# -----------------------------
def plot_roc_curves_per_model(mname: str, curves: Dict[str, Dict[str, List[dict]]]):
    """ROC plot with 5 folds for a given model name."""
    plt.figure()
    for i, item in enumerate(curves[mname]["roc"], start=1):
        plt.plot(item["fpr"], item["tpr"], label=f"Fold {i} (AUC={item['auc']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC — {mname}")
    plt.legend(loc="lower right")
    plt.show()


def plot_pr_curves_per_model(mname: str, curves: Dict[str, Dict[str, List[dict]]]):
    """PR plot with 5 folds for a given model name."""
    plt.figure()
    for i, item in enumerate(curves[mname]["pr"], start=1):
        plt.plot(item["recall"], item["precision"], label=f"Fold {i} (AP={item['ap']:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision–Recall — {mname}")
    plt.legend(loc="lower left")
    plt.show()


def plot_comparison_clouds(median_and_bands: Dict[str, Dict[str, Dict[str, np.ndarray]]]):
    """Comparison ROC & PR plots across models using median curves and 25–75% clouds."""
    # ROC
    plt.figure()
    for mname, stats in median_and_bands.items():
        fpr = stats["roc"]["fpr"]
        p25, p50, p75 = stats["roc"]["tpr_p25"], stats["roc"]["tpr_p50"], stats["roc"]["tpr_p75"]
        plt.plot(fpr, p50, label=mname)
        plt.fill_between(fpr, p25, p75, alpha=0.2)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC — Median per Model with Variance Cloud")
    plt.legend(loc="lower right")
    plt.show()

    # PR
    plt.figure()
    for mname, stats in median_and_bands.items():
        rec = stats["pr"]["recall"]
        p25, p50, p75 = stats["pr"]["prec_p25"], stats["pr"]["prec_p50"], stats["pr"]["prec_p75"]
        plt.plot(rec, p50, label=mname)
        plt.fill_between(rec, p25, p75, alpha=0.2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall — Median per Model with Variance Cloud")
    plt.legend(loc="lower left")
    plt.show()

# --- PCA / UMAP ---------------------------------------------------------------

def compute_pca(
    X: pd.DataFrame,
    y: Optional[pd.Series] = None,
    n_components: int = 10,
    scale_before: bool = True,
    impute_before: bool = True,
    impute_strategy: str = "median",
    drop_feature_missing_thresh: Optional[float] = None,  # e.g., 0.5 to drop cols with >50% NaN
) -> Tuple[pd.DataFrame, PCA, Optional[StandardScaler], Optional[SimpleImputer], List[str]]:
    """
    Fit PCA after optional feature dropping, imputation, and scaling.

    Returns:
      scores_df (PC1..PCk[,+label]), fitted_pca, fitted_scaler (or None),
      fitted_imputer (or None), kept_feature_names
    """
    Xw = X.copy()
    # Replace infs
    Xw = Xw.replace([np.inf, -np.inf], np.nan)

    # Drop very-sparse features if requested
    kept_cols = list(Xw.columns)
    if drop_feature_missing_thresh is not None:
        miss_frac = Xw.isna().mean()
        kept_cols = miss_frac[miss_frac <= drop_feature_missing_thresh].index.tolist()
        Xw = Xw[kept_cols]

    # Imputation
    imputer = None
    if impute_before:
        imputer = SimpleImputer(strategy=impute_strategy)
        Xw = pd.DataFrame(imputer.fit_transform(Xw), index=X.index, columns=kept_cols)

    # Scaling
    scaler = None
    Xs = Xw.values
    if scale_before:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(Xw)

    # PCA
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE_DEFAULT)
    Z = pca.fit_transform(Xs)
    cols = [f"PC{i}" for i in range(1, Z.shape[1] + 1)]
    scores = pd.DataFrame(Z, columns=cols, index=X.index)
    if y is not None:
        scores["label"] = y.values
    return scores, pca, scaler, imputer, kept_cols


def plot_pca_scatter(scores: pd.DataFrame, color_col: str = "label", pcx: str = "PC1", pcy: str = "PC2"):
    """2D PCA scatter helper."""
    plt.figure()
    if color_col in scores:
        for cls in sorted(scores[color_col].dropna().unique()):
            m = scores[color_col] == cls
            plt.scatter(scores.loc[m, pcx], scores.loc[m, pcy], label=str(cls), alpha=0.7)
        plt.legend()
    else:
        plt.scatter(scores[pcx], scores[pcy], alpha=0.7)
    plt.xlabel(pcx)
    plt.ylabel(pcy)
    plt.title(f"PCA: {pcx} vs {pcy}")
    plt.show()

def plot_pca_explained_variance(
    X: pd.DataFrame,
    max_components: Optional[int] = None,
    scale_before: bool = True,
    impute_before: bool = True,
    impute_strategy: str = "median",
    drop_feature_missing_thresh: Optional[float] = None,  # e.g., 0.5 to drop cols with >50% NaN
    random_state: int = RANDOM_STATE_DEFAULT,
    show: bool = True,
):
    """
    Plot cumulative explained variance of PCA with optional preprocessing.
    Returns: (fig, ax, ev_df, pca, scaler, imputer, kept_cols)

    ev_df columns:
      - component (1..k)
      - explained_variance_ratio
      - cumulative_explained_variance
    """
    # Copy & clean
    Xw = X.copy()
    Xw = Xw.replace([np.inf, -np.inf], np.nan)

    # Optionally drop very sparse features
    kept_cols = list(Xw.columns)
    if drop_feature_missing_thresh is not None:
        miss_frac = Xw.isna().mean()
        kept_cols = miss_frac[miss_frac <= drop_feature_missing_thresh].index.tolist()
        Xw = Xw[kept_cols]

    # Impute
    imputer = None
    if impute_before:
        imputer = SimpleImputer(strategy=impute_strategy)
        Xw = pd.DataFrame(imputer.fit_transform(Xw), index=X.index, columns=kept_cols)

    # Scale
    scaler = None
    Xs = Xw.values
    if scale_before:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(Xw)

    # Choose k
    n_samples, n_features = Xs.shape
    kmax = n_features if max_components is None else min(max_components, n_features)
    kmax = max(1, min(kmax, n_samples))  # guard

    # PCA fit
    pca = PCA(n_components=kmax, random_state=random_state)
    pca.fit(Xs)

    evr = np.asarray(pca.explained_variance_ratio_)
    cum = np.cumsum(evr)
    ev_df = pd.DataFrame({
        "component": np.arange(1, len(evr) + 1, dtype=int),
        "explained_variance_ratio": evr,
        "cumulative_explained_variance": cum,
    })

    # Plot
    fig, ax = plt.subplots()
    ax.plot(ev_df["component"], ev_df["cumulative_explained_variance"])
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance")
    ax.set_title("PCA Cumulative Explained Variance")

    # helpful reference lines
    for thr in (0.80, 0.90, 0.95):
        try:
            k_thr = int(np.searchsorted(cum, thr) + 1)
            ax.axhline(thr, linestyle="--", linewidth=1)
            ax.annotate(f"{thr*100:.0f}% @ {k_thr} PCs", xy=(k_thr, thr), xytext=(k_thr, min(thr+0.05, 0.99)))
        except Exception:
            pass

    if show:
        plt.show()

    return fig, ax, ev_df, pca, scaler, imputer, kept_cols


def compute_umap(
    X: pd.DataFrame,
    y: Optional[pd.Series] = None,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    scale_before: bool = True,
    impute_before: bool = True,
    impute_strategy: str = "median",
    drop_feature_missing_thresh: Optional[float] = None,
):
    """
    Fit UMAP after optional feature dropping, imputation, and scaling.

    Returns:
      emb_df (UMAP1..[+label]), fitted_umap, fitted_scaler (or None),
      fitted_imputer (or None), kept_feature_names
    """
    if not _UMAP_AVAILABLE:
        raise ImportError(f"umap-learn is not available. Install 'umap-learn'. ({_UMAP_IMPORT_ERROR})")

    Xw = X.copy()
    Xw = Xw.replace([np.inf, -np.inf], np.nan)

    kept_cols = list(Xw.columns)
    if drop_feature_missing_thresh is not None:
        miss_frac = Xw.isna().mean()
        kept_cols = miss_frac[miss_frac <= drop_feature_missing_thresh].index.tolist()
        Xw = Xw[kept_cols]

    imputer = None
    if impute_before:
        imputer = SimpleImputer(strategy=impute_strategy)
        Xw = pd.DataFrame(imputer.fit_transform(Xw), index=X.index, columns=kept_cols)

    scaler = None
    Xs = Xw.values
    if scale_before:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(Xw)

    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=RANDOM_STATE_DEFAULT,
        metric="euclidean",
    )
    Z = reducer.fit_transform(Xs)
    cols = [f"UMAP{i}" for i in range(1, Z.shape[1] + 1)]
    emb = pd.DataFrame(Z, columns=cols, index=X.index)
    if y is not None:
        emb["label"] = y.values
    return emb, reducer, scaler, imputer, kept_cols



def plot_umap_scatter(emb: pd.DataFrame, color_col: str = "label", ax_cols: Tuple[str, str] = ("UMAP1", "UMAP2")):
    """2D UMAP scatter helper."""
    xcol, ycol = ax_cols
    plt.figure()
    if color_col in emb:
        for cls in sorted(emb[color_col].dropna().unique()):
            m = emb[color_col] == cls
            plt.scatter(emb.loc[m, xcol], emb.loc[m, ycol], label=str(cls), alpha=0.7)
        plt.legend()
    else:
        plt.scatter(emb[xcol], emb[ycol], alpha=0.7)
    plt.xlabel(xcol)
    plt.ylabel(ycol)
    plt.title(f"UMAP: {xcol} vs {ycol}")
    plt.show()

# --- TRAIN MODELS ON PCs ------------------------------------------------------

def _build_pc_pipeline(base_clf: object, n_components: int) -> Pipeline:
    """
    Impute -> Scale -> PCA -> Classifier
    (All steps are inside the CV fold to avoid leakage.)
    """
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components, random_state=RANDOM_STATE_DEFAULT)),
        ("clf", base_clf),
    ])


def evaluate_models_on_pcs(
    X: pd.DataFrame,
    y: pd.Series,
    n_components_list: List[int] = [10, 25, 50],
    feature_sets: Optional[Dict[str, List[str]]] = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE_DEFAULT,
    models_override: Optional[Dict[str, object]] = None,
):
    """
    Nested-like sweep over #PCs (outer CV only for simplicity):
      For each n_components, fit PC pipeline per model and report metrics, curves, and comparison.
    Returns:
      results_by_k: dict[k] -> (per_model_metrics_df, models_by_type, curves, comparison_df, bands)
    """
    models = models_override or build_models_dict_sklearn_only(random_state=random_state)
    if feature_sets is None:
        feature_sets = {"all_features": list(X.columns)}
    _, fs_cols = next(iter(feature_sets.items()))
    X_use = X[fs_cols].copy()

    results_by_k = {}
    for k in n_components_list:
        # Wrap each model in a PCA pipeline
        models_pc = {f"{name}_PC{k}": _build_pc_pipeline(model, n_components=k) for name, model in models.items()}

        # Reuse your CV/eval routine by temporarily swapping models
        out = evaluate_models_cv_sklearn(
            X_use, y, feature_sets={"PC_features": list(X_use.columns)},  # placeholder; pipeline does PCA
            n_splits=n_splits, random_state=random_state, models_override=models_pc
        )
        results_by_k[k] = out
    return results_by_k

# --- FEATURE IMPORTANCE -------------------------------------------------------

def _linear_coef_importance(pipe_or_clf) -> Optional[np.ndarray]:
    """Return absolute standardized coefficients if available (handles Pipeline or bare clf)."""
    clf = pipe_or_clf
    if isinstance(pipe_or_clf, Pipeline):
        clf = pipe_or_clf.named_steps.get("clf", pipe_or_clf)
    if hasattr(clf, "coef_") and clf.coef_ is not None:
        coefs = np.ravel(clf.coef_)
        return np.abs(coefs)
    return None


def _tree_feature_importance(pipe_or_clf) -> Optional[np.ndarray]:
    """Return native feature_importances_ if available (handles Pipeline or bare clf)."""
    clf = pipe_or_clf
    if isinstance(pipe_or_clf, Pipeline):
        clf = pipe_or_clf.named_steps.get("clf", pipe_or_clf)
    if hasattr(clf, "feature_importances_"):
        return np.asarray(clf.feature_importances_)
    return None


def _permutation_importance(
    pipe_or_clf,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 5,
    random_state: int = RANDOM_STATE_DEFAULT,
) -> Optional[np.ndarray]:
    """Compute permutation importance on a (pipeline) model using held-out data."""
    try:
        r = permutation_importance(
            pipe_or_clf, X_test, y_test, n_repeats=n_repeats, random_state=random_state, scoring="roc_auc"
        )
        return r.importances_mean
    except Exception:
        return None


def collect_feature_importances(
    models_by_type: Dict[str, List[Any]],
    X: pd.DataFrame,
    y: pd.Series,
    feature_sets: Optional[Dict[str, List[str]]] = None,
    use_permutation: bool = True,
    n_repeats: int = 5,
) -> Dict[str, pd.DataFrame]:
    """
    Aggregate feature importances across folds for each model.
    - linear models: |coef_|
    - tree/boosting: feature_importances_
    - (optional) permutation importance on test folds (requires you to re-run fold splits)
    Returns dict[model_name] -> DataFrame(columns: feature, mean_importance, std_importance)
    """
    if feature_sets is None:
        fs_cols = list(X.columns)
    else:
        _, fs_cols = next(iter(feature_sets.items()))
    X_use = X[fs_cols].copy()

    skf = StratifiedKFold(n_splits=len(next(iter(models_by_type.values()))), shuffle=True, random_state=RANDOM_STATE_DEFAULT)
    # NOTE: We assume the folds models_by_type[m][i] correspond to the same skf split order you used earlier.

    importances_by_model: Dict[str, List[np.ndarray]] = {}
    for mname, fold_models in models_by_type.items():
        fold_imps = []
        for (train_idx, test_idx), model in zip(skf.split(X_use, y), fold_models):
            # Prefer native importances; fall back to permutation if requested
            imp = _linear_coef_importance(model)
            if imp is None:
                imp = _tree_feature_importance(model)
            if imp is None and use_permutation:
                imp = _permutation_importance(model, X_use.iloc[test_idx], y.iloc[test_idx], n_repeats=n_repeats)
            if imp is not None:
                fold_imps.append(imp)

        if len(fold_imps) == 0:
            continue

        # Align to feature names. If a Pipeline contains PCA, feature space has changed;
        # in that case, we name them as PC1..PCk.
        if isinstance(fold_models[0], Pipeline) and "pca" in fold_models[0].named_steps:
            n_feats = fold_imps[0].shape[0]
            feat_names = [f"PC{i}" for i in range(1, n_feats + 1)]
        else:
            feat_names = fs_cols

        M = np.vstack(fold_imps)
        imp_mean = M.mean(axis=0)
        imp_std = M.std(axis=0)
        df_imp = pd.DataFrame({"feature": feat_names, "mean_importance": imp_mean, "std_importance": imp_std})
        df_imp = df_imp.sort_values("mean_importance", ascending=False).reset_index(drop=True)
        importances_by_model[mname] = df_imp

    return importances_by_model

