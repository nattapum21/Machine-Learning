"""Module 08: Train/Val/Test split, Subject-wise split, and Data Leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
from load_data import FEATURE_COLS, OUTPUT_DIR, load_dataset
from plot_result import plot_confusion_matrix_test, plot_split_comparison
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


def eval_split(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    scenario: str,
    model_cls: str = "LogReg",
) -> tuple[dict, np.ndarray]:
    if model_cls == "RF":
        clf = RandomForestClassifier(n_estimators=150, random_state=42)
    else:
        clf = LogisticRegression(max_iter=1000, random_state=42)

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=8, random_state=42)),
            ("model", clf),
        ]
    )
    pipe.fit(X_train, y_train)
    val_pred = pipe.predict(X_val)
    test_pred = pipe.predict(X_test)

    # K-Means fit strictly on transformed train, evaluated on transformed test
    prep = pipe[:-1]
    X_tr_t = prep.transform(X_train)
    X_te_t = prep.transform(X_test)
    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(X_tr_t)
    km_te_labels = km.predict(X_te_t)
    sil = silhouette_score(X_te_t, km_te_labels) if len(np.unique(km_te_labels)) > 1 else 0.0

    metrics = {
        "scenario": scenario,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "val_accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
        "test_precision_macro": round(float(precision_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "test_recall_macro": round(float(recall_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "test_macro_f1": round(float(f1_score(y_test, test_pred, average="macro", zero_division=0)), 4),
        "kmeans_test_silhouette": round(float(sil), 4),
    }
    return metrics, test_pred


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_dataset()
    raw.loc[(raw["age"] < 10) | (raw["age"] > 100), "age"] = np.nan

    # Deduplicated clean table for proper splits
    df = raw.drop_duplicates().reset_index(drop=True)
    X = df[FEATURE_COLS].copy()
    le = LabelEncoder()
    y = le.fit_transform(df["emotion_label"].astype(str).str.strip())
    groups = df["subject_id"].values
    y_valence = df["valence"].fillna(df["valence"].median()).values

    # Scenario A: BAD - Duplicate + Fit preprocessing on entire raw dataset before splitting
    X_raw_full = raw[FEATURE_COLS].copy()
    y_raw_full = le.transform(raw["emotion_label"].astype(str).str.strip())
    imp_all = SimpleImputer(strategy="median").fit_transform(X_raw_full)
    scl_all = StandardScaler().fit_transform(imp_all)
    pca_all = PCA(n_components=8, random_state=42).fit_transform(scl_all)
    X_l_tr, X_l_tmp, y_l_tr, y_l_tmp = train_test_split(pca_all, y_raw_full, test_size=0.4, stratify=y_raw_full, random_state=42)
    X_l_va, X_l_te, y_l_va, y_l_te = train_test_split(X_l_tmp, y_l_tmp, test_size=0.5, stratify=y_l_tmp, random_state=42)
    clf_leak = LogisticRegression(max_iter=1000, random_state=42).fit(X_l_tr, y_l_tr)
    l_va_pred = clf_leak.predict(X_l_va)
    l_te_pred = clf_leak.predict(X_l_te)
    km_leak = KMeans(n_clusters=4, random_state=42, n_init=10).fit(X_l_tr)
    leak_metrics = {
        "scenario": "Leaky (Full Fit + Dups)",
        "n_train": len(X_l_tr),
        "n_val": len(X_l_va),
        "n_test": len(X_l_te),
        "val_accuracy": round(float(accuracy_score(y_l_va, l_va_pred)), 4),
        "test_accuracy": round(float(accuracy_score(y_l_te, l_te_pred)), 4),
        "test_precision_macro": round(float(precision_score(y_l_te, l_te_pred, average="macro", zero_division=0)), 4),
        "test_recall_macro": round(float(recall_score(y_l_te, l_te_pred, average="macro", zero_division=0)), 4),
        "test_macro_f1": round(float(f1_score(y_l_te, l_te_pred, average="macro", zero_division=0)), 4),
        "kmeans_test_silhouette": round(float(silhouette_score(X_l_te, km_leak.predict(X_l_te))), 4),
    }

    # Scenario B: GOOD - Stratified 60/20/20 Split + Pipeline fit strictly on Train
    X_tr, X_tmp, y_tr, y_tmp, v_tr, v_tmp = train_test_split(
        X, y, y_valence, test_size=0.4, stratify=y, random_state=42
    )
    X_va, X_te, y_va, y_te, v_va, v_te = train_test_split(
        X_tmp, y_tmp, v_tmp, test_size=0.5, stratify=y_tmp, random_state=42
    )
    strat_lr, test_pred_lr = eval_split(X_tr, X_va, X_te, y_tr, y_va, y_te, "Stratified Split (LogReg)", "LogReg")
    strat_rf, _ = eval_split(X_tr, X_va, X_te, y_tr, y_va, y_te, "Stratified Split (RF)", "RF")

    # Scenario C: BEST for EEG - Subject-wise GroupShuffleSplit (no subject overlap across splits)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=42)
    tr_idx, tmp_idx = next(gss1.split(X, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    va_rel, te_rel = next(gss2.split(X.iloc[tmp_idx], y[tmp_idx], groups[tmp_idx]))
    va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]
    subj_lr, _ = eval_split(
        X.iloc[tr_idx], X.iloc[va_idx], X.iloc[te_idx],
        y[tr_idx], y[va_idx], y[te_idx],
        "Subject-Wise Split (LogReg)", "LogReg",
    )

    metrics_df = pd.DataFrame([leak_metrics, strat_lr, strat_rf, subj_lr])
    metrics_df.to_csv(OUTPUT_DIR / "split_leakage_metrics.csv", index=False)

    # Regression RMSE benchmark predicting continuous valence from EEG signals
    reg_rows = []
    for name, (tr_x, te_x, tr_v, te_v) in [
        ("Stratified 60/20/20", (X_tr, X_te, v_tr, v_te)),
        ("Subject-Wise Split", (X.iloc[tr_idx], X.iloc[te_idx], y_valence[tr_idx], y_valence[te_idx])),
    ]:
        reg_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=1.0)),
            ]
        )
        reg_pipe.fit(tr_x, tr_v)
        preds_v = reg_pipe.predict(te_x)
        reg_rows.append(
            {
                "split": name,
                "target": "valence",
                "model": "Ridge(alpha=1.0)",
                "test_rmse": round(float(root_mean_squared_error(te_v, preds_v)), 4),
            }
        )
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(OUTPUT_DIR / "regression_rmse_summary.csv", index=False)

    cm = confusion_matrix(y_te, test_pred_lr)
    plot_split_comparison(metrics_df, OUTPUT_DIR)
    plot_confusion_matrix_test(cm, list(le.classes_), OUTPUT_DIR)

    print("Split & Data Leakage Metrics:")
    print(metrics_df.to_string(index=False))
    print("\nRegression RMSE Summary (Predicting Valence from EEG):")
    print(reg_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
