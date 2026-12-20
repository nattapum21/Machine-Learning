"""Module 08: Stratified, Subject-Wise Split (DEAP), Leakage Prevention & Valence/Arousal RMSE."""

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
    clf = RandomForestClassifier(n_estimators=150, random_state=42) if model_cls == "RF" else LogisticRegression(max_iter=1000, random_state=42)
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=12, random_state=42)),
            ("model", clf),
        ]
    )
    pipe.fit(X_train, y_train)
    val_pred = pipe.predict(X_val)
    test_pred = pipe.predict(X_test)

    prep = pipe[:-1]
    X_tr_t, X_te_t = prep.transform(X_train), prep.transform(X_test)
    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(X_tr_t)
    te_c = km.predict(X_te_t)
    sil = silhouette_score(X_te_t, te_c) if len(np.unique(te_c)) > 1 else 0.0

    return (
        {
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
        },
        test_pred,
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_dataset()
    df = raw.drop_duplicates().reset_index(drop=True)

    X = df[FEATURE_COLS].copy()
    le = LabelEncoder()
    y = le.fit_transform(df["emotion_label"].astype(str).str.strip())
    groups = df["subject_id"].values
    y_valence = df["valence"].fillna(df["valence"].median()).values
    y_arousal = df["arousal"].fillna(df["arousal"].median()).values

    # Scenario A: BAD - Fit preprocessing on full raw dataset (with duplicates) before split
    X_raw = raw[FEATURE_COLS].copy()
    y_raw = le.transform(raw["emotion_label"].astype(str).str.strip())
    X_leak_all = PCA(n_components=12, random_state=42).fit_transform(
        StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_raw))
    )
    Xl_tr, Xl_tmp, yl_tr, yl_tmp = train_test_split(X_leak_all, y_raw, test_size=0.4, stratify=y_raw, random_state=42)
    Xl_va, Xl_te, yl_va, yl_te = train_test_split(Xl_tmp, yl_tmp, test_size=0.5, stratify=yl_tmp, random_state=42)
    clf_l = LogisticRegression(max_iter=1000, random_state=42).fit(Xl_tr, yl_tr)
    lv_p, lt_p = clf_l.predict(Xl_va), clf_l.predict(Xl_te)
    km_l = KMeans(n_clusters=4, random_state=42, n_init=10).fit(Xl_tr)
    leak_m = {
        "scenario": "Leaky (Full Fit + Dups)",
        "n_train": len(Xl_tr),
        "n_val": len(Xl_va),
        "n_test": len(Xl_te),
        "val_accuracy": round(float(accuracy_score(yl_va, lv_p)), 4),
        "test_accuracy": round(float(accuracy_score(yl_te, lt_p)), 4),
        "test_precision_macro": round(float(precision_score(yl_te, lt_p, average="macro", zero_division=0)), 4),
        "test_recall_macro": round(float(recall_score(yl_te, lt_p, average="macro", zero_division=0)), 4),
        "test_macro_f1": round(float(f1_score(yl_te, lt_p, average="macro", zero_division=0)), 4),
        "kmeans_test_silhouette": round(float(silhouette_score(Xl_te, km_l.predict(Xl_te))), 4),
    }

    # Scenario B: Stratified 60/20/20 Split (no preprocessing leakage)
    X_tr, X_tmp, y_tr, y_tmp, v_tr, v_tmp, a_tr, a_tmp = train_test_split(
        X, y, y_valence, y_arousal, test_size=0.4, stratify=y, random_state=42
    )
    X_va, X_te, y_va, y_te, v_va, v_te, a_va, a_te = train_test_split(
        X_tmp, y_tmp, v_tmp, a_tmp, test_size=0.5, stratify=y_tmp, random_state=42
    )
    strat_lr, _ = eval_split(X_tr, X_va, X_te, y_tr, y_va, y_te, "Stratified Split (LogReg)", "LogReg")
    strat_rf, _ = eval_split(X_tr, X_va, X_te, y_tr, y_va, y_te, "Stratified Split (RF)", "RF")

    # Scenario C: Subject-Wise GroupShuffleSplit (unseen DEAP subjects!)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=42)
    tr_idx, tmp_idx = next(gss1.split(X, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    va_rel, te_rel = next(gss2.split(X.iloc[tmp_idx], y[tmp_idx], groups[tmp_idx]))
    va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]
    subj_lr, subj_pred_lr = eval_split(
        X.iloc[tr_idx], X.iloc[va_idx], X.iloc[te_idx],
        y[tr_idx], y[va_idx], y[te_idx],
        "Subject-Wise Split (LogReg)", "LogReg",
    )

    metrics_df = pd.DataFrame([leak_m, strat_lr, strat_rf, subj_lr])
    metrics_df.to_csv(OUTPUT_DIR / "split_leakage_metrics.csv", index=False)

    # Continuous DEAP affect regression (predicting Valence & Arousal strictly from EEG signals)
    reg_rows = []
    for target_name, y_cont_all, tr_c, te_c in [
        ("valence", y_valence, v_tr, v_te),
        ("arousal", y_arousal, a_tr, a_te),
    ]:
        for split_name, tx, vx, ty, vy in [
            ("Stratified 60/20/20", X_tr, X_te, tr_c, te_c),
            ("Subject-Wise Split", X.iloc[tr_idx], X.iloc[te_idx], y_cont_all[tr_idx], y_cont_all[te_idx]),
        ]:
            rp = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=1.0)),
                ]
            )
            rp.fit(tx, ty)
            preds = rp.predict(vx)
            reg_rows.append(
                {
                    "split": split_name,
                    "target": target_name,
                    "model": "Ridge(alpha=1.0)",
                    "test_rmse": round(float(root_mean_squared_error(vy, preds)), 4),
                }
            )
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(OUTPUT_DIR / "regression_rmse_summary.csv", index=False)

    cm = confusion_matrix(y[te_idx], subj_pred_lr)
    plot_split_comparison(metrics_df, OUTPUT_DIR)
    plot_confusion_matrix_test(cm, list(le.classes_), OUTPUT_DIR)

    print("DEAP Split & Leakage Metrics (32ch EEG + Bands, NO affect leakage):")
    print(metrics_df.to_string(index=False))
    print("\nAffective Rating Regression RMSE (Valence & Arousal from EEG):")
    print(reg_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
