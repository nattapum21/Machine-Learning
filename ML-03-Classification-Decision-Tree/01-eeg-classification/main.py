"""Comprehensive, leak-free Decision Tree classification pipeline for EEG data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from load_data import OUTPUT_DIR, load_eeg_data
from plot_result import (
    save_confusion_matrix,
    save_decision_tree,
    save_depth_curve,
    save_feature_importance,
    save_workflow_flowchart,
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text


class IQRClipper:
    """Clip extreme EOG/EMG spikes using IQR bounds fitted strictly on train data."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor
        self.bounds_: dict[str, tuple[float, float]] = {}

    def fit(self, df: pd.DataFrame) -> "IQRClipper":
        self.bounds_ = {}
        for col in df.columns:
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = float(q3 - q1)
            self.bounds_[col] = (float(q1 - self.factor * iqr), float(q3 + self.factor * iqr))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col, (lo, hi) in self.bounds_.items():
            out[col] = out[col].clip(lower=lo, upper=hi)
        return out


def evaluate(
    name: str,
    task: str,
    clf: DecisionTreeClassifier,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    y_te: np.ndarray,
    cv_scores: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    """Compute Accuracy, Precision, Recall, F1-score, RMSE (label & prob), and ROC-AUC."""
    y_pred = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)

    rmse_label = float(root_mean_squared_error(y_te, y_pred))
    if task == "Binary":
        roc_auc = float(roc_auc_score(y_te, y_proba[:, 1]))
        rmse_prob = float(root_mean_squared_error(y_te, y_proba[:, 1]))
    else:
        y_oh = np.eye(y_proba.shape[1])[y_te]
        roc_auc = float(roc_auc_score(y_te, y_proba, multi_class="ovr", average="macro"))
        rmse_prob = float(np.sqrt(np.mean((y_oh - y_proba) ** 2)))

    row = {
        "model": name,
        "task": task,
        "n_features": int(X_tr.shape[1]),
        "depth": int(clf.get_depth()),
        "n_leaves": int(clf.get_n_leaves()),
        "train_f1": round(float(f1_score(y_tr, clf.predict(X_tr), average="macro", zero_division=0)), 4),
        "cv_f1_mean": round(float(cv_scores.mean()), 4),
        "cv_f1_std": round(float(cv_scores.std()), 4),
        "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "precision": round(float(precision_score(y_te, y_pred, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, y_pred, average="macro", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_te, y_pred, average="macro", zero_division=0)), 4),
        "rmse": round(rmse_label, 4),
        "rmse_prob": round(rmse_prob, 4),
        "roc_auc": round(roc_auc, 4),
    }
    return row, y_pred


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_raw, feature_cols, target_col, is_synthetic = load_eeg_data()

    raw_rows = len(df_raw)
    missing_before = int(df_raw[feature_cols].isna().sum().sum())
    df = df_raw.drop_duplicates().reset_index(drop=True)
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y_str = df[target_col].astype(str).str.strip()
    le = LabelEncoder()
    y = le.fit_transform(y_str)
    class_names = list(le.classes_)

    # Split BEFORE preprocessing to prevent data leakage
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=42)
    X_tr_raw, X_te_raw = X.iloc[idx_tr], X.iloc[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]

    # 1. Missing value handling (median fitted on train only) + IQR outlier clipping
    imputer = SimpleImputer(strategy="median")
    X_tr_imp = pd.DataFrame(imputer.fit_transform(X_tr_raw), columns=feature_cols)
    X_te_imp = pd.DataFrame(imputer.transform(X_te_raw), columns=feature_cols)
    clipper = IQRClipper(factor=1.5).fit(X_tr_imp)
    X_tr_clean = clipper.transform(X_tr_imp)
    X_te_clean = clipper.transform(X_te_imp)

    # 2. Feature selection (Mutual Information fitted on train only)
    mi_scores = mutual_info_classif(X_tr_clean, y_tr, random_state=42)
    mi_series = pd.Series(mi_scores, index=feature_cols).sort_values(ascending=False)
    top_k = min(10, len(feature_cols))
    selected_cols = list(mi_series.head(top_k).index)

    # 3. Scaling (StandardScaler fitted on train only)
    scaler = StandardScaler()
    X_tr_sc = pd.DataFrame(scaler.fit_transform(X_tr_clean[selected_cols]), columns=selected_cols)
    X_te_sc = pd.DataFrame(scaler.transform(X_te_clean[selected_cols]), columns=selected_cols)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 4. Depth sweep (bias-variance tradeoff)
    depth_rows = []
    for d in [1, 2, 3, 4, 5, 6, 8, 10, None]:
        clf_d = DecisionTreeClassifier(criterion="gini", max_depth=d, random_state=42)
        cv_d = cross_val_score(clf_d, X_tr_sc, y_tr, cv=skf, scoring="f1_macro")
        clf_d.fit(X_tr_sc, y_tr)
        pred_d = clf_d.predict(X_te_sc)
        depth_rows.append({
            "max_depth": "None" if d is None else str(d),
            "actual_depth": int(clf_d.get_depth()),
            "n_leaves": int(clf_d.get_n_leaves()),
            "train_f1": round(float(f1_score(y_tr, clf_d.predict(X_tr_sc), average="macro")), 4),
            "cv_f1_mean": round(float(cv_d.mean()), 4),
            "cv_f1_std": round(float(cv_d.std()), 4),
            "test_f1": round(float(f1_score(y_te, pred_d, average="macro")), 4),
            "test_rmse": round(float(root_mean_squared_error(y_te, pred_d)), 4),
        })
    depth_df = pd.DataFrame(depth_rows)
    depth_df.to_csv(OUTPUT_DIR / "max_depth_curve.csv", index=False)
    save_depth_curve(depth_df, OUTPUT_DIR)

    # 5. Minimal Cost-Complexity Pruning (CCP) path
    path = DecisionTreeClassifier(criterion="gini", random_state=42).cost_complexity_pruning_path(X_tr_sc, y_tr)
    raw_alphas = np.unique(np.round(path.ccp_alphas, 6))
    alphas = raw_alphas[:-1] if len(raw_alphas) > 1 else raw_alphas
    ccp_rows = []
    for alpha in alphas:
        clf_a = DecisionTreeClassifier(criterion="gini", ccp_alpha=float(alpha), random_state=42)
        cv_a = cross_val_score(clf_a, X_tr_sc, y_tr, cv=skf, scoring="f1_macro")
        clf_a.fit(X_tr_sc, y_tr)
        pred_a = clf_a.predict(X_te_sc)
        ccp_rows.append({
            "ccp_alpha": float(alpha),
            "n_nodes": int(clf_a.tree_.node_count),
            "n_leaves": int(clf_a.get_n_leaves()),
            "depth": int(clf_a.get_depth()),
            "cv_f1_mean": round(float(cv_a.mean()), 4),
            "test_f1": round(float(f1_score(y_te, pred_a, average="macro")), 4),
            "test_rmse": round(float(root_mean_squared_error(y_te, pred_a)), 4),
        })
    ccp_df = pd.DataFrame(ccp_rows)
    ccp_df.to_csv(OUTPUT_DIR / "ccp_pruning_path.csv", index=False)
    best_alpha = float(ccp_df.sort_values(["cv_f1_mean", "n_nodes"], ascending=[False, True]).iloc[0]["ccp_alpha"])

    # 6. Hyperparameter selection via 5-fold Stratified CV
    best_cv_mean = -1.0
    best_params: dict[str, object] = {}
    for crit in ["gini", "entropy"]:
        for depth in [3, 4, 5, 6]:
            for msl in [1, 2, 4]:
                cand = DecisionTreeClassifier(criterion=crit, max_depth=depth, min_samples_leaf=msl, random_state=42)
                sc = cross_val_score(cand, X_tr_sc, y_tr, cv=skf, scoring="f1_macro").mean()
                if sc > best_cv_mean:
                    best_cv_mean = float(sc)
                    best_params = {"criterion": crit, "max_depth": depth, "min_samples_leaf": msl}

    # Train comparison models
    dt_base = DecisionTreeClassifier(criterion="gini", max_depth=None, random_state=42)
    cv_base = cross_val_score(dt_base, X_tr_clean, y_tr, cv=skf, scoring="f1_macro")
    dt_base.fit(X_tr_clean, y_tr)
    m_base, pred_base = evaluate("Baseline Unpruned (All 19)", "Multi-Class", dt_base, X_tr_clean, y_tr, X_te_clean, y_te, cv_base)

    dt_pre = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=2, random_state=42)
    cv_pre = cross_val_score(dt_pre, X_tr_clean, y_tr, cv=skf, scoring="f1_macro")
    dt_pre.fit(X_tr_clean, y_tr)
    m_pre, _ = evaluate("Pre-Pruned depth=4 (All 19)", "Multi-Class", dt_pre, X_tr_clean, y_tr, X_te_clean, y_te, cv_pre)

    dt_ccp = DecisionTreeClassifier(criterion="gini", ccp_alpha=best_alpha, random_state=42)
    cv_ccp = cross_val_score(dt_ccp, X_tr_sc, y_tr, cv=skf, scoring="f1_macro")
    dt_ccp.fit(X_tr_sc, y_tr)
    m_ccp, _ = evaluate(f"CCP-Pruned alpha={best_alpha:.4f} (Top-{top_k})", "Multi-Class", dt_ccp, X_tr_sc, y_tr, X_te_sc, y_te, cv_ccp)

    dt_best_sc = DecisionTreeClassifier(random_state=42, **best_params)
    cv_best = cross_val_score(dt_best_sc, X_tr_sc, y_tr, cv=skf, scoring="f1_macro")
    dt_best_sc.fit(X_tr_sc, y_tr)
    m_best_sc, pred_best = evaluate(
        f"Tuned Best ({best_params['criterion']}, Scaled, Top-{top_k})",
        "Multi-Class", dt_best_sc, X_tr_sc, y_tr, X_te_sc, y_te, cv_best,
    )

    dt_best_raw = DecisionTreeClassifier(random_state=42, **best_params)
    dt_best_raw.fit(X_tr_clean[selected_cols], y_tr)
    m_best_raw, _ = evaluate(
        f"Tuned Best ({best_params['criterion']}, Unscaled, Top-{top_k})",
        "Multi-Class", dt_best_raw, X_tr_clean[selected_cols], y_tr, X_te_clean[selected_cols], y_te, cv_best,
    )

    metric_rows = [m_base, m_pre, m_ccp, m_best_sc, m_best_raw]
    cm_panels = [
        ("Baseline Unpruned\n(All 19 Features)", confusion_matrix(y_te, pred_base), class_names),
        (f"Decision Tree (d={dt_pre.get_depth()}, leaves={dt_pre.get_n_leaves()})\n(All 19 Features)", confusion_matrix(y_te, dt_pre.predict(X_te_clean)), class_names),
    ]

    # Binary demo: High Arousal (HVHA/LVHA -> 1) vs Low Arousal (HVLA/LVLA -> 0)
    if set(["HVHA", "LVHA", "HVLA", "LVLA"]).issubset(class_names):
        y_bin = y_str.isin(["HVHA", "LVHA"]).astype(int).to_numpy()
        yb_tr, yb_te = y_bin[idx_tr], y_bin[idx_te]
        dt_bin = DecisionTreeClassifier(criterion="entropy", max_depth=3, min_samples_leaf=2, random_state=42)
        cv_bin = cross_val_score(dt_bin, X_tr_sc, yb_tr, cv=skf, scoring="f1_macro")
        dt_bin.fit(X_tr_sc, yb_tr)
        m_bin, pred_bin = evaluate("Binary Arousal (High vs Low)", "Binary", dt_bin, X_tr_sc, yb_tr, X_te_sc, yb_te, cv_bin)
        metric_rows.append(m_bin)
        cm_panels.append(("Binary Arousal\n(High vs Low)", confusion_matrix(yb_te, pred_bin), ["Low", "High"]))

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    # Per-class report for tuned best model
    rep_df = pd.DataFrame(
        classification_report(y_te, pred_best, target_names=class_names, output_dict=True, zero_division=0)
    ).T.round(4)
    rep_df.index.name = "class_or_avg"
    rep_df.to_csv(OUTPUT_DIR / "classification_report.csv")

    # Feature importance table (combine split importance from best model + MI over all 19)
    tree_imp_map = dict(zip(selected_cols, dt_best_raw.feature_importances_))
    imp_df = (
        pd.DataFrame({
            "feature": feature_cols,
            "selected_top_k": [c in selected_cols for c in feature_cols],
            "tree_importance": [round(float(tree_imp_map.get(c, 0.0)), 5) for c in feature_cols],
            "mutual_info": np.round(mi_scores, 5),
        })
        .sort_values(["tree_importance", "mutual_info"], ascending=[False, False])
        .reset_index(drop=True)
    )
    imp_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    # Export readable If-Else rules & diagram from depth=4, leaves=12 tree (physical EEG units)
    rules_txt = export_text(dt_pre, feature_names=feature_cols, class_names=class_names, decimals=3)
    (OUTPUT_DIR / "decision_tree_rules.txt").write_text(rules_txt, encoding="utf-8")

    # Save charts (no mindmap)
    save_workflow_flowchart(OUTPUT_DIR)
    save_confusion_matrix(cm_panels, OUTPUT_DIR)
    save_decision_tree(dt_pre, feature_cols, class_names, OUTPUT_DIR, max_display_depth=4)
    save_feature_importance(imp_df, OUTPUT_DIR, top_k=12)

    print("=" * 78)
    print("01-eeg-classification | Comprehensive Decision Tree EEG Evaluation")
    print("=" * 78)
    print(f"Data source   : {'synthetic_fallback' if is_synthetic else 'local_csv'} ({raw_rows} raw -> {len(df)} clean, {missing_before} NaN imputed)")
    print(f"Split         : Train={len(idx_tr)}, Test={len(idx_te)} (Stratified 80/20, leak-free)")
    print(f"Selected Top  : {selected_cols}")
    print(f"Best Params   : {best_params} | Best CCP Alpha: {best_alpha:.6f}")
    print("\n--- Model Comparison Metrics ---")
    print(metrics_df.to_string(index=False))
    print("\n--- Per-Class Report (Tuned Best Multi-Class) ---")
    print(rep_df.to_string())
    print("\n--- Top 10 Features ---")
    print(imp_df.head(10).to_string(index=False))
    print(f"\nSaved all outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
