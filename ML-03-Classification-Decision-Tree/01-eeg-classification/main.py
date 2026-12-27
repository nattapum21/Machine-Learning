"""01-eeg-classification: Leak-free preprocessing & Decision Tree EEG classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
from load_data import OUTPUT_DIR, extract_eeg_domain_features, load_eeg_dataset
from plot_result import (
    plot_confusion_matrices,
    plot_decision_tree_diagram,
    plot_depth_curve,
    plot_feature_importance,
    plot_workflow_flowchart,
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
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text


class IQRClipper:
    """Leak-free IQR outlier clipper fitted strictly on training data."""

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
        clipped = df.copy()
        for col, (lo, hi) in self.bounds_.items():
            clipped[col] = clipped[col].clip(lower=lo, upper=hi)
        return clipped


def preprocess_split(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    add_domain_features: bool = True,
    scale: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Apply leak-free preprocessing: impute -> IQR clip -> feature extract -> scale."""
    imp = SimpleImputer(strategy="median")
    X_tr = pd.DataFrame(imp.fit_transform(X_train_raw), columns=X_train_raw.columns, index=X_train_raw.index)
    X_te = pd.DataFrame(imp.transform(X_test_raw), columns=X_test_raw.columns, index=X_test_raw.index)

    clipper = IQRClipper(factor=1.5).fit(X_tr)
    X_tr = clipper.transform(X_tr)
    X_te = clipper.transform(X_te)

    if add_domain_features:
        eng_tr = extract_eeg_domain_features(X_tr)
        eng_te = extract_eeg_domain_features(X_te)
        if not eng_tr.empty:
            X_tr = pd.concat([X_tr, eng_tr], axis=1)
            X_te = pd.concat([X_te, eng_te], axis=1)

    feature_names = list(X_tr.columns)
    if scale:
        scaler = StandardScaler()
        X_tr = pd.DataFrame(scaler.fit_transform(X_tr), columns=feature_names, index=X_tr.index)
        X_te = pd.DataFrame(scaler.transform(X_te), columns=feature_names, index=X_te.index)
    return X_tr, X_te, feature_names


def evaluate_model(
    model_name: str,
    task_type: str,
    split_type: str,
    clf: DecisionTreeClassifier,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    y_te: np.ndarray,
    cv_scores: np.ndarray | None = None,
) -> tuple[dict[str, object], np.ndarray]:
    """Evaluate Decision Tree classifier with Accuracy, Precision, Recall, F1, and RMSE."""
    y_pred = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)

    acc = float(accuracy_score(y_te, y_pred))
    prec = float(precision_score(y_te, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_te, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
    rmse_label = float(root_mean_squared_error(y_te, y_pred))

    if task_type == "Binary":
        roc_auc = float(roc_auc_score(y_te, y_proba[:, 1]))
        rmse_prob = float(root_mean_squared_error(y_te, y_proba[:, 1]))
    else:
        y_oh = np.eye(y_proba.shape[1])[y_te]
        roc_auc = float(roc_auc_score(y_te, y_proba, multi_class="ovr", average="macro"))
        rmse_prob = float(np.sqrt(np.mean((y_oh - y_proba) ** 2)))

    row = {
        "model": model_name,
        "task": task_type,
        "split": split_type,
        "depth": int(clf.get_depth()),
        "n_leaves": int(clf.get_n_leaves()),
        "train_f1": round(float(f1_score(y_tr, clf.predict(X_tr), average="macro", zero_division=0)), 4),
        "cv_f1_mean": round(float(cv_scores.mean()), 4) if cv_scores is not None else np.nan,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "rmse": round(rmse_label, 4),
        "rmse_prob": round(rmse_prob, 4),
        "roc_auc": round(roc_auc, 4),
    }
    return row, y_pred


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    loaded = load_eeg_dataset()
    raw_df = loaded.df.copy()

    # Basic integrity stats before deduplication
    raw_rows = len(raw_df)
    raw_dups = int(raw_df.duplicated().sum())
    raw_missing = int(raw_df[loaded.feature_cols].isna().sum().sum())

    df = raw_df.drop_duplicates().reset_index(drop=True)
    y_str = df[loaded.target_col].astype(str).str.strip()
    le = LabelEncoder()
    y = le.fit_transform(y_str)
    class_names = list(le.classes_)
    X_raw = df[loaded.feature_cols].apply(pd.to_numeric, errors="coerce")

    has_subjects = loaded.subject_col is not None and df[loaded.subject_col].nunique() >= 5
    groups = df[loaded.subject_col].astype(str).to_numpy() if has_subjects else None

    # Save dataset summary
    summary_rows = [
        {"metric": "data_source", "value": loaded.source_name},
        {"metric": "is_synthetic_fallback", "value": loaded.is_synthetic},
        {"metric": "raw_rows", "value": raw_rows},
        {"metric": "duplicate_rows_removed", "value": raw_dups},
        {"metric": "clean_rows", "value": len(df)},
        {"metric": "missing_feature_cells_before_impute", "value": raw_missing},
        {"metric": "base_feature_count", "value": len(loaded.feature_cols)},
        {"metric": "num_classes", "value": len(class_names)},
        {"metric": "classes", "value": ", ".join(class_names)},
        {"metric": "unique_subjects", "value": int(df[loaded.subject_col].nunique()) if has_subjects else 0},
    ]
    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "dataset_summary.csv", index=False)

    # 1. Leak-free primary split (Subject-Wise when subject_id exists, else Stratified 80/20)
    if has_subjects and groups is not None:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        tr_idx, te_idx = next(gss.split(X_raw, y, groups))
        primary_split_name = "Subject-Wise (75/25)"
        cv_splitter = GroupKFold(n_splits=5)
        cv_groups = groups[tr_idx]
    else:
        tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=42)
        primary_split_name = "Stratified (80/20)"
        cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_groups = None

    # Leak-free preprocessing fitted on training split only
    X_base_tr, X_base_te, base_cols = preprocess_split(
        X_raw.iloc[tr_idx], X_raw.iloc[te_idx], add_domain_features=False, scale=True
    )
    X_eng_tr, X_eng_te, eng_cols = preprocess_split(
        X_raw.iloc[tr_idx], X_raw.iloc[te_idx], add_domain_features=True, scale=True
    )
    # Also verify scale-invariance of Decision Tree (unscaled domain features)
    X_unsc_tr, X_unsc_te, _ = preprocess_split(
        X_raw.iloc[tr_idx], X_raw.iloc[te_idx], add_domain_features=True, scale=False
    )
    y_tr, y_te = y[tr_idx], y[te_idx]

    # Mutual Information feature selection (computed strictly on train split)
    mi_scores = mutual_info_classif(X_eng_tr, y_tr, random_state=42)
    mi_series = pd.Series(mi_scores, index=eng_cols).sort_values(ascending=False)
    top_k = min(15, len(eng_cols))
    selected_cols = list(mi_series.head(top_k).index)

    # 2. Baseline Unpruned Decision Tree (raw 32ch + 5 bands)
    dt_base = DecisionTreeClassifier(criterion="gini", random_state=42)
    cv_base = cross_val_score(
        DecisionTreeClassifier(criterion="gini", random_state=42),
        X_base_tr, y_tr, cv=cv_splitter, groups=cv_groups, scoring="f1_macro",
    )
    dt_base.fit(X_base_tr, y_tr)
    m_base, pred_base = evaluate_model(
        "DT Baseline (Unpruned, Base Features)", "Multi-Class", primary_split_name,
        dt_base, X_base_tr, y_tr, X_base_te, y_te, cv_base,
    )

    # 3. Depth Sweep on preprocessed + domain-engineered EEG features
    depth_rows = []
    for d in [1, 2, 3, 4, 5, 6, 8, 10, None]:
        clf_d = DecisionTreeClassifier(criterion="gini", max_depth=d, random_state=42)
        cv_d = cross_val_score(clf_d, X_eng_tr, y_tr, cv=cv_splitter, groups=cv_groups, scoring="f1_macro")
        clf_d.fit(X_eng_tr, y_tr)
        pred_d = clf_d.predict(X_eng_te)
        depth_rows.append({
            "max_depth": "None" if d is None else str(d),
            "actual_depth": int(clf_d.get_depth()),
            "n_leaves": int(clf_d.get_n_leaves()),
            "train_f1": round(float(f1_score(y_tr, clf_d.predict(X_eng_tr), average="macro")), 4),
            "cv_f1_mean": round(float(cv_d.mean()), 4),
            "test_f1": round(float(f1_score(y_te, pred_d, average="macro")), 4),
            "test_rmse": round(float(root_mean_squared_error(y_te, pred_d)), 4),
        })
    depth_df = pd.DataFrame(depth_rows)
    depth_df.to_csv(OUTPUT_DIR / "max_depth_curve.csv", index=False)
    plot_depth_curve(depth_df, OUTPUT_DIR)

    # 4. Cost-Complexity Pruning (CCP) Path
    ccp_path = DecisionTreeClassifier(criterion="gini", random_state=42).cost_complexity_pruning_path(X_eng_tr, y_tr)
    raw_alphas = np.unique(np.round(ccp_path.ccp_alphas, 6))
    alphas = raw_alphas[:-1] if len(raw_alphas) > 1 else raw_alphas
    ccp_rows = []
    for alpha in alphas:
        clf_a = DecisionTreeClassifier(criterion="gini", ccp_alpha=float(alpha), random_state=42)
        cv_a = cross_val_score(clf_a, X_eng_tr, y_tr, cv=cv_splitter, groups=cv_groups, scoring="f1_macro")
        clf_a.fit(X_eng_tr, y_tr)
        pred_a = clf_a.predict(X_eng_te)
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
    best_ccp_alpha = float(ccp_df.sort_values(["cv_f1_mean", "n_nodes"], ascending=[False, True]).iloc[0]["ccp_alpha"])

    # 5. Select Best Multi-Class Decision Tree via CV (criterion x max_depth x min_samples_leaf x ccp_alpha)
    best_score = -1.0
    best_params: dict[str, object] = {}
    for crit in ["gini", "entropy"]:
        for depth in [3, 4, 5, 6]:
            for msl in [1, 2, 4]:
                for alpha in [0.0, best_ccp_alpha]:
                    cand = DecisionTreeClassifier(
                        criterion=crit, max_depth=depth, min_samples_leaf=msl, ccp_alpha=alpha, random_state=42
                    )
                    sc = cross_val_score(cand, X_eng_tr, y_tr, cv=cv_splitter, groups=cv_groups, scoring="f1_macro").mean()
                    if sc > best_score:
                        best_score = float(sc)
                        best_params = {
                            "criterion": crit,
                            "max_depth": depth,
                            "min_samples_leaf": msl,
                            "ccp_alpha": alpha,
                        }

    dt_best = DecisionTreeClassifier(random_state=42, **best_params)
    cv_best = cross_val_score(
        DecisionTreeClassifier(random_state=42, **best_params),
        X_eng_tr, y_tr, cv=cv_splitter, groups=cv_groups, scoring="f1_macro",
    )
    dt_best.fit(X_eng_tr, y_tr)
    m_best, pred_best = evaluate_model(
        "DT Tuned Best (Scaled + Engineered)", "Multi-Class", primary_split_name,
        dt_best, X_eng_tr, y_tr, X_eng_te, y_te, cv_best,
    )

    # Unscaled comparison (demonstrates Decision Tree scale invariance)
    dt_unsc = DecisionTreeClassifier(random_state=42, **best_params)
    dt_unsc.fit(X_unsc_tr, y_tr)
    m_unsc, _ = evaluate_model(
        "DT Tuned Best (Unscaled + Engineered)", "Multi-Class", primary_split_name,
        dt_unsc, X_unsc_tr, y_tr, X_unsc_te, y_te, cv_best,
    )

    # Top-K MI Selected features model
    dt_mi = DecisionTreeClassifier(random_state=42, **best_params)
    cv_mi = cross_val_score(
        DecisionTreeClassifier(random_state=42, **best_params),
        X_eng_tr[selected_cols], y_tr, cv=cv_splitter, groups=cv_groups, scoring="f1_macro",
    )
    dt_mi.fit(X_eng_tr[selected_cols], y_tr)
    m_mi, _ = evaluate_model(
        f"DT Tuned Best (Top-{top_k} MI Selected)", "Multi-Class", primary_split_name,
        dt_mi, X_eng_tr[selected_cols], y_tr, X_eng_te[selected_cols], y_te, cv_mi,
    )

    # 6. Stratified 80/20 Multi-Class comparison
    s_tr_idx, s_te_idx = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=42)
    Xs_tr, Xs_te, _ = preprocess_split(X_raw.iloc[s_tr_idx], X_raw.iloc[s_te_idx], add_domain_features=True, scale=True)
    ys_tr, ys_te = y[s_tr_idx], y[s_te_idx]
    dt_strat = DecisionTreeClassifier(random_state=42, **best_params)
    cv_strat = cross_val_score(
        DecisionTreeClassifier(random_state=42, **best_params),
        Xs_tr, ys_tr, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), scoring="f1_macro",
    )
    dt_strat.fit(Xs_tr, ys_tr)
    m_strat, pred_strat = evaluate_model(
        "DT Tuned Best (Scaled + Engineered)", "Multi-Class", "Stratified (80/20)",
        dt_strat, Xs_tr, ys_tr, Xs_te, ys_te, cv_strat,
    )

    # 7. Binary Classification Demo: High Arousal (HVHA/LVHA -> 1) vs Low Arousal (HVLA/LVLA -> 0)
    cm_panels = [
        (f"Baseline Multi-Class\n({primary_split_name})", confusion_matrix(y_te, pred_base), class_names),
        (f"Tuned Multi-Class\n({primary_split_name})", confusion_matrix(y_te, pred_best), class_names),
    ]
    metric_rows = [m_base, m_best, m_unsc, m_mi, m_strat]

    if set(["HVHA", "LVHA", "HVLA", "LVLA"]).issubset(class_names):
        y_bin = y_str.isin(["HVHA", "LVHA"]).astype(int).to_numpy()
        yb_tr, yb_te = y_bin[tr_idx], y_bin[te_idx]
        dt_bin = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)
        cv_bin = cross_val_score(
            DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42),
            X_eng_tr, yb_tr, cv=cv_splitter, groups=cv_groups, scoring="f1_macro",
        )
        dt_bin.fit(X_eng_tr, yb_tr)
        m_bin, pred_bin = evaluate_model(
            "DT Binary Arousal (High vs Low)", "Binary", primary_split_name,
            dt_bin, X_eng_tr, yb_tr, X_eng_te, yb_te, cv_bin,
        )
        metric_rows.append(m_bin)
        cm_panels.append(
            (f"Binary High/Low Arousal\n({primary_split_name})", confusion_matrix(yb_te, pred_bin), ["Low", "High"])
        )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUTPUT_DIR / "evaluation_metrics.csv", index=False)

    # Per-class report for best tuned multi-class model
    rep = pd.DataFrame(
        classification_report(y_te, pred_best, target_names=class_names, output_dict=True, zero_division=0)
    ).T.round(4)
    rep.index.name = "class_or_avg"
    rep.to_csv(OUTPUT_DIR / "classification_report.csv")

    # Feature importance table
    imp_df = (
        pd.DataFrame({
            "feature": eng_cols,
            "tree_importance": np.round(dt_best.feature_importances_, 5),
            "mutual_info": np.round(mi_scores, 5),
            "is_engineered": [c not in loaded.feature_cols for c in eng_cols],
        })
        .sort_values(["tree_importance", "mutual_info"], ascending=[False, False])
        .reset_index(drop=True)
    )
    imp_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    # Save readable text decision rules (use unscaled model so thresholds are in physical units!)
    rules_txt = export_text(dt_unsc, feature_names=eng_cols, class_names=class_names, decimals=3)
    (OUTPUT_DIR / "decision_tree_rules.txt").write_text(rules_txt, encoding="utf-8")

    # Generate all required plots inside outputs/
    plot_workflow_flowchart(OUTPUT_DIR, is_synthetic=loaded.is_synthetic)
    plot_confusion_matrices(cm_panels, OUTPUT_DIR)
    plot_decision_tree_diagram(dt_unsc, eng_cols, class_names, OUTPUT_DIR, max_display_depth=4)
    plot_feature_importance(imp_df, OUTPUT_DIR, top_k=12)

    print("=" * 78)
    print("01-eeg-classification | Decision Tree EEG Classification Summary")
    print("=" * 78)
    print(f"Data source   : {loaded.source_name} (synthetic={loaded.is_synthetic})")
    print(f"Rows / Split  : {raw_rows} raw -> {len(df)} clean | Train={len(tr_idx)}, Test={len(te_idx)} ({primary_split_name})")
    print(f"Missing cells : {raw_missing} imputed (median fit on train only)")
    print(f"Best params   : {best_params}")
    print(f"Best CCP alpha: {best_ccp_alpha:.6f}")
    print("\n--- Evaluation Metrics (Accuracy, Precision, Recall, F1, RMSE, ROC-AUC) ---")
    print(metrics_df.to_string(index=False))
    print("\n--- Top 10 EEG Features ---")
    print(imp_df.head(10).to_string(index=False))
    print("\n--- Per-Class Classification Report (Best Tuned Multi-Class) ---")
    print(rep.to_string())
    print(f"\nSaved all outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
