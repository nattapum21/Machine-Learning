"""Clean, minimal Decision Tree classification pipeline for EEG emotion data."""

from __future__ import annotations

import pandas as pd
from load_data import OUTPUT_DIR, load_eeg_data
from plot_result import save_confusion_matrix, save_decision_tree, save_workflow_flowchart
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, feature_cols, target_col, is_synthetic = load_eeg_data()

    # Clean duplicates & encode target labels
    df = df.drop_duplicates().reset_index(drop=True)
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str).str.strip())
    class_names = list(le.classes_)

    # Split before preprocessing to prevent data leakage
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 1. Handle missing values (median fitted on train only)
    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train_raw), columns=feature_cols)
    X_test_imp = pd.DataFrame(imputer.transform(X_test_raw), columns=feature_cols)

    # 2. Feature selection (Mutual Information fitted on train only)
    mi = pd.Series(mutual_info_classif(X_train_imp, y_train, random_state=42), index=feature_cols)
    selected_cols = list(mi.sort_values(ascending=False).head(min(10, len(feature_cols))).index)

    # 3. Scale features (StandardScaler fitted on train only — verifies DT scale invariance)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_imp[selected_cols]), columns=selected_cols)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test_imp[selected_cols]), columns=selected_cols)

    # Train Decision Tree (fit unscaled copy for readable physical thresholds in decision_tree.png)
    params = {"criterion": "gini", "max_depth": 4, "min_samples_leaf": 2, "random_state": 42}
    clf_scaled = DecisionTreeClassifier(**params).fit(X_train_scaled, y_train)
    clf_plot = DecisionTreeClassifier(**params).fit(X_train_imp[selected_cols], y_train)
    y_pred = clf_scaled.predict(X_test_scaled)

    # Save metrics CSV (Accuracy, Precision, Recall, F1-score, RMSE)
    metrics = pd.DataFrame(
        [
            {
                "model": "DecisionTreeClassifier",
                "data_source": "synthetic_fallback" if is_synthetic else "local_csv",
                "n_features_selected": len(selected_cols),
                "depth": int(clf_scaled.get_depth()),
                "n_leaves": int(clf_scaled.get_n_leaves()),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "rmse": round(float(root_mean_squared_error(y_test, y_pred)), 4),
            }
        ]
    )
    metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    # Save evaluation charts
    cm = confusion_matrix(y_test, y_pred)
    save_workflow_flowchart(OUTPUT_DIR)
    save_confusion_matrix(cm, class_names, OUTPUT_DIR)
    save_decision_tree(clf_plot, selected_cols, class_names, OUTPUT_DIR)

    print("Selected Top Features:", selected_cols)
    print("\nDecision Tree EEG Classification Metrics:")
    print(metrics.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
