"""Clean, minimal Decision Tree classification pipeline for EEG emotion data."""

from __future__ import annotations

import pandas as pd
from load_data import OUTPUT_DIR, load_eeg_data
from plot_result import save_confusion_matrix, save_decision_tree, save_workflow_flowchart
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
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, feature_cols, target_col, is_synthetic = load_eeg_data()

    # Prepare features & encoded labels (drop duplicates first)
    df = df.drop_duplicates().reset_index(drop=True)
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str).str.strip())
    class_names = list(le.classes_)

    # Split before imputation to avoid data leakage
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(imputer.fit_transform(X_train_raw), columns=feature_cols)
    X_test = pd.DataFrame(imputer.transform(X_test_raw), columns=feature_cols)

    # Train Decision Tree Classifier
    clf = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=2, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # Evaluate and save metrics CSV
    metrics = pd.DataFrame(
        [
            {
                "model": "DecisionTreeClassifier",
                "data_source": "synthetic_fallback" if is_synthetic else "local_csv",
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "depth": int(clf.get_depth()),
                "n_leaves": int(clf.get_n_leaves()),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "rmse": round(float(root_mean_squared_error(y_test, y_pred)), 4),
            }
        ]
    )
    metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    # Save required PNG figures
    cm = confusion_matrix(y_test, y_pred)
    save_workflow_flowchart(OUTPUT_DIR)
    save_confusion_matrix(cm, class_names, OUTPUT_DIR)
    save_decision_tree(clf, feature_cols, class_names, OUTPUT_DIR)

    print("Decision Tree EEG Classification Metrics:")
    print(metrics.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
