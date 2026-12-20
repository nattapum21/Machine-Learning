"""Module 04: Cleaning and encoding nominal, ordinal, and target categorical features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from load_data import EDU_ORDER, NOMINAL_COLS, NUMERIC_FEATURES, ORDINAL_COL, OUTPUT_DIR, load_dataset
from plot_result import plot_categorical_distributions, plot_encoding_comparison
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler


def standardize_gender(val: object) -> object:
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in {"m", "male"}:
        return "Male"
    if s in {"f", "female"}:
        return "Female"
    return str(val).strip().title()


def eval_feature_set(X: np.ndarray, y: np.ndarray, name: str) -> dict:
    X_scaled = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    c_lbl = km.fit_predict(X_scaled)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    scores = cross_validate(
        clf,
        X_scaled,
        y,
        cv=cv,
        scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
    )

    return {
        "encoding_method": name,
        "num_features": X.shape[1],
        "silhouette": round(float(silhouette_score(X_scaled, c_lbl)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_scaled, c_lbl)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, c_lbl)), 2),
        "clf_accuracy": round(float(scores["test_accuracy"].mean()), 4),
        "clf_precision": round(float(scores["test_precision_macro"].mean()), 4),
        "clf_recall": round(float(scores["test_recall_macro"].mean()), 4),
        "clf_macro_f1": round(float(scores["test_f1_macro"].mean()), 4),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset().drop_duplicates().reset_index(drop=True)

    # Clean strings before encoding
    df["gender"] = df["gender"].apply(standardize_gender)
    for col in ["ethnicity", "sensor_region", "session", "education_level", "emotion_label"]:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())

    # Impute missing values
    df.loc[(df["age"] < 10) | (df["age"] > 100), "age"] = np.nan
    num_df = pd.DataFrame(
        SimpleImputer(strategy="median").fit_transform(df[NUMERIC_FEATURES]),
        columns=NUMERIC_FEATURES,
    )
    cat_cols = NOMINAL_COLS + [ORDINAL_COL]
    cat_df = pd.DataFrame(
        SimpleImputer(strategy="most_frequent").fit_transform(df[cat_cols]),
        columns=cat_cols,
    )

    # Encoding summary
    summary_rows = []
    for col in cat_cols + ["emotion_label"]:
        summary_rows.append(
            {
                "column": col,
                "role": "target" if col == "emotion_label" else ("ordinal" if col == ORDINAL_COL else "nominal"),
                "n_unique": int(df[col].nunique(dropna=True)),
                "recommended_encoding": (
                    "LabelEncoder (target only)"
                    if col == "emotion_label"
                    else ("OrdinalEncoder" if col == ORDINAL_COL else "OneHotEncoder")
                ),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_DIR / "encoding_summary.csv", index=False)

    # Label encode target
    le = LabelEncoder()
    y = le.fit_transform(df["emotion_label"])

    # Ordinal encode all categories (not ideal for nominal, shown for comparison)
    ord_all = OrdinalEncoder().fit_transform(cat_df[cat_cols])

    # Proper mixed encoding: Ordinal for education + OneHot for nominal
    ord_edu = OrdinalEncoder(categories=[EDU_ORDER]).fit_transform(cat_df[[ORDINAL_COL]])
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ohe_nom = ohe.fit_transform(cat_df[NOMINAL_COLS])
    ohe_cols = list(ohe.get_feature_names_out(NOMINAL_COLS))

    X_num_only = num_df.values
    X_ord_all = np.hstack([num_df.values, ord_all])
    X_proper_ohe = np.hstack([num_df.values, ord_edu, ohe_nom])

    # Save sample of encoded table
    encoded_sample = pd.concat(
        [
            num_df[["age", "valence", "arousal"]].head(10),
            pd.DataFrame(ord_edu[:10], columns=["education_ord"]),
            pd.DataFrame(ohe_nom[:10], columns=ohe_cols),
            pd.Series(y[:10], name="emotion_label_id"),
        ],
        axis=1,
    )
    encoded_sample.to_csv(OUTPUT_DIR / "encoded_sample.csv", index=False)

    metrics_df = pd.DataFrame(
        [
            eval_feature_set(X_num_only, y, "Numeric Only"),
            eval_feature_set(X_ord_all, y, "Numeric + Ordinal All"),
            eval_feature_set(X_proper_ohe, y, "Numeric + OHE/Ordinal"),
        ]
    )
    metrics_df.to_csv(OUTPUT_DIR / "encoding_metrics.csv", index=False)

    clean_plot_df = pd.concat([cat_df, df["emotion_label"]], axis=1)
    plot_categorical_distributions(clean_plot_df, OUTPUT_DIR)
    plot_encoding_comparison(metrics_df, OUTPUT_DIR)

    print("Encoding Summary:")
    print(summary_df.to_string(index=False))
    print("\nEncoding Metrics Comparison:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
