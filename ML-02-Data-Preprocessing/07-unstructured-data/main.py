"""Module 07: Unstructured text preprocessing (cleaning, TF-IDF, similarity, clustering)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from load_data import NUMERIC_EEG, OUTPUT_DIR, load_dataset
from plot_result import plot_similarity_comparison, plot_tfidf_clusters
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


def clean_text(text: object) -> str:
    if pd.isna(text):
        return ""
    s = str(text).lower()
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def map_clusters(y_true: pd.Series, clusters: np.ndarray) -> np.ndarray:
    mapping = {c: y_true.iloc[clusters == c].mode().iloc[0] for c in np.unique(clusters)}
    return np.array([mapping[c] for c in clusters])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset().drop_duplicates().reset_index(drop=True)

    # Filter out missing notes for pure text analysis, fill empty otherwise
    df["clean_notes"] = df["notes"].apply(clean_text)
    valid_df = df[df["clean_notes"].str.len() > 0].reset_index(drop=True)
    y_true = valid_df["emotion_label"].astype(str).str.strip().reset_index(drop=True)

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=120)
    X_tfidf = vectorizer.fit_transform(valid_df["clean_notes"])
    X_tfidf_dense = X_tfidf.toarray()
    feature_names = vectorizer.get_feature_names_out()

    # Cosine vs Euclidean on first 24 notes
    sample_mat = X_tfidf_dense[:24]
    cos_sim = cosine_similarity(sample_mat)
    euc_dist = pairwise_distances(sample_mat, metric="euclidean")

    # K-Means clustering on TF-IDF
    km_text = KMeans(n_clusters=4, random_state=42, n_init=10)
    c_text = km_text.fit_predict(X_tfidf_dense)
    y_pred_text = map_clusters(y_true, c_text)

    # Extract top terms per cluster
    term_rows = []
    for cluster_id in range(4):
        center = km_text.cluster_centers_[cluster_id]
        top_idx = center.argsort()[::-1][:8]
        top_terms = ", ".join(feature_names[i] for i in top_idx)
        dominant_emotion = y_true.iloc[c_text == cluster_id].mode().iloc[0]
        term_rows.append(
            {
                "cluster_id": cluster_id,
                "size": int((c_text == cluster_id).sum()),
                "dominant_emotion": dominant_emotion,
                "top_terms": top_terms,
            }
        )
    terms_df = pd.DataFrame(term_rows)
    terms_df.to_csv(OUTPUT_DIR / "text_cluster_top_terms.csv", index=False)

    # Compare Numeric EEG vs TF-IDF Text vs Combined (EEG + SVD text features)
    X_num = SimpleImputer(strategy="median").fit_transform(valid_df[NUMERIC_EEG])
    X_num_scaled = StandardScaler().fit_transform(X_num)
    c_num = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X_num_scaled)
    y_pred_num = map_clusters(y_true, c_num)

    svd_comb = TruncatedSVD(n_components=8, random_state=42).fit_transform(X_tfidf)
    X_comb = np.hstack([X_num_scaled, StandardScaler().fit_transform(svd_comb)])
    c_comb = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X_comb)
    y_pred_comb = map_clusters(y_true, c_comb)

    metrics_df = pd.DataFrame(
        [
            {
                "representation": "TF-IDF Only",
                "silhouette_cosine": round(float(silhouette_score(X_tfidf_dense, c_text, metric="cosine")), 4),
                "silhouette_euclidean": round(float(silhouette_score(X_tfidf_dense, c_text, metric="euclidean")), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_tfidf_dense, c_text)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_tfidf_dense, c_text)), 2),
                "accuracy": round(float(accuracy_score(y_true, y_pred_text)), 4),
                "macro_f1": round(float(f1_score(y_true, y_pred_text, average="macro", zero_division=0)), 4),
            },
            {
                "representation": "EEG Numeric Only",
                "silhouette_cosine": round(float(silhouette_score(X_num_scaled, c_num, metric="cosine")), 4),
                "silhouette_euclidean": round(float(silhouette_score(X_num_scaled, c_num, metric="euclidean")), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_num_scaled, c_num)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_num_scaled, c_num)), 2),
                "accuracy": round(float(accuracy_score(y_true, y_pred_num)), 4),
                "macro_f1": round(float(f1_score(y_true, y_pred_num, average="macro", zero_division=0)), 4),
            },
            {
                "representation": "Combined (EEG+TF-IDF)",
                "silhouette_cosine": round(float(silhouette_score(X_comb, c_comb, metric="cosine")), 4),
                "silhouette_euclidean": round(float(silhouette_score(X_comb, c_comb, metric="euclidean")), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_comb, c_comb)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_comb, c_comb)), 2),
                "accuracy": round(float(accuracy_score(y_true, y_pred_comb)), 4),
                "macro_f1": round(float(f1_score(y_true, y_pred_comb, average="macro", zero_division=0)), 4),
            },
        ]
    )
    metrics_df.to_csv(OUTPUT_DIR / "unstructured_metrics.csv", index=False)

    coords_2d = TruncatedSVD(n_components=2, random_state=42).fit_transform(X_tfidf)
    plot_similarity_comparison(cos_sim, euc_dist, OUTPUT_DIR)
    plot_tfidf_clusters(coords_2d, c_text, y_true, metrics_df, OUTPUT_DIR)

    print("Top Terms per Text Cluster:")
    print(terms_df.to_string(index=False))
    print("\nUnstructured vs Numeric Clustering Metrics:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
