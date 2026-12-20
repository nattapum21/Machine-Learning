"""Module 09: Benchmark reading/writing CSV, TSV, JSON, JSONL, Pickle, and SQLite."""

from __future__ import annotations

import sqlite3
import time

import pandas as pd
from load_data import CLUSTER_COLS, OUTPUT_DIR, load_dataset
from plot_result import plot_format_benchmark, plot_read_write_time
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def compute_silhouette(df: pd.DataFrame) -> float:
    X = SimpleImputer(strategy="median").fit_transform(df[CLUSTER_COLS])
    X_s = StandardScaler().fit_transform(X)
    labels = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X_s)
    return round(float(silhouette_score(X_s, labels)), 4)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset().drop_duplicates().reset_index(drop=True)

    csv_path = OUTPUT_DIR / "format_sample.csv"
    tsv_path = OUTPUT_DIR / "format_sample.tsv"
    json_path = OUTPUT_DIR / "format_sample.json"
    jsonl_path = OUTPUT_DIR / "format_sample.jsonl"
    sqlite_path = OUTPUT_DIR / "format_sample.sqlite"

    def write_sqlite(d: pd.DataFrame) -> None:
        with sqlite3.connect(sqlite_path) as conn:
            d.to_sql("eeg_records", conn, if_exists="replace", index=False)

    def read_sqlite() -> pd.DataFrame:
        with sqlite3.connect(sqlite_path) as conn:
            return pd.read_sql_query("SELECT * FROM eeg_records", conn)

    formats = [
        ("CSV", csv_path, lambda d: d.to_csv(csv_path, index=False), lambda: pd.read_csv(csv_path)),
        ("TSV", tsv_path, lambda d: d.to_csv(tsv_path, sep="\t", index=False), lambda: pd.read_csv(tsv_path, sep="\t")),
        ("JSON", json_path, lambda d: d.to_json(json_path, orient="records", indent=2), lambda: pd.read_json(json_path, orient="records")),
        ("JSONL", jsonl_path, lambda d: d.to_json(jsonl_path, orient="records", lines=True), lambda: pd.read_json(jsonl_path, orient="records", lines=True)),
        ("SQLite", sqlite_path, write_sqlite, read_sqlite),
    ]

    bench_rows = []
    for fmt_name, fpath, writer, reader in formats:
        t0 = time.perf_counter()
        writer(df)
        write_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        loaded = reader()
        read_ms = (time.perf_counter() - t1) * 1000.0

        size_kb = fpath.stat().st_size / 1024.0
        sil = compute_silhouette(loaded)
        bench_rows.append(
            {
                "format": fmt_name,
                "file_size_kb": round(size_kb, 2),
                "write_time_ms": round(write_ms, 2),
                "read_time_ms": round(read_ms, 2),
                "rows_loaded": len(loaded),
                "cols_loaded": loaded.shape[1],
                "kmeans_silhouette": sil,
                "shape_match": loaded.shape == df.shape,
            }
        )

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(OUTPUT_DIR / "format_benchmark.csv", index=False)

    plot_format_benchmark(bench_df, OUTPUT_DIR)
    plot_read_write_time(bench_df, OUTPUT_DIR)

    print("File Format Benchmark:")
    print(bench_df.to_string(index=False))
    print(f"\nSaved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
