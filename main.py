"""Main entry: pull embeddings from Milvus and produce an inspection report.

Edit the CONFIG block below and run::

    python -m embedding_viz.main
    # or
    python embedding_viz/main.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

# Make the script runnable both ways:
#   python -m embedding_viz.main
#   python embedding_viz/main.py
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from embedding_viz.cluster import (
    cluster as cluster_points,
    cluster_centroids,
    cluster_representatives,
)
from embedding_viz.cluster_summary import summarize_clusters
from embedding_viz.config import LLMConfig, MilvusConfig
from embedding_viz.milvus_client import fetch_embeddings, list_collections
from embedding_viz.reducer import reduce
from embedding_viz.stats import (
    compute_stats,
    nearest_neighbor_distances,
    pairwise_cosine_sample,
)
from embedding_viz.visualizer import build_distribution_png, build_scatter_html


# ============================================================================
# EDIT ME — inputs for one inspection run
# ============================================================================

# Set to True to just print the available collections and exit.
LIST_COLLECTIONS_ONLY = False

# Milvus database / collection to inspect.
DATABASE = "VacationHomeDB"
COLLECTION = "vacation_home_embeddings_temp_1778623444"

# How many rows to pull. Keep <= 20000 for reasonable plotting time.
LIMIT = 5000

# Server-side filter (Milvus boolean expression). "" means no filter.
# Example: 'source == "manual"' or 'doc_id in ["a","b","c"]'.
EXPR = ""

# None -> auto-detect the first vector field on the schema.
VECTOR_FIELD: str | None = None

# None -> pull every scalar field. Otherwise list the ones you want, e.g.
# ["text", "source", "doc_id"].
METADATA_FIELDS: list[str] | None = None

# Dimensionality reduction method for the scatter plot: "umap" | "tsne" | "pca"
METHOD = "umap"

# Metadata column used to color the scatter when clustering is disabled.
# When CLUSTER is True this is overridden by cluster id.
COLOR_FIELD: str | None = None

# ---- Clustering -----------------------------------------------------------
# Group nearby points so we can label each blob.
CLUSTER = True
# "hdbscan" (no preset K, marks outliers as noise) | "kmeans"
CLUSTER_METHOD = "hdbscan"
# "projection" (cluster the 2D UMAP/t-SNE/PCA output — visual blobs match
# the plot) | "embedding" (cluster the original high-D vectors with cosine,
# more semantically grounded but may not match what the eye sees)
CLUSTER_SPACE = "projection"
# HDBSCAN: smallest blob size we consider a cluster. Bumped automatically
# down for tiny datasets in cluster.py.
HDBSCAN_MIN_CLUSTER_SIZE = 30
# KMeans: number of clusters.
KMEANS_N_CLUSTERS = 12
# Per cluster, how many representative chunks to send to the LLM.
SAMPLES_PER_CLUSTER = 8

# ---- LLM cluster labeling -------------------------------------------------
# Skip the LLM call entirely (faster, no network).
LLM_LABEL_CLUSTERS = True
# Which metadata column holds the chunk text the LLM should read. None ->
# the cluster_summary module falls back to the longest string field on each
# row.
TEXT_FIELD: str | None = "text"
# Truncate each representative chunk to this many characters before sending.
MAX_CHARS_PER_CHUNK = 500

# Where reports go. Created if missing.
OUTPUT_DIR = "reports/embedding_viz_update"

# Random seed for sampling and the reduction algorithm.
SEED = 0

# ============================================================================


def _print_stats(stats, embeddings: np.ndarray) -> None:
    print(f"\nFetched {embeddings.shape[0]} embeddings of dim {embeddings.shape[1]}")
    print("Summary statistics:")
    print(stats.pretty())
    if stats.pairwise_cos_mean > 0.6:
        print(
            "\n[!] mean pairwise cosine > 0.6 — embeddings look collapsed; "
            "expect retrieval to struggle to discriminate."
        )
    if stats.duplicate_rate > 0.05:
        print(
            f"\n[!] {stats.duplicate_rate:.1%} of rows have a near-duplicate "
            "neighbor; consider deduplicating before indexing."
        )
    if stats.norm_std / max(stats.norm_mean, 1e-6) > 0.05 and stats.norm_mean > 0.1:
        print(
            "\n[!] L2 norms vary noticeably across rows; if your retrieval "
            "uses inner-product distance, normalize before indexing."
        )


def main() -> None:
    cfg = MilvusConfig()
    cfg.database = DATABASE

    if LIST_COLLECTIONS_ONLY:
        print(f"Collections in database '{cfg.database}':")
        for name in list_collections(cfg):
            print(f"  - {name}")
        return

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Connecting to {cfg.host}:{cfg.port} (db={cfg.database})")
    embeddings, rows, vector_field = fetch_embeddings(
        cfg,
        COLLECTION,
        limit=LIMIT,
        vector_field=VECTOR_FIELD,
        metadata_fields=METADATA_FIELDS,
        expr=EXPR,
    )
    print(f"Vector field used: {vector_field}")

    if embeddings.shape[0] == 0:
        print("No rows returned. Check COLLECTION and EXPR.")
        return

    stats = compute_stats(embeddings, seed=SEED)
    _print_stats(stats, embeddings)

    (output_dir / "stats.json").write_text(json.dumps(asdict(stats), indent=2))

    norms = np.linalg.norm(embeddings, axis=1)
    pw = pairwise_cosine_sample(embeddings, sample=2000, seed=SEED)
    nn = nearest_neighbor_distances(embeddings, k=1).ravel()
    build_distribution_png(
        norms, pw, nn, output_path=output_dir / "distributions.png"
    )

    print(f"Reducing to 2D with {METHOD}...")
    coords = reduce(embeddings, method=METHOD, n_components=2, seed=SEED)

    labels: np.ndarray | None = None
    centroids: dict[int, tuple[float, float]] | None = None
    summaries: dict[int, dict[str, str]] | None = None

    if CLUSTER:
        print(f"Clustering with {CLUSTER_METHOD} on {CLUSTER_SPACE} space...")
        labels = cluster_points(
            coords,
            embeddings,
            method=CLUSTER_METHOD,
            space=CLUSTER_SPACE,
            min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
            n_clusters=KMEANS_N_CLUSTERS,
            seed=SEED,
        )
        n_clusters = int((np.unique(labels) >= 0).sum())
        n_noise = int((labels == -1).sum())
        print(f"  -> {n_clusters} clusters, {n_noise} noise points")
        centroids = cluster_centroids(coords, labels)

        if LLM_LABEL_CLUSTERS and n_clusters > 0:
            llm_cfg = LLMConfig()
            llm_cfg.assert_ready()
            reps = cluster_representatives(
                coords, rows, labels, samples_per_cluster=SAMPLES_PER_CLUSTER
            )
            print(f"Asking on-prem LLM ({llm_cfg.model}) to label {len(reps)} clusters...")
            summaries = summarize_clusters(
                reps,
                text_field=TEXT_FIELD,
                model=llm_cfg.model,
                api_key=llm_cfg.api_key,
                base_url=llm_cfg.base_url,
                verify_ssl=llm_cfg.verify_ssl,
                max_chars_per_chunk=MAX_CHARS_PER_CHUNK,
            )
            (output_dir / "cluster_summaries.json").write_text(
                json.dumps(
                    {str(k): v for k, v in summaries.items()},
                    indent=2,
                    ensure_ascii=False,
                )
            )

    scatter_path = build_scatter_html(
        coords,
        rows,
        output_path=output_dir / "scatter.html",
        color_field=COLOR_FIELD,
        cluster_labels=labels,
        cluster_summaries=summaries,
        cluster_centroids=centroids,
        title=f"{COLLECTION} — {METHOD} ({embeddings.shape[0]} pts)",
    )

    df = pd.DataFrame(rows)
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]
    if labels is not None:
        df["cluster_id"] = labels
        if summaries:
            df["cluster_label"] = [
                "" if cid == -1
                else summaries.get(int(cid), {}).get("label", "")
                for cid in labels
            ]
    df.to_csv(output_dir / "points.csv", index=False)

    print("\nReport written to:")
    print(f"  {scatter_path}")
    print(f"  {output_dir / 'distributions.png'}")
    print(f"  {output_dir / 'stats.json'}")
    print(f"  {output_dir / 'points.csv'}")
    if summaries:
        print(f"  {output_dir / 'cluster_summaries.json'}")


if __name__ == "__main__":
    main()
