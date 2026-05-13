"""Cluster the embedding points so we can label each blob in the scatter.

We cluster in the projected 2D space by default (so the labels match the
visual blobs in the plot), but you can switch to the original embedding
space if you trust UMAP less than the high-D cosine geometry. HDBSCAN is
the default because it doesn't need a preset K, handles variable density,
and flags outliers with label ``-1``.
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans

Method = Literal["hdbscan", "kmeans"]
Space = Literal["projection", "embedding"]


def cluster(
    coords: np.ndarray,
    embeddings: np.ndarray,
    *,
    method: Method = "hdbscan",
    space: Space = "projection",
    min_cluster_size: int = 30,
    n_clusters: int = 12,
    seed: int = 0,
) -> np.ndarray:
    """Return a per-point cluster label.

    ``-1`` means "noise / no cluster" (HDBSCAN only).
    """
    if space == "embedding":
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        x = embeddings / norms
    else:
        x = coords

    if method == "hdbscan":
        mcs = max(5, min(min_cluster_size, max(5, len(x) // 20)))
        return HDBSCAN(min_cluster_size=mcs).fit_predict(x)

    if method == "kmeans":
        k = max(2, min(n_clusters, len(x) - 1))
        return KMeans(
            n_clusters=k, random_state=seed, n_init="auto"
        ).fit_predict(x)

    raise ValueError(f"unknown clustering method: {method}")


def cluster_representatives(
    coords: np.ndarray,
    rows: Sequence[dict],
    labels: np.ndarray,
    *,
    samples_per_cluster: int = 8,
) -> dict[int, list[dict]]:
    """Pick representative rows per cluster (closest to the 2D centroid)."""
    out: dict[int, list[dict]] = {}
    for cluster_id in np.unique(labels):
        if cluster_id == -1:
            continue
        idx = np.where(labels == cluster_id)[0]
        if idx.size == 0:
            continue
        centroid = coords[idx].mean(axis=0)
        order = idx[np.argsort(np.linalg.norm(coords[idx] - centroid, axis=1))]
        picked = order[:samples_per_cluster].tolist()
        out[int(cluster_id)] = [rows[i] for i in picked]
    return out


def cluster_centroids(
    coords: np.ndarray, labels: np.ndarray
) -> dict[int, tuple[float, float]]:
    """Return the 2D centroid of each non-noise cluster."""
    out: dict[int, tuple[float, float]] = {}
    for cluster_id in np.unique(labels):
        if cluster_id == -1:
            continue
        idx = np.where(labels == cluster_id)[0]
        if idx.size == 0:
            continue
        c = coords[idx].mean(axis=0)
        out[int(cluster_id)] = (float(c[0]), float(c[1]))
    return out
