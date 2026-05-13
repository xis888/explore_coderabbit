"""Dimensionality reduction wrappers used for the 2D scatter plots.

UMAP is the default because it preserves global structure better than t-SNE
on RAG-style corpora, while still revealing local clusters. PCA is kept for
sanity-checking against a linear projection.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.decomposition import PCA

Method = Literal["umap", "tsne", "pca"]


def reduce(
    embeddings: np.ndarray,
    *,
    method: Method = "umap",
    n_components: int = 2,
    seed: int = 0,
) -> np.ndarray:
    if embeddings.shape[0] < n_components + 1:
        raise ValueError(
            f"Need at least {n_components + 1} embeddings for "
            f"{n_components}D projection, got {embeddings.shape[0]}"
        )

    if method == "pca":
        return PCA(n_components=n_components, random_state=seed).fit_transform(
            embeddings
        )

    if method == "tsne":
        from sklearn.manifold import TSNE

        perplexity = min(30, max(5, embeddings.shape[0] // 4))
        return TSNE(
            n_components=n_components,
            perplexity=perplexity,
            random_state=seed,
            init="pca",
            learning_rate="auto",
        ).fit_transform(embeddings)

    if method == "umap":
        try:
            import umap
        except ImportError as e:
            raise ImportError(
                "UMAP is not installed. `pip install umap-learn` or pass "
                "--method tsne / --method pca."
            ) from e
        n_neighbors = min(15, max(2, embeddings.shape[0] - 1))
        return umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=0.1,
            metric="cosine",
            random_state=seed,
        ).fit_transform(embeddings)

    raise ValueError(f"unknown method: {method}")
