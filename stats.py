"""Quality-oriented summary statistics for an embedding matrix.

The numbers here are the first thing to look at when retrieval feels weak:
- norm distribution     -> is the encoder output normalized? are there outliers?
- pairwise cosine sim   -> if mean is high (>0.6) the space is collapsing,
                           recall will suffer because everything looks similar
- nearest-neighbor gap  -> tight gaps mean lots of near-duplicates which
                           inflate top-k overlap but hurt diversity
- effective rank (PCA)  -> how many directions the data actually uses
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


@dataclass
class EmbeddingStats:
    n: int
    dim: int
    norm_mean: float
    norm_std: float
    norm_min: float
    norm_max: float
    pairwise_cos_mean: float
    pairwise_cos_std: float
    pairwise_cos_p95: float
    nn_distance_mean: float
    nn_distance_median: float
    nn_distance_p05: float
    duplicate_rate: float
    effective_rank: float
    explained_variance_top10: float

    def pretty(self) -> str:
        return "\n".join(f"  {k:>26s}: {v:.4f}" for k, v in asdict(self).items())


def _sample_indices(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    return rng.choice(n, size=k, replace=False)


def compute_stats(
    embeddings: np.ndarray,
    *,
    pairwise_sample: int = 2000,
    duplicate_threshold: float = 1e-3,
    seed: int = 0,
) -> EmbeddingStats:
    if embeddings.ndim != 2:
        raise ValueError(f"expected 2D matrix, got shape {embeddings.shape}")

    n, dim = embeddings.shape
    rng = np.random.default_rng(seed)

    norms = np.linalg.norm(embeddings, axis=1)
    safe_norms = np.where(norms == 0, 1.0, norms)
    normed = embeddings / safe_norms[:, None]

    sample_idx = _sample_indices(n, pairwise_sample, rng)
    sample = normed[sample_idx]
    sims = sample @ sample.T
    iu = np.triu_indices(sims.shape[0], k=1)
    sims_flat = sims[iu]

    nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(normed)
    nn_dists, _ = nn.kneighbors(normed)
    nn_d = nn_dists[:, 1]
    duplicate_rate = float(np.mean(nn_d < duplicate_threshold))

    n_components = min(min(n, dim), 50)
    pca = PCA(n_components=n_components).fit(normed)
    ev = pca.explained_variance_ratio_
    # Effective rank == exp(entropy of the explained-variance distribution).
    # Sometimes called the "participation ratio" — concrete answer to
    # "how many independent directions are actually used".
    p = ev / ev.sum()
    effective_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    top10 = float(ev[: min(10, len(ev))].sum())

    return EmbeddingStats(
        n=int(n),
        dim=int(dim),
        norm_mean=float(norms.mean()),
        norm_std=float(norms.std()),
        norm_min=float(norms.min()),
        norm_max=float(norms.max()),
        pairwise_cos_mean=float(sims_flat.mean()),
        pairwise_cos_std=float(sims_flat.std()),
        pairwise_cos_p95=float(np.percentile(sims_flat, 95)),
        nn_distance_mean=float(nn_d.mean()),
        nn_distance_median=float(np.median(nn_d)),
        nn_distance_p05=float(np.percentile(nn_d, 5)),
        duplicate_rate=duplicate_rate,
        effective_rank=effective_rank,
        explained_variance_top10=top10,
    )


def pairwise_cosine_sample(
    embeddings: np.ndarray,
    *,
    sample: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Return the upper-triangle of a cosine-similarity matrix on a sample."""
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normed = embeddings / norms
    idx = _sample_indices(len(embeddings), sample, rng)
    sims = normed[idx] @ normed[idx].T
    return sims[np.triu_indices(sims.shape[0], k=1)]


def nearest_neighbor_distances(
    embeddings: np.ndarray, *, k: int = 1
) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normed = embeddings / norms
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(normed)
    dists, _ = nn.kneighbors(normed)
    return dists[:, 1:]
