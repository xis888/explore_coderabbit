"""Render plots for the inspection report.

Two output formats:
- An interactive Plotly HTML scatter where you can hover on a point and see
  the chunk text / metadata. This is the primary tool for spotting clusters
  of low-quality / duplicated chunks.
- A static matplotlib PNG with the distribution histograms, useful for a
  quick glance and for embedding into a document.

When cluster labels are provided, points are coloured by cluster and each
cluster centroid is annotated with the LLM-generated topic label.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.express as px


def _truncate(value: object, n: int = 200) -> str:
    s = "" if value is None else str(value)
    return s if len(s) <= n else s[: n - 1] + "…"


def build_scatter_html(
    coords: np.ndarray,
    rows: Sequence[dict],
    *,
    output_path: Path,
    color_field: Optional[str] = None,
    cluster_labels: Optional[np.ndarray] = None,
    cluster_summaries: Optional[dict[int, dict[str, str]]] = None,
    cluster_centroids: Optional[dict[int, tuple[float, float]]] = None,
    title: str = "Embedding projection",
    hover_truncate: int = 200,
) -> Path:
    if coords.shape[1] != 2:
        raise ValueError(f"expected 2D coords, got shape {coords.shape}")

    df = pd.DataFrame(rows).copy()
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]

    if cluster_labels is not None:
        if len(cluster_labels) != len(df):
            raise ValueError(
                f"cluster_labels length {len(cluster_labels)} "
                f"!= n points {len(df)}"
            )
        summaries = cluster_summaries or {}
        df["cluster"] = [
            "noise" if cid == -1
            else summaries.get(int(cid), {}).get("label") or f"cluster {cid}"
            for cid in cluster_labels
        ]
        df["cluster_summary"] = [
            "" if cid == -1
            else summaries.get(int(cid), {}).get("summary", "")
            for cid in cluster_labels
        ]
        # Override the user-specified color_field when we have clusters.
        color_field = "cluster"

    hover_cols = [c for c in df.columns if c not in {"x", "y"}]
    for col in hover_cols:
        df[col] = df[col].map(lambda v: _truncate(v, hover_truncate))

    color = None
    if color_field:
        if color_field not in df.columns:
            raise ValueError(
                f"color field '{color_field}' not in metadata. "
                f"Available: {list(df.columns)}"
            )
        color = color_field

    fig = px.scatter(
        df,
        x="x",
        y="y",
        color=color,
        hover_data=hover_cols,
        title=title,
        opacity=0.7,
    )
    fig.update_traces(marker={"size": 5})
    fig.update_layout(
        xaxis_title="component 1",
        yaxis_title="component 2",
        legend_title=color or "",
    )

    if cluster_centroids and cluster_summaries:
        for cid, (cx, cy) in cluster_centroids.items():
            label = cluster_summaries.get(cid, {}).get("label") or f"cluster {cid}"
            fig.add_annotation(
                x=cx,
                y=cy,
                text=f"<b>{_truncate(label, 60)}</b>",
                showarrow=False,
                bgcolor="rgba(255,255,255,0.75)",
                bordercolor="rgba(0,0,0,0.35)",
                borderwidth=1,
                borderpad=3,
                font={"size": 11, "color": "#222"},
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return output_path


def _safe_hist(ax, data: np.ndarray, *, bins: int = 50, color: str) -> None:
    """Histogram that doesn't blow up on degenerate input.

    Handles three edge cases that numpy.histogram refuses to:
    - empty array
    - all-identical values (e.g. unit-normalized norms)
    - values that differ only by float-precision noise (range too small for
      ``bins`` finite-sized intervals)
    """
    data = np.asarray(data)
    if data.size == 0:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        ax.text(0.5, 0.5, "no finite values", ha="center", va="center", transform=ax.transAxes)
        return
    lo, hi = float(finite.min()), float(finite.max())

    def _draw_constant() -> None:
        center = 0.5 * (lo + hi)
        ax.axvline(center, color=color, linewidth=2)
        ax.set_xlim(center - 1, center + 1)
        ax.text(
            0.02,
            0.95,
            f"≈ constant {center:.6f}\n(n={finite.size}, span={hi - lo:.2e})",
            transform=ax.transAxes,
            ha="left",
            va="top",
        )

    n_bins = min(bins, max(2, finite.size))
    try:
        ax.hist(finite, bins=n_bins, range=(lo, hi), color=color)
    except ValueError:
        # Range too tight for numpy to create finite-sized bins
        # (e.g. unit-normalized vectors with float32 round-off noise).
        ax.clear()
        _draw_constant()


def build_distribution_png(
    norms: np.ndarray,
    pairwise_cos: np.ndarray,
    nn_distances: np.ndarray,
    *,
    output_path: Path,
) -> Path:
    """One PNG with three side-by-side histograms."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    _safe_hist(axes[0], norms, color="#4C78A8")
    axes[0].set_title("L2 norm")
    axes[0].set_xlabel("‖x‖")
    axes[0].set_ylabel("count")

    _safe_hist(axes[1], pairwise_cos, color="#F58518")
    axes[1].set_title("pairwise cosine similarity (sample)")
    axes[1].set_xlabel("cos(x_i, x_j)")
    if pairwise_cos.size and np.isfinite(pairwise_cos).any():
        axes[1].axvline(
            float(np.nanmean(pairwise_cos)),
            color="black",
            linestyle="--",
            linewidth=1,
        )

    _safe_hist(axes[2], nn_distances, color="#54A24B")
    axes[2].set_title("nearest-neighbor distance")
    axes[2].set_xlabel("distance to NN (cosine-normalized)")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path
