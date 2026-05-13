# embedding_viz

A small CLI for inspecting the embeddings stored in a Milvus collection. The
goal is to answer one question quickly: *does the vector representation of
this corpus look healthy enough to retrieve well?*

## What you get

Running the tool produces four artifacts in `--output-dir`:

| file | what it shows |
| --- | --- |
| `scatter.html` | Interactive 2D projection (UMAP / t-SNE / PCA). Hover a point to read the chunk text and metadata; pan + zoom to find suspicious clusters. |
| `distributions.png` | Three histograms: L2 norm, pairwise cosine similarity (sampled), and nearest-neighbor distance. |
| `stats.json` | Numerical summary: norm stats, mean/std cosine, duplicate rate, effective rank, top-10 explained variance. |
| `points.csv` | The 2D coordinates plus all fetched metadata, for ad-hoc analysis. |

## How to read the output

- **Mean pairwise cosine > ~0.6** — the embedding space has collapsed; the
  encoder is not discriminating chunks well. Retrieval recall@k will look
  fine while precision is poor (everything is "kind of relevant").
- **High duplicate rate (>5%)** — your chunking is producing near-identical
  vectors. Deduplicate before indexing or top-k will be wasted on copies.
- **L2 norm CV > 5%** — the encoder output is not unit-normalized; if your
  index uses inner product instead of cosine, ranking will be skewed by norm.
- **Effective rank ≪ embedding dim** — most directions are unused. Often a
  symptom of using a too-large model on a narrow domain, or of training-time
  collapse.
- **Scatter has one giant blob** — domain is homogeneous or the model is
  underfit; recall is OK but the index can't disambiguate within the blob.
- **Scatter has well-separated clusters that match metadata** — healthy.
  Color the plot with `--color-field` to verify the clusters correspond to a
  meaningful axis (source, document type, language…).

## Setup

```bash
pip install -r embedding_viz/requirements.txt
export MILVUS_PASSWORD='...'       # required
# optional overrides:
export MILVUS_HOST=...
export MILVUS_PORT=...
export MILVUS_USER=...
export MILVUS_DATABASE=...
```

## Run

Open `embedding_viz/main.py` and edit the `EDIT ME` block at the top
(`COLLECTION`, `DATABASE`, `LIMIT`, `METHOD`, `COLOR_FIELD`, …). Then from
the repo root:

```bash
# 1. (optional) see what collections are there: set LIST_COLLECTIONS_ONLY = True
python -m embedding_viz.main

# 2. set LIST_COLLECTIONS_ONLY = False, set COLLECTION, run again
python -m embedding_viz.main

# 3. open the report
open reports/embedding_viz/scatter.html
```

Things you'll usually edit:

- `METHOD` — `"umap"` (default) / `"tsne"` / `"pca"`. Use `pca` for a quick
  linear sanity check; `tsne` if UMAP looks too compressed.
- `METADATA_FIELDS` — `None` pulls every scalar field; set a list to
  restrict. Smaller payload = faster fetch.
- `EXPR` — Milvus boolean expression for server-side filtering, e.g.
  `'source == "manual"'`.
- `VECTOR_FIELD` — set explicitly if the schema has multiple vector fields.
- `COLOR_FIELD` — name of a metadata column to color the scatter by.
