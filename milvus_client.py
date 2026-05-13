"""Thin wrapper around pymilvus to pull embeddings + metadata for inspection."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, List, Optional, Sequence

import numpy as np
from pymilvus import Collection, connections, db, utility

from .config import MilvusConfig


@contextmanager
def milvus_connection(cfg: MilvusConfig) -> Iterator[None]:
    cfg.assert_password()
    connections.connect(
        alias=cfg.alias,
        host=cfg.host,
        port=cfg.port,
        user=cfg.user,
        password=cfg.password,
    )
    try:
        if cfg.database and cfg.database != "default":
            db.using_database(cfg.database, using=cfg.alias)
        yield
    finally:
        connections.disconnect(cfg.alias)


def list_collections(cfg: MilvusConfig) -> List[str]:
    with milvus_connection(cfg):
        return list(utility.list_collections(using=cfg.alias))


def _is_vector_dtype(dtype) -> bool:
    # pymilvus DataType is an IntEnum. In Python 3.11+ ``str(member)`` returns
    # only the integer value, so checking the string is unreliable. Prefer the
    # ``.name`` attribute, then fall back to the numeric range (all vector
    # dtypes have integer values >= 100 across pymilvus 2.x).
    name = getattr(dtype, "name", "")
    if "VECTOR" in str(name).upper():
        return True
    try:
        return int(dtype) >= 100
    except (TypeError, ValueError):
        return False


def detect_vector_field(collection: Collection) -> str:
    """Return the first vector field of a collection."""
    for field in collection.schema.fields:
        if _is_vector_dtype(field.dtype):
            return field.name
    raise RuntimeError(
        f"No vector field found on collection '{collection.name}'. "
        f"Schema fields: "
        f"{[(f.name, getattr(f.dtype, 'name', f.dtype)) for f in collection.schema.fields]}"
    )


def _default_match_all_expr(collection: Collection) -> str:
    """Build a Milvus boolean expression that matches every row.

    pymilvus' query_iterator rejects an empty ``expr``, so when the caller
    didn't pass a filter we synthesize a permissive one based on the primary
    key type.
    """
    pk = next((f for f in collection.schema.fields if f.is_primary), None)
    if pk is None:
        return ""
    name = getattr(pk.dtype, "name", str(pk.dtype)).upper()
    if "VARCHAR" in name or "STRING" in name:
        return f'{pk.name} like "%"'
    return f"{pk.name} >= 0"


def fetch_embeddings(
    cfg: MilvusConfig,
    collection_name: str,
    *,
    limit: int = 5000,
    vector_field: Optional[str] = None,
    metadata_fields: Optional[Sequence[str]] = None,
    batch_size: int = 1000,
    expr: str = "",
) -> tuple[np.ndarray, list[dict], str]:
    """Stream up to ``limit`` rows from a collection.

    Returns
    -------
    embeddings : np.ndarray
        Shape (N, D), float32.
    rows : list[dict]
        The metadata payload per row (excluding the vector itself), aligned
        with ``embeddings``.
    vector_field : str
        The vector field name that was actually used.
    """
    with milvus_connection(cfg):
        collection = Collection(collection_name, using=cfg.alias)
        collection.load()
        print(
            f"collection '{collection_name}' reports {collection.num_entities} "
            f"entities"
        )

        if vector_field is None:
            vector_field = detect_vector_field(collection)

        all_field_names = [f.name for f in collection.schema.fields]
        if metadata_fields is None:
            metadata_fields = [n for n in all_field_names if n != vector_field]
        else:
            unknown = set(metadata_fields) - set(all_field_names)
            if unknown:
                raise ValueError(
                    f"Unknown metadata fields {sorted(unknown)}. "
                    f"Available: {all_field_names}"
                )

        output_fields = [vector_field, *metadata_fields]

        if not expr:
            expr = _default_match_all_expr(collection)
            print(f"no EXPR provided -> using default match-all: {expr!r}")

        iterator = collection.query_iterator(
            expr=expr,
            output_fields=output_fields,
            batch_size=min(batch_size, limit),
        )

        vectors: list[list[float]] = []
        rows: list[dict] = []
        try:
            while len(vectors) < limit:
                batch = iterator.next()
                if not batch:
                    break
                for record in batch:
                    if len(vectors) >= limit:
                        break
                    vec = record.pop(vector_field)
                    vectors.append(vec)
                    rows.append(record)
        finally:
            iterator.close()

    embeddings = np.asarray(vectors, dtype=np.float32)
    return embeddings, rows, vector_field
