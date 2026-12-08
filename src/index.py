from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np

from src.config import (
    ARTIFACTS_DIR,
    BI_ENCODER_MODEL,
    DATA_DIR,
    DB_PATH,
    DOC_IDS_PATH,
    EMBEDDINGS_PATH,
    INDEX_BATCH_SIZE,
)
from src.data import load_corpus

SCHEMA_SQL = """
DROP TABLE IF EXISTS docs;
DROP TABLE IF EXISTS docs_fts;

CREATE TABLE docs (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    text TEXT NOT NULL
);

CREATE VIRTUAL TABLE docs_fts USING fts5(
    doc_id UNINDEXED,
    title,
    text,
    tokenize = 'porter unicode61'
);
"""


def build_sqlite_index(
    corpus: dict[str, dict[str, str]],
    doc_ids: list[str],
    db_path: Path = DB_PATH,
) -> float:
    """Build SQLite docs + FTS5 tables in a single transaction. Returns elapsed seconds."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    rows = [(doc_id, corpus[doc_id]["title"], corpus[doc_id]["text"]) for doc_id in doc_ids]

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        with conn:
            conn.executemany(
                "INSERT INTO docs (doc_id, title, text) VALUES (?, ?, ?)",
                rows,
            )
            conn.executemany(
                "INSERT INTO docs_fts (doc_id, title, text) VALUES (?, ?, ?)",
                rows,
            )
        conn.execute("PRAGMA optimize;")
        conn.commit()
    finally:
        conn.close()

    return time.perf_counter() - t0


def build_dense_index(
    corpus: dict[str, dict[str, str]],
    doc_ids: list[str],
    embeddings_path: Path = EMBEDDINGS_PATH,
    doc_ids_path: Path = DOC_IDS_PATH,
    model_name: str = BI_ENCODER_MODEL,
    batch_size: int = INDEX_BATCH_SIZE,
) -> tuple[float, tuple[int, ...]]:
    """Encode documents with the bi-encoder and atomically save embeddings + doc_ids."""
    from sentence_transformers import SentenceTransformer

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    doc_ids_path.parent.mkdir(parents=True, exist_ok=True)

    texts = [f"{corpus[doc_id]['title']}. {corpus[doc_id]['text']}".strip() for doc_id in doc_ids]

    t0 = time.perf_counter()
    model = SentenceTransformer(model_name, device="cpu")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    expected_shape = (len(doc_ids), 384)
    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Unexpected embeddings shape {embeddings.shape}, expected {expected_shape}"
        )

    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError(
            f"Embeddings are not unit-normalized: min_norm={norms.min():.6f}, "
            f"max_norm={norms.max():.6f}"
        )

    tmp_emb = embeddings_path.with_suffix(embeddings_path.suffix + ".tmp")
    with tmp_emb.open("wb") as f:
        np.save(f, embeddings)
    os.replace(tmp_emb, embeddings_path)

    tmp_ids = doc_ids_path.with_suffix(doc_ids_path.suffix + ".tmp")
    with tmp_ids.open("w", encoding="utf-8") as f:
        json.dump(doc_ids, f)
    os.replace(tmp_ids, doc_ids_path)

    elapsed = time.perf_counter() - t0
    return elapsed, embeddings.shape


def build_index(
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    limit: int | None = None,
) -> None:
    """Run the full SQLite + dense indexing pipeline."""
    corpus = load_corpus(data_dir)
    doc_ids = sorted(corpus.keys())
    if limit is not None:
        doc_ids = doc_ids[:limit]

    db_path = artifacts_dir / "index.db"
    embeddings_path = artifacts_dir / "embeddings.npy"
    doc_ids_path = artifacts_dir / "doc_ids.json"

    sqlite_sec = build_sqlite_index(corpus, doc_ids, db_path=db_path)
    emb_sec, shape = build_dense_index(
        corpus,
        doc_ids,
        embeddings_path=embeddings_path,
        doc_ids_path=doc_ids_path,
    )

    db_mb = db_path.stat().st_size / (1024 * 1024)
    emb_mb = embeddings_path.stat().st_size / (1024 * 1024)
    ids_mb = doc_ids_path.stat().st_size / (1024 * 1024)

    print(f"Indexed documents: {len(doc_ids)}")
    print(f"SQLite FTS5 indexing time: {sqlite_sec:.2f}s ({db_path}: {db_mb:.2f} MB)")
    print(
        f"Dense embeddings time: {emb_sec:.2f}s "
        f"(shape={shape}, {embeddings_path}: {emb_mb:.2f} MB, {doc_ids_path}: {ids_mb:.2f} MB)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SQLite FTS5 and dense vector indices.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of documents to index (smoke-test only).",
    )
    args = parser.parse_args()
    build_index(limit=args.limit)


if __name__ == "__main__":
    main()
