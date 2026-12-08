from __future__ import annotations

import json
import zipfile
from pathlib import Path

import httpx

from src.config import BEIR_SCIFACT_URL, DATA_DIR


def download_scifact(data_dir: Path = DATA_DIR) -> Path:
    """Idempotently download and extract the BEIR SciFact dataset."""
    corpus_path = data_dir / "corpus.jsonl"
    queries_path = data_dir / "queries.jsonl"
    qrels_test_path = data_dir / "qrels" / "test.tsv"

    if corpus_path.exists() and queries_path.exists() and qrels_test_path.exists():
        return data_dir

    parent_dir = data_dir.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    zip_path = parent_dir / "scifact.zip.tmp"

    try:
        with httpx.stream(
            "GET",
            BEIR_SCIFACT_URL,
            timeout=60.0,
            follow_redirects=True,
        ) as response:
            response.raise_for_status()
            with zip_path.open("wb") as f:
                for chunk in response.iter_bytes(chunk_size=65536):
                    f.write(chunk)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(parent_dir)
    finally:
        if zip_path.exists():
            zip_path.unlink()

    if not (corpus_path.exists() and queries_path.exists() and qrels_test_path.exists()):
        raise FileNotFoundError(
            f"Expected SciFact files not found under {data_dir} after extraction."
        )

    return data_dir


def load_corpus(data_dir: Path = DATA_DIR) -> dict[str, dict[str, str]]:
    """Read corpus.jsonl and return {doc_id: {'title': str, 'text': str}}."""
    corpus_path = data_dir / "corpus.jsonl"
    corpus: dict[str, dict[str, str]] = {}
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            doc_id = str(item["_id"])
            corpus[doc_id] = {
                "title": str(item.get("title", "")),
                "text": str(item.get("text", "")),
            }
    return corpus


def load_queries(data_dir: Path = DATA_DIR) -> dict[str, str]:
    """Read queries.jsonl and return {query_id: text}."""
    queries_path = data_dir / "queries.jsonl"
    queries: dict[str, str] = {}
    with queries_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            queries[str(item["_id"])] = str(item.get("text", ""))
    return queries


def load_qrels(data_dir: Path = DATA_DIR, split: str = "test") -> dict[str, dict[str, int]]:
    """Read qrels/{split}.tsv, keeping only pairs with score > 0."""
    qrels_path = data_dir / "qrels" / f"{split}.tsv"
    qrels: dict[str, dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        next(f, None)  # skip header: query-id\tcorpus-id\tscore
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            query_id, doc_id, score_str = parts[0], parts[1], parts[2]
            score = int(score_str)
            if score > 0:
                qrels.setdefault(query_id, {})[doc_id] = score
    return qrels


def validate_dataset(
    corpus: dict[str, dict[str, str]],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
) -> dict[str, float | int]:
    """Verify referential integrity between qrels, queries, and corpus."""
    missing_queries = [qid for qid in qrels if qid not in queries]
    if missing_queries:
        raise ValueError(
            f"Found {len(missing_queries)} query_ids in qrels missing from queries "
            f"(e.g. {missing_queries[:5]})"
        )

    missing_docs = [
        doc_id for doc_scores in qrels.values() for doc_id in doc_scores if doc_id not in corpus
    ]
    if missing_docs:
        raise ValueError(
            f"Found {len(missing_docs)} doc_ids in qrels missing from corpus "
            f"(e.g. {missing_docs[:5]})"
        )

    total_relevant = sum(len(doc_scores) for doc_scores in qrels.values())
    qrel_query_count = len(qrels)
    avg_relevant = total_relevant / qrel_query_count if qrel_query_count > 0 else 0.0

    return {
        "doc_count": len(corpus),
        "total_query_count": len(queries),
        "qrel_query_count": qrel_query_count,
        "total_relevant_pairs": total_relevant,
        "avg_relevant_per_query": round(avg_relevant, 4),
    }


def main() -> None:
    data_dir = download_scifact(DATA_DIR)
    corpus = load_corpus(data_dir)
    queries = load_queries(data_dir)
    qrels = load_qrels(data_dir, split="test")
    stats = validate_dataset(corpus, queries, qrels)

    print(f"Dataset directory: {data_dir.resolve()}")
    print(f"Documents in corpus: {stats['doc_count']}")
    print(f"Total queries in queries.jsonl: {stats['total_query_count']}")
    print(f"Queries with test qrels: {stats['qrel_query_count']}")
    print(f"Total relevant pairs (test): {stats['total_relevant_pairs']}")
    print(f"Avg relevant docs / query (test): {stats['avg_relevant_per_query']:.4f}")


if __name__ == "__main__":
    main()
