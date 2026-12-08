from __future__ import annotations

import math


def recall_at_k(retrieved: list[str], qrel: dict[str, int], k: int = 10) -> float:
    """Compute Recall@k for a single query."""
    if not qrel or k <= 0:
        return 0.0
    relevant_docs = {doc_id for doc_id, rel in qrel.items() if rel > 0}
    if not relevant_docs:
        return 0.0
    hits = len(set(retrieved[:k]) & relevant_docs)
    return hits / len(relevant_docs)


def mrr_at_k(retrieved: list[str], qrel: dict[str, int], k: int = 10) -> float:
    """Compute Reciprocal Rank@k for a single query."""
    if not qrel or k <= 0:
        return 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if qrel.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], qrel: dict[str, int], k: int = 10) -> float:
    """Compute nDCG@k for a single query using standard exponential gain."""
    if not qrel or k <= 0:
        return 0.0

    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        rel = qrel.get(doc_id, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)

    ideal_rels = sorted((rel for rel in qrel.values() if rel > 0), reverse=True)
    idcg = 0.0
    for rank, rel in enumerate(ideal_rels[:k], start=1):
        idcg += (2**rel - 1) / math.log2(rank + 1)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg
