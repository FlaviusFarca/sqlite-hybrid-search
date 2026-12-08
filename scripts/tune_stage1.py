from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.config import DATA_DIR, HYBRID_CANDIDATES, ONNX_BI_ENCODER_DIR, REPORTS_DIR, RRF_K
from src.data import load_qrels, load_queries
from src.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from src.search import HybridSearchEngine, reciprocal_rank_fusion

TITLE_WEIGHTS: tuple[float, ...] = (1.0, 2.0, 3.0)
W_DENSE_VALUES: tuple[float, ...] = (0.5, 0.6, 0.7)


def tune_stage1(
    data_dir: Path = DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Grid-search title_weight and w_dense strictly on SciFact train.tsv."""
    queries = load_queries(data_dir)
    train_qrels = load_qrels(data_dir, split="train")
    test_qrels = load_qrels(data_dir, split="test")

    overlap = set(train_qrels.keys()) & set(test_qrels.keys())
    if overlap:
        raise AssertionError(
            f"Data leakage detected between train and test: {len(overlap)} queries"
        )

    train_qids = sorted(train_qrels.keys())
    backend = "onnx_int8" if (ONNX_BI_ENCODER_DIR / "model_quantized.onnx").exists() else "pytorch"
    engine = HybridSearchEngine(backend=backend, num_threads=6, mmap_embeddings=True)

    t0 = time.perf_counter()
    try:
        dense_cache: dict[str, list[tuple[str, float]]] = {}
        for qid in train_qids:
            dense_cache[qid] = engine.search_dense(queries[qid], top_k=HYBRID_CANDIDATES)

        lexical_cache: dict[float, dict[str, list[tuple[str, float]]]] = {}
        for tw in TITLE_WEIGHTS:
            lexical_cache[tw] = {
                qid: engine.search_lexical(queries[qid], top_k=HYBRID_CANDIDATES, title_weight=tw)
                for qid in train_qids
            }
    finally:
        engine.close()

    grid_results: list[dict[str, Any]] = []
    for tw in TITLE_WEIGHTS:
        for w_dense in W_DENSE_VALUES:
            w_lexical = round(1.0 - w_dense, 6)
            recalls: list[float] = []
            mrrs: list[float] = []
            ndcgs: list[float] = []

            for qid in train_qids:
                fused = reciprocal_rank_fusion(
                    [lexical_cache[tw][qid], dense_cache[qid]],
                    k=RRF_K,
                    top_k=10,
                    weights=[w_lexical, w_dense],
                )
                top_10_ids = [doc_id for doc_id, _ in fused]
                qrel = train_qrels[qid]
                recalls.append(recall_at_k(top_10_ids, qrel, k=10))
                mrrs.append(mrr_at_k(top_10_ids, qrel, k=10))
                ndcgs.append(ndcg_at_k(top_10_ids, qrel, k=10))

            grid_results.append(
                {
                    "title_weight": tw,
                    "w_lexical": w_lexical,
                    "w_dense": w_dense,
                    "recall_10": round(float(np.mean(recalls)), 4),
                    "mrr_10": round(float(np.mean(mrrs)), 4),
                    "ndcg_10": round(float(np.mean(ndcgs)), 4),
                }
            )

    best = max(grid_results, key=lambda r: (r["ndcg_10"], r["recall_10"], r["mrr_10"]))
    elapsed = round(time.perf_counter() - t0, 2)

    output = {
        "split": "train",
        "train_query_count": len(train_qids),
        "test_overlap_count": len(overlap),
        "dense_backend": backend,
        "elapsed_s": elapsed,
        "best": best,
        "grid": grid_results,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "stage1_tuning.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    res = tune_stage1()
    print(
        f"Stage-1 tuning on train.tsv ({res['train_query_count']} queries, "
        f"test overlap={res['test_overlap_count']}, backend={res['dense_backend']}) "
        f"finished in {res['elapsed_s']}s\n"
    )
    print("| title_weight | w_lexical | w_dense | Recall@10 | MRR@10 | nDCG@10 |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in res["grid"]:
        print(
            f"| {row['title_weight']:.1f} | {row['w_lexical']:.1f} | {row['w_dense']:.1f} | "
            f"{row['recall_10']:.4f} | {row['mrr_10']:.4f} | {row['ndcg_10']:.4f} |"
        )
    print("\nBest train config:", json.dumps(res["best"]))


if __name__ == "__main__":
    main()
