from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from src.config import (
    BI_ENCODER_MODEL,
    CROSS_ENCODER_MODEL,
    DATA_DIR,
    DB_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DOC_IDS_PATH,
    EMBEDDINGS_PATH,
    MXBAI_CROSS_ENCODER_MODEL,
    ONNX_MXBAI_CROSS_ENCODER_DIR,
    REPORTS_DIR,
)
from src.data import load_qrels, load_queries
from src.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from src.search import BackendType, HybridSearchEngine, SearchMode


@dataclass(frozen=True)
class EvalConfigSpec:
    name: str
    mode: SearchMode
    backend: BackendType
    cross_encoder_backend: BackendType
    cross_encoder_model: str = CROSS_ENCODER_MODEL
    rerank_top_n: int | None = None
    rerank_max_length: int = DEFAULT_RERANK_MAX_LENGTH
    num_threads: int | None = None
    title_weight: float = 1.0
    w_dense: float = 0.5
    backend_note: str = ""


def load_stage1_tuning(reports_dir: Path = REPORTS_DIR) -> tuple[float, float, dict[str, Any]]:
    """Load best Stage-1 weights from train.tsv tuning report, or safe defaults."""
    tuning_path = reports_dir / "stage1_tuning.json"
    if tuning_path.exists():
        data = json.loads(tuning_path.read_text(encoding="utf-8"))
        best = data["best"]
        return float(best["title_weight"]), float(best["w_dense"]), data
    return 2.0, 0.5, {"split": "default_no_tuning", "best": {"title_weight": 2.0, "w_dense": 0.5}}


def build_eval_configs(
    reports_dir: Path = REPORTS_DIR,
) -> tuple[list[EvalConfigSpec], dict[str, Any]]:
    tuned_tw, tuned_wd, tuning_data = load_stage1_tuning(reports_dir)
    mxbai_onnx = (ONNX_MXBAI_CROSS_ENCODER_DIR / "model_quantized.onnx").exists()
    mxbai_ce_backend: BackendType = "onnx_int8" if mxbai_onnx else "pytorch"
    mxbai_note = (
        "onnx_int8"
        if mxbai_onnx
        else "pytorch_fallback (DeBERTa-v3 INT8 failed parity)"
    )

    configs = [
        # 1. Baseline PyTorch
        EvalConfigSpec(
            name="lexical",
            mode="lexical",
            backend="pytorch",
            cross_encoder_backend="pytorch",
            title_weight=1.0,
            w_dense=0.5,
            backend_note="sqlite_fts5",
        ),
        EvalConfigSpec(
            name="dense",
            mode="dense",
            backend="pytorch",
            cross_encoder_backend="pytorch",
            backend_note="pytorch",
        ),
        EvalConfigSpec(
            name="hybrid",
            mode="hybrid",
            backend="pytorch",
            cross_encoder_backend="pytorch",
            title_weight=1.0,
            w_dense=0.5,
            backend_note="pytorch",
        ),
        EvalConfigSpec(
            name="hybrid_rerank_10",
            mode="hybrid_rerank",
            backend="pytorch",
            cross_encoder_backend="pytorch",
            rerank_top_n=10,
            rerank_max_length=512,
            num_threads=None,
            title_weight=1.0,
            w_dense=0.5,
            backend_note="pytorch",
        ),
        # 2. Optimized ONNX INT8 + Stage-1 Tuned + Reranker Ablation
        EvalConfigSpec(
            name="dense_onnx",
            mode="dense",
            backend="onnx_int8",
            cross_encoder_backend="onnx_int8",
            num_threads=6,
            backend_note="onnx_int8",
        ),
        EvalConfigSpec(
            name="hybrid_onnx",
            mode="hybrid",
            backend="onnx_int8",
            cross_encoder_backend="onnx_int8",
            num_threads=6,
            title_weight=1.0,
            w_dense=0.5,
            backend_note="onnx_int8",
        ),
        EvalConfigSpec(
            name="hybrid_tuned_onnx",
            mode="hybrid",
            backend="onnx_int8",
            cross_encoder_backend="onnx_int8",
            num_threads=6,
            title_weight=tuned_tw,
            w_dense=tuned_wd,
            backend_note="onnx_int8",
        ),
        EvalConfigSpec(
            name="hybrid_rerank_minilm_onnx_10",
            mode="hybrid_rerank",
            backend="onnx_int8",
            cross_encoder_backend="onnx_int8",
            rerank_top_n=10,
            rerank_max_length=256,
            num_threads=6,
            title_weight=tuned_tw,
            w_dense=tuned_wd,
            backend_note="onnx_int8",
        ),
        EvalConfigSpec(
            name="hybrid_rerank_mxbai_10",
            mode="hybrid_rerank",
            backend="onnx_int8",
            cross_encoder_backend=mxbai_ce_backend,
            cross_encoder_model=MXBAI_CROSS_ENCODER_MODEL,
            rerank_top_n=10,
            rerank_max_length=256,
            num_threads=6,
            title_weight=tuned_tw,
            w_dense=tuned_wd,
            backend_note=mxbai_note,
        ),
        EvalConfigSpec(
            name="hybrid_rerank_mxbai_25",
            mode="hybrid_rerank",
            backend="onnx_int8",
            cross_encoder_backend=mxbai_ce_backend,
            cross_encoder_model=MXBAI_CROSS_ENCODER_MODEL,
            rerank_top_n=25,
            rerank_max_length=256,
            num_threads=6,
            title_weight=tuned_tw,
            w_dense=tuned_wd,
            backend_note=mxbai_note,
        ),
    ]
    return configs, tuning_data


def _run_spec(
    engine: HybridSearchEngine,
    query: str,
    spec: EvalConfigSpec,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    if spec.mode == "lexical":
        return engine.search_lexical(query, top_k=top_k)
    if spec.mode == "dense":
        return engine.search_dense(query, top_k=top_k)
    if spec.mode == "hybrid":
        return engine.search_hybrid(query, top_k=top_k)
    if spec.mode == "hybrid_rerank":
        return engine.search_hybrid_rerank(
            query,
            top_k=top_k,
            rerank_top_n=spec.rerank_top_n if spec.rerank_top_n is not None else 10,
        )
    raise ValueError(f"Unsupported mode: {spec.mode}")


def measure_isolated_rss(
    cfg_name: str,
    data_dir: Path = DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
    db_path: Path = DB_PATH,
    embeddings_path: Path = EMBEDDINGS_PATH,
    doc_ids_path: Path = DOC_IDS_PATH,
) -> float:
    """Measure RSS (MB) in the current process for a single isolated configuration."""
    configs, _ = build_eval_configs(reports_dir)
    spec_map = {c.name: c for c in configs}
    if cfg_name not in spec_map:
        raise ValueError(f"Unknown config name: {cfg_name}")
    spec = spec_map[cfg_name]

    queries = load_queries(data_dir)
    qrels = load_qrels(data_dir, split="test")
    sample_qids = sorted(qrels.keys())[:10]

    engine = HybridSearchEngine(
        db_path=db_path,
        embeddings_path=embeddings_path,
        doc_ids_path=doc_ids_path,
        backend=spec.backend,
        cross_encoder_backend=spec.cross_encoder_backend,
        cross_encoder_model=spec.cross_encoder_model,
        rerank_max_length=spec.rerank_max_length,
        num_threads=spec.num_threads,
        title_weight=spec.title_weight,
        w_dense=spec.w_dense,
        mmap_embeddings=True,
    )
    try:
        for qid in sample_qids:
            _run_spec(engine, queries[qid], spec, top_k=10)
        rss_mb = psutil.Process().memory_info().rss / (1024**2)
    finally:
        engine.close()

    return round(float(rss_mb), 1)


def _measure_rss_subprocess(cfg_name: str) -> float:
    proc = subprocess.run(
        [sys.executable, "-m", "src.eval", "--measure-rss-config", cfg_name],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            payload = json.loads(line)
            return float(payload["rss_mb"])
    raise RuntimeError(f"Failed to parse isolated RSS output for {cfg_name}: {proc.stdout}")


def run_evaluation(
    max_queries: int | None = None,
    data_dir: Path = DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
    db_path: Path = DB_PATH,
    embeddings_path: Path = EMBEDDINGS_PATH,
    doc_ids_path: Path = DOC_IDS_PATH,
) -> dict[str, Any]:
    """Run the PyTorch vs ONNX INT8 benchmark on SciFact test split."""
    queries = load_queries(data_dir)
    qrels = load_qrels(data_dir, split="test")
    eval_query_ids = sorted(qrels.keys())
    if max_queries is not None:
        eval_query_ids = eval_query_ids[:max_queries]

    configs, tuning_data = build_eval_configs(reports_dir)
    cpu_ablation_path = reports_dir / "cpu_ablation.json"
    cpu_ablation = (
        json.loads(cpu_ablation_path.read_text(encoding="utf-8"))
        if cpu_ablation_path.exists()
        else None
    )

    summary: list[dict[str, Any]] = []
    per_query: dict[str, dict[str, dict[str, Any]]] = {}

    engine_cache: dict[tuple[Any, ...], HybridSearchEngine] = {}
    doc_count = 0

    try:
        for spec in configs:
            cache_key = (
                spec.backend,
                spec.cross_encoder_backend,
                spec.cross_encoder_model,
                spec.rerank_max_length,
                spec.num_threads,
            )
            if cache_key not in engine_cache:
                engine_cache[cache_key] = HybridSearchEngine(
                    db_path=db_path,
                    embeddings_path=embeddings_path,
                    doc_ids_path=doc_ids_path,
                    backend=spec.backend,
                    cross_encoder_backend=spec.cross_encoder_backend,
                    cross_encoder_model=spec.cross_encoder_model,
                    rerank_max_length=spec.rerank_max_length,
                    num_threads=spec.num_threads,
                    title_weight=spec.title_weight,
                    w_dense=spec.w_dense,
                    mmap_embeddings=True,
                )
            engine = engine_cache[cache_key]
            engine.title_weight = spec.title_weight
            engine.w_dense = spec.w_dense
            engine.w_lexical = 1.0 - spec.w_dense
            doc_count = engine.indexed_docs

            # Warm-up on first 5 queries (unrecorded)
            for qid in eval_query_ids[: min(5, len(eval_query_ids))]:
                _run_spec(engine, queries[qid], spec, top_k=10)

            cfg_per_query: dict[str, dict[str, Any]] = {}
            recalls: list[float] = []
            mrrs: list[float] = []
            ndcgs: list[float] = []
            latencies: list[float] = []

            for qid in eval_query_ids:
                q_text = queries[qid]
                qrel = qrels[qid]

                t0 = time.perf_counter()
                ranked = _run_spec(engine, q_text, spec, top_k=10)
                latency_ms = (time.perf_counter() - t0) * 1000.0

                top_10_ids = [doc_id for doc_id, _ in ranked[:10]]
                r10 = recall_at_k(top_10_ids, qrel, k=10)
                m10 = mrr_at_k(top_10_ids, qrel, k=10)
                n10 = ndcg_at_k(top_10_ids, qrel, k=10)

                recalls.append(r10)
                mrrs.append(m10)
                ndcgs.append(n10)
                latencies.append(latency_ms)

                cfg_per_query[qid] = {
                    "top_10_ids": top_10_ids,
                    "recall_10": round(r10, 6),
                    "mrr_10": round(m10, 6),
                    "ndcg_10": round(n10, 6),
                    "latency_ms": round(latency_ms, 3),
                }

            isolated_rss_mb = _measure_rss_subprocess(spec.name)
            per_query[spec.name] = cfg_per_query
            summary.append(
                {
                    "config": spec.name,
                    "mode": spec.mode,
                    "backend": spec.backend,
                    "cross_encoder_backend": (
                        spec.cross_encoder_backend if spec.mode == "hybrid_rerank" else None
                    ),
                    "cross_encoder_model": (
                        spec.cross_encoder_model if spec.mode == "hybrid_rerank" else None
                    ),
                    "backend_note": spec.backend_note,
                    "rerank_top_n": spec.rerank_top_n,
                    "rerank_max_length": (
                        spec.rerank_max_length if spec.mode == "hybrid_rerank" else None
                    ),
                    "num_threads": spec.num_threads,
                    "title_weight": spec.title_weight,
                    "w_dense": spec.w_dense,
                    "recall_10": round(float(np.mean(recalls)), 4),
                    "mrr_10": round(float(np.mean(mrrs)), 4),
                    "ndcg_10": round(float(np.mean(ndcgs)), 4),
                    "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
                    "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
                    "mean_latency_ms": round(float(np.mean(latencies)), 2),
                    "rss_mb": isolated_rss_mb,
                }
            )
    finally:
        for eng in engine_cache.values():
            eng.close()

    metadata = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": platform.processor() or platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "python_version": platform.python_version(),
        "doc_count": doc_count,
        "query_count": len(eval_query_ids),
        "bi_encoder": BI_ENCODER_MODEL,
        "cross_encoder": CROSS_ENCODER_MODEL,
        "mxbai_cross_encoder": MXBAI_CROSS_ENCODER_MODEL,
    }

    results = {
        "metadata": metadata,
        "stage1_tuning": tuning_data,
        "cpu_ablation": cpu_ablation,
        "summary": summary,
        "per_query": per_query,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    output_path = reports_dir / "eval_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def format_markdown_table(summary: list[dict[str, Any]]) -> str:
    header = (
        "| Config | Backend | Recall@10 | MRR@10 | nDCG@10 | "
        "p50 (ms) | p95 (ms) | Mean (ms) | Isolated RSS (MB) |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    rows = [
        f"| {row['config']} | {row['backend_note']} | {row['recall_10']:.4f} | "
        f"{row['mrr_10']:.4f} | {row['ndcg_10']:.4f} | {row['p50_latency_ms']:.2f} | "
        f"{row['p95_latency_ms']:.2f} | {row['mean_latency_ms']:.2f} | {row['rss_mb']:.1f} |"
        for row in summary
    ]
    return "\n".join([header, *rows])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate search configurations on BEIR SciFact.")
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Optional cap on number of test queries to evaluate (smoke test).",
    )
    parser.add_argument(
        "--measure-rss-config",
        type=str,
        default=None,
        help="Measure isolated RSS (MB) for a single configuration and exit.",
    )
    args = parser.parse_args()

    if args.measure_rss_config is not None:
        rss_mb = measure_isolated_rss(args.measure_rss_config)
        print(json.dumps({"config": args.measure_rss_config, "rss_mb": rss_mb}))
        return

    results = run_evaluation(max_queries=args.max_queries)
    print(format_markdown_table(results["summary"]))
    print(f"\nSaved evaluation report to {(REPORTS_DIR / 'eval_results.json').resolve()}")


if __name__ == "__main__":
    main()
