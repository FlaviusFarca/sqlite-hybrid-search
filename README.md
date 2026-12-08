# sqlhybrid — Hybrid Search Engine (SQLite FTS5 + BGE Dense + RRF + ONNX INT8)

[![CI](https://github.com/FlaviusFarca/sqlite-hybrid-search/actions/workflows/ci.yml/badge.svg)](https://github.com/FlaviusFarca/sqlite-hybrid-search/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A lightweight, self-contained hybrid information retrieval engine benchmarked on **BEIR SciFact** (5,183 scientific abstracts, 300 test queries, 339 test relevance judgments; 809 disjoint train queries used strictly for Stage-1 tuning).

It combines:
1. **Lexical retrieval**: SQLite `FTS5` (`porter unicode61` tokenizer) with configurable BM25 column weights `bm25(docs_fts, 0.0, title_weight, 1.0)` and query sanitization.
2. **Dense retrieval**: `BAAI/bge-small-en-v1.5` (384-d L2-normalized embeddings memory-mapped via `mmap_mode="r"`, exact cosine similarity via matrix-vector product + `argpartition`).
3. **CPU Inference Optimization**: ONNX Runtime with dynamic `per_channel` INT8 quantization (`artifacts/onnx/`), pure `tokenizers` tokenization (zero `torch` import on the ONNX path), and physical-core thread tuning (`num_threads=6`).
4. **Hybrid fusion**: Reciprocal Rank Fusion (`RRF`, `k = 60`, configurable `w_lexical`, `w_dense`) over top-50 lexical and top-50 dense candidates.
5. **Cross-encoder reranking (optional)**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (PyTorch & ONNX INT8) and `mixedbread-ai/mxbai-rerank-xsmall-v1` (PyTorch fallback after DeBERTa-v3 INT8 failed parity).
6. **Serving API**: FastAPI (`GET /health`, `POST /search`) defaulting to unweighted `hybrid_onnx` (`title_weight=1.0`, `w_lexical=0.5`, `w_dense=0.5`, `backend="onnx_int8"`, `num_threads=6`) with `mmap_mode="r"` and a bounded 256-entry thread-safe LRU cache exposing `cache_hit`.

---

## Benchmark Results (BEIR SciFact Test Split, 300 Queries)

Measured on CPU (`Windows 10`, `AMD64 Family 25 Model 33 Stepping 2`, 6 physical / 12 logical cores, `15.91 GB RAM`, `Python 3.12.10`) after a 5-query warm-up per configuration. **Isolated RSS** is measured in a fresh subprocess loading only that configuration's runtime and models. Full raw metrics are stored in [`reports/eval_results.json`](reports/eval_results.json).

| Config | Backend | Recall@10 | MRR@10 | nDCG@10 | p50 (ms) | p95 (ms) | Mean (ms) | Isolated RSS (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical` | `sqlite_fts5` | 0.8188 | 0.6506 | 0.6867 | 2.26 | 4.10 | 2.36 | 41.2 |
| `dense` | `pytorch` | 0.8296 | 0.6725 | 0.7057 | 14.65 | 17.82 | 14.96 | 491.0 |
| `hybrid` | `pytorch` | 0.8662 | **0.6950** | **0.7304** | 17.87 | 21.94 | 18.13 | 492.5 |
| `hybrid_rerank_10` | `pytorch` | 0.8662 | 0.6712 | 0.7127 | 529.13 | 547.37 | 506.13 | 690.1 |
| `dense_onnx` | `onnx_int8` | 0.8286 | 0.6765 | 0.7068 | 4.32 | 6.17 | 4.50 | 159.0 |
| `hybrid_onnx` | `onnx_int8` | **0.8696** | 0.6893 | 0.7288 | **7.55** | 11.18 | **7.88** | 160.5 |
| `hybrid_tuned_onnx` | `onnx_int8` | 0.8612 | 0.6918 | 0.7288 | 7.66 | **11.00** | 7.92 | 161.4 |
| `hybrid_rerank_minilm_onnx_10` | `onnx_int8` | 0.8612 | 0.6690 | 0.7095 | 184.59 | 192.68 | 184.79 | 414.2 |
| `hybrid_rerank_mxbai_10` | `pytorch_fallback` | 0.8612 | 0.6780 | 0.7179 | 830.23 | 851.70 | 828.77 | 1051.6 |
| `hybrid_rerank_mxbai_25` | `pytorch_fallback` | 0.8457 | 0.6608 | 0.7004 | 2169.07 | 2303.89 | 2179.43 | 992.1 |

### Quality vs. Tail Latency (PyTorch vs. ONNX INT8 Pareto Frontier)

![BEIR SciFact PyTorch vs ONNX INT8 Pareto Frontier](reports/pareto.png)

### Key Takeaways

- **ONNX INT8 + pure `tokenizers` cuts Stage-1 latency by 2.4×–3.4× and RAM by 3.1×**:
  - `dense_onnx` cuts p50 latency from `14.65 ms` to **`4.32 ms`** (`3.4×` faster) and isolated RSS from `491.0 MB` to **`159.0 MB`** (`3.1×` less RAM), while slightly improving nDCG@10 (`0.7068` vs `0.7057`).
  - `hybrid_onnx` cuts p50 latency from `17.87 ms` to **`7.55 ms`** (`11.18 ms` p95) and isolated RSS from `492.5 MB` to **`160.5 MB`** (`3.1×` less RAM, with `"torch"` never imported), achieving **`0.7288` nDCG@10** and **`0.8696` Recall@10**.
- **Combined reranker speedup (`ONNX INT8 + rerank_max_length=256 + num_threads=6`)**:
  - `hybrid_rerank_minilm_onnx_10` achieves **`184.59 ms` p50** (`2.9×` faster than baseline PyTorch `529.13 ms`). This speedup comes from the **combined** effect of `ONNX INT8 + rerank_max_length=256 + num_threads=6` — as shown in [`reports/cpu_ablation.json`](reports/cpu_ablation.json), running ONNX INT8 at `max_length=512` with default threads was actually slower than PyTorch (`660.32 ms` p50).
- **Train-to-Test Generalization & API Default**:
  - Tuning Stage-1 on `train.tsv` (809 queries, zero test overlap) selected `title_weight=1.0`, `w_lexical=0.3`, `w_dense=0.7` (`0.7586` train nDCG@10 vs `0.7560` unweighted). On `test.tsv` (300 queries), however, unweighted `hybrid_onnx` (`0.5 / 0.5`) tied `hybrid_tuned_onnx` on nDCG@10 (`0.7288`) while achieving higher Recall@10 (`0.8696` vs `0.8612`) with zero tuned fusion weights. Therefore, unweighted **`hybrid_onnx`** (`title_weight=1.0`, `w_lexical=0.5`, `w_dense=0.5`, `num_threads=6`) is set as the production API default.
- **Reranker Ablation (`mxbai-rerank-xsmall-v1` vs `MiniLM` vs `hybrid`)**:
  - `mxbai-rerank-xsmall-v1` (`0.7179` nDCG@10 at `top_n=10`) outperforms `ms-marco-MiniLM-L-6-v2` (`0.7127` PyTorch / `0.7095` ONNX), but still trails Stage-1 `hybrid` (`0.7304` PyTorch / `0.7288` ONNX INT8) while adding `851.70 ms` p95 latency and `1051.6 MB` RSS.

---

## Optimization Details & Ablations

### 1. ONNX Export & Dynamic INT8 Quantization (`artifacts/onnx/export_summary.json`)

| Model | FP32 Size | INT8 Size | Parity vs. PyTorch | Status |
| --- | ---: | ---: | --- | --- |
| `BAAI/bge-small-en-v1.5` | 126.88 MB | 66.49 MB | `min cosine = 0.993084` (`mean = 0.993345`) | `ok` (`per_channel=True`) |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 86.75 MB | 56.14 MB | `pearson_r = 0.999717`, `order_match = true` | `ok` (`per_channel=True`) |
| `mixedbread-ai/mxbai-rerank-xsmall-v1` | 271.06 MB | — | FP32 ONNX `r = 0.9965`; INT8 `r = 0.7430`, `order_match = false` | `fallback_pytorch` |

### 2. Stage-1 Grid Search Strictly on `train.tsv` (Zero Test Leakage)

Evaluated on `data/scifact/qrels/train.tsv` (**809 queries**, **0 overlap** with `test.tsv`) in [`reports/stage1_tuning.json`](reports/stage1_tuning.json):

| `title_weight` | `w_lexical` | `w_dense` | Train Recall@10 | Train MRR@10 | Train nDCG@10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | 0.5 | 0.5 | 0.8652 | 0.7274 | 0.7560 |
| 1.0 | 0.4 | 0.6 | 0.8695 | 0.7251 | 0.7551 |
| **1.0** | **0.3** | **0.7** | **0.8711** | **0.7301** | **0.7586** |
| 2.0 | 0.5 | 0.5 | 0.8683 | 0.7281 | 0.7568 |
| 2.0 | 0.4 | 0.6 | 0.8677 | 0.7242 | 0.7539 |
| 2.0 | 0.3 | 0.7 | 0.8741 | 0.7262 | 0.7565 |
| 3.0 | 0.5 | 0.5 | 0.8646 | 0.7278 | 0.7561 |
| 3.0 | 0.4 | 0.6 | 0.8664 | 0.7222 | 0.7522 |
| 3.0 | 0.3 | 0.7 | 0.8735 | 0.7272 | 0.7568 |

### 3. CPU Threading & Sequence Length Micro-Ablation (`train.tsv`, 30 Queries)

From [`reports/cpu_ablation.json`](reports/cpu_ablation.json) using MiniLM ONNX INT8 (`rerank_top_n=10`):

| `rerank_max_length` | `num_threads` | Dense p50 (ms) | Rerank-10 p50 (ms) | Rerank-10 p95 (ms) | Train-30 nDCG@10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | default | 10.08 | 660.32 | 881.13 | 0.7913 |
| 512 | 6 (physical) | 10.78 | 564.80 | 798.27 | 0.7913 |
| 256 | default | 6.63 | 187.10 | 198.32 | 0.7828 |
| **256** | **6 (physical)** | **6.48** | **183.91** | **191.15** | 0.7828 |

### Indexing Footprint

- Corpus size: `5,183` documents (`300` test queries, `339` relevant pairs)
- SQLite FTS5 index (`artifacts/index.db`): `24.30 MB` (built in `1.09s`)
- Dense embeddings (`artifacts/embeddings.npy`): `7.59 MB`, shape `(5183, 384)` `float32`, loaded via `np.load(..., mmap_mode="r")`

---

## Project Structure

```text
├── src/
│   ├── config.py          # Paths, model IDs, ONNX dirs, and retrieval defaults
│   ├── data.py            # Idempotent BEIR SciFact downloader, loaders, integrity validator
│   ├── index.py           # SQLite FTS5 + BGE-small dense embedding indexer
│   ├── search.py          # FTS5 sanitizer, weighted RRF, PyTorch + ONNX INT8 HybridSearchEngine
│   ├── metrics.py         # Recall@k, MRR@k, nDCG@k
│   ├── eval.py            # Benchmark runner + isolated subprocess RSS measurement
│   └── api.py             # FastAPI service (/health, /search with mmap & LRU cache)
├── scripts/
│   ├── export_onnx.py     # Export & dynamic INT8 quantization + PyTorch parity checks
│   ├── tune_stage1.py     # Leakage-free Stage-1 grid search strictly on train.tsv
│   ├── error_analysis.py  # Generates reports/error_cases.md
│   └── plot_results.py    # Generates reports/pareto.png
├── tests/                 # Fast offline unit & API tests
├── reports/               # Benchmark JSON, tuning report, error analysis, Pareto plot
└── .github/workflows/ci.yml
```

---

## Quickstart

### 1. Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. Run Tests & Linter (Offline)

```bash
ruff check .
pytest -v
```

### 3. Build Indices, Export ONNX INT8 & Start the FastAPI Server

Run the data, indexing, and ONNX export pipeline in order before starting the server:

```bash
python -m src.data
python -m src.index
python -m scripts.export_onnx
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

> The server warms up SQLite FTS5 and the ONNX INT8 session during startup (`lifespan`) without polluting the LRU cache, and raises a clear `RuntimeError` if required index or ONNX artifacts are missing.

Example requests (`mode` defaults to unweighted `hybrid_onnx`, and repeated identical requests set `"cache_hit": true`):

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Cancer cells consume glucose via aerobic glycolysis", "top_k": 5}'
```

### 4. Optional: Re-run Stage-1 Tuning, Benchmark & Analysis Reports

```bash
python -m scripts.tune_stage1
python -m src.eval
python -m scripts.error_analysis
python -m scripts.plot_results
```

## License

[MIT](LICENSE)
