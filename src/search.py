from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.config import (
    BGE_QUERY_PREFIX,
    BI_ENCODER_MODEL,
    CROSS_ENCODER_MODEL,
    DB_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_TOP_N,
    DEFAULT_TITLE_WEIGHT,
    DEFAULT_W_DENSE,
    DOC_IDS_PATH,
    EMBEDDINGS_PATH,
    HYBRID_CANDIDATES,
    ONNX_BI_ENCODER_DIR,
    ONNX_CROSS_ENCODER_DIR,
    RERANK_BATCH_SIZE,
    RRF_K,
)

SearchMode = Literal["lexical", "dense", "hybrid", "hybrid_rerank"]
BackendType = Literal["pytorch", "onnx_int8"]
SEARCH_MODES: tuple[SearchMode, ...] = ("lexical", "dense", "hybrid", "hybrid_rerank")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "of",
        "in",
        "to",
        "for",
        "with",
        "on",
        "by",
        "as",
        "at",
        "from",
        "that",
        "this",
        "be",
        "or",
        "and",
        "not",
        "it",
        "can",
        "has",
        "have",
        "were",
        "was",
        "their",
        "than",
        "into",
        "between",
        "during",
        "after",
        "before",
        "more",
        "less",
        "also",
        "been",
        "its",
        "which",
        "who",
        "what",
        "when",
        "where",
        "such",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    title: str
    snippet: str
    score: float


def build_fts5_query(raw_query: str) -> str:
    """Sanitize a free-text query into a safe FTS5 OR expression."""
    tokens = _TOKEN_RE.findall(raw_query.lower())
    if not tokens:
        return ""

    filtered = [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    selected = filtered if filtered else tokens

    deduped = list(dict.fromkeys(selected))
    return " OR ".join(f'"{tok}"' for tok in deduped)


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    k: int = RRF_K,
    top_k: int = 10,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked lists using (optionally weighted) Reciprocal Rank Fusion."""
    if top_k <= 0:
        return []

    if weights is None:
        list_weights = [1.0] * len(ranked_lists)
    else:
        if len(weights) != len(ranked_lists):
            raise ValueError(
                f"weights length ({len(weights)}) must match ranked_lists ({len(ranked_lists)})"
            )
        list_weights = [float(w) for w in weights]

    rrf_scores: dict[str, float] = {}
    for weight, ranked in zip(list_weights, ranked_lists, strict=True):
        if weight == 0.0:
            continue
        for rank, (doc_id, _score) in enumerate(ranked, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + weight / (k + rank)

    sorted_items = sorted(rrf_scores.items(), key=lambda item: (item[1], item[0]), reverse=True)
    return sorted_items[:top_k]


def _build_ort_session(model_dir: Path, num_threads: int | None = None) -> Any:
    import onnxruntime as ort

    quantized = model_dir / "model_quantized.onnx"
    onnx_path = quantized if quantized.exists() else (model_dir / "model.onnx")
    if not onnx_path.exists():
        raise FileNotFoundError(f"No ONNX model file found in {model_dir}")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.inter_op_num_threads = 1
    if num_threads is not None:
        opts.intra_op_num_threads = num_threads

    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def _load_fast_tokenizer(model_dir: Path, max_length: int) -> Any:
    from tokenizers import Tokenizer

    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")

    tok = Tokenizer.from_file(str(tok_path))
    pad_token = "[PAD]"
    cfg_path = model_dir / "tokenizer_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw_pad = cfg.get("pad_token")
        if isinstance(raw_pad, str):
            pad_token = raw_pad
    pad_id = tok.token_to_id(pad_token)
    tok.enable_padding(pad_id=pad_id if pad_id is not None else 0, pad_token=pad_token)
    tok.enable_truncation(max_length=max_length)
    return tok


def _encode_batch_inputs(
    tokenizer: Any,
    queries: list[str],
    docs: list[str] | None,
    max_length: int,
    input_names: set[str],
) -> dict[str, np.ndarray]:
    if hasattr(tokenizer, "encode_batch"):
        batch = list(zip(queries, docs, strict=True)) if docs is not None else queries
        encodings = tokenizer.encode_batch(batch)
        raw_inputs: dict[str, np.ndarray] = {
            "input_ids": np.asarray([enc.ids for enc in encodings], dtype=np.int64),
            "attention_mask": np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64),
            "token_type_ids": np.asarray([enc.type_ids for enc in encodings], dtype=np.int64),
        }
        return {k: v for k, v in raw_inputs.items() if k in input_names}

    encoded = (
        tokenizer(
            queries,
            docs,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        if docs is not None
        else tokenizer(
            queries,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
    )
    return {k: v for k, v in encoded.items() if k in input_names}


class _OnnxBiEncoder:
    """ONNX Runtime bi-encoder wrapper with CLS pooling and L2 normalization."""

    def __init__(
        self,
        model_dir: Path,
        num_threads: int | None = None,
        tokenizer: Any | None = None,
        session: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.max_length = 512
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else _load_fast_tokenizer(self.model_dir, max_length=self.max_length)
        )
        self.session = (
            session if session is not None else _build_ort_session(self.model_dir, num_threads)
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def encode(
        self,
        texts: str | list[str],
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        single = isinstance(texts, str)
        batch = [texts] if single else texts
        ort_inputs = _encode_batch_inputs(
            self.tokenizer, batch, None, self.max_length, self.input_names
        )
        outputs = self.session.run(None, ort_inputs)
        cls_emb = np.asarray(outputs[0][:, 0, :], dtype=np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(cls_emb, axis=1, keepdims=True)
            cls_emb = cls_emb / np.clip(norms, 1e-12, None)
        return cls_emb[0] if single else cls_emb


class _OnnxCrossEncoder:
    """ONNX Runtime cross-encoder wrapper with configurable max sequence length."""

    def __init__(
        self,
        model_dir: Path,
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
        num_threads: int | None = None,
        tokenizer: Any | None = None,
        session: Any | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.max_length = max_length
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else _load_fast_tokenizer(self.model_dir, max_length=self.max_length)
        )
        self.session = (
            session if session is not None else _build_ort_session(self.model_dir, num_threads)
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = RERANK_BATCH_SIZE,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if not pairs:
            return np.empty((0,), dtype=np.float32)

        all_scores: list[np.ndarray] = []
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            queries = [q for q, _ in chunk]
            docs = [d for _, d in chunk]
            ort_inputs = _encode_batch_inputs(
                self.tokenizer, queries, docs, self.max_length, self.input_names
            )
            logits = np.asarray(self.session.run(None, ort_inputs)[0], dtype=np.float32)
            if logits.ndim == 2 and logits.shape[1] == 1:
                batch_scores = logits[:, 0]
            elif logits.ndim == 2 and logits.shape[1] >= 2:
                batch_scores = logits[:, 1]
            else:
                batch_scores = logits.reshape(-1)
            all_scores.append(batch_scores)

        return np.concatenate(all_scores, axis=0)


class HybridSearchEngine:
    """Hybrid search engine combining SQLite FTS5, BGE dense vectors, RRF, and Cross-Encoder."""

    def __init__(
        self,
        db_path: Path = DB_PATH,
        embeddings_path: Path = EMBEDDINGS_PATH,
        doc_ids_path: Path = DOC_IDS_PATH,
        bi_encoder: Any | None = None,
        cross_encoder: Any | None = None,
        backend: BackendType = "pytorch",
        cross_encoder_backend: BackendType | None = None,
        rerank_max_length: int = DEFAULT_RERANK_MAX_LENGTH,
        num_threads: int | None = None,
        title_weight: float = DEFAULT_TITLE_WEIGHT,
        w_lexical: float | None = None,
        w_dense: float = DEFAULT_W_DENSE,
        cross_encoder_model: str = CROSS_ENCODER_MODEL,
        onnx_bi_encoder_dir: Path = ONNX_BI_ENCODER_DIR,
        onnx_cross_encoder_dir: Path = ONNX_CROSS_ENCODER_DIR,
        mmap_embeddings: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.embeddings_path = Path(embeddings_path)
        self.doc_ids_path = Path(doc_ids_path)
        self.backend: BackendType = backend
        self.cross_encoder_backend: BackendType = (
            backend if cross_encoder_backend is None else cross_encoder_backend
        )
        self.rerank_max_length = rerank_max_length
        self.num_threads = num_threads
        self.title_weight = float(title_weight)
        self.w_dense = float(w_dense)
        self.w_lexical = float(1.0 - self.w_dense if w_lexical is None else w_lexical)
        self.cross_encoder_model = cross_encoder_model
        self.onnx_bi_encoder_dir = Path(onnx_bi_encoder_dir)
        self.onnx_cross_encoder_dir = Path(onnx_cross_encoder_dir)

        loaded = np.load(self.embeddings_path, mmap_mode="r" if mmap_embeddings else None)
        self.embeddings: np.ndarray = (
            loaded if loaded.dtype == np.float32 else loaded.astype(np.float32, copy=False)
        )
        with self.doc_ids_path.open("r", encoding="utf-8") as f:
            self.doc_ids: list[str] = json.load(f)

        if len(self.doc_ids) != self.embeddings.shape[0]:
            raise ValueError(
                f"doc_ids length ({len(self.doc_ids)}) does not match embeddings rows "
                f"({self.embeddings.shape[0]})"
            )

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

        self._bi_encoder = bi_encoder
        self._cross_encoder = cross_encoder

    @property
    def indexed_docs(self) -> int:
        return len(self.doc_ids)

    @property
    def bi_encoder(self) -> Any:
        if self._bi_encoder is None:
            if self.backend == "onnx_int8":
                self._bi_encoder = _OnnxBiEncoder(
                    self.onnx_bi_encoder_dir,
                    num_threads=self.num_threads,
                )
            else:
                if self.num_threads is not None:
                    import torch

                    torch.set_num_threads(self.num_threads)
                from sentence_transformers import SentenceTransformer

                self._bi_encoder = SentenceTransformer(BI_ENCODER_MODEL, device="cpu")
        return self._bi_encoder

    @property
    def cross_encoder(self) -> Any:
        if self._cross_encoder is None:
            if self.cross_encoder_backend == "onnx_int8":
                self._cross_encoder = _OnnxCrossEncoder(
                    self.onnx_cross_encoder_dir,
                    max_length=self.rerank_max_length,
                    num_threads=self.num_threads,
                )
            else:
                if self.num_threads is not None:
                    import torch

                    torch.set_num_threads(self.num_threads)
                from sentence_transformers import CrossEncoder

                self._cross_encoder = CrossEncoder(
                    self.cross_encoder_model,
                    device="cpu",
                    max_length=self.rerank_max_length,
                )
        return self._cross_encoder

    def close(self) -> None:
        self.conn.close()

    def search_lexical(
        self,
        query: str,
        top_k: int,
        title_weight: float | None = None,
    ) -> list[tuple[str, float]]:
        fts_query = build_fts5_query(query)
        if not fts_query or top_k <= 0:
            return []

        tw = self.title_weight if title_weight is None else float(title_weight)
        cursor = self.conn.execute(
            """
            SELECT doc_id, bm25(docs_fts, 0.0, ?, 1.0) AS raw_score
            FROM docs_fts
            WHERE docs_fts MATCH ?
            ORDER BY raw_score ASC
            LIMIT ?
            """,
            (tw, fts_query, top_k),
        )
        rows = cursor.fetchall()
        return [(str(row["doc_id"]), float(-row["raw_score"])) for row in rows]

    def search_dense(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0 or len(self.doc_ids) == 0:
            return []

        q_vec = self.bi_encoder.encode(
            BGE_QUERY_PREFIX + query,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        q_vec = np.asarray(q_vec, dtype=np.float32).reshape(-1)

        scores = self.embeddings @ q_vec
        k = min(top_k, len(scores))
        if k == len(scores):
            top_indices = np.argsort(-scores)
        else:
            candidate_idx = np.argpartition(scores, -k)[-k:]
            top_indices = candidate_idx[np.argsort(-scores[candidate_idx])]

        return [(self.doc_ids[int(idx)], float(scores[int(idx)])) for idx in top_indices]

    def search_hybrid(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []
        candidate_k = max(HYBRID_CANDIDATES, top_k)
        lexical_hits = self.search_lexical(query, candidate_k)
        dense_hits = self.search_dense(query, candidate_k)
        return reciprocal_rank_fusion(
            [lexical_hits, dense_hits],
            k=RRF_K,
            top_k=top_k,
            weights=[self.w_lexical, self.w_dense],
        )

    def _fetch_docs(self, doc_ids: list[str]) -> dict[str, tuple[str, str]]:
        if not doc_ids:
            return {}
        placeholders = ",".join("?" for _ in doc_ids)
        cursor = self.conn.execute(
            f"SELECT doc_id, title, text FROM docs WHERE doc_id IN ({placeholders})",
            doc_ids,
        )
        return {str(row["doc_id"]): (str(row["title"]), str(row["text"])) for row in cursor}

    def search_hybrid_rerank(
        self,
        query: str,
        top_k: int,
        rerank_top_n: int = DEFAULT_RERANK_TOP_N,
    ) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []

        candidates = self.search_hybrid(query, top_k=max(rerank_top_n, top_k))
        if not candidates:
            return []

        candidate_ids = [doc_id for doc_id, _ in candidates]
        docs_map = self._fetch_docs(candidate_ids)

        ordered_ids: list[str] = []
        pairs: list[tuple[str, str]] = []
        for doc_id in candidate_ids:
            if doc_id in docs_map:
                title, text = docs_map[doc_id]
                ordered_ids.append(doc_id)
                pairs.append((query, f"{title}. {text}".strip()))

        if not pairs:
            return []

        scores = self.cross_encoder.predict(
            pairs,
            batch_size=RERANK_BATCH_SIZE,
            show_progress_bar=False,
        )
        scored = [
            (doc_id, float(score))
            for doc_id, score in zip(ordered_ids, scores, strict=True)
        ]
        scored.sort(key=lambda item: (item[1], item[0]), reverse=True)
        return scored[:top_k]

    def search(
        self,
        query: str,
        mode: SearchMode = "hybrid_rerank",
        top_k: int = 10,
        rerank_top_n: int = DEFAULT_RERANK_TOP_N,
    ) -> list[SearchResult]:
        if mode == "lexical":
            ranked = self.search_lexical(query, top_k=top_k)
        elif mode == "dense":
            ranked = self.search_dense(query, top_k=top_k)
        elif mode == "hybrid":
            ranked = self.search_hybrid(query, top_k=top_k)
        elif mode == "hybrid_rerank":
            ranked = self.search_hybrid_rerank(query, top_k=top_k, rerank_top_n=rerank_top_n)
        else:
            raise ValueError(f"Unsupported search mode: {mode}")

        if not ranked:
            return []

        docs_map = self._fetch_docs([doc_id for doc_id, _ in ranked])
        results: list[SearchResult] = []
        for doc_id, score in ranked:
            title, text = docs_map.get(doc_id, ("", ""))
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    title=title,
                    snippet=text[:240],
                    score=score,
                )
            )
        return results
