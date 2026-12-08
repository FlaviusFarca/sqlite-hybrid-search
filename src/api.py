from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from pydantic import BaseModel, Field

from src.config import (
    DB_PATH,
    DEFAULT_RERANK_TOP_N,
    DOC_IDS_PATH,
    EMBEDDINGS_PATH,
    ONNX_BI_ENCODER_DIR,
    ONNX_CROSS_ENCODER_DIR,
)
from src.search import SEARCH_MODES, BackendType, HybridSearchEngine, SearchMode

CACHE_MAX_SIZE = 256


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    rerank_top_n: int = Field(default=DEFAULT_RERANK_TOP_N, ge=5, le=100)


class SearchHit(BaseModel):
    doc_id: str
    title: str
    snippet: str
    score: float


class SearchResponse(BaseModel):
    mode: SearchMode
    latency_ms: float
    cache_hit: bool = False
    results: list[SearchHit]


class HealthResponse(BaseModel):
    status: str
    indexed_docs: int
    modes: list[SearchMode]


class _LRUCache:
    """Thread-safe bounded in-memory LRU cache for search responses."""

    def __init__(self, max_size: int = CACHE_MAX_SIZE) -> None:
        self.max_size = max_size
        self._lock = threading.Lock()
        self._data: OrderedDict[tuple[object, ...], list[SearchHit]] = OrderedDict()

    def get(self, key: tuple[object, ...]) -> list[SearchHit] | None:
        with self._lock:
            value = self._data.get(key)
            if value is None:
                return None
            self._data.move_to_end(key)
            return value

    def put(self, key: tuple[object, ...], value: list[SearchHit]) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            if len(self._data) > self.max_size:
                self._data.popitem(last=False)


def _validate_artifacts_present() -> None:
    required = [
        DB_PATH,
        EMBEDDINGS_PATH,
        DOC_IDS_PATH,
        ONNX_BI_ENCODER_DIR / "model_quantized.onnx",
        ONNX_CROSS_ENCODER_DIR / "model_quantized.onnx",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise RuntimeError(
            f"Missing required index/ONNX artifacts ({', '.join(missing)}). "
            "Run python -m src.index && python -m scripts.export_onnx first."
        )


def _load_default_engine_params() -> tuple[BackendType, float, float, float]:
    has_onnx = (ONNX_BI_ENCODER_DIR / "model_quantized.onnx").exists() and (
        ONNX_CROSS_ENCODER_DIR / "model_quantized.onnx"
    ).exists()
    backend: BackendType = "onnx_int8" if has_onnx else "pytorch"
    # Unweighted hybrid_onnx (1.0 / 0.5 / 0.5) matched tuned nDCG@10 on test.tsv (0.7288)
    # while achieving higher Recall@10 (0.8696 vs 0.8612) with zero tuned fusion weights.
    return backend, 1.0, 0.5, 0.5


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not hasattr(app.state, "cache") or app.state.cache is None:
        app.state.cache = _LRUCache(max_size=CACHE_MAX_SIZE)

    created_here = False
    if not hasattr(app.state, "engine") or app.state.engine is None:
        _validate_artifacts_present()
        backend, title_weight, w_lexical, w_dense = _load_default_engine_params()
        app.state.engine = HybridSearchEngine(
            backend=backend,
            rerank_max_length=256,
            num_threads=6,
            title_weight=title_weight,
            w_lexical=w_lexical,
            w_dense=w_dense,
            mmap_embeddings=True,
        )
        # Warm up SQLite FTS5 + ONNX INT8 session without polluting the LRU cache
        app.state.engine.search("warmup", mode="hybrid", top_k=1)
        created_here = True
    try:
        yield
    finally:
        if created_here and getattr(app.state, "engine", None) is not None:
            app.state.engine.close()
            app.state.engine = None


app = FastAPI(
    title="SQLite + Dense Hybrid Search API",
    version="0.1.0",
    lifespan=lifespan,
)


def get_engine(request: Request) -> HybridSearchEngine:
    return request.app.state.engine


def _get_cache(request: Request) -> _LRUCache:
    cache = getattr(request.app.state, "cache", None)
    if cache is None:
        cache = _LRUCache(max_size=CACHE_MAX_SIZE)
        request.app.state.cache = cache
    return cache


@app.get("/health", response_model=HealthResponse)
def health(engine: HybridSearchEngine = Depends(get_engine)) -> HealthResponse:  # noqa: B008
    return HealthResponse(
        status="ok",
        indexed_docs=engine.indexed_docs,
        modes=list(SEARCH_MODES),
    )


@app.post("/search", response_model=SearchResponse)
def search(
    payload: SearchRequest,
    request: Request,
    engine: HybridSearchEngine = Depends(get_engine),  # noqa: B008
) -> SearchResponse:
    t0 = time.perf_counter()
    cache = _get_cache(request)
    cache_key = (
        payload.query,
        payload.mode,
        payload.top_k,
        payload.rerank_top_n if payload.mode == "hybrid_rerank" else None,
    )
    cached_hits = cache.get(cache_key)
    if cached_hits is not None:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SearchResponse(
            mode=payload.mode,
            latency_ms=latency_ms,
            cache_hit=True,
            results=cached_hits,
        )

    results = engine.search(
        query=payload.query,
        mode=payload.mode,
        top_k=payload.top_k,
        rerank_top_n=payload.rerank_top_n,
    )
    hits = [
        SearchHit(
            doc_id=r.doc_id,
            title=r.title,
            snippet=r.snippet,
            score=r.score,
        )
        for r in results
    ]
    cache.put(cache_key, hits)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return SearchResponse(
        mode=payload.mode,
        latency_ms=latency_ms,
        cache_hit=False,
        results=hits,
    )
