from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import src.api as api_module
from src.api import app, get_engine
from src.search import SearchMode, SearchResult


class FakeEngine:
    indexed_docs = 42

    def __init__(self) -> None:
        self.call_count = 0

    def search(
        self,
        query: str,
        mode: SearchMode = "hybrid",
        top_k: int = 10,
        rerank_top_n: int = 25,
    ) -> list[SearchResult]:
        self.call_count += 1
        return [
            SearchResult(
                doc_id="doc-1",
                title="Fake Title",
                snippet=f"Result for {query}",
                score=0.9876,
            )
        ][:top_k]

    def close(self) -> None:
        pass


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def client(fake_engine: FakeEngine) -> Iterator[TestClient]:
    app.state.engine = fake_engine
    app.state.cache = None
    app.dependency_overrides[get_engine] = lambda: fake_engine
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        app.state.engine = None
        app.state.cache = None


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["indexed_docs"] == 42
    assert data["modes"] == ["lexical", "dense", "hybrid", "hybrid_rerank"]


def test_search_valid_and_lru_cache(client: TestClient, fake_engine: FakeEngine) -> None:
    resp1 = client.post(
        "/search",
        json={"query": "glucose metabolism", "top_k": 5},
    )
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["mode"] == "hybrid"
    assert data1["cache_hit"] is False
    assert isinstance(data1["latency_ms"], float)
    assert len(data1["results"]) == 1
    hit = data1["results"][0]
    assert hit["doc_id"] == "doc-1"
    assert hit["title"] == "Fake Title"
    assert "glucose metabolism" in hit["snippet"]
    assert hit["score"] == pytest.approx(0.9876)
    assert fake_engine.call_count == 1

    # Identical repeat request hits LRU cache without calling engine.search() again
    resp2 = client.post(
        "/search",
        json={"query": "glucose metabolism", "top_k": 5},
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["cache_hit"] is True
    assert data2["results"] == data1["results"]
    assert fake_engine.call_count == 1


def test_search_empty_query_returns_422(client: TestClient) -> None:
    response = client.post("/search", json={"query": "", "mode": "lexical"})
    assert response.status_code == 422


def test_search_invalid_mode_returns_422(client: TestClient) -> None:
    response = client.post("/search", json={"query": "cancer", "mode": "invalid"})
    assert response.status_code == 422


def test_lifespan_missing_artifacts_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(api_module, "DB_PATH", tmp_path / "index.db")
    monkeypatch.setattr(api_module, "EMBEDDINGS_PATH", tmp_path / "embeddings.npy")
    monkeypatch.setattr(api_module, "DOC_IDS_PATH", tmp_path / "doc_ids.json")
    monkeypatch.setattr(api_module, "ONNX_BI_ENCODER_DIR", tmp_path / "onnx_bi")
    monkeypatch.setattr(api_module, "ONNX_CROSS_ENCODER_DIR", tmp_path / "onnx_ce")
    app.state.engine = None
    app.state.cache = None

    with pytest.raises(RuntimeError, match="python -m src.index && python -m scripts.export_onnx"):
        with TestClient(app):
            pass
