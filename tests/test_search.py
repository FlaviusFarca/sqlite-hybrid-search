from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from src.config import ONNX_BI_ENCODER_DIR, ONNX_CROSS_ENCODER_DIR
from src.index import build_sqlite_index
from src.search import (
    HybridSearchEngine,
    _OnnxBiEncoder,
    _OnnxCrossEncoder,
    build_fts5_query,
    reciprocal_rank_fusion,
)


def _make_sample_corpus() -> dict[str, dict[str, str]]:
    return {
        "d1": {
            "title": "Cancer cell glucose metabolism",
            "text": "Cancer cells consume glucose rapidly through aerobic glycolysis.",
        },
        "d2": {
            "title": "CD4+ T-cells and IL-6 signaling",
            "text": "CD4+ T-cells respond to IL-6 in autoimmune inflammation models.",
        },
        "d3": {
            "title": "Solar photovoltaic efficiency",
            "text": "Silicon solar panels convert sunlight into electrical energy.",
        },
    }


def _create_temp_artifacts(
    tmp_path: Path,
    corpus: dict[str, dict[str, str]],
    embeddings: np.ndarray,
) -> tuple[Path, Path, Path]:
    doc_ids = sorted(corpus.keys())
    db_path = tmp_path / "index.db"
    emb_path = tmp_path / "embeddings.npy"
    ids_path = tmp_path / "doc_ids.json"

    build_sqlite_index(corpus, doc_ids, db_path=db_path)
    np.save(emb_path, embeddings.astype(np.float32))
    ids_path.write_text(json.dumps(doc_ids), encoding="utf-8")
    return db_path, emb_path, ids_path


def test_build_fts5_query_punctuation(tmp_path: Path) -> None:
    raw = 'CD4+ T-cells: "IL-6" (0-dimensional)?'
    fts_query = build_fts5_query(raw)
    assert " OR " in fts_query

    corpus = _make_sample_corpus()
    db_path = tmp_path / "index.db"
    build_sqlite_index(corpus, sorted(corpus.keys()), db_path=db_path)

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT doc_id, bm25(docs_fts) AS s FROM docs_fts "
            "WHERE docs_fts MATCH ? ORDER BY s ASC",
            (fts_query,),
        ).fetchall()
    finally:
        conn.close()

    assert len(rows) >= 1
    assert rows[0][0] == "d2"


def test_build_fts5_query_empty_and_stopwords() -> None:
    q = build_fts5_query("the and of")
    assert q != ""
    assert '"the"' in q
    assert build_fts5_query("   !!! ???   ") == ""


def test_fts5_bm25_sign_and_ordering(tmp_path: Path) -> None:
    corpus = _make_sample_corpus()
    embeddings = np.eye(3, 4, dtype=np.float32)
    db_path, emb_path, ids_path = _create_temp_artifacts(tmp_path, corpus, embeddings)

    engine = HybridSearchEngine(
        db_path=db_path,
        embeddings_path=emb_path,
        doc_ids_path=ids_path,
    )
    try:
        hits = engine.search_lexical("glucose metabolism in cancer cells", top_k=3)
    finally:
        engine.close()

    assert len(hits) >= 1
    assert hits[0][0] == "d1"
    assert hits[0][1] > 0.0


def test_rrf_merging() -> None:
    list_a = [("d1", 10.0), ("d2", 5.0)]
    list_b = [("d3", 0.9), ("d1", 0.8)]
    fused = dict(reciprocal_rank_fusion([list_a, list_b], k=60, top_k=10))
    assert fused["d1"] == pytest.approx(1.0 / 61.0 + 1.0 / 62.0)


class _FakeBiEncoder:
    def encode(
        self,
        text: str,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        vec = np.array([1.0, 0.2, 0.0, 0.0], dtype=np.float32)
        if normalize_embeddings:
            vec = vec / np.linalg.norm(vec)
        return vec


class _ReversingCrossEncoder:
    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 16,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        # Assign strictly increasing scores so the last hybrid candidate becomes rank 1
        return np.arange(1, len(pairs) + 1, dtype=np.float32)


def test_hybrid_rerank_with_mock_models(tmp_path: Path) -> None:
    corpus = _make_sample_corpus()
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # d1
            [0.0, 1.0, 0.0, 0.0],  # d2
            [0.0, 0.0, 1.0, 0.0],  # d3
        ],
        dtype=np.float32,
    )
    db_path, emb_path, ids_path = _create_temp_artifacts(tmp_path, corpus, embeddings)

    engine = HybridSearchEngine(
        db_path=db_path,
        embeddings_path=emb_path,
        doc_ids_path=ids_path,
        bi_encoder=_FakeBiEncoder(),
        cross_encoder=_ReversingCrossEncoder(),
    )
    try:
        hybrid_ids = [doc_id for doc_id, _ in engine.search_hybrid("cancer glucose", top_k=3)]
        reranked = engine.search_hybrid_rerank("cancer glucose", top_k=3, rerank_top_n=3)
        reranked_ids = [doc_id for doc_id, _ in reranked]
        hydrated = engine.search("cancer glucose", mode="hybrid_rerank", top_k=3, rerank_top_n=3)
    finally:
        engine.close()

    assert len(hybrid_ids) == 3
    assert reranked_ids == list(reversed(hybrid_ids))
    assert [r.doc_id for r in hydrated] == reranked_ids
    assert all(len(r.snippet) <= 240 for r in hydrated)


def test_bm25_title_weight(tmp_path: Path) -> None:
    corpus = {
        "title_hit": {
            "title": "Onchocerciasis treatment protocol",
            "text": "Clinical guidelines for parasitic control.",
        },
        "body_hit": {
            "title": "Clinical guidelines",
            "text": "Onchocerciasis is treated using standard antiparasitic regimens.",
        },
    }
    embeddings = np.eye(2, 4, dtype=np.float32)
    db_path, emb_path, ids_path = _create_temp_artifacts(tmp_path, corpus, embeddings)

    eng_low = HybridSearchEngine(
        db_path=db_path,
        embeddings_path=emb_path,
        doc_ids_path=ids_path,
        title_weight=1.0,
    )
    eng_high = HybridSearchEngine(
        db_path=db_path,
        embeddings_path=emb_path,
        doc_ids_path=ids_path,
        title_weight=3.0,
    )
    try:
        scores_low = dict(eng_low.search_lexical("onchocerciasis", top_k=2))
        scores_high = dict(eng_high.search_lexical("onchocerciasis", top_k=2))
    finally:
        eng_low.close()
        eng_high.close()

    assert scores_high["title_hit"] > scores_low["title_hit"]
    assert scores_high["title_hit"] > scores_high["body_hit"]


def test_weighted_rrf() -> None:
    list_a = [("d1", 10.0), ("d2", 5.0)]
    list_b = [("d3", 0.9), ("d1", 0.8)]
    fused = dict(reciprocal_rank_fusion([list_a, list_b], k=60, top_k=10, weights=[0.3, 0.7]))
    assert fused["d1"] == pytest.approx(0.3 / 61.0 + 0.7 / 62.0)
    assert fused["d3"] == pytest.approx(0.7 / 61.0)


def test_mmap_embeddings(tmp_path: Path) -> None:
    corpus = _make_sample_corpus()
    embeddings = np.eye(3, 4, dtype=np.float32)
    db_path, emb_path, ids_path = _create_temp_artifacts(tmp_path, corpus, embeddings)

    engine = HybridSearchEngine(
        db_path=db_path,
        embeddings_path=emb_path,
        doc_ids_path=ids_path,
        mmap_embeddings=True,
    )
    try:
        assert isinstance(engine.embeddings, np.memmap)
        assert engine.embeddings.dtype == np.float32
    finally:
        engine.close()


class _FakeOrtInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeTokenizer:
    def __call__(self, *args: object, **kwargs: object) -> dict[str, np.ndarray]:
        first = args[0]
        batch_size = len(first) if isinstance(first, list) else 1
        return {
            "input_ids": np.ones((batch_size, 4), dtype=np.int64),
            "attention_mask": np.ones((batch_size, 4), dtype=np.int64),
            "token_type_ids": np.zeros((batch_size, 4), dtype=np.int64),
        }


class _FakeBiOrtSession:
    def get_inputs(self) -> list[_FakeOrtInput]:
        return [_FakeOrtInput("input_ids"), _FakeOrtInput("attention_mask")]

    def run(self, _outputs: object, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert "token_type_ids" not in inputs
        batch_size = inputs["input_ids"].shape[0]
        hidden = np.zeros((batch_size, 4, 4), dtype=np.float32)
        hidden[:, 0, :] = np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)
        return [hidden]


class _FakeCrossOrtSession:
    def get_inputs(self) -> list[_FakeOrtInput]:
        return [_FakeOrtInput("input_ids"), _FakeOrtInput("attention_mask")]

    def run(self, _outputs: object, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert "token_type_ids" not in inputs
        batch_size = inputs["input_ids"].shape[0]
        logits = np.arange(batch_size, dtype=np.float32).reshape(batch_size, 1)
        return [logits]


def test_onnx_wrappers_with_mocks(tmp_path: Path) -> None:
    bi = _OnnxBiEncoder(tmp_path, tokenizer=_FakeTokenizer(), session=_FakeBiOrtSession())
    vec = bi.encode("cancer glucose")
    assert vec.shape == (4,)
    assert np.linalg.norm(vec) == pytest.approx(1.0)
    assert vec[0] == pytest.approx(0.6)
    assert vec[1] == pytest.approx(0.8)

    ce = _OnnxCrossEncoder(
        tmp_path, max_length=256, tokenizer=_FakeTokenizer(), session=_FakeCrossOrtSession()
    )
    scores = ce.predict([("q", "d1"), ("q", "d2"), ("q", "d3")], batch_size=2)
    assert scores.shape == (3,)
    assert np.allclose(scores, np.array([0.0, 1.0, 0.0], dtype=np.float32))


@pytest.mark.skipif(
    not (ONNX_BI_ENCODER_DIR / "model_quantized.onnx").exists()
    or not (ONNX_CROSS_ENCODER_DIR / "model_quantized.onnx").exists(),
    reason="Local ONNX INT8 artifacts not exported",
)
def test_local_onnx_int8_parity() -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    pytest.importorskip("torch")
    st = pytest.importorskip("sentence_transformers")

    from src.config import BGE_QUERY_PREFIX, BI_ENCODER_MODEL

    pt_bi = st.SentenceTransformer(BI_ENCODER_MODEL, device="cpu")
    onnx_bi = _OnnxBiEncoder(ONNX_BI_ENCODER_DIR, num_threads=6)

    q = BGE_QUERY_PREFIX + "Cancer cells consume glucose rapidly through aerobic glycolysis."
    pt_vec = np.asarray(pt_bi.encode(q, normalize_embeddings=True), dtype=np.float32)
    onnx_vec = onnx_bi.encode(q, normalize_embeddings=True)
    assert float(np.dot(pt_vec, onnx_vec)) >= 0.98

    onnx_ce = _OnnxCrossEncoder(ONNX_CROSS_ENCODER_DIR, max_length=256, num_threads=6)
    ce_scores = onnx_ce.predict(
        [
            ("ivermectin treats onchocerciasis", "Ivermectin is used to treat onchocerciasis."),
            ("ivermectin treats onchocerciasis", "Solar panels convert sunlight."),
        ]
    )
    assert ce_scores[0] > ce_scores[1]
