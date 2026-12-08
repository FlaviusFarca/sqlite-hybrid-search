from __future__ import annotations

import math

import pytest

from src.metrics import mrr_at_k, ndcg_at_k, recall_at_k


def test_ndcg_perfect_ranking() -> None:
    assert ndcg_at_k(["d1", "d2"], {"d1": 1, "d2": 1}, k=2) == pytest.approx(1.0)


def test_ndcg_rank_two_single_relevant() -> None:
    assert ndcg_at_k(["d_bad", "d1"], {"d1": 1}, k=2) == pytest.approx((1 / math.log2(3)) / 1.0)


def test_mrr_at_k() -> None:
    assert mrr_at_k(["x", "y", "d1"], {"d1": 1}, k=10) == pytest.approx(1 / 3)


def test_recall_at_k() -> None:
    assert recall_at_k(["d1", "x"], {"d1": 1, "d2": 1}, k=2) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("retrieved", "qrel", "k"),
    [
        ([], {"d1": 1}, 10),
        (["d1", "d2"], {}, 10),
        (["d1", "d2"], {"d1": 1}, 0),
        ([], {}, 0),
    ],
)
def test_edge_cases(retrieved: list[str], qrel: dict[str, int], k: int) -> None:
    assert recall_at_k(retrieved, qrel, k=k) == 0.0
    assert mrr_at_k(retrieved, qrel, k=k) == 0.0
    assert ndcg_at_k(retrieved, qrel, k=k) == 0.0
