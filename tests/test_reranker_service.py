
import pytest

from app.rag.reranker_service import RerankService


class FakeCrossEncoder:
    """模拟 Cross-Encoder 模型。"""

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def predict(self, pairs, **kwargs):
        self.calls.append(pairs)
        return self.scores


@pytest.fixture
def chunks():
    return [
        {
            "chunk_id": "c1",
            "text": "First document",
            "source": "paper.pdf",
            "page": 1,
        },
        {
            "chunk_id": "c2",
            "text": "Second document",
            "source": "paper.pdf",
            "page": 2,
        },
        {
            "chunk_id": "c3",
            "text": "Third document",
            "source": "paper.pdf",
            "page": 3,
        },
    ]


def test_rerank_orders_by_score(chunks):
    model = FakeCrossEncoder([0.2, 0.9, 0.5])
    service = RerankService(model=model)

    results = service.rerank(
        "test question",
        chunks,
        top_k=3,
    )

    assert [c["chunk_id"] for c in results] == [
        "c2", "c3", "c1"
    ]

    assert results[0]["rerank_score"] == pytest.approx(0.9)


def test_rerank_respects_top_k(chunks):
    model = FakeCrossEncoder([0.2, 0.9, 0.5])
    service = RerankService(model=model)

    results = service.rerank(
        "test question",
        chunks,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "c2"
    assert results[1]["chunk_id"] == "c3"


def test_rerank_empty_chunks():
    service = RerankService()

    results = service.rerank(
        "test question",
        [],
        top_k=5,
    )

    assert results == []
    assert service.model is None


@pytest.mark.parametrize("top_k", [0, -1])
def test_rerank_invalid_top_k(chunks, top_k):
    model = FakeCrossEncoder([0.2, 0.9, 0.5])
    service = RerankService(model=model)

    with pytest.raises(ValueError):
        service.rerank(
            "test question",
            chunks,
            top_k=top_k,
        )


def test_rerank_score_count_mismatch(chunks):
    model = FakeCrossEncoder([0.2, 0.9])
    service = RerankService(model=model)

    with pytest.raises(ValueError):
        service.rerank(
            "test question",
            chunks,
            top_k=3,
        )


def test_rerank_preserves_original_chunks(chunks):
    model = FakeCrossEncoder([0.2, 0.9, 0.5])
    service = RerankService(model=model)

    results = service.rerank(
        "test question",
        chunks,
        top_k=3,
    )

    assert "rerank_score" not in chunks[0]
    assert "rerank_score" in results[0]

    assert results[0]["source"] == "paper.pdf"
    assert results[0]["page"] == 2


def test_rerank_stable_order_for_equal_scores(chunks):
    model = FakeCrossEncoder([0.5, 0.5, 0.5])
    service = RerankService(model=model)

    results = service.rerank(
        "test question",
        chunks,
        top_k=3,
    )

    assert [c["chunk_id"] for c in results] == [
        "c1", "c2", "c3"
    ]


def test_rerank_builds_query_chunk_pairs(chunks):
    model = FakeCrossEncoder([0.2, 0.9, 0.5])
    service = RerankService(model=model)

    service.rerank(
        "test question",
        chunks,
        top_k=3,
    )

    assert model.calls == [
        [
            ("test question", "First document"),
            ("test question", "Second document"),
            ("test question", "Third document"),
        ]
    ]
