
import pytest

from app.rag.retrieval_pipeline import (
    search_with_optional_rerank,
)


class FakeSearchService:
    """模拟原始论文检索服务。"""

    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def search(self, question, top_k=5):
        self.calls.append((question, top_k))

        return {
            "question": question,
            "strategy": "bm25",
            "total_chunks": len(self.chunks),
            "results": [
                item.copy()
                for item in self.chunks[:top_k]
            ],
        }


class FakeReranker:
    """模拟 Cross-Encoder 重排序。"""

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def rerank(self, question, chunks, top_k=5):
        self.calls.append((question, len(chunks), top_k))

        if self.fail:
            raise RuntimeError("模拟 Reranker 推理失败")

        # 模拟模型将原始候选顺序反转
        ranked = list(reversed(chunks))

        return [
            {
                **item,
                "rerank_score": float(len(ranked) - i),
            }
            for i, item in enumerate(ranked[:top_k])
        ]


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


def test_reranker_disabled(chunks):
    search = FakeSearchService(chunks)
    reranker = FakeReranker()

    result = search_with_optional_rerank(
        question="test",
        top_k=2,
        use_reranker=False,
        search_service=search,
        rerank_service=reranker,
    )

    assert result["rerank_applied"] is False

    assert [
        item["chunk_id"] for item in result["results"]
    ] == ["c1", "c2"]

    assert search.calls == [("test", 2)]
    assert reranker.calls == []


def test_reranker_enabled(chunks):
    search = FakeSearchService(chunks)
    reranker = FakeReranker()

    result = search_with_optional_rerank(
        question="test",
        top_k=2,
        candidate_k=3,
        use_reranker=True,
        search_service=search,
        rerank_service=reranker,
    )

    assert result["rerank_applied"] is True

    assert [
        item["chunk_id"] for item in result["results"]
    ] == ["c3", "c2"]

    assert search.calls == [("test", 3)]
    assert reranker.calls == [("test", 3, 2)]

    assert "rerank_score" in result["results"][0]


def test_reranker_failure_falls_back(chunks):
    search = FakeSearchService(chunks)
    reranker = FakeReranker(fail=True)

    result = search_with_optional_rerank(
        question="test",
        top_k=2,
        candidate_k=3,
        use_reranker=True,
        search_service=search,
        rerank_service=reranker,
    )

    assert result["rerank_applied"] is False

    assert [
        item["chunk_id"] for item in result["results"]
    ] == ["c1", "c2"]

    assert len(result["results"]) == 2


def test_reranker_empty_candidates():
    search = FakeSearchService([])
    reranker = FakeReranker()

    result = search_with_optional_rerank(
        question="test",
        top_k=5,
        candidate_k=20,
        use_reranker=True,
        search_service=search,
        rerank_service=reranker,
    )

    assert result["results"] == []
    assert result["rerank_applied"] is False
    assert reranker.calls == []


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(chunks, top_k):
    search = FakeSearchService(chunks)

    with pytest.raises(ValueError):
        search_with_optional_rerank(
            question="test",
            top_k=top_k,
            search_service=search,
        )

    assert search.calls == []


def test_candidate_k_smaller_than_top_k(chunks):
    search = FakeSearchService(chunks)

    with pytest.raises(ValueError):
        search_with_optional_rerank(
            question="test",
            top_k=5,
            candidate_k=3,
            use_reranker=True,
            search_service=search,
        )

    assert search.calls == []


@pytest.mark.parametrize(
    "env_value, expected",
    [
        ("true", True),
        ("false", False),
    ],
)
def test_environment_switch(
    monkeypatch,
    chunks,
    env_value,
    expected,
):
    monkeypatch.setenv(
        "RAG_USE_RERANKER",
        env_value,
    )

    search = FakeSearchService(chunks)
    reranker = FakeReranker()

    result = search_with_optional_rerank(
        question="test",
        top_k=2,
        candidate_k=3,
        search_service=search,
        rerank_service=reranker,
    )

    assert result["rerank_applied"] is expected


def test_default_reranker_is_disabled(monkeypatch, chunks):
    monkeypatch.delenv(
        "RAG_USE_RERANKER",
        raising=False,
    )

    search = FakeSearchService(chunks)

    result = search_with_optional_rerank(
        question="test",
        top_k=2,
        search_service=search,
    )

    assert result["rerank_applied"] is False
    assert search.calls == [("test", 2)]
