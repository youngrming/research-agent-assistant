
from app.agents import workflow
from app.rag import reranker_service


class FakeSearchService:
    """模拟论文检索服务。"""

    def __init__(self):
        self.calls = []

        self.chunks = [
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
    """模拟重排序及推理失败。"""

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def rerank(self, question, chunks, top_k=5):
        self.calls.append(
            (question, len(chunks), top_k)
        )

        if self.fail:
            raise RuntimeError(
                "模拟 Cross-Encoder 推理失败"
            )

        return list(reversed(chunks))[:top_k]


def setup_services(monkeypatch, search, reranker):
    monkeypatch.setattr(
        workflow,
        "SearchService",
        lambda: search,
    )

    monkeypatch.setattr(
        reranker_service,
        "RerankService",
        lambda: reranker,
    )


def test_research_agent_reranker_disabled(monkeypatch):
    monkeypatch.setenv("RAG_USE_RERANKER", "false")

    search = FakeSearchService()
    reranker = FakeReranker()

    setup_services(monkeypatch, search, reranker)

    result = workflow.research_agent({
        "question": "test question",
        "top_k": 2,
        "trace": [],
    })

    assert [
        item["chunk_id"]
        for item in result["chunks"]
    ] == ["c1", "c2"]

    assert search.calls == [("test question", 2)]
    assert reranker.calls == []
    assert result["rerank_applied"] is False

def test_research_agent_reranker_enabled(monkeypatch):
    monkeypatch.setenv("RAG_USE_RERANKER", "true")

    search = FakeSearchService()
    reranker = FakeReranker()

    setup_services(monkeypatch, search, reranker)

    result = workflow.research_agent({
        "question": "test question",
        "top_k": 2,
        "trace": [],
    })

    assert [
        item["chunk_id"]
        for item in result["chunks"]
    ] == ["c3", "c2"]

    assert search.calls == [("test question", 20)]

    assert reranker.calls == [
        ("test question", 3, 2)
    ]
    assert result["rerank_applied"] is True

def test_research_agent_reranker_failure_fallback(
    monkeypatch,
):
    monkeypatch.setenv("RAG_USE_RERANKER", "true")

    search = FakeSearchService()
    reranker = FakeReranker(fail=True)

    setup_services(monkeypatch, search, reranker)

    result = workflow.research_agent({
        "question": "test question",
        "top_k": 2,
        "trace": [],
    })

    # Reranker 异常后，应保留原始结果
    assert [
        item["chunk_id"]
        for item in result["chunks"]
    ] == ["c1", "c2"]

    assert reranker.calls == [
        ("test question", 3, 2)
    ]

    assert "research" in result["trace"]
    assert result["rerank_applied"] is False