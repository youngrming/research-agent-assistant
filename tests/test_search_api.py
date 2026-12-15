from fastapi.testclient import TestClient

from app.main import app
from app.api.routes.search import get_search_service


client = TestClient(app)


class FakeSearchService:
    """测试用的模拟检索服务。"""

    def search(self, question: str, top_k: int = 5):
        return {
            "question": question,
            "strategy": "bm25",
            "total_chunks": 102,
            "results": [
                {
                    "chunk_id": "paper.pdf:p6:c5",
                    "source": "paper.pdf",
                    "page": 6,
                    "text": "The strain sensitivity is 6.8 pm.",
                }
            ],
        }


def test_search_returns_results():
    app.dependency_overrides[get_search_service] = (
        lambda: FakeSearchService()
    )

    try:
        response = client.post(
            "/search",
            json={
                "question": "What is the strain sensitivity?",
                "top_k": 5,
            },
        )
    finally:
        app.dependency_overrides.pop(
            get_search_service, None
        )

    assert response.status_code == 200

    data = response.json()

    assert data["strategy"] == "bm25"
    assert data["total_chunks"] == 102
    assert len(data["results"]) == 1
    assert data["results"][0]["page"] == 6


def test_search_rejects_empty_question():
    response = client.post(
        "/search",
        json={
            "question": "   ",
            "top_k": 5,
        },
    )

    assert response.status_code == 422


def test_search_rejects_invalid_top_k():
    response = client.post(
        "/search",
        json={
            "question": "What is the sensitivity?",
            "top_k": 0,
        },
    )

    assert response.status_code == 422