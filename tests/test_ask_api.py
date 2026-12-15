import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.api.routes.ask import get_answer_service


class FakeAnswerService:
    """模拟 DeepSeek 问答，不调用真实 API。"""

    def ask(self, question: str, top_k: int = 5):
        return {
            "question": question,
            "strategy": "bm25",
            "answer": "The strain sensitivity is 6.8 pm/με [1].",
            "sources": [
                {
                    "ref": 1,
                    "chunk_id": "paper.pdf:p6:c5",
                    "source": "paper.pdf",
                    "page": 6,
                }
            ],
        }


@pytest.fixture
def client():
    app.dependency_overrides[get_answer_service] = (
        lambda: FakeAnswerService()
    )

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(
            get_answer_service,
            None,
        )


def test_ask_returns_answer(client):
    response = client.post(
        "/ask",
        json={
            "question": "What is the strain sensitivity?",
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["strategy"] == "bm25"
    assert "6.8 pm/με" in data["answer"]
    assert data["sources"][0]["page"] == 6


def test_ask_rejects_empty_question(client):
    response = client.post(
        "/ask",
        json={"question": "", "top_k": 5},
    )

    assert response.status_code == 422


def test_ask_rejects_whitespace_question(client):
    response = client.post(
        "/ask",
        json={"question": "   ", "top_k": 5},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("top_k", [0, 21])
def test_ask_rejects_invalid_top_k(client, top_k):
    response = client.post(
        "/ask",
        json={
            "question": "What is the strain sensitivity?",
            "top_k": top_k,
        },
    )

    assert response.status_code == 422