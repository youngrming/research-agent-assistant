
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api.routes import agent as agent_module


@pytest.mark.parametrize(
    "rerank_status",
    [True, False],
)
def test_agent_api_returns_rerank_status(
    monkeypatch,
    rerank_status,
):
    class FakeWorkflow:
        def invoke(self, state):
            assert state["question"] == "test question"
            assert state["top_k"] == 5

            return {
                "strategy": "bm25",
                "answer": "Test answer [1]",
                "review_passed": True,
                "attempts": 1,
                "review_feedback": "",
                "review_history": [
                    {
                        "attempt": 1,
                        "passed": True,
                        "feedback": "",
                    }
                ],
                "trace": [
                    "research",
                    "answer",
                    "review",
                ],
                "chunks": [
                    {
                        "chunk_id": "c1",
                        "text": "Test evidence",
                        "source": "paper.pdf",
                        "page": 6,
                    }
                ],
                "rerank_applied": rerank_status,
            }

    monkeypatch.setattr(
        agent_module,
        "build_workflow",
        lambda: FakeWorkflow(),
    )

    client = TestClient(app)

    response = client.post(
        "/agent/ask",
        json={
            "question": "test question",
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["rerank_applied"] is rerank_status

    assert data["trace"] == [
        "research",
        "answer",
        "review",
    ]

    assert data["sources"][0]["chunk_id"] == "c1"
