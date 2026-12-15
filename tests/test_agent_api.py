import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.api.routes import agent as agent_module


@pytest.fixture
def agent_client(monkeypatch):
    calls = []

    class FakeWorkflow:
        def invoke(self, state):
            calls.append(state)

            return {
                "strategy": "bm25",
                "answer": (
                    "FPI strain sensitivity "
                    "is 6.8 pm/με [1]."
                ),
                "chunks": [
                    {
                        "chunk_id": "paper.pdf:p6:c5",
                        "source": "paper.pdf",
                        "page": 6,
                        "text": (
                            "FPI strain sensitivity "
                            "is 6.8 pm/με."
                        ),
                    }
                ],
                "review_passed": True,
                "attempts": 2,
                "review_feedback": "",
                "review_history": [
                    {
                        "attempt": 1,
                        "passed": False,
                        "feedback": "回答缺少引用。",
                    },
                    {
                        "attempt": 2,
                        "passed": True,
                        "feedback": "",
                    },
                ],
                "trace": [
                    "research",
                    "answer",
                    "review",
                    "answer",
                    "review",
                ],
            }

    monkeypatch.setattr(
        agent_module,
        "build_workflow",
        lambda: FakeWorkflow(),
    )

    return TestClient(app), calls


def test_agent_ask_returns_workflow_result(agent_client):
    client, calls = agent_client

    response = client.post(
        "/agent/ask",
        json={
            "question": "What is the strain sensitivity?",
            "top_k": 8,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["strategy"] == "bm25"
    assert data["review_passed"] is True
    assert data["attempts"] == 2

    assert len(data["review_history"]) == 2
    assert len(data["sources"]) == 1

    assert data["sources"][0]["chunk_id"] == (
        "paper.pdf:p6:c5"
    )

    assert data["trace"] == [
        "research",
        "answer",
        "review",
        "answer",
        "review",
    ]

    assert calls[0]["top_k"] == 8


def test_agent_ask_uses_default_top_k(agent_client):
    client, calls = agent_client

    response = client.post(
        "/agent/ask",
        json={
            "question": "What is the strain sensitivity?"
        },
    )

    assert response.status_code == 200
    assert calls[0]["top_k"] == 5


def test_agent_ask_rejects_empty_question(agent_client):
    client, calls = agent_client

    response = client.post(
        "/agent/ask",
        json={
            "question": "",
            "top_k": 5,
        },
    )

    assert response.status_code == 422
    assert calls == []


def test_agent_ask_rejects_whitespace_question(agent_client):
    client, calls = agent_client

    response = client.post(
        "/agent/ask",
        json={
            "question": "   ",
            "top_k": 5,
        },
    )

    assert response.status_code == 422
    assert calls == []


@pytest.mark.parametrize("top_k", [0, 21])
def test_agent_ask_rejects_invalid_top_k(
    agent_client,
    top_k,
):
    client, calls = agent_client

    response = client.post(
        "/agent/ask",
        json={
            "question": "What is the strain sensitivity?",
            "top_k": top_k,
        },
    )

    assert response.status_code == 422
    assert calls == []