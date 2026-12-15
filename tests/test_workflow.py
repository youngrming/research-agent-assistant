import pytest

from app.agents import workflow as workflow_module
from app.agents.workflow import (
    build_workflow,
    review_agent,
)


class FakeSearchService:
    """模拟论文检索。"""

    def search(self, question, top_k=5):
        return {
            "strategy": "bm25",
            "results": [
                {
                    "chunk_id": "paper.pdf:p6:c5",
                    "source": "paper.pdf",
                    "page": 6,
                    "text": "FPI strain sensitivity is 6.8 pm/με.",
                }
            ],
        }


class FakeEmptySearchService:
    """模拟空检索结果。"""

    def search(self, question, top_k=5):
        return {
            "strategy": "bm25",
            "results": [],
        }


class FakeAnswerService:
    """模拟 DeepSeek，避免真实 API 调用。"""

    def generate_from_chunks(
        self,
        question,
        chunks,
        review_feedback="",
    ):
        assert chunks[0]["chunk_id"] == "paper.pdf:p6:c5"

        return "The FPI strain sensitivity is 6.8 pm/με [1]."


def test_workflow_runs_all_nodes(monkeypatch):
    monkeypatch.setattr(
        workflow_module,
        "SearchService",
        FakeSearchService,
    )

    monkeypatch.setattr(
        workflow_module,
        "AnswerService",
        FakeAnswerService,
    )

    result = build_workflow().invoke({
        "question": "What is the strain sensitivity?",
        "trace": [],
    })

    assert result["strategy"] == "bm25"
    assert result["review_passed"] is True

    assert result["trace"] == [
        "research",
        "answer",
        "review",
    ]

    assert len(result["chunks"]) == 1
    assert "6.8 pm/με" in result["answer"]


def test_workflow_rejects_empty_question():
    with pytest.raises(ValueError, match="问题不能为空"):
        build_workflow().invoke({
            "question": "   ",
            "trace": [],
        })


def test_workflow_handles_no_chunks(monkeypatch):
    monkeypatch.setattr(
        workflow_module,
        "SearchService",
        FakeEmptySearchService,
    )

    result = build_workflow().invoke({
        "question": "Unknown question",
        "trace": [],
    })

    assert result["chunks"] == []
    assert result["review_passed"] is False
    assert "没有检索到" in result["answer"]


def test_review_rejects_invalid_reference():
    result = review_agent({
        "chunks": [
            {"text": "Sample evidence"}
        ],
        "answer": "The result is 6.8 pm/με [2].",
        "trace": [],
    })

    assert result["review_passed"] is False
    assert result["review_feedback"]
def test_workflow_retries_failed_review(monkeypatch):
    monkeypatch.setattr(
        workflow_module,
        "SearchService",
        FakeSearchService,
    )

    class FakeRetryAnswerService:
        calls = 0

        def generate_from_chunks(
            self,
            question,
            chunks,
            review_feedback="",
        ):
            FakeRetryAnswerService.calls += 1

            if FakeRetryAnswerService.calls == 1:
                return "The strain sensitivity is 6.8 pm/με."

            assert review_feedback

            return "The strain sensitivity is 6.8 pm/με [1]."

    monkeypatch.setattr(
        workflow_module,
        "AnswerService",
        FakeRetryAnswerService,
    )

    result = build_workflow().invoke({
        "question": "What is the strain sensitivity?",
        "trace": [],
    })

    assert result["review_passed"] is True

    assert result["attempts"] == 2

    assert result["trace"] == [
        "research",
        "answer",
        "review",
        "answer",
        "review",
    ]

    assert FakeRetryAnswerService.calls == 2

    history = result["review_history"]

    assert len(history) == 2

    assert history[0]["attempt"] == 1
    assert history[0]["passed"] is False
    assert history[0]["feedback"]

    assert history[1]["attempt"] == 2
    assert history[1]["passed"] is True
    assert history[1]["feedback"] == ""
def test_workflow_stops_after_max_retries(monkeypatch):
    monkeypatch.setattr(
        workflow_module,
        "SearchService",
        FakeSearchService,
    )

    class FakeFailedAnswerService:
        calls = 0

        def generate_from_chunks(
            self,
            question,
            chunks,
            review_feedback="",
        ):
            FakeFailedAnswerService.calls += 1
            return "The strain sensitivity is 6.8 pm/με."

    monkeypatch.setattr(
        workflow_module,
        "AnswerService",
        FakeFailedAnswerService,
    )

    result = build_workflow().invoke({
        "question": "What is the strain sensitivity?",
        "trace": [],
    })

    assert result["review_passed"] is False
    assert result["attempts"] == 2

    assert result["trace"] == [
        "research",
        "answer",
        "review",
        "answer",
        "review",
    ]

    assert FakeFailedAnswerService.calls == 2
def test_review_rejects_unsupported_measurement():
    result = review_agent({
        "chunks": [
            {
                "text": (
                    "FPI strain sensitivity "
                    "is 6.8 pm/με."
                ),
            },
        ],
        "answer": (
            "FPI strain sensitivity "
            "is 99.9 pm/με [1]."
        ),
        "trace": [],
    })

    assert result["review_passed"] is False
    assert "99.9" in result["review_feedback"]
def test_review_accepts_supported_measurement():
    result = review_agent({
        "chunks": [
            {
                "text": (
                    "FPI strain sensitivity "
                    "is 6.8 pm/με."
                ),
            },
        ],
        "answer": (
            "FPI strain sensitivity "
            "is 6.8 pm/με [1]."
        ),
        "trace": [],
    })

    assert result["review_passed"] is True
    assert result["review_feedback"] == ""