
import pytest

from app.rag.query_router import choose_retriever


def test_numeric_question():
    question = (
        "What are the temperature "
        "and strain sensitivities?"
    )

    assert choose_retriever(question) == "bm25"


def test_concept_question():
    question = (
        "Explain the working principle "
        "of the hybrid interferometer."
    )

    assert choose_retriever(question) == "hybrid"


def test_chinese_question():
    question = "什么是FPI-MI混合干涉仪？"

    assert choose_retriever(question) == "dense"


def test_empty_question():
    with pytest.raises(ValueError):
        choose_retriever("   ")
