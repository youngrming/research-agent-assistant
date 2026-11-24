
import pytest

from app.rag.chunker import split_documents

def test_chunk_overlap():
    documents = [{
        "source": "paper.pdf",
        "page": 1,
        "text": "abcdefghij",
    }]

    chunks = split_documents(
        documents,
        chunk_size=6,
        overlap=2,
    )

    assert len(chunks) == 2
    assert chunks[0]["text"] == "abcdef"
    assert chunks[1]["text"] == "efghij"
    assert chunks[0]["end_char"] == 6
    assert chunks[1]["start_char"] == 4

def test_short_document():
    documents = [{
        "source": "paper.pdf",
        "page": 3,
        "text": "hello",
    }]

    chunks = split_documents(documents)

    assert len(chunks) == 1
    assert chunks[0]["page"] == 3
    assert chunks[0]["text"] == "hello"

def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_documents(
            [],
            chunk_size=100,
            overlap=100,
        )