from app.rag.retriever import bm25_rank, rrf_fuse


def test_bm25_rank():
    ids = ["doc1", "doc2", "doc3"]

    texts = [
        "The hybrid sensor uses an optical fiber.",
        "The experimental setup contains a light source.",
        "The temperature sensitivity is 11.6 pm per degree.",
    ]

    question = "What is the temperature sensitivity?"

    results = bm25_rank(
        question=question,
        ids=ids,
        texts=texts,
        top_k=3,
    )

    assert results[0] == "doc3"


def test_rrf_fuse():
    bm25_ids = ["doc1", "doc2", "doc3"]
    dense_ids = ["doc2", "doc1", "doc4"]

    results = rrf_fuse(
        bm25_ids=bm25_ids,
        dense_ids=dense_ids,
        top_k=4,
    )

    assert results[0] == "doc1"
    assert len(results) == 4