
import re
from collections import defaultdict

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """简单英文分词。"""
    return re.findall(
        r"[a-z]+|\d+(?:\.\d+)?",
        text.lower(),
    )


def bm25_rank(
    question: str,
    ids: list[str],
    texts: list[str],
    top_k: int = 20,
) -> list[str]:
    """返回 BM25 排序后的 Chunk ID。"""

    if len(ids) != len(texts):
        raise ValueError("ID 和文本数量不一致")

    if not ids or top_k <= 0:
        return []

    corpus = [tokenize(t) for t in texts]

    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tokenize(question))

    order = sorted(
        range(len(ids)),
        key=lambda i: scores[i],
        reverse=True,
    )

    return [
        ids[i]
        for i in order
        if scores[i] > 0
    ][:top_k]


def rrf_fuse(
    bm25_ids: list[str],
    dense_ids: list[str],
    bm25_weight: float = 1.0,
    top_k: int = 8,
) -> list[str]:
    """使用 RRF 融合 BM25 与 Dense 排名。"""

    scores = defaultdict(float)

    for rank, chunk_id in enumerate(
        bm25_ids, start=1
    ):
        scores[chunk_id] += (
            bm25_weight / (60 + rank)
        )

    for rank, chunk_id in enumerate(
        dense_ids, start=1
    ):
        scores[chunk_id] += 1 / (60 + rank)

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        chunk_id
        for chunk_id, score in ranked[:top_k]
    ]
