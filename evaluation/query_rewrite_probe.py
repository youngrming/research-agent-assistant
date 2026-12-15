
import json
from pathlib import Path

from app.rag.search_service import SearchService
from app.rag.retriever import bm25_rank, rrf_fuse


TOP_K = 8


def evaluate(ranked_ids, relevant_ids):
    relevant = set(relevant_ids)

    matched = set(ranked_ids) & relevant

    recall = len(matched) / len(relevant)
    hit = int(bool(matched))

    first_rank = next(
        (
            i
            for i, chunk_id in enumerate(
                ranked_ids[:TOP_K],
                start=1,
            )
            if chunk_id in relevant
        ),
        None,
    )

    rr = 1 / first_rank if first_rank else 0.0

    return recall, hit, rr


def main():
    path = Path("evaluation/queries.json")

    cases = json.loads(
        path.read_text(encoding="utf-8")
    )

    case = next(
        c for c in cases
        if c["id"] == "q07"
    )

    relevant_ids = case["relevant_ids"]

    queries = {
        "original_chinese": case["question"],
        "english_translation": (
            "Which two types of interferometers "
            "are combined to form the proposed "
            "hybrid interferometer?"
        ),
    }

    service = SearchService()

    data = service.collection.get(
        include=["documents"]
    )

    ids = data["ids"]
    texts = data["documents"] or []

    if not ids:
        raise ValueError("数据库中没有 Chunk")

    depth = min(max(TOP_K, 20), len(ids))

    print("===== 中文查询改写实验 =====")
    print("相关 Chunk:", relevant_ids)

    for query_type, question in queries.items():
        print("\n" + "=" * 60)
        print("查询类型:", query_type)
        print("查询内容:", question)

        bm25_ids = bm25_rank(
            question=question,
            ids=ids,
            texts=texts,
            top_k=depth,
        )

        dense_ids = service.dense_rank(
            question=question,
            top_k=depth,
        )

        hybrid_ids = rrf_fuse(
            bm25_ids=bm25_ids,
            dense_ids=dense_ids,
            bm25_weight=2.0,
            top_k=TOP_K,
        )

        results = {
            "bm25": bm25_ids[:TOP_K],
            "dense": dense_ids[:TOP_K],
            "hybrid": hybrid_ids,
        }

        for strategy, ranked_ids in results.items():
            recall, hit, rr = evaluate(
                ranked_ids,
                relevant_ids,
            )

            print(f"\n策略: {strategy}")
            print(f"Recall@8: {recall:.2%}")
            print(f"Hit@8: {hit}")
            print(f"RR@8: {rr:.3f}")

            for rank, chunk_id in enumerate(
                ranked_ids,
                start=1,
            ):
                marker = (
                    " [相关]"
                    if chunk_id in relevant_ids
                    else ""
                )

                print(
                    f"  Top {rank}: {chunk_id}{marker}"
                )


if __name__ == "__main__":
    main()
