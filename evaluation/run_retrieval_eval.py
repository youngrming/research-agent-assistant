import json
from pathlib import Path

from app.rag.search_service import SearchService


TOP_K = 8


def main():
    dataset_path = (
        Path(__file__).parent / "queries.json"
    )

    cases = json.loads(
        dataset_path.read_text(encoding="utf-8")
    )

    service = SearchService()

    recalls = []
    hits = []
    reciprocal_ranks = []

    print("\n===== RAG 检索评测 =====")

    for case in cases:
        question = case["question"]
        relevant_ids = set(case["relevant_ids"])

        result = service.search(
            question,
            top_k=TOP_K,
        )

        ranked_ids = [
            item["chunk_id"]
            for item in result["results"]
        ]

        found = relevant_ids.intersection(
            ranked_ids
        )

        recall = (
            len(found) / len(relevant_ids)
            if relevant_ids
            else 0.0
        )

        hit = 1 if found else 0

        first_rank = next(
            (
                rank
                for rank, chunk_id in enumerate(
                    ranked_ids,
                    start=1,
                )
                if chunk_id in relevant_ids
            ),
            None,
        )

        reciprocal_rank = (
            1 / first_rank
            if first_rank is not None
            else 0.0
        )

        recalls.append(recall)
        hits.append(hit)
        reciprocal_ranks.append(reciprocal_rank)

        print(f"\n问题: {case['id']}")
        print(f"检索策略: {result['strategy']}")
        print(f"Recall@8: {recall:.2%}")
        print(f"Hit@8: {hit}")
        print(f"MRR@8: {reciprocal_rank:.3f}")
        print(f"命中 Chunk: {sorted(found)}")

    count = len(cases)

    if not count:
        raise ValueError("评测集不能为空")

    print("\n===== 总体评测结果 =====")

    print(
        f"平均 Recall@8: "
        f"{sum(recalls) / count:.2%}"
    )

    print(
        f"Hit@8: "
        f"{sum(hits) / count:.2%}"
    )

    print(
        f"MRR@8: "
        f"{sum(reciprocal_ranks) / count:.3f}"
    )


if __name__ == "__main__":
    main()