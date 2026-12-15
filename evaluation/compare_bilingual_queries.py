
import json
from pathlib import Path

from app.rag.search_service import SearchService
from app.rag.retriever import bm25_rank, rrf_fuse


# 与已有评测集中的 q01～q07 一一对应
CHINESE_QUERIES = {
    "q01": "FPI样品的轴向应变灵敏度是多少？",
    "q02": "FPI样品的温度灵敏度是多少？",
    "q03": "实验采用的温度变化范围和步长是多少？",
    "q04": "实验施加的轴向应变范围和步长是多少？",
    "q05": "混合传感器中的 FPI 和 MI 两个干涉腔如何排列？",
    "q06": "该传感器报告的温度和应变灵敏度是多少？",
    "q07": "混合干涉仪由哪两种干涉仪组成？",
}

# q01～q06 直接复用原有英文问题
ENGLISH_OVERRIDE = {
    "q07": (
        "Which two types of interferometers "
        "are combined to form the proposed "
        "hybrid interferometer?"
    ),
}

TOP_K = 8
STRATEGIES = ("bm25", "dense", "hybrid")


def recall_at_k(ranked_ids, relevant_ids, k):
    relevant = set(relevant_ids)

    if not relevant:
        raise ValueError("相关 Chunk 标注不能为空")

    matched = set(ranked_ids[:k]) & relevant

    return len(matched) / len(relevant)


def retrieve_all(service, question, ids, texts, depth):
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

    return {
        "bm25": bm25_ids,
        "dense": dense_ids,
        "hybrid": hybrid_ids,
    }


def main():
    path = Path(__file__).parent / "queries.json"

    cases = json.loads(
        path.read_text(encoding="utf-8")
    )

    service = SearchService()

    data = service.collection.get(
        include=["documents"]
    )

    ids = data["ids"]
    texts = data["documents"] or []

    if not ids:
        raise ValueError("ChromaDB 中没有 Chunk")

    depth = min(max(TOP_K, 20), len(ids))

    summary = {
        (language, strategy): []
        for language in ("chinese", "english")
        for strategy in STRATEGIES
    }

    print("\n===== 中英文查询对照实验 =====")
    print("Chunk 数量:", len(ids))
    print("问题组数:", len(cases))

    for case in cases:
        question_id = case["id"]
        relevant_ids = case["relevant_ids"]

        chinese = CHINESE_QUERIES[question_id]
        english = ENGLISH_OVERRIDE.get(
            question_id,
            case["question"],
        )

        print(f"\n===== {question_id} =====")

        for language, question in (
            ("chinese", chinese),
            ("english", english),
        ):
            results = retrieve_all(
                service,
                question,
                ids,
                texts,
                depth,
            )

            print(f"\n{language}: {question}")

            for strategy in STRATEGIES:
                ranked = results[strategy]

                recall5 = recall_at_k(
                    ranked,
                    relevant_ids,
                    5,
                )

                recall8 = recall_at_k(
                    ranked,
                    relevant_ids,
                    8,
                )

                summary[
                    (language, strategy)
                ].append((recall5, recall8))

                print(
                    f"{strategy:7s} | "
                    f"Recall@5={recall5:6.2%} | "
                    f"Recall@8={recall8:6.2%}"
                )

    print("\n===== 总体指标 =====")
    print(
        f"{'语言':10s} "
        f"{'策略':8s} "
        f"{'Recall@5':>10s} "
        f"{'Recall@8':>10s}"
    )

    for language in ("chinese", "english"):
        for strategy in STRATEGIES:
            rows = summary[(language, strategy)]
            count = len(rows)

            avg5 = sum(r[0] for r in rows) / count
            avg8 = sum(r[1] for r in rows) / count

            print(
                f"{language:10s} "
                f"{strategy:8s} "
                f"{avg5:10.2%} "
                f"{avg8:10.2%}"
            )


if __name__ == "__main__":
    main()
