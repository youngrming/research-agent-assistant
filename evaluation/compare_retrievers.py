
import json
from pathlib import Path

from app.rag.search_service import SearchService
from app.rag.retriever import bm25_rank, rrf_fuse
from app.rag.query_router import choose_retriever


TOP_K = 8
STRATEGIES = ("bm25", "dense", "hybrid", "router")


def calculate_metrics(ranked_ids, relevant_ids):
    relevant = set(relevant_ids)

    if not relevant:
        raise ValueError("每个问题至少需要一个相关 Chunk 标注")

    hits = [
        rank
        for rank, chunk_id in enumerate(ranked_ids, start=1)
        if chunk_id in relevant
    ]

    recall = len(set(ranked_ids) & relevant) / len(relevant)
    hit = 1 if hits else 0
    rr = 1 / hits[0] if hits else 0.0

    return recall, hit, rr


def main():
    dataset_path = Path(__file__).parent / "queries.json"
    cases = json.loads(
        dataset_path.read_text(encoding="utf-8")
    )

    if not cases:
        raise ValueError("评测集不能为空")

    service = SearchService()

    # 与 SearchService.search() 保持相同的数据来源
    data = service.collection.get(
        include=["documents", "metadatas"]
    )

    ids = data["ids"]
    texts = data["documents"] or []

    if not ids:
        raise ValueError("ChromaDB 中没有论文 Chunk")

    depth = min(max(TOP_K, 20), len(ids))

    scores = {
        name: []
        for name in STRATEGIES
    }

    print("\n===== 检索策略公平对照实验 =====")
    print(f"语料 Chunk 数: {len(ids)}")
    print(f"Top-K: {TOP_K}")
    print(f"候选深度: {depth}")
    print("Hybrid BM25 权重: 2.0")

    for case in cases:
        question = case["question"]
        relevant_ids = case["relevant_ids"]

        # BM25：英文关键词匹配
        bm25_ids = bm25_rank(
            question=question,
            ids=ids,
            texts=texts,
            top_k=depth,
        )

        # Dense：Embedding 语义检索
        dense_ids = service.dense_rank(
            question=question,
            top_k=depth,
        )

        # Hybrid：复用项目现有 RRF 实现
        hybrid_ids = rrf_fuse(
            bm25_ids=bm25_ids,
            dense_ids=dense_ids,
            bm25_weight=2.0,
            top_k=TOP_K,
        )

        selected = {
            "bm25": bm25_ids[:TOP_K],
            "dense": dense_ids[:TOP_K],
            "hybrid": hybrid_ids,
        }

        # Router 不重新检索，直接采用其选中的结果
        routed_strategy = choose_retriever(question)
        selected["router"] = selected[routed_strategy]

        print(f"\n===== {case['id']} =====")
        print("问题:", question)
        print("Router 选择:", routed_strategy)
        print("人工标注:", relevant_ids)

        for strategy in STRATEGIES:
            ranked_ids = selected[strategy]

            recall, hit, rr = calculate_metrics(
                ranked_ids,
                relevant_ids,
            )

            scores[strategy].append((recall, hit, rr))

            print(
                f"{strategy:7s} | "
                f"Recall@8={recall:6.2%} | "
                f"Hit@8={hit} | "
                f"RR@8={rr:.3f}"
            )

        # 额外查看此前存在问题的 q05 和 q07
        if case["id"] in ("q05", "q07"):
            print("\n各策略 Top-8 Chunk ID:")

            for strategy in STRATEGIES:
                print(f"\n{strategy}:")
                for rank, chunk_id in enumerate(
                    selected[strategy],
                    start=1,
                ):
                    marker = (
                        " [相关]"
                        if chunk_id in relevant_ids
                        else ""
                    )
                    print(
                        f"  {rank}. {chunk_id}{marker}"
                    )

    print("\n===== 总体指标对比 =====")

    print(
        f"{'策略':8s} "
        f"{'Recall@8':>12s} "
        f"{'Hit@8':>10s} "
        f"{'MRR@8':>10s}"
    )

    for strategy in STRATEGIES:
        rows = scores[strategy]
        count = len(rows)

        avg_recall = sum(row[0] for row in rows) / count
        avg_hit = sum(row[1] for row in rows) / count
        mrr = sum(row[2] for row in rows) / count

        print(
            f"{strategy:8s} "
            f"{avg_recall:12.2%} "
            f"{avg_hit:10.2%} "
            f"{mrr:10.3f}"
        )


if __name__ == "__main__":
    main()
