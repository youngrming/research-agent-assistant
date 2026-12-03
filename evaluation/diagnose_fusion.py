
import json
from pathlib import Path

from app.rag.search_service import SearchService
from app.rag.retriever import bm25_rank, rrf_fuse

from evaluation.bilingual_fusion import (
    CHINESE_QUERIES,
    ENGLISH_OVERRIDE,
    multi_rrf,
    recall_at_k,
)


TOP_K = 8


def main():
    path = Path(__file__).with_name("queries.json")
    cases = json.loads(path.read_text(encoding="utf-8"))

    service = SearchService()
    data = service.collection.get(include=["documents"])

    ids = data["ids"]
    texts = data["documents"] or []
    depth = min(max(TOP_K, 20), len(ids))

    if not ids or not cases:
        raise ValueError("语料或评测集为空")

    methods = [
        "en_bm25",
        "three_way_rrf",
        "four_way_rrf",
        "candidate_pool",
    ]

    scores = {name: [] for name in methods}

    for case in cases:
        qid = case["id"]
        relevant = set(case["relevant_ids"])

        zh = CHINESE_QUERIES[qid]
        en = ENGLISH_OVERRIDE.get(
            qid, case["question"]
        )

        zh_bm25 = bm25_rank(zh, ids, texts, depth)
        zh_dense = service.dense_rank(zh, depth)

        en_bm25 = bm25_rank(en, ids, texts, depth)
        en_dense = service.dense_rank(en, depth)

        zh_hybrid = rrf_fuse(
            bm25_ids=zh_bm25,
            dense_ids=zh_dense,
            bm25_weight=2.0,
            top_k=depth,
        )

        # 三路基础检索融合
        three_way = multi_rrf([
            zh_dense,
            en_bm25,
            en_dense,
        ])

        # 原来的四路融合
        four_way = multi_rrf([
            zh_dense,
            zh_hybrid,
            en_bm25,
            en_dense,
        ])

        # 四路候选池：仅用于计算覆盖率上界
        pool = set().union(
            set(zh_dense[:TOP_K]),
            set(zh_hybrid[:TOP_K]),
            set(en_bm25[:TOP_K]),
            set(en_dense[:TOP_K]),
        )

        rankings = {
            "en_bm25": en_bm25,
            "three_way_rrf": three_way,
            "four_way_rrf": four_way,
        }

        print(f"\n===== {qid} =====")

        for name, ranked in rankings.items():
            r5 = recall_at_k(ranked, relevant, 5)
            r8 = recall_at_k(ranked, relevant, 8)

            scores[name].append((r5, r8))

            print(
                f"{name:16s} "
                f"R@5={r5:6.2%} "
                f"R@8={r8:6.2%}"
            )

        pool_recall = len(pool & relevant) / len(relevant)

        scores["candidate_pool"].append(
            (pool_recall, pool_recall)
        )

        print(
            f"候选池覆盖率: {pool_recall:.2%}"
        )

        if qid in ("q01", "q05", "q06", "q07"):
            print("相关 Chunk 的融合后排名:")

            for chunk_id in sorted(relevant):
                positions = []

                for name, ranked in rankings.items():
                    rank = (
                        ranked.index(chunk_id) + 1
                        if chunk_id in ranked
                        else "未进入候选"
                    )
                    positions.append(f"{name}={rank}")

                print(chunk_id)
                print("  " + " | ".join(positions))

    print("\n===== 总体对照 =====")

    for name in methods:
        rows = scores[name]

        avg5 = sum(r[0] for r in rows) / len(rows)
        avg8 = sum(r[1] for r in rows) / len(rows)

        print(
            f"{name:16s} "
            f"R@5={avg5:6.2%} "
            f"R@8={avg8:6.2%}"
        )

    print(
        "\n注意：candidate_pool 是候选覆盖率，"
        "不是最终 Top-K 检索指标。"
    )


if __name__ == "__main__":
    main()
