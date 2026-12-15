from time import perf_counter
from statistics import median
import json
from pathlib import Path

from sentence_transformers import CrossEncoder

from app.rag.search_service import SearchService
from app.rag.retriever import bm25_rank, rrf_fuse
from evaluation.bilingual_fusion import (
    CHINESE_QUERIES,
    ENGLISH_OVERRIDE,
    multi_rrf,
)

TOP_K = 8
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


def recall(ranked_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def main():
    path = Path(__file__).with_name("queries.json")
    cases = json.loads(path.read_text(encoding="utf-8"))

    service = SearchService()
    data = service.collection.get(include=["documents"])

    ids = data["ids"]
    texts = data["documents"] or []
    text_map = dict(zip(ids, texts))

    depth = min(max(TOP_K, 20), len(ids))

    print("正在加载 Cross-Encoder...")
    reranker = CrossEncoder(MODEL_NAME, device="cpu")

    methods = [
        "en_bm25",
        "three_way",
        "four_way",
        "reranker",
    ]
    results = {name: [] for name in methods}
    rerank_times = []

    for case in cases:
        qid = case["id"]
        relevant = case["relevant_ids"]

        zh = CHINESE_QUERIES[qid]
        en = ENGLISH_OVERRIDE.get(qid, case["question"])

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

        three_way = multi_rrf([
            zh_dense,
            en_bm25,
            en_dense,
        ])

        four_way = multi_rrf([
            zh_dense,
            zh_hybrid,
            en_bm25,
            en_dense,
        ])

        # 与上一轮相同：四路各取 Top-8
        # 合并去重，得到重排序候选池
        candidates = list(dict.fromkeys(
            zh_dense[:TOP_K]
            + zh_hybrid[:TOP_K]
            + en_bm25[:TOP_K]
            + en_dense[:TOP_K]
        ))

        candidates = [
            cid for cid in candidates
            if cid in text_map
        ]

        # 注意：重排序输入是英文查询和英文 Chunk
        pairs = [
            (en, text_map[cid])
            for cid in candidates
        ]

        start = perf_counter()

        scores = reranker.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False,
        )

        elapsed = perf_counter() - start

        rerank_times.append(elapsed)

        print(f"Reranker 推理耗时: {elapsed:.3f} 秒")

        ranked = sorted(
            range(len(candidates)),
            key=lambda i: -float(scores[i]),
        )

        reranked_ids = [
            candidates[i]
            for i in ranked
        ]

        rankings = {
            "en_bm25": en_bm25,
            "three_way": three_way,
            "four_way": four_way,
            "reranker": reranked_ids,
        }

        print(f"\n===== {qid} =====")
        print("候选数量:", len(candidates))

        for name, ranking in rankings.items():
            r5 = recall(ranking, relevant, 5)
            r8 = recall(ranking, relevant, 8)

            results[name].append((r5, r8))

            print(
                f"{name:12s} "
                f"R@5={r5:6.2%} "
                f"R@8={r8:6.2%}"
            )

        if qid in ("q01", "q05", "q06", "q07"):
            print("Reranker Top-8:")

            for pos, cid in enumerate(
                reranked_ids[:TOP_K],
                start=1,
            ):
                label = (
                    " [相关]"
                    if cid in relevant
                    else ""
                )
                print(f"  {pos}. {cid}{label}")

    print("\n===== 总体对照 =====")
    print(
        f"{'方法':12s} "
        f"{'Recall@5':>10s} "
        f"{'Recall@8':>10s}"
    )

    for name, rows in results.items():
        avg5 = sum(x[0] for x in rows) / len(rows)
        avg8 = sum(x[1] for x in rows) / len(rows)

        print(
            f"{name:12s} "
            f"{avg5:10.2%} "
            f"{avg8:10.2%}"
        )
    print("\n===== Reranker 性能统计 =====")

    print(
        f"平均推理耗时: "
        f"{sum(rerank_times) / len(rerank_times):.3f} 秒"
    )

    print(
        f"中位数推理耗时: "
        f"{median(rerank_times):.3f} 秒"
    )

    print(
        f"最大推理耗时: "
        f"{max(rerank_times):.3f} 秒"
    )


if __name__ == "__main__":
    main()

