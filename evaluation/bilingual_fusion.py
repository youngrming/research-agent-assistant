
import json
from pathlib import Path
from collections import defaultdict

from app.rag.search_service import SearchService
from app.rag.retriever import bm25_rank, rrf_fuse


TOP_K = 8
RRF_K = 60

CHINESE_QUERIES = {
    "q01": "FPI样品的轴向应变灵敏度是多少？",
    "q02": "FPI样品的温度灵敏度是多少？",
    "q03": "实验采用的温度变化范围和步长是多少？",
    "q04": "实验施加的轴向应变范围和步长是多少？",
    "q05": "混合传感器中的 FPI 和 MI 两个干涉腔如何排列？",
    "q06": "该传感器报告的温度和应变灵敏度是多少？",
    "q07": "混合干涉仪由哪两种干涉仪组成？",
}

ENGLISH_OVERRIDE = {
    "q07": (
        "Which two types of interferometers "
        "are combined to form the proposed "
        "hybrid interferometer?"
    ),
}


def multi_rrf(rankings, k=60):
    """对多个候选列表进行等权 RRF 融合。"""

    scores = defaultdict(float)
    first_seen = {}
    unique_rankings = []
    signatures = set()

    # 避免完全相同的检索列表被重复计分
    for ranking in rankings:
        signature = tuple(ranking)

        if not signature or signature in signatures:
            continue

        signatures.add(signature)
        unique_rankings.append(ranking)

    for ranking in unique_rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id not in first_seen:
                first_seen[chunk_id] = len(first_seen)

            scores[chunk_id] += 1.0 / (k + rank)

    return sorted(
        scores,
        key=lambda cid: (-scores[cid], first_seen[cid]),
    )


def recall_at_k(ranked_ids, relevant_ids, k):
    relevant = set(relevant_ids)

    if not relevant:
        raise ValueError("相关 Chunk 标注不能为空")

    return (
        len(set(ranked_ids[:k]) & relevant)
        / len(relevant)
    )


def main():
    path = Path(__file__).with_name("queries.json")
    cases = json.loads(path.read_text(encoding="utf-8"))

    if not cases:
        raise ValueError("评测集为空")

    service = SearchService()

    data = service.collection.get(include=["documents"])
    ids = data["ids"]
    texts = data["documents"] or []

    if not ids:
        raise ValueError("数据库中没有 Chunk")

    depth = min(max(TOP_K, 20), len(ids))

    methods = (
        "zh_dense",
        "zh_hybrid",
        "en_bm25",
        "en_dense",
        "en_hybrid",
        "bilingual_rrf",
    )

    summary = {method: [] for method in methods}

    print("\n===== 双语检索融合实验 =====")

    for case in cases:
        qid = case["id"]
        relevant = case["relevant_ids"]

        zh_query = CHINESE_QUERIES[qid]
        en_query = ENGLISH_OVERRIDE.get(
            qid,
            case["question"],
        )

        # 中文 BM25 主要用于中文 Hybrid 的融合
        zh_bm25 = bm25_rank(
            question=zh_query,
            ids=ids,
            texts=texts,
            top_k=depth,
        )

        zh_dense = service.dense_rank(
            question=zh_query,
            top_k=depth,
        )

        en_bm25 = bm25_rank(
            question=en_query,
            ids=ids,
            texts=texts,
            top_k=depth,
        )

        en_dense = service.dense_rank(
            question=en_query,
            top_k=depth,
        )

        zh_hybrid = rrf_fuse(
            bm25_ids=zh_bm25,
            dense_ids=zh_dense,
            bm25_weight=2.0,
            top_k=depth,
        )

        en_hybrid = rrf_fuse(
            bm25_ids=en_bm25,
            dense_ids=en_dense,
            bm25_weight=2.0,
            top_k=depth,
        )

        # 四条检索路径：等权融合
        bilingual = multi_rrf(
            [
                zh_dense,
                zh_hybrid,
                en_bm25,
                en_dense,
            ],
            k=RRF_K,
        )

        results = {
            "zh_dense": zh_dense,
            "zh_hybrid": zh_hybrid,
            "en_bm25": en_bm25,
            "en_dense": en_dense,
            "en_hybrid": en_hybrid,
            "bilingual_rrf": bilingual,
        }

        print(f"\n===== {qid} =====")

        for method, ranked in results.items():
            r5 = recall_at_k(ranked, relevant, 5)
            r8 = recall_at_k(ranked, relevant, 8)

            summary[method].append((r5, r8))

            print(
                f"{method:14s} "
                f"Recall@5={r5:6.2%} "
                f"Recall@8={r8:6.2%}"
            )

        if qid in ("q05", "q06", "q07"):
            print("双语融合 Top-8:")

            for rank, cid in enumerate(
                bilingual[:TOP_K],
                start=1,
            ):
                marker = (
                    " [相关]" if cid in relevant else ""
                )
                print(f"  {rank}. {cid}{marker}")

    print("\n===== 总体指标 =====")
    print(
        f"{'方法':14s} "
        f"{'Recall@5':>10s} "
        f"{'Recall@8':>10s}"
    )

    for method in methods:
        rows = summary[method]

        avg5 = sum(r[0] for r in rows) / len(rows)
        avg8 = sum(r[1] for r in rows) / len(rows)

        print(
            f"{method:14s} "
            f"{avg5:10.2%} "
            f"{avg8:10.2%}"
        )


if __name__ == "__main__":
    main()
