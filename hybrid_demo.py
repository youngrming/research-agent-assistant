
import re
from collections import defaultdict

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from app.rag.query_router import choose_retriever

MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

QUESTION = (
    "What are the temperature and strain "
    "sensitivities of the proposed sensor?"
)


def tokenize(text: str) -> list[str]:
    """简单英文分词；中文分词以后单独处理。"""
    return re.findall(
        r"[a-z]+|\d+(?:\.\d+)?",
        text.lower(),
    )


# 1. 连接已有 Chroma 数据库
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="research_papers_demo",
    embedding_function=None,
)

# 2. 获取已入库的全部 Chunk
data = collection.get(
    include=["documents", "metadatas"]
)

ids = data["ids"]
documents = data["documents"] or []
metadatas = data["metadatas"] or []

if not ids or len(ids) != len(documents):
    raise RuntimeError("向量数据库没有可用的文档")

print(f"数据库 Chunk 数量: {len(ids)}")

# 3. BM25 关键词检索
bm25 = BM25Okapi([
    tokenize(text) for text in documents
])

bm25_scores = bm25.get_scores(
    tokenize(QUESTION)
)

bm25_order = sorted(
    range(len(ids)),
    key=lambda i: bm25_scores[i],
    reverse=True,
)

bm25_ids = [
    ids[i]
    for i in bm25_order
    if bm25_scores[i] > 0
][:20]

# 4. Chroma 向量检索
print("正在加载 Embedding 模型...")

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu",
)

query_vector = model.encode(
    QUESTION,
    normalize_embeddings=True,
).tolist()

dense_results = collection.query(
    query_embeddings=[query_vector],
    n_results=min(20, len(ids)),
    include=["distances"],
)

dense_ids = dense_results["ids"][0]

# 5. RRF 融合排序
rrf_scores = defaultdict(float)

for ranking in [bm25_ids, dense_ids]:
    for rank, chunk_id in enumerate(
        ranking, start=1
    ):
        rrf_scores[chunk_id] += 1 / (60 + rank)

hybrid_results = sorted(
    rrf_scores.items(),
    key=lambda item: item[1],
    reverse=True,
)[:8]

# 6. 建立 Chunk ID 到内容的映射
chunk_map = {
    chunk_id: {
        "text": text,
        "metadata": metadata or {},
    }
    for chunk_id, text, metadata in zip(
        ids, documents, metadatas
    )
}

# 7. 展示三种检索结果
print("\n===== Dense Top-8 =====")
for chunk_id in dense_ids[:8]:
    print(chunk_id)

print("\n===== BM25 Top-8 =====")
for chunk_id in bm25_ids[:8]:
    print(chunk_id)

print("\n===== Hybrid Top-8 =====")
for rank, (chunk_id, score) in enumerate(
    hybrid_results, start=1
):
    chunk = chunk_map[chunk_id]

    print(f"\nTop {rank}")
    print("Chunk ID:", chunk_id)
    print("页码:", chunk["metadata"].get("page"))
    print("RRF 分数:", round(score, 5))
    print("内容:", chunk["text"][:500])
# 8. 检索召回率评测

# 当前问题对应的关键答案 Chunk
relevant_ids = {
    "paper.pdf:p2:c2",
    "paper.pdf:p5:c8",
    "paper.pdf:p6:c0",
    "paper.pdf:p6:c5",
    "paper.pdf:p7:c7",
}


def recall_at_k(ranked_ids, relevant_ids, k=8):
    retrieved = set(ranked_ids[:k])
    hits = retrieved & relevant_ids
    return len(hits) / len(relevant_ids)


# 获取 Hybrid 排名中的 Chunk ID
hybrid_ids = [
    chunk_id
    for chunk_id, score in hybrid_results
]

print("\n===== Recall@8 评测 =====")

for name, ranked_ids in [
    ("Dense", dense_ids),
    ("BM25", bm25_ids),
    ("Hybrid", hybrid_ids),
]:
    score = recall_at_k(
        ranked_ids,
        relevant_ids,
        k=8,
    )

    print(f"{name}: Recall@8 = {score:.2%}")
    # 9. 加权 RRF 实验

print("\n===== Weighted RRF 实验 =====")

for bm25_weight in [1.0, 2.0, 3.0, 5.0]:

    weighted_scores = defaultdict(float)

    # BM25 排名
    for rank, chunk_id in enumerate(
        bm25_ids, start=1
    ):
        weighted_scores[chunk_id] += (
            bm25_weight / (60 + rank)
        )

    # Dense 排名
    for rank, chunk_id in enumerate(
        dense_ids, start=1
    ):
        weighted_scores[chunk_id] += (
            1.0 / (60 + rank)
        )

    # 融合排序
    ranked = sorted(
        weighted_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    ranked_ids = [
        chunk_id
        for chunk_id, score in ranked
    ]

    recall = recall_at_k(
        ranked_ids,
        relevant_ids,
        k=8,
    )

    print(
        f"BM25权重={bm25_weight}: "
        f"Recall@8={recall:.2%}"
    )
# 10. 根据问题类型动态选择检索策略

print("\n===== Query Router 实验 =====")

# 判断当前问题适合哪种检索
strategy = choose_retriever(QUESTION)

print("当前问题:", QUESTION)
print("选择的检索策略:", strategy)

# 不同策略对应不同的检索结果
retrieval_results = {
    "bm25": bm25_ids,
    "dense": dense_ids,
    "hybrid": hybrid_ids,
}

# 获取路由器选择的结果
selected_ids = retrieval_results[strategy]

print("\n最终 Top-8 Chunk：")

for rank, chunk_id in enumerate(
    selected_ids[:8],
    start=1,
):
    print(f"Top {rank}: {chunk_id}")

# 当前问题的召回率
score = recall_at_k(
    selected_ids,
    relevant_ids,
    k=8,
)

print(f"\n最终 Recall@8: {score:.2%}")
