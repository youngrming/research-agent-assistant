from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from app.rag.query_router import choose_retriever
from app.rag.retriever import bm25_rank, rrf_fuse


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "chroma_db"

COLLECTION_NAME = "research_papers_demo"
MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


class SearchService:
    """科研论文检索服务。"""

    def __init__(self):
        # 连接已经建立的 ChromaDB
        if not DB_PATH.exists():
            raise FileNotFoundError(
                f"找不到向量数据库：{DB_PATH}"
            )

        self.client = chromadb.PersistentClient(
            path=str(DB_PATH)
        )

        self.collection = self.client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
        )

        # 延迟加载模型：BM25 检索不需要模型
        self.model = None

    def dense_rank(
        self,
        question: str,
        top_k: int = 20,
    ) -> list[str]:
        """执行 Dense 向量检索。"""

        if self.model is None:
            print("正在加载 Embedding 模型...")
            self.model = SentenceTransformer(
                MODEL_NAME
            )

        embedding = self.model.encode(question)

        results = self.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=top_k,
        )

        return results["ids"][0]

    def search(
        self,
        question: str,
        top_k: int = 5,
    ) -> dict:
        """根据 Query Router 选择并执行检索。"""

        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        strategy = choose_retriever(question)

        # 获取数据库中的 Chunk
        data = self.collection.get(
            include=["documents", "metadatas"]
        )

        ids = data["ids"]
        texts = data["documents"] or []
        metadatas = data["metadatas"] or []

        if not ids:
            return {
                "question": question,
                "strategy": strategy,
                "total_chunks": 0,
                "results": [],
            }

        # 建立 Chunk ID 与原文的对应关系
        chunk_map = {
            chunk_id: {
                "chunk_id": chunk_id,
                "text": text,
                "source": (meta or {}).get("source", ""),
                "page": (meta or {}).get("page"),
            }
            for chunk_id, text, meta in zip(
                ids, texts, metadatas
            )
        }

        depth = min(max(top_k, 20), len(ids))

        bm25_ids = []
        dense_ids = []

        if strategy in ("bm25", "hybrid"):
            bm25_ids = bm25_rank(
                question=question,
                ids=ids,
                texts=texts,
                top_k=depth,
            )

        if strategy in ("dense", "hybrid"):
            dense_ids = self.dense_rank(
                question=question,
                top_k=depth,
            )

        if strategy == "bm25":
            selected_ids = bm25_ids[:top_k]

        elif strategy == "dense":
            selected_ids = dense_ids[:top_k]

        else:
            selected_ids = rrf_fuse(
                bm25_ids=bm25_ids,
                dense_ids=dense_ids,
                bm25_weight=2.0,
                top_k=top_k,
            )

        return {
            "question": question,
            "strategy": strategy,
            "total_chunks": len(ids),
            "results": [
                chunk_map[chunk_id]
                for chunk_id in selected_ids
                if chunk_id in chunk_map
            ],
        }