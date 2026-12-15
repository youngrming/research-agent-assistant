
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


class RerankService:
    """使用 Cross-Encoder 对检索结果重新排序。"""

    def __init__(self, model=None):
        # 支持注入模拟模型，便于单元测试
        self.model = model

    def _get_model(self):
        """延迟加载模型，避免启动 API 时立即加载。"""

        if self.model is None:
            print("正在加载 Reranker 模型...")

            self.model = CrossEncoder(
                MODEL_NAME,
                device="cpu",
            )

        return self.model

    def rerank(
        self,
        question: str,
        chunks: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        """对候选 Chunk 打分并返回前 top_k 个。"""

        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        if not chunks:
            return []

        # 构建 Query-Chunk 配对
        pairs = [
            (question, chunk["text"])
            for chunk in chunks
        ]

        model = self._get_model()

        scores = model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False,
        )

        if len(scores) != len(chunks):
            raise ValueError("Reranker 返回的分数数量不正确")

        # 分数越高，排序越靠前
        # 同分时保留原始候选顺序
        ranked_indices = sorted(
            range(len(chunks)),
            key=lambda i: (-float(scores[i]), i),
        )

        selected = []

        for i in ranked_indices[:top_k]:
            item = chunks[i].copy()
            item["rerank_score"] = float(scores[i])
            selected.append(item)

        return selected
