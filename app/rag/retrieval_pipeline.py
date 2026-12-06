
import logging
import os

from app.rag.search_service import SearchService


logger = logging.getLogger(__name__)


def search_with_optional_rerank(
    question: str,
    top_k: int = 5,
    use_reranker: bool | None = None,
    candidate_k: int = 20,
    search_service=None,
    rerank_service=None,
) -> dict:
    """可选 Reranker 检索入口，支持异常回退。"""

    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    # 默认读取环境变量，未设置时关闭
    if use_reranker is None:
        enabled = os.getenv(
            "RAG_USE_RERANKER", "false"
        ).strip().lower()

        use_reranker = enabled in (
            "true", "1", "yes", "on"
        )

    if use_reranker and candidate_k < top_k:
        raise ValueError(
            "candidate_k 不能小于 top_k"
        )

    service = (
        search_service
        if search_service is not None
        else SearchService()
    )

    # 默认模式：完全复用现有检索方式
    if not use_reranker:
        result = service.search(
            question,
            top_k=top_k,
        )

        return {
            **result,
            "rerank_applied": False,
        }

    # 启用 Reranker 时，先获取更多候选
    retrieval = service.search(
        question,
        top_k=candidate_k,
    )

    candidates = retrieval["results"]

    # 保留原始结果作为回退方案
    fallback = {
        **retrieval,
        "results": candidates[:top_k],
        "rerank_applied": False,
    }

    if not candidates:
        return fallback

    try:
        # 只有真正启用时才导入并创建模型
        if rerank_service is None:
            from app.rag.reranker_service import RerankService
            rerank_service = RerankService()

        ranked = rerank_service.rerank(
            question=question,
            chunks=candidates,
            top_k=top_k,
        )

        return {
            **retrieval,
            "results": ranked,
            "rerank_applied": True,
        }

    except Exception:
        logger.exception(
            "Reranker 执行失败，回退原始检索结果"
        )

        return fallback
