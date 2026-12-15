
import re


def choose_retriever(question: str) -> str:
    """
    根据问题类型选择检索方式。

    返回：
        bm25   - 英文精确数值查询
        dense  - 中文查询（暂时）
        hybrid - 其他英文查询
    """

    if not question.strip():
        raise ValueError("问题不能为空")

    # 当前 BM25 只支持简单英文分词
    if re.search(r"[\u4e00-\u9fff]", question):
        return "dense"

    query = question.lower()

    numeric_keywords = {
        "sensitivity",
        "sensitivities",
        "coefficient",
        "coefficients",
        "value",
        "values",
        "range",
        "resolution",
        "fsr",
    }

    tokens = set(re.findall(r"[a-z]+", query))

    if tokens & numeric_keywords:
        return "bm25"

    if "how many" in query or "how much" in query:
        return "bm25"

    return "hybrid"
