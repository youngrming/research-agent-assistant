import re
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from app.rag.search_service import SearchService
from app.rag.answer_service import AnswerService
from app.rag.retrieval_pipeline import search_with_optional_rerank

class AgentState(TypedDict, total=False):
    """LangGraph 工作流共享状态。"""

    question: str
    strategy: str
    chunks: list[dict]
    answer: str
    review_passed: bool
    review_feedback: str
    trace: list[str]
    attempts: int
    review_history: list[dict]
    top_k: int
    rerank_applied: bool

def research_agent(state: AgentState) -> dict:
    """Research Agent：检索论文。"""

    question = state.get("question", "").strip()

    if not question:
        raise ValueError("问题不能为空")

    retrieval = search_with_optional_rerank(
    question = question,
    top_k = state.get("top_k", 5),
    search_service=SearchService(),
)

    return {
        "strategy": retrieval["strategy"],
        "chunks": retrieval["results"],
        "trace": state.get("trace", []) + ["research"],
        "rerank_applied": retrieval.get("rerank_applied", False),
    }


def answer_agent(state: AgentState) -> dict:
    """Answer Agent：根据已有 Chunk 调用 DeepSeek。"""

    chunks = state.get("chunks", [])

    if not chunks:
        answer = "没有检索到可用于回答的论文片段。"
    else:
        service = AnswerService()

        answer = service.generate_from_chunks(
            question=state["question"],
            chunks=chunks,
            review_feedback=state.get(
                "review_feedback",
                "",
            ),
        )

    return {
        "answer": answer,
        "attempts": state.get("attempts", 0) + 1,
        "trace": state.get("trace", []) + ["answer"],
    }

def extract_measurements(text: str) -> set[tuple[str, str]]:
    """提取应变、温度灵敏度数值及单位。"""

    normalized = re.sub(
        r"\s+",
        "",
        text.lower(),
    )

    normalized = normalized.replace("µ", "μ")
    normalized = normalized.replace("◦", "°")

    pattern = r"(\d+(?:\.\d+)?)(pm/(?:°c|με))"

    return set(re.findall(pattern, normalized))

def review_agent(state: AgentState) -> dict:
    """检查引用编号及有单位的数值是否有证据支持。"""

    chunks = state.get("chunks", [])
    answer = state.get("answer", "")

    references = [
        int(number)
        for number in re.findall(r"\[(\d+)\]", answer)
    ]

    passed = True
    feedback = ""

    if not chunks:
        passed = False
        feedback = "没有检索到相关论文证据。"

    elif not references:
        passed = False
        feedback = "回答缺少论文引用编号。"

    elif not all(
        1 <= ref <= len(chunks)
        for ref in references
    ):
        passed = False
        feedback = "回答包含无效的论文引用编号。"

    else:
        for line in answer.splitlines():
            claims = extract_measurements(line)

            if not claims:
                continue

            cited_refs = [
                int(number)
                for number in re.findall(
                    r"\[(\d+)\]",
                    line,
                )
            ]

            if not cited_refs:
                passed = False
                feedback = "包含灵敏度数值的句子缺少引用。"
                break

            supported = set()

            for ref in cited_refs:
                chunk_text = chunks[ref - 1].get(
                    "text",
                    "",
                )

                supported.update(
                    extract_measurements(chunk_text)
                )

            unsupported = claims - supported

            if unsupported:
                passed = False
                feedback = (
                    "以下灵敏度数值未在引用片段中找到："
                    f"{sorted(unsupported)}"
                )
                break

    return {
    "review_passed": passed,
    "review_feedback": feedback,

    "review_history": state.get(
        "review_history", []
    ) + [
        {
            "attempt": state.get("attempts", 0),
            "passed": passed,
            "feedback": feedback,
        }
    ],

    "trace": state.get("trace", []) + ["review"],
}

def route_after_review(state: AgentState) -> str:
    """审核后决定结束，还是重新生成回答。"""

    if state.get("review_passed", False):
        return "finish"

    if not state.get("chunks", []):
        return "finish"

    if state.get("attempts", 0) >= 2:
        return "finish"

    return "retry"

def build_workflow():
    """构建并编译 LangGraph 工作流。"""

    graph = StateGraph(AgentState)

    graph.add_node("research", research_agent)
    graph.add_node("answer", answer_agent)
    graph.add_node("review", review_agent)

    graph.add_edge(START, "research")
    graph.add_edge("research", "answer")
    graph.add_edge("answer", "review")
    graph.add_conditional_edges(
    "review",
    route_after_review,
    {
        "retry": "answer",
        "finish": END,
    },
)

    return graph.compile()
