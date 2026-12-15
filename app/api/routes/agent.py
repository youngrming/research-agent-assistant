from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator

from app.agents.workflow import build_workflow


router = APIRouter(
    prefix="/agent",
    tags=["agents"],
)


class AgentAskRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        question = value.strip()

        if not question:
            raise ValueError("问题不能为空")

        return question


class AgentAskResponse(BaseModel):
    question: str
    strategy: str
    answer: str
    review_passed: bool
    attempts: int
    review_feedback: str
    review_history: list[dict]
    trace: list[str]
    sources: list[dict]
    rerank_applied: bool = False

@router.post(
    "/ask",
    response_model=AgentAskResponse,
)
def agent_ask(request: AgentAskRequest) -> AgentAskResponse:
    workflow = build_workflow()

    result = workflow.invoke({
        "question": request.question,
        "top_k": request.top_k,
        "trace": [],
    })

    sources = [
        {
            "ref": index,
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "page": chunk["page"],
        }
        for index, chunk in enumerate(
            result["chunks"],
            start=1,
        )
    ]

    return AgentAskResponse(
        question=request.question,
        strategy=result["strategy"],
        answer=result["answer"],
        review_passed=result["review_passed"],
        attempts=result["attempts"],
        review_feedback=result["review_feedback"],
        review_history=result.get(
            "review_history",
            [],
        ),
        trace=result["trace"],
        sources=sources,
        rerank_applied=result.get("rerank_applied", False),
    )