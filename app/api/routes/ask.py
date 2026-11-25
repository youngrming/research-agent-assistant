from functools import lru_cache

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from app.rag.answer_service import AnswerService


router = APIRouter(tags=["RAG Answer"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("问题不能为空")
        return value.strip()


@lru_cache(maxsize=1)
def get_answer_service() -> AnswerService:
    return AnswerService()


@router.post("/ask")
def ask(
    request: AskRequest,
    service: AnswerService = Depends(get_answer_service),
) -> dict:
    return service.ask(
        question=request.question,
        top_k=request.top_k,
    )