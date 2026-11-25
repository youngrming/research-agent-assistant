from functools import lru_cache

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from app.rag.search_service import SearchService


router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("问题不能为空")

        return value


class SearchResult(BaseModel):
    chunk_id: str
    source: str
    page: int | None = None
    text: str


class SearchResponse(BaseModel):
    question: str
    strategy: str
    total_chunks: int
    results: list[SearchResult]


@lru_cache(maxsize=1)
def get_search_service() -> SearchService:
    return SearchService()


@router.post("/search", response_model=SearchResponse)
def search_papers(
    request: SearchRequest,
    service: SearchService = Depends(get_search_service),
):
    return service.search(
        question=request.question,
        top_k=request.top_k,
    )