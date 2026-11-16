from fastapi import APIRouter
from pydantic import BaseModel
from typing import Literal

router = APIRouter(tags=["system"])


class HealthResponse(BaseModel):
    status: Literal["ok"]


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness probe: the FastAPI service is responding."""
    return HealthResponse(status="ok")
