from fastapi import FastAPI
from app.api.routes.health import router as health_router

app = FastAPI(
    title="Research Knowledge Base Multi-Agent Assistant",
    description="Stage 1: API skeleton. RAG and LangGraph agents will be added later.",
    version="0.1.0",
)

app.include_router(health_router)


@app.get("/", tags=["system"])
def root() -> dict[str, str]:
    return {
        "project": "research-agent-assistant",
        "stage": "01-foundation",
    }
