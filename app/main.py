from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.api.routes.search import router as search_router
from app.api.routes.ask import router as ask_router
from app.api.routes.agent import router as agent_router
from pathlib import Path
from fastapi.responses import FileResponse

app = FastAPI(
    title="Research Knowledge Base Multi-Agent Assistant",
    description="Research paper RAG retrieval API.",
    version="0.1.0",
)


# 注册路由
app.include_router(health_router)
app.include_router(search_router)
app.include_router(ask_router)
app.include_router(agent_router)

@app.get("/", tags=["system"])
def root() -> dict[str, str]:
    return {
        "project": "research-agent-assistant",
        "stage": "01-foundation",
    }

@app.get("/chat", include_in_schema=False)
def chat_page():
    html_path = (
        Path(__file__).resolve().parent
        / "web"
        / "chat.html"
    )
    return FileResponse(html_path)