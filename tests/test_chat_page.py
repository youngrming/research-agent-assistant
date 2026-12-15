
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_chat_page_returns_html():
    response = client.get("/chat")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Research Agent Assistant" in response.text


def test_chat_page_contains_input_and_api_call():
    response = client.get("/chat")

    html = response.text

    assert 'id="chat-form"' in html
    assert 'id="question"' in html
    assert 'id="messages"' in html
    assert 'fetch("/agent/ask"' in html


def test_original_api_remains_available():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["project"] == "research-agent-assistant"

def test_chat_page_contains_evidence_and_agent_panels():
    response = client.get("/chat")

    assert response.status_code == 200

    html = response.text

    # 论文引用卡片
    assert "sources-panel" in html
    assert "sources-grid" in html
    assert "source-card" in html

    # Agent 执行状态
    assert "agent-panel" in html
    assert "rerank_applied" in html
    assert "review_passed" in html
    assert "data.trace.join" in html


def test_chat_page_uses_single_response_renderer():
    response = client.get("/chat")
    html = response.text

    # 防止之前出现的函数重复定义问题
    assert html.count(
        "function appendFormattedText("
    ) == 1

    assert html.count(
        "function renderMarkdownSafe("
    ) == 1

    # 确保正确解析 API 返回值
    assert "const data = await response.json()" in html
    assert "addAssistantResponse(data)" in html

    # 确保旧的回答拼接逻辑已经删除
    assert 'addMessage(output, "assistant")' not in html
