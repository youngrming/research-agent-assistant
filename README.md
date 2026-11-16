# 科研知识库多智能体助手（Stage 1）

这是第一阶段的**可运行 FastAPI 基础工程**。当前有健康检查、自动 API 文档、pytest 测试、Docker Compose；**尚未实现 RAG / LangGraph / LLM**，下一阶段逐步添加。

## 目录说明

```text
app/main.py                # FastAPI 应用入口
app/api/routes/health.py   # 健康检查接口
app/rag/                   # 之后放文档处理与向量检索
app/agents/                # 之后放 LangGraph 节点与状态
app/memory/                # 之后放记忆与 checkpoint
app/api/                   # HTTP 接口
tests/test_api.py          # 三个基础接口测试
Dockerfile                 # 镜像构建
compose.yaml               # 容器编排
```

## Windows PowerShell 运行（推荐 Python 3.11）

在工程根目录打开 VS Code 终端（PowerShell）：

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

如果本机只有 Python 3.12，可把前面两条命令中的 `py -3.11` 改为 `py -3.12`（推荐 3.11，以便与容器保持一致）。

浏览器查看：
- http://127.0.0.1:8000/health
- http://127.0.0.1:8000/docs

注意：运行 Uvicorn 的终端会被持续占用，停服务按 `Ctrl+C`。Docker 起服务前先停掉本地 Uvicorn，避免端口 8000 被占用。

## Docker Compose 部署（先启动 Docker Desktop）

```powershell
docker version
docker compose version
docker compose up --build -d
docker compose ps
docker compose logs -f api
```

在浏览器访问 http://127.0.0.1:8000/health。`docker compose logs -f api` 看完按 Ctrl+C（容器继续运行）。

进入运行中的容器：

```powershell
docker compose exec api python --version
```

关闭容器：

```powershell
docker compose down
```

## Git 版本管理

```powershell
git init
git add .
git status
git commit -m "feat: bootstrap FastAPI project"
git branch -M main
```

在 GitHub 先创建一个**空仓库**（不要自动添加 README 或 .gitignore），再执行（把占位符换成自己的 GitHub 用户名）：

```powershell
git remote add origin https://github.com/YOUR_USERNAME/research-agent-assistant.git
git remote -v
git push -u origin main
```

后续每完成一个阶段：`git add .`、`git commit -m "..."`、`git push`。

> `.gitignore` 已排除 `.venv` 和 `.env`；任何 API Key 都不要提交进 Git。

## 阶段验收

- [ ] `/health` 返回 `{"status":"ok"}`
- [ ] `/docs` 能看到 Swagger API 文档
- [ ] `python -m pytest -q` 三个测试全部通过
- [ ] `docker compose ps` 显示 api 服务正常运行（健康状态可能需要几秒才更新）
- [ ] 完成首次 Git commit，并理解 `push`、`pull`、`clone` 的区别

## 后续功能路线

Stage 2: 论文解析、Chunk 切分、Embedding、向量库与检索评测；Stage 3: LangGraph 工作流和 Agent；Stage 4: 持久化记忆、人审中断与恢复；Stage 5: 端到端测试、日志追踪、部署与面试复盘。
