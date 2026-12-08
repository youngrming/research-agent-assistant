# Research Agent Assistant — 科研论文 RAG 多智能体问答助手

> **当前进度（2026-12）**：Stage 1–3 核心功能已完成，Stage 5 的 Web 演示与自动化测试已实现；Stage 4 的持久化记忆、人工审核中断与恢复，以及 Stage 5 的完整 Docker 部署仍待完善。
>
> **本地最近验证**：65 项 pytest 测试通过（另有 1 条 Starlette/AnyIO 弃用警告）。该数字来自本地开发验证，并非 GitHub Actions 自动运行结果。

这是一个面向科研论文的 **RAG（Retrieval-Augmented Generation）+ LangGraph** 问答项目。系统从论文中检索证据片段，通过 DeepSeek 生成带编号引用的回答，再由 Review Agent 检查引用编号及部分数值证据。项目提供 FastAPI 接口和浏览器聊天页面，可展示论文来源、检索策略、审核状态、Reranker 状态以及 Agent 执行轨迹。

## 功能与当前阶段

| 阶段 | 状态 | 已实现内容 |
| --- | --- | --- |
| Stage 1 · 工程基础 | ✅ 已完成 | FastAPI、健康检查、Swagger、pytest、Dockerfile / Compose 初始配置 |
| Stage 2 · RAG 检索 | ✅ 已完成 | PDF 解析、Chunk 切分、Embedding、ChromaDB、BM25 / Dense / Hybrid、RRF、Query Router、检索实验 |
| Stage 3 · Agent 工作流 | ✅ 已完成核心功能 | LangGraph Research / Answer / Review、DeepSeek 生成、证据引用校验、失败后有限重试 |
| Stage 4 · 记忆与人审 | ⏳ 规划中 | 持久化记忆、Checkpoint、人审中断与恢复；目前**尚未实现** |
| Stage 5 · 展示与工程化 | 🚧 部分完成 | Web 聊天页面、论文引用卡片、状态面板、65 项本地测试；完整容器化部署和可复现性仍待完善 |

**注意**：`GET /` 仍会返回历史字段 `"stage": "01-foundation"`；这个字段尚未随实际开发进度同步更新，以上表格才是当前功能状态。README 不等于生产部署承诺。

## 技术栈

- **API / Web**：FastAPI、Uvicorn、HTML、CSS、JavaScript
- **RAG**：pypdf、Sentence Transformers、ChromaDB、BM25、加权 RRF
- **Embedding**：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Reranker**：`cross-encoder/ms-marco-MiniLM-L6-v2`（CPU、按需加载）
- **Agent**：LangGraph（Research / Answer / Review）
- **LLM**：DeepSeek，通过 OpenAI 兼容接口调用
- **测试 / 工程**：pytest、FastAPI TestClient、Git、Dockerfile / Compose（完整部署待验证）

## 系统工作流程

```mermaid
flowchart TD
    U[用户 /chat 或 POST /agent/ask] --> API[FastAPI]
    API --> R[Research Agent]
    R --> Q[Query Router]
    Q --> BM[BM25]
    Q --> DE[Dense / ChromaDB]
    Q --> HY[Hybrid / RRF]
    BM --> C[证据候选 Chunk]
    DE --> C
    HY --> C
    C --> RK{启用 Reranker?}
    RK -- 否 --> A[Answer Agent]
    RK -- 是 --> CE[Cross-Encoder 重排序]
    CE -- 成功 --> A
    CE -- 失败回退原始候选 --> A
    A --> L[DeepSeek 生成带引用回答]
    L --> V[Review Agent]
    V -- 未通过且未达到次数上限 --> A
    V -- 通过 / 达到上限 --> OUT[回答 + Sources + Trace + Review / Rerank 状态]
```

- Query Router 当前采用规则策略：中文问题选择 Dense；包含指定数值关键词的英文问题选择 BM25；其余英文问题选择 Hybrid。这是启发式路由，不是训练好的分类器。
- 混合检索采用加权 RRF；Cross-Encoder Reranker 可通过环境变量开关，失败时回退原候选列表。
- Review Agent 使用规则检查引用编号，以及部分带单位的灵敏度数值是否出现在所引用证据中；**不等于全面事实核查或语义正确性保证**。
- 未通过审核时最多生成两次；最终返回审核历史和执行路径。

## 主要项目结构

```text
app/
  main.py                    # FastAPI 入口与 /chat 页面
  api/routes/
    health.py                # GET /health
    search.py                # POST /search
    ask.py                   # POST /ask
    agent.py                 # POST /agent/ask
  rag/
    pdf_parser.py            # PDF 文本提取
    chunker.py               # Chunk 切分
    search_service.py        # BM25 / Dense / Hybrid 检索
    query_router.py          # 查询策略选择
    retriever.py             # BM25 与 RRF
    reranker_service.py      # Cross-Encoder
    retrieval_pipeline.py    # 可选重排序与回退
    answer_service.py        # DeepSeek 证据问答
  agents/workflow.py         # LangGraph 状态、节点、审核与重试
  web/chat.html              # 聊天页：回答、引用卡片、Agent 状态
  memory/                    # 预留目录，尚未实现
evaluation/                 # 检索策略与 Reranker 实验脚本
tests/                      # API、检索、Agent、Web 等测试
rag_demo.py                 # 创建本地 Chroma 索引并试查
hybrid_demo.py              # 混合检索示例
requirements.txt
requirements-dev.txt
Dockerfile
compose.yaml
```

## 本地运行（Windows + WSL Ubuntu / Python 3.12）

以下步骤面向已具备 Python 及网络环境的开发机器。**仓库不附带测试论文原文、向量数据库或模型权重**，首次运行需自行准备论文并下载模型；实际安装可能受到网络环境影响。

### 1. 获取代码和安装依赖

```bash
git clone -b feat/rag-ingestion https://github.com/youngrming/research-agent-assistant.git
cd research-agent-assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

### 2. 准备论文与向量索引

把有权使用的 PDF 论文放到 `data/papers/paper.pdf`，然后运行项目现有的索引示例：

```bash
mkdir -p data/papers
# 手动将你的 PDF 放入 data/papers/paper.pdf
python rag_demo.py
```

脚本使用 `chunk_size=500`、`overlap=100` 切分文本，并写入本地 `chroma_db/` 中的 `research_papers_demo` 集合。此演示脚本目前针对**单篇、固定文件路径**；不是通用的批量论文上传系统。

### 3. 配置 DeepSeek

在项目根目录创建本地 `.env`：

```dotenv
DEEPSEEK_API_KEY=your_key_here
```

不要把真实密钥写入 README、提交到 Git 或发到截图中。当前应用从**进程环境变量**读取 API Key；在 WSL 终端载入后再启动：

```bash
set -a
source .env
set +a
```

### 4. 启动服务

默认不启用 Reranker：

```bash
HF_HUB_OFFLINE=1 RAG_USE_RERANKER=false python -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

`HF_HUB_OFFLINE=1` 只适用于 Embedding / Reranker 模型**已经缓存**的环境；首次下载时不要设置该变量。启用重排序可将 `RAG_USE_RERANKER` 改为 `true`（会额外加载 Cross-Encoder）。

在浏览器中访问：

- 聊天页面：`http://127.0.0.1:8002/chat`
- Swagger：`http://127.0.0.1:8002/docs`
- 健康检查：`http://127.0.0.1:8002/health`

### 5. 发起 Agent 问答

```bash
curl -X POST http://127.0.0.1:8002/agent/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the temperature and strain sensitivities of the proposed sensor?","top_k":5}'
```

主要返回字段：

- `question`、`strategy`、`answer`：问题、检索策略与生成结果
- `sources`：编号、Chunk ID、PDF 文件名和页码
- `review_passed`、`review_feedback`、`review_history`、`attempts`：规则审核和重试信息
- `trace`：例如 `research → answer → review`
- `rerank_applied`：是否**成功应用** Reranker；`false` 可能是关闭或异常回退

此外还保留了 `POST /search`（检索）及 `POST /ask`（普通 RAG 问答）接口。

## 测试与实验

本地开发过程中运行：

```bash
HF_HUB_OFFLINE=1 python -m pytest -q
```

最近一次本地记录：**65 passed，1 warning**；警告来自 Starlette / AnyIO 的弃用接口。单元测试和集成测试涉及 FastAPI、路由输入校验、检索策略、Reranker 排序与异常回退、LangGraph 节点、Agent API、Web 页面结构等。部分测试通过模拟依赖运行，不能替代真实端到端运行及部署验证。

仓库的 `evaluation/` 提供策略对比、双语查询和 Reranker 的实验脚本；开发阶段还进行了 10 题独立问题集的本地探索，但该独立集文件**尚未纳入此分支**。实验样本规模较小，Reranker 并非在所有指标或问题上都优于 BM25。不要将实验数值解释为通用性能保证。

## 已知限制及后续计划

1. **数据与复现**：`data/` 下论文及 `chroma_db/` 被 Git 忽略，克隆仓库后必须自行准备输入论文并生成索引。
2. **检索质量**：当前索引示例为单篇论文、简易英语 BM25 分词与规则 Query Router；中英文跨语言检索和复杂问法仍存在召回短板。
3. **审查边界**：Review Agent 是基于引用和部分数值的规则审核，不是完整事实核查；引用页码不保证所有结论都正确。
4. **记忆与持久化**：`app/memory/` 是占位目录；还未接入持久化记忆、Checkpoint 或人审恢复。
5. **Docker**：项目保留了初始 Dockerfile / Compose 配置，但包含模型、论文索引和密钥注入的**完整 RAG 容器部署尚未验证成功**，建议优先使用上述 WSL 本地启动方式。
6. **Web**：聊天页面是单页原型；尚未实现会话持久化、账号系统或实时流式输出。

## Git 开发说明

当前主要开发分支：`feat/rag-ingestion`。`main` 可能仍保留 Stage 1 初始版本，直到明确合并分支。请在 GitHub 切换到功能分支查看最新代码。

请勿提交 `.env`、模型缓存、论文原文或本地向量数据库；改动前先运行测试，按功能划分提交，查看 `git diff --cached --check` 后再推送。
