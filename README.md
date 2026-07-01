# 🧠 SmartNotes-RAG: 基于大模型的下一代智能笔记助手

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/LangChain-0.3.0-gray?logo=langchain" alt="LangChain">
  <img src="https://img.shields.io/badge/Qdrant-VectorDB-red?logo=qdrant" alt="Qdrant">
  <img src="https://img.shields.io/badge/LLM-Qwen--Plus-orange" alt="Qwen">
  <img src="https://img.shields.io/badge/Docker-Compose-blue?logo=docker" alt="Docker">
</p>

**SmartNotes-RAG** 是一个专为个人知识管理和长文本笔记设计的检索增强生成（RAG）系统。本项目不仅实现了基础的文档问答，更针对 RAG 落地中的 **“检索失焦”** 和 **“大模型幻觉”** 等核心痛点，引入了**两阶段检索架构（向量粗排 + 云端 Reranker 精排）** 与**防幻觉 Prompt 工程**，是一个具备企业级工程规范的 AI 落地实践项目。

---

## ✨ 核心亮点 (Features)

- 🚀 **两阶段高精度检索架构**：
  - **粗排**：基于 Qdrant 向量数据库进行 Top-10 语义召回。
  - **精排**：摒弃笨重的本地模型，接入 SiliconFlow 云端 `BAAI/bge-reranker-v2-m3` API 进行交叉编码器重排序，大幅提升复杂 Query 下的检索准确率，同时保持系统轻量与低延迟。
- 🛡️ **企业级容错与降级机制 (Fallback)**：
  - 针对云端 Reranker API 可能出现的超时或宕机，设计了平滑降级策略。当精排服务不可用时，系统自动回退至粗排结果，保障核心问答链路的高可用性。
- 🧠 **防幻觉 Prompt 工程**：
  - 采用严格的上下文约束 Prompt，强制大模型“仅根据检索到的笔记内容回答”，有效抑制 LLM 的知识幻觉（Hallucination）。
- ⚡ **现代化异步工程实践**：
  - 后端采用 `FastAPI` 构建异步 API，支持高并发请求；前端使用 `Streamlit` 快速构建交互式 UI；通过 `Docker Compose` 实现向量数据库的一键容器化部署。

---

## 🏗️ 系统架构 (Architecture)

*(💡 提示：建议你用 Draw.io 或 Excalidraw 画一张简单的架构图，导出为 `architecture.png` 放在项目根目录，并取消下面这行的注释)*
<!-- ![系统架构图](./architecture.png) -->

1. **Ingestion (数据摄入)**：用户上传 PDF/TXT 笔记 -> `pypdf` 解析 -> `RecursiveCharacterTextSplitter` 智能分块 -> 阿里云 `text-embedding-v3` 向量化 -> 存入 Qdrant。
2. **Retrieval & Rerank (检索与重排)**：用户提问 -> 向量相似度检索 Top 10 -> 调用云端 Reranker 重新打分 -> 截取 Top 3 最相关上下文。
3. **Generation (生成)**：组装防幻觉 Prompt -> 调用通义千问 (`qwen-plus`) -> 返回精准答案及参考来源。

---

## 🚀 快速开始 (Quick Start)

### 1. 环境准备
- Python 3.10+
- Docker & Docker Compose (用于运行 Qdrant)

### 2. 克隆项目并配置密钥
```bash
git clone https://github.com/你的用户名/你的仓库名.git
cd 你的仓库名
```
在 `backend/` 目录下创建 `.env` 文件，并填入你的 API Keys：
```env
# 阿里云百炼 (DashScope) API Key，用于千问大模型和 Embedding
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxx
# 硅基流动 API Key，用于云端 Reranker (可选，不填则自动降级为纯向量检索)
SILICONFLOW_API_KEY=sk-xxxxxxxxxxxxxxxx
```

### 3. 启动向量数据库
在项目根目录运行：
```bash
docker compose up -d
```

### 4. 启动后端服务
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate | Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```
*(后端 API 文档将运行在 http://localhost:8000/docs)*

### 5. 启动前端界面
打开一个新的终端窗口：
```bash
cd frontend
python -m venv .venv
# 激活虚拟环境...
pip install -r requirements.txt
streamlit run app.py
```
*(浏览器将自动打开 http://localhost:8501，开始体验！)*

---

## 📂 项目结构

```text
├── backend/
│   ├── main.py           # FastAPI 路由与入口
│   ├── rag_engine.py     # RAG 核心引擎 (含云端 Reranker 与降级逻辑)
│   ├── schemas.py        # Pydantic 数据校验模型
│   ├── requirements.txt  # 后端精确依赖清单
│   └── .env              # 环境变量配置 (已 gitignore)
├── frontend/
│   ├── app.py            # Streamlit 交互式前端
│   └── requirements.txt  # 前端依赖清单
├── docker-compose.yml    # Qdrant 容器编排
├── .gitignore            # Git 忽略规则
└── README.md             # 项目说明文档
```

---

## 🧠 技术选型与架构思考 (Tech Decisions)

**Q: 为什么选择云端 Reranker API 而不是本地部署 `sentence-transformers`？**
> 在项目初期，我尝试了在本地加载 `bge-reranker` 模型。虽然精度提升明显，但导致后端服务启动缓慢，且占用大量内存，不利于未来的 Serverless 或轻量级容器化部署。
> 经过权衡，我重构了架构，将 Reranker 剥离为独立的云端 API 调用（使用 SiliconFlow 托管服务）。这不仅让业务后端保持极致轻量，我还通过手动封装 `requests` 加入了**超时降级机制**，在保障检索精度的同时，提升了系统的整体鲁棒性。这更符合企业级微服务架构的设计原则。

**Q: 为什么 Embedding 使用阿里云官方 SDK，而 LLM 使用 OpenAI 兼容接口？**
> 在对接通义千问时，我发现 LangChain 的 `OpenAIEmbeddings` 兼容接口在处理多模态 payload 时与阿里云当前的 API 规范存在冲突（报 400 错误）。为了系统的稳定性，我采取了**混合接入策略**：Embedding 采用阿里云官方 `DashScopeEmbeddings` 确保向量化不出错，而 LLM 对话则继续使用极其稳定的 OpenAI 兼容模式，以保留流式输出等高级特性的支持。

---

## 📈 未来规划 (Roadmap)

- [ ] **混合检索 (Hybrid Search)**：引入 BM25 关键词检索，结合 RRF 算法，解决专有名词和代码片段检索不准的问题。
- [ ] **RAG 量化评估**：引入 `RAGAS` 框架，构建测试集，自动化评估系统的 `Context Precision` 和 `Faithfulness` 指标。
- [ ] **复杂文档解析**：将 `pypdf` 升级为 `PyMuPDF4llm` 或 `Marker`，以支持 PDF 中复杂表格和双栏排版的 Markdown 转换。

---

## 📄 License

This project is licensed under the MIT License.

