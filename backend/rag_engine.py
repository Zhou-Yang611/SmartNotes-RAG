import os
import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance

# 加载环境变量 (从 .env 文件读取)
load_dotenv()


class RAGEngine:
    def __init__(self):
        # 1. 初始化 Qdrant 向量数据库客户端
        self.client = QdrantClient(host="localhost", port=6333)
        self.collection_name = "smart_notes"

        # 2. 配置 Embedding 模型 (使用阿里云官方类，避免 OpenAI 兼容接口的 400 报错)
        # 注意：text-embedding-v3 默认维度为 1024，不需要也不能传 dimension 参数
        self.embeddings = DashScopeEmbeddings(
            model="text-embedding-v3",
            dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
        )

        # 3. 配置 LLM 大模型 (千问的对话接口使用 OpenAI 兼容模式最稳定)
        os.environ["OPENAI_API_KEY"] = os.getenv("DASHSCOPE_API_KEY")
        os.environ["OPENAI_API_BASE"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        self.llm = ChatOpenAI(model="qwen-plus", temperature=0.1)

        # 4. 确保 Qdrant 中存在对应的 Collection
        self._ensure_collection()

        # 5. 初始化 LangChain 向量存储
        self.vectorstore = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.embeddings
        )

    def _ensure_collection(self):
        """确保 Qdrant 中存在对应的 Collection，维度必须与 Embedding 模型一致 (1024)"""
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=1024, distance=Distance.COSINE)
            )
            print(f"成功创建 Qdrant Collection: {self.collection_name}")

    def ingest_document(self, file_path: str, file_type: str) -> int:
        """解析文档、切分并存入向量数据库"""
        if file_type == "pdf":
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path, encoding="utf-8")

        docs = loader.load()

        # 基础分块策略：按字符递归切分，加入中文标点作为分隔符
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=200,
            separators=["\n\n", "\n", "。", "！", "？", ".", " ", ""]
        )
        splits = text_splitter.split_documents(docs)

        # 存入 Qdrant
        self.vectorstore.add_documents(splits)
        return len(splits)

    def _cloud_rerank(self, query: str, documents: list, top_n: int = 3) -> list:
        """
        调用 SiliconFlow 云端 Reranker API 进行重排序
        工程亮点：不盲目依赖 LangChain 封装，手动实现 HTTP 调用，更轻量且包含降级容错机制
        """
        api_key = os.getenv("SILICONFLOW_API_KEY")
        if not api_key:
            print("警告：未配置 SILICONFLOW_API_KEY，跳过 Rerank 步骤，降级使用粗排结果。")
            return documents[:top_n]

        url = "https://api.siliconflow.cn/v1/rerank"

        # 提取文档的纯文本内容
        doc_texts = [doc.page_content for doc in documents]

        payload = {
            "model": "BAAI/bge-reranker-v2-m3",  # 目前公认效果极好的开源 Reranker
            "query": query,
            "documents": doc_texts,
            "top_n": top_n,
            "return_documents": False  # 只需要分数和索引，节省网络带宽
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(url, json=payload, headers=headers, timeout=10)
            response.raise_for_status()
            result = response.json()

            # 解析返回结果，按分数重新排序文档
            reranked_docs = []
            for item in result.get("results", []):
                idx = item["index"]
                score = item["relevance_score"]
                doc = documents[idx]
                # 把重排分数存进元数据，方便前端展示或后续过滤
                doc.metadata["rerank_score"] = score
                reranked_docs.append(doc)

            return reranked_docs

        except Exception as e:
            # 容错设计：API 挂了或超时，不影响主流程，降级使用粗排结果
            print(f"Rerank API 调用失败: {e}，降级使用粗排结果。")
            return documents[:top_n]

    def query(self, question: str) -> dict:
        """检索、云端重排序并生成回答"""
        # 1. 粗排：召回 Top 10 个文档 (给 Reranker 足够的候选池)
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 10})
        docs = retriever.invoke(question)

        if not docs:
            return {"answer": "知识库中没有找到相关内容。", "source_documents": []}

        # 2. 精排：调用云端 Reranker 重新打分并取 Top 3
        reranked_docs = self._cloud_rerank(question, docs, top_n=3)

        # 打印日志，方便调试（展现系统的可观测性）
        print(f"\n--- 云端 Reranker 结果 (Query: {question}) ---")
        for i, doc in enumerate(reranked_docs):
            score = doc.metadata.get("rerank_score", "N/A")
            print(f"Top {i + 1} | Score: {score} | Content: {doc.page_content[:50].replace(chr(10), ' ')}...")
        print("-" * 40)

        # 3. 生成：将重排序后的文档喂给大模型
        # 防幻觉 Prompt 设计：强制要求仅根据上下文回答
        system_prompt = (
            "你是一个专业的智能笔记助手。请严格根据以下检索到的笔记内容来回答用户的问题。\n"
            "如果笔记内容中没有相关信息，请明确回答'根据现有笔记，我无法找到相关答案'，绝对不要编造。\n\n"
            "笔记内容:\n{context}"
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])

        # 使用 create_stuff_documents_chain 处理文档上下文
        question_answer_chain = create_stuff_documents_chain(self.llm, prompt)

        # 手动传入 reranked_docs 作为 context
        response = question_answer_chain.invoke({
            "input": question,
            "context": reranked_docs
        })

        # 格式化来源文档，返回给前端
        sources = []
        for doc in reranked_docs:
            sources.append({
                "content": doc.page_content[:200] + "...",
                "metadata": doc.metadata
            })

        return {"answer": response, "source_documents": sources}
