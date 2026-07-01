import os
import shutil
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from rag_engine import RAGEngine
from schemas import ChatRequest, ChatResponse

app = FastAPI(title="Smart Notes RAG API")

# 允许 Streamlit 跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化 RAG 引擎
rag_engine = RAGEngine()


@app.post("/upload", summary="上传并解析笔记")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith(('.txt', '.pdf', '.md')):
        raise HTTPException(status_code=400, detail="仅支持 txt, pdf, md 格式")

    # 保存临时文件
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        file_type = "pdf" if suffix == ".pdf" else "text"
        chunks = rag_engine.ingest_document(tmp_path, file_type)
        return {"message": f"成功解析 {file.filename}，生成 {chunks} 个文本块"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"解析失败: {str(e)}")
    finally:
        os.unlink(tmp_path)  # 清理临时文件


@app.post("/chat", response_model=ChatResponse, summary="智能问答")
async def chat(request: ChatRequest):
    try:
        result = rag_engine.query(request.question)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"生成回答失败: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
