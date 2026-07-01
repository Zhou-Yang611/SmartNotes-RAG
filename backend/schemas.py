from pydantic import BaseModel
from typing import List, Dict, Any

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str
    source_documents: List[Dict[str, Any]]
