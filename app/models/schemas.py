from pydantic import BaseModel
from typing import List, Optional

class DocumentInput(BaseModel):
    content: str
    metadata: Optional[dict] = {}

class SearchQuery(BaseModel):
    query: str
    top_k: int = 5

class SearchResult(BaseModel):
    content: str
    score: float
    metadata: dict

class RAGQuery(BaseModel):
    question: str

class RAGResponse(BaseModel):
    answer: str
    source_documents: List[SearchResult]
