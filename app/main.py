from fastapi import FastAPI, HTTPException
from app.core.config import settings
from app.models.schemas import DocumentInput, RAGQuery, RAGResponse, SearchResult
from app.services.rag_service import RAGService
from app.services.vector_store import MilvusService

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    openapi_url=f"{settings.API_V1_STR}/openapi.json"
)

# Initialize Services
# Note: In a real production app, consider using dependency injection or lifespan events
rag_service = RAGService()
milvus_service = MilvusService()

@app.get("/")
async def root():
    return {"message": "Korean RAG Service is Running"}

@app.post(f"{settings.API_V1_STR}/documents", status_code=201)
async def add_document(doc: DocumentInput):
    try:
        rag_service.add_document(doc.content, doc.metadata)
        return {"message": "Document added successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post(f"{settings.API_V1_STR}/query", response_model=RAGResponse)
async def query_rag(query: RAGQuery):
    try:
        result = rag_service.query(query.question)
        
        # Format response
        source_documents = []
        for doc in result.get("source_documents", []):
            source_documents.append(SearchResult(
                content=doc.page_content,
                score=0.0, # RetrievalQA doesn't easy expose scores in standard output, would need modification or different chain used
                metadata=doc.metadata
            ))

        return RAGResponse(
            answer=result["result"],
            source_documents=source_documents
        )
    except ValueError as e:
         raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
