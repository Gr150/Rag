from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
import uvicorn
import os

from src.ingestion.ingest_pipeline import IngestionPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.reranking.cross_encoder import Reranker
from src.generation.generator import AnswerGenerator
from src.config import settings
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

app = FastAPI(title="Ask My Docs API", description="Production RAG System")

# Global instances (lazy load)
hybrid_retriever = None
reranker = None
generator = None

class QueryRequest(BaseModel):
    query: str

@app.on_event("startup")
def startup_event():
    """Initialize necessary models on startup."""
    global hybrid_retriever, reranker, generator
    logger.info("Initializing models on startup...")
    # These might be slow but are required for API readiness
    try:
        hybrid_retriever = HybridRetriever()
        reranker = Reranker()
        generator = AnswerGenerator()
        logger.info("Models initialized successfully.")
    except Exception as e:
        logger.error(f"Error initializing models: {e}")

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/upload")
def upload_trigger(background_tasks: BackgroundTasks):
    """Triggers the background ingestion pipeline over the data directory."""
    pipeline = IngestionPipeline()
    background_tasks.add_task(pipeline.run)
    return {"status": "success", "message": "Ingestion started in background."}

@app.post("/query")
def query_docs(request: QueryRequest):
    if not hybrid_retriever or not reranker or not generator:
        raise HTTPException(status_code=503, detail="Models are initializing or failed to load.")
        
    try:
        # 1. Hybrid Retrieval
        retrieved_docs = hybrid_retriever.retrieve(request.query, top_k=20)
        
        # 2. Reranking
        reranked_docs = reranker.rerank(request.query, retrieved_docs, top_k=5)
        
        # 3. Generation
        response = generator.generate(request.query, reranked_docs)
        
        return response
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("src.api.fastapi_app:app", host=settings.host, port=settings.port, reload=True)
