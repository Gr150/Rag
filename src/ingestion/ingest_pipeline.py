import os
import pickle
from typing import List, Dict, Any

from src.ingestion.loader import DocumentLoader
from src.ingestion.chunker import SemanticChunker
from src.ingestion.embeddings import EmbeddingService
from src.vectorstore.qdrant_manager import QdrantManager
from src.retrieval.bm25_retriever import BM25
from src.config import settings
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class IngestionPipeline:
    """
    Orchestrates the entire ingestion workflow:
    Docs -> Chunks -> Embeddings -> Vector DB / BM25 Index
    """

    def __init__(self):
        self.loader = DocumentLoader(settings.data_dir)
        self.chunker = SemanticChunker(
            chunk_size=settings.chunk_size, 
            chunk_overlap=settings.chunk_overlap
        )
        self.embedding_service = EmbeddingService(settings.embedding_model)
        
        # We assume local execution format for now
        self.qdrant_manager = QdrantManager(
            path=settings.qdrant_path,
            vector_size=self.embedding_service.vector_size
        )
        self.bm25 = BM25()
        self.bm25_index_path = os.path.join(settings.data_dir, "bm25_index.pkl")
        self.chunks_path = os.path.join(settings.data_dir, "chunks_cache.pkl")

    def run(self):
        """Execute the ingestion pipeline."""
        logger.info("Starting ingestion pipeline...")
        
        # 1. Load documents
        documents = self.loader.load_documents()
        if not documents:
            logger.warning("No documents found. Aborting ingestion.")
            return
            
        # 2. Chunk documents
        chunks = self.chunker.chunk_documents(documents)
        
        # 3. Create embeddings
        logger.info("Generating embeddings for chunks...")
        texts = [c["text"] for c in chunks]
        embeddings = self.embedding_service.embed_documents(texts)
        
        # 4. Upsert to Vector DB (Qdrant)
        logger.info("Upserting vectors and payloads to Qdrant...")
        self.qdrant_manager.upsert_chunks(chunks, embeddings)
        
        # 5. Build BM25 Index
        logger.info("Building BM25 index...")
        self.bm25.fit(chunks)
        
        # 6. Save BM25 and chunks to disk
        self._save_bm25_state(chunks)
        
        logger.info("Ingestion pipeline completed successfully.")

    def _save_bm25_state(self, chunks: List[Dict[str, Any]]):
        """Serializes BM25 and chunks to disk for later retrieval."""
        try:
            with open(self.bm25_index_path, 'wb') as f:
                pickle.dump(self.bm25, f)
            with open(self.chunks_path, 'wb') as f:
                pickle.dump(chunks, f)
            logger.info("BM25 index and chunk cache saved to disk.")
        except Exception as e:
            logger.error(f"Failed to save BM25 index: {e}")
