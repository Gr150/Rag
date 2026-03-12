from typing import List, Dict, Any
from src.vectorstore.qdrant_manager import QdrantManager
from src.ingestion.embeddings import EmbeddingService
from src.config import settings

class VectorRetriever:
    """
    Handles semantic search against the Qdrant index.
    """
    
    def __init__(self):
        self.embedding_service = EmbeddingService(settings.embedding_model)
        self.qdrant_manager = QdrantManager(
            path=settings.qdrant_path,
            vector_size=self.embedding_service.vector_size
        )

    def retrieve(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """
        Embeds the query and fetches top K closest chunks.
        """
        query_vector = self.embedding_service.embed_queries([query])[0]
        results = self.qdrant_manager.search(query_vector=query_vector, limit=top_k)
        
        # Standardize output format
        formatted_results = []
        for res in results:
            formatted_results.append({
                "text": res["text"],
                "metadata": res["metadata"],
                "score": res["score"]  # Qdrant cosine similarity
            })
            
        return formatted_results
