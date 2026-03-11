from typing import List, Dict, Any
from sentence_transformers import CrossEncoder

from src.utils.logger import setup_logger
from src.config import settings

logger = setup_logger(__name__)


class Reranker:
    """
    Reranks a list of retrieved documents against a query using a Cross-Encoder.
    Cross-Encoders process the query and document together to output a relevance score,
    which is vastly more accurate than Bi-Encoder cosine similarity, but slower.
    """
    
    def __init__(self):
        self.model_name = settings.cross_encoder_model
        logger.info(f"Loading Cross-Encoder model: {self.model_name}...")
        try:
            self.model = CrossEncoder(self.model_name, max_length=512)
            logger.info("Cross-Encoder loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load Cross-Encoder {self.model_name}: {e}")
            raise

    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Reranks the document chunks.
        """
        if not documents:
            return []
            
        # Format pairs for the Cross-Encoder: [(query, doc_text1), (query, doc_text2), ...]
        pairs = [[query, doc["text"]] for doc in documents]
        
        # Calculate relevance scores
        logger.debug(f"Calculating cross-encoder scores for {len(pairs)} pairs...")
        scores = self.model.predict(pairs).tolist()
        
        # Attach new scores to documents
        for doc, score in zip(documents, scores):
            doc["rerank_score"] = score
            
        # Sort sequentially by new score descending
        reranked_docs = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)
        
        # Return top N
        return reranked_docs[:top_k]
