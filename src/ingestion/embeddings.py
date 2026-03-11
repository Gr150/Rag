from typing import List
from sentence_transformers import SentenceTransformer
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class EmbeddingService:
    """
    Wraps the underlying HuggingFace embedding model.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en"):
        self.model_name = model_name
        logger.info(f"Loading embedding model: {self.model_name}...")
        try:
            self.model = SentenceTransformer(self.model_name)
            self.vector_size = self.model.get_sentence_embedding_dimension()
            logger.info(f"Embedding model loaded. Dimension: {self.vector_size}")
        except Exception as e:
            logger.error(f"Failed to load embedding model {self.model_name}: {e}")
            raise

    def embed_queries(self, queries: List[str]) -> List[List[float]]:
        """Embedding configured for queries (useful for asymmetric models)."""
        # BAAI models often expect a prompt prepend for asymmetric search
        instruction = "Represent this sentence for searching relevant passages: "
        formatted_queries = [f"{instruction}{q}" for q in queries]
        return self.model.encode(formatted_queries, normalize_embeddings=True).tolist()

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """Embeds raw document chunks."""
        return self.model.encode(documents, normalize_embeddings=True).tolist()
