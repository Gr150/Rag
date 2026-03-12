from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class QdrantManager:
    """
    Manages connections and insertions to the local Qdrant collection.
    """

    def __init__(self, path: str, collection_name: str = "ask_my_docs", vector_size: int = 384):
        self.path = path
        self.collection_name = collection_name
        self.vector_size = vector_size
        
        logger.info(f"Connecting to Qdrant at path: {self.path}")
        self.client = QdrantClient(path=self.path)
        
        self._ensure_collection()

    def _ensure_collection(self):
        """Creates the logical collection if it doesn't already exist."""
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        
        if not exists:
            logger.info(f"Creating collection '{self.collection_name}' with size {self.vector_size}")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size, 
                    distance=Distance.COSINE
                ),
            )
        else:
            logger.info(f"Collection '{self.collection_name}' already exists.")

    def upsert_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """Inserts document chunks and embeddings into Qdrant."""
        if len(chunks) != len(embeddings):
            raise ValueError("Mismatched counts between chunks and embeddings")
            
        import uuid
        
        points = []
        for i, (chunk, vector) in enumerate(zip(chunks, embeddings)):
            # Generate deterministic UUID for idempotency, or random here
            # We will use random UUID for simplicity, though chunk-based deterministic is better in prod
            point_id = str(uuid.uuid4())
            
            payload = {
                "text": chunk["text"],
                "source": chunk["metadata"].get("source", "unknown"),
                "chunk_id": chunk["metadata"].get("chunk_id", "unknown")
            }
            
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))
            
        # Batch insert
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i+batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
            
        logger.info(f"Upserted {len(points)} points into Qdrant collection '{self.collection_name}'.")

    def search(self, query_vector: List[float], limit: int = 20) -> List[Dict[str, Any]]:
        """Vector similarity search."""
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True
        )
        hits = response.points
        
        results = []
        for hit in hits:
            results.append({
                "id": hit.id,
                "score": hit.score,
                "text": hit.payload.get("text", ""),
                "metadata": {
                    "source": hit.payload.get("source", ""),
                    "chunk_id": hit.payload.get("chunk_id", "")
                }
            })
            
        return results
