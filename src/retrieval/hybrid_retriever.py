from typing import List, Dict, Any
import os
import pickle
from src.retrieval.bm25_retriever import BM25
from src.retrieval.vector_retriever import VectorRetriever
from src.config import settings
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class HybridRetriever:
    """
    Combines Vector Search (Qdrant) and Keyword Search (BM25)
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, k_rrf: int = 60):
        self.vector_retriever = VectorRetriever()
        self.k_rrf = k_rrf
        self.bm25 = None
        self.chunks = None
        self._load_bm25_index()

    def _load_bm25_index(self):
        index_path = os.path.join(settings.data_dir, "bm25_index.pkl")
        chunks_path = os.path.join(settings.data_dir, "chunks_cache.pkl")
        
        try:
            with open(index_path, 'rb') as f:
                self.bm25 = pickle.load(f)
            with open(chunks_path, 'rb') as f:
                self.chunks = pickle.load(f)
            logger.info("BM25 index loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load BM25 index: {e}")
            logger.warning("BM25 retrieval will be disabled. Only vector search available.")

    def retrieve(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """Executes hybrid retrieval and fuses results."""
        
        # 1. Vector Search
        logger.debug(f"Executing Vector Search for query: '{query}'")
        vector_results = self.vector_retriever.retrieve(query, top_k=top_k)
        
        # 2. BM25 Search
        bm25_results = []
        if self.bm25 and self.chunks:
            logger.debug(f"Executing BM25 Search for query: '{query}'")
            bm25_results = self.bm25.get_top_n(query, self.chunks, n=top_k)
            
        # 3. Apply Reciprocal Rank Fusion
        fused_results = self._reciprocal_rank_fusion(vector_results, bm25_results)
        
        # Return top K fused results
        return fused_results[:top_k]

    def _reciprocal_rank_fusion(self, vector_results: List[Dict[str, Any]], bm25_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Fuses two ranked lists using RRF.
        RRF Score = sum( 1 / (k + rank) ) for each method
        """
        fused_scores = {}
        chunk_map = {}

        def add_to_fusion(results, list_indicator):
            for rank, res in enumerate(results):
                # Ensure unique identifier for the chunk
                chunk_id = res["metadata"].get("chunk_id", f"unknown_{hash(res['text'])}")
                
                if chunk_id not in fused_scores:
                    fused_scores[chunk_id] = 0.0
                    chunk_map[chunk_id] = res
                    
                # RRF calculation
                fused_scores[chunk_id] += 1.0 / (self.k_rrf + rank + 1)
                
        add_to_fusion(vector_results, "vector")
        add_to_fusion(bm25_results, "bm25")
        
        # Sort by fused descending score
        sorted_fused = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        
        final_results = []
        for chunk_id, fused_score in sorted_fused:
            res = chunk_map[chunk_id]
            res["score"] = fused_score  # Replace with normalized fused score
            res["fusion_method"] = "rrf"
            final_results.append(res)
            
        return final_results
