from typing import List, Dict, Any
import tiktoken
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class SemanticChunker:
    """
    Cleans text and chunks it using a token-aware approach.
    Default encoder is cl100k_base (used in OpenAI models).
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {e}")
            raise

    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Splits incoming documents into multiple token-limited chunks."""
        all_chunks = []
        
        for doc_index, doc in enumerate(documents):
            text = doc.get("text", "")
            source = doc.get("metadata", {}).get("source", f"doc_{doc_index}")
            
            # Simple whitespace cleanup
            text = " ".join(text.split())
            
            tokens = self.tokenizer.encode(text)
            
            if not tokens:
                continue

            doc_chunks = self._split_tokens(tokens)
            
            for i, chunk_tokens in enumerate(doc_chunks):
                chunk_text = self.tokenizer.decode(chunk_tokens)
                chunk_id = f"chunk_{i}"
                
                all_chunks.append({
                    "text": chunk_text,
                    "metadata": {
                        "source": source,
                        "chunk_id": chunk_id,
                        "token_count": len(chunk_tokens)
                    }
                })
                
        logger.info(f"Chunked {len(documents)} documents into {len(all_chunks)} chunks.")
        return all_chunks

    def _split_tokens(self, tokens: List[int]) -> List[List[int]]:
        """Splits token lists respecting overlap."""
        chunks = []
        
        if len(tokens) <= self.chunk_size:
            return [tokens]
            
        start = 0
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk = tokens[start:end]
            chunks.append(chunk)
            
            if end == len(tokens):
                break
                
            start += (self.chunk_size - self.chunk_overlap)
            
        return chunks
