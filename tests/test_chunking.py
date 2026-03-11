import pytest
from src.ingestion.chunker import SemanticChunker

def test_semantic_chunker():
    chunker = SemanticChunker(chunk_size=10, chunk_overlap=2)
    
    docs = [{"text": "This is a very simple test document that we want to split into smaller chunks.", "metadata": {"source": "test.txt"}}]
    
    chunks = chunker.chunk_documents(docs)
    
    assert len(chunks) > 1
    assert "test.txt" in chunks[0]["metadata"]["source"]
    assert "chunk_0" == chunks[0]["metadata"]["chunk_id"]

def test_chunker_empty_doc():
    chunker = SemanticChunker()
    chunks = chunker.chunk_documents([{"text": ""}])
    assert len(chunks) == 0
