import pytest
from src.retrieval.bm25_retriever import BM25

def test_bm25_retrieval():
    chunks = [
        {"text": "The quick brown fox jumps over the lazy dog.", "metadata": {"chunk_id": "c1"}},
        {"text": "Fast brown foxes are very clever animals.", "metadata": {"chunk_id": "c2"}},
        {"text": "A completely unrelated sentence about spaceships.", "metadata": {"chunk_id": "c3"}},
    ]
    
    bm25 = BM25()
    bm25.fit(chunks)
    
    results = bm25.get_top_n("brown fox", chunks, n=2)
    
    assert len(results) == 2
    assert "brown" in results[0]["text"].lower()
    
def test_bm25_empty():
    bm25 = BM25()
    bm25.fit([])
    results = bm25.get_top_n("query", [], n=2)
    assert len(results) == 0
