from typing import List, Dict, Any
import math
from collections import Counter

class BM25:
    """
    A simple Python implementation of BM25.
    Instead of relying on the 'rank_bm25' library which can be tricky to serialize
    or update dynamically, we provide a robust internal implementation specifically 
    tailored to our chunks.
    """

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        
        self.doc_len = []
        self.doc_freqs = []
        self.idf = {}
        self.avgdl = 0
        self.vocab = set()
        self.chunks = []
        self.corpus_size = 0

    def fit(self, chunks: List[Dict[str, Any]]):
        """Builds index from chunks."""
        self.chunks = chunks
        self.corpus_size = len(chunks)
        
        if self.corpus_size == 0:
            return
            
        nd = {}  # term -> number of documents containing term
        num_doc = 0
        
        for chunk in chunks:
            text = chunk.get("text", "").lower()
            tokens = text.split()
            
            self.doc_len.append(len(tokens))
            num_doc += len(tokens)
            
            freq = Counter(tokens)
            self.doc_freqs.append(freq)
            
            for word, count in freq.items():
                if word not in nd:
                    nd[word] = 0
                nd[word] += 1
                self.vocab.add(word)

        self.avgdl = num_doc / self.corpus_size
        
        # Calculate IDF
        for word, freq in nd.items():
            # BM25 IDF formula
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def get_scores(self, query: str) -> List[float]:
        """Calculates BM25 scores for a given query over all documents."""
        query_tokens = query.lower().split()
        scores = [0.0] * self.corpus_size
        
        for index, doc_freq in enumerate(self.doc_freqs):
            score = 0.0
            doc_len = self.doc_len[index]
            for token in query_tokens:
                if token not in doc_freq:
                    continue
                
                freq = doc_freq[token]
                numerator = self.idf[token] * freq * (self.k1 + 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                score += (numerator / denominator)
            scores[index] = score
            
        return scores

    def get_top_n(self, query: str, chunks: List[Dict[str, Any]], n=20) -> List[Dict[str, Any]]:
        """Returns the top N scoring chunks."""
        scores = self.get_scores(query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                result = dict(chunks[idx])
                result['score'] = scores[idx]
                results.append(result)
        return results
