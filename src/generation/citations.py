import re
from typing import List, Dict, Any, Tuple

class CitationFormatter:
    """
    Validates and formats citations extracted from the LLM output.
    """
    
    @staticmethod
    def extract_citations(answer: str) -> Tuple[str, List[str]]:
        """
        Extracts citations from the text format [source chunk_id] 
        and returns the clean text and a list of citations found.
        """
        # Matches patterns like [doc.pdf chunk_1]
        pattern = r'\[(.*?) (chunk_\d+)\]'
        
        citations = []
        for match in re.finditer(pattern, answer):
            source = match.group(1)
            chunk_id = match.group(2)
            citations.append(f"[{source} {chunk_id}]")
            
        return answer, citations
