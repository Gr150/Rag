from typing import List, Dict, Any

class PromptTemplate:
    """
    Manages the prompt structure for the LLM to enforce citations.
    """
    
    SYSTEM_PROMPT = """You are a helpful assistant. Answer the user's question using ONLY the provided context. 
If the context does not contain the answer, say "I don't know based on the provided documents."

Every generated answer MUST include citations referencing the source document and chunk_id. 
Format citations inline like this: [source_name chunk_id].

Example output:
Refunds may be requested within 30 days of purchase [policy.pdf chunk_12]. We do not offer exchanges [faq.md chunk_4].
"""
    
    @staticmethod
    def format_context(documents: List[Dict[str, Any]]) -> str:
        """Formats retrieved chunks into a context string."""
        context_parts = []
        for i, doc in enumerate(documents):
            source = doc.get("metadata", {}).get("source", "unknown")
            chunk_id = doc.get("metadata", {}).get("chunk_id", f"chunk_{i}")
            text = doc.get("text", "")
            
            part = f"Document: {source} | Chunk: {chunk_id}\nContent: {text}\n"
            context_parts.append(part)
            
        return "\n".join(context_parts)
        
    @classmethod
    def build_prompt(cls, query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Builds the messages array for the OpenAI ChatCompletion API."""
        context_str = cls.format_context(documents)
        
        user_msg = f"Context information is below.\n---------------------\n{context_str}\n---------------------\nGiven the context information and not prior knowledge, answer the query.\nQuery: {query}\nAnswer:"
        
        return [
            {"role": "system", "content": cls.SYSTEM_PROMPT},
            {"role": "user", "content": user_msg}
        ]
