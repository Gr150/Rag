from typing import List, Dict, Any
from openai import OpenAI
from src.generation.prompt_template import PromptTemplate
from src.generation.citations import CitationFormatter
from src.config import settings
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class AnswerGenerator:
    """
    Generates answers using OpenAI's API based on retrieved context.
    """
    
    def __init__(self):
        self.api_key = settings.openai_api_key
        if not self.api_key:
            logger.warning("OPENAI_API_KEY is not set. Generation will fail.")
        self.client = OpenAI(api_key=self.api_key)
        self.model = settings.llm_model

    def generate(self, query: str, context_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generates an answer from context and returns response payload.
        """
        logger.info(f"Generating answer using {self.model} with {len(context_docs)} chunks of context.")
        
        messages = PromptTemplate.build_prompt(query, context_docs)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.0,  # Ensure deterministic, grounded answers
            )
            
            raw_answer = response.choices[0].message.content
            
            # Extract formatted citations for structured payload
            _, citations_found = CitationFormatter.extract_citations(raw_answer)
            
            return {
                "answer": raw_answer,
                "citations": citations_found,
                "context_used": [
                    {
                        "source": d["metadata"].get("source"),
                        "chunk_id": d["metadata"].get("chunk_id"),
                        "text": d["text"]
                    } for d in context_docs
                ]
            }
            
        except Exception as e:
            logger.error(f"Failed to generate answer via OpenAI API: {e}")
            raise
