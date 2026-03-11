import pytest
from src.generation.prompt_template import PromptTemplate
from src.generation.citations import CitationFormatter

def test_prompt_formatting():
    docs = [
        {"text": "Info A", "metadata": {"source": "f1.txt", "chunk_id": "chunk_0"}},
        {"text": "Info B", "metadata": {"source": "f2.txt", "chunk_id": "chunk_1"}}
    ]
    
    context = PromptTemplate.format_context(docs)
    assert "f1.txt" in context
    assert "chunk_0" in context
    assert "Info A" in context
    
    messages = PromptTemplate.build_prompt("What is Info?", docs)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"

def test_citation_extraction():
    answer = "Here is the answer [doc.pdf chunk_12]. It is quite clear [file.txt chunk_3]."
    clean, citations = CitationFormatter.extract_citations(answer)
    
    assert len(citations) == 2
    assert citations[0] == "[doc.pdf chunk_12]"
    assert citations[1] == "[file.txt chunk_3]"
