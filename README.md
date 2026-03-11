# Ask My Docs - Production RAG System

A modern, enterprise-grade Retrieval Augmented Generation (RAG) system utilizing hybrid retrieval, Reciprocal Rank Fusion (RRF), cross-encoder reranking, and automated evaluation with RAGAS.

## Project Overview
"Ask My Docs" allows users to ingest local documents (PDF, Markdown, TXT) and query them. It's built for accuracy and traceability, strictly enforcing citations in its generative outputs and leveraging advanced retrieval strategies to find the best possible context before generation.

## Features
- **Intelligent Ingestion:** Token-aware chunking with `tiktoken` and local embeddings via `BAAI/bge-small-en`.
- **Hybrid Retrieval:** Merges Keyword search (BM25) and Semantic search (Qdrant) using Reciprocal Rank Fusion.
- **Cross-Encoder Reranking:** Re-scores retrieved context using `BAAI/bge-reranker-base` to surface the most relevant chunks.
- **Citation Enforcement:** Strict prompting ensures the generated answer cites the specific document and chunk ID.
- **Built-in Evaluation:** Automated evaluation script using RAGAS to measure Faithfulness and Answer Relevancy.
- **Dual Interface:** Provides both a CLI tool and a FastAPI web service.

## Architecture Diagram
```
[Documents] -> (Ingestion Pipeline) -> Token Chunks -> (Embeddings) -> [Vector DB (Qdrant)]
                                                      \-> [BM25 Index]

[User Query] -> (Hybrid Retriever) -> BM25 + Qdrant -> (RRF Fusion top 20) -> (Cross-Encoder Reranker top 5)
             -> (Context + Query) -> [OpenAI API] -> (Answer w/ Citations)
```

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd ask-my-docs-rag
   ```

2. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Configure Environment:**
   Copy the example environment file and add your OpenAI API Key.
   ```bash
   cp .env.example .env
   # Edit .env and set OPENAI_API_KEY
   ```

## Usage

### Ingesting Documents
Place your `.pdf`, `.txt`, or `.md` files in the `data/` directory (or provide a custom path).
```bash
# Using Python script directly
python scripts/ingest_docs.py

# Using the CLI entrypoint
python src/cli/main.py ingest ./data
```

### Querying
```bash
python src/cli/main.py query "What is the refund policy?"
```
*Expected Output:*
> Answer: Refunds may be requested within 30 days...
> Sources:
>  - [policy.pdf chunk_3]

### Starting the API Server
```bash
python src/cli/main.py serve
```
Access the interactive Swagger documentation at `http://localhost:8000/docs`.

### Running Evaluations
You can evaluate the pipeline's generation capability using the embedded RAGAS integration.
Ensure there is an `eval_dataset.json` in the `data/` folder, or the script will generate a dummy one.
```bash
python src/cli/main.py evaluate
```
This will print out scores for Faithfulness, Relevance, Precision, and Recall against expected thresholds.

## Testing
Run the pytest suite to test chunking logic, custom BM25 logic, and prompt configuration:
```bash
pytest tests/ -v
```

## Future Improvements
- **Persistent BM25:** Move from pickle-backed BM25 to a dedicated full-text search engine (e.g., Elasticsearch) for horizontal scaling.
- **Async Processing:** Enhance FastAPI endpoints with Celery to decouple ingestion from the web request.
- **Deterministic IDs:** Implement consistent hashing on document chunks to prevent duplicates during repeated ingestions.
