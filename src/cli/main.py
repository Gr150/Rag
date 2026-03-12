import argparse
import sys
import os

# Ensure src namespace works directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.ingestion.ingest_pipeline import IngestionPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.reranking.cross_encoder import Reranker
from src.generation.generator import AnswerGenerator
from src.api.fastapi_app import app
import uvicorn
from src.config import settings

def ingest(args):
    print(f"Starting ingestion on directory: {args.dir}")
    # Temporarily override settings if a custom data directory is supplied
    settings.data_dir = args.dir
    pipeline = IngestionPipeline()
    pipeline.run()

def query(args):
    print(f"Querying: {args.question}")
    
    retriever = HybridRetriever()
    reranker = Reranker()
    generator = AnswerGenerator()
    
    docs = retriever.retrieve(args.question, top_k=20)
    reranked = reranker.rerank(args.question, docs, top_k=5)
    
    response = generator.generate(args.question, reranked)
    
    print("\n--- Answer ---")
    print(response["answer"])
    
    print("\n--- Sources ---")
    for citation in response["citations"]:
        print(f" - {citation}")

def serve(args):
    print(f"Starting API Server on {settings.host}:{settings.port}")
    uvicorn.run("src.api.fastapi_app:app", host=settings.host, port=settings.port, reload=True)

def evaluate(args):
    from scripts.run_eval import run_evaluation_pipeline
    print("Running Ragas Evaluation Pipeline...")
    run_evaluation_pipeline()

def ui(args):
    import subprocess
    ui_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../ui/app.py'))
    print(f"Launching Streamlit UI from {ui_path}...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", ui_path])

def main():
    parser = argparse.ArgumentParser(description="Ask My Docs - Production RAG CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Ingest command
    parser_ingest = subparsers.add_parser("ingest", help="Ingest documents from a directory")
    parser_ingest.add_argument("dir", type=str, nargs='?', default=settings.data_dir, help="Directory containing documents")
    parser_ingest.set_defaults(func=ingest)

    # Query command
    parser_query = subparsers.add_parser("query", help="Ask a question against the ingested documents")
    parser_query.add_argument("question", type=str, help="The question to ask")
    parser_query.set_defaults(func=query)

    # Serve command
    parser_serve = subparsers.add_parser("serve", help="Run the FastAPI backend")
    parser_serve.set_defaults(func=serve)

    # Evaluate command
    parser_evaluate = subparsers.add_parser("evaluate", help="Run the Evaluation pipeline")
    parser_evaluate.set_defaults(func=evaluate)

    # UI command
    parser_ui = subparsers.add_parser("ui", help="Launch the Streamlit Web Interface")
    parser_ui.set_defaults(func=ui)

    args = parser.parse_args()

    if "func" in args:
        args.func(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
