#!/usr/bin/env python3
import sys
import os

# Add root project path to PYTHONPATH allowing imports like `src.config`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ingestion.ingest_pipeline import IngestionPipeline

if __name__ == "__main__":
    pipeline = IngestionPipeline()
    pipeline.run()
