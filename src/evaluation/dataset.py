import json
from typing import List, Dict, Any
import os

from src.config import settings

class EvaluationDatasetLoader:
    """
    Loads ground-truth datasets for RAGAS evaluation.
    """
    @staticmethod
    def load(file_name: str = "eval_dataset.json") -> List[Dict[str, Any]]:
        path = os.path.join(settings.data_dir, file_name)
        if not os.path.exists(path):
            return []
            
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
            
    @staticmethod
    def create_dummy_dataset(file_name: str = "eval_dataset.json"):
        """Creates a small dummy dataset for testing if none exists."""
        path = os.path.join(settings.data_dir, file_name)
        if os.path.exists(path):
            return
            
        dummy_data = [
            {
                "question": "What is the refund policy?",
                "ground_truth": "Refunds can be requested within 30 days of purchase.",
                "contexts": ["The company offers a generous 30-day refund policy for all unused products."],
                "answer": "" # To be filled by pipeline during eval
            }
        ]
        
        os.makedirs(settings.data_dir, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(dummy_data, f, indent=4)
