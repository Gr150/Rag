import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.evaluation.ragas_eval import RagasEvaluator

def run_evaluation_pipeline():
    evaluator = RagasEvaluator()
    evaluator.run_evaluation()

if __name__ == "__main__":
    run_evaluation_pipeline()
