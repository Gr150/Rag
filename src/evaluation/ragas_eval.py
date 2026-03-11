import os
from typing import Dict, Any

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

from src.evaluation.dataset import EvaluationDatasetLoader
from src.retrieval.hybrid_retriever import HybridRetriever
from src.reranking.cross_encoder import Reranker
from src.generation.generator import AnswerGenerator
from src.config import settings
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class RagasEvaluator:
    """
    Evaluates the current RAG pipeline using Ragas metrics.
    """
    
    EXPECTED_THRESHOLDS = {
        "faithfulness": 0.80,
        "answer_relevancy": 0.75,
        "context_precision": 0.70,
        "context_recall": 0.75
    }

    def __init__(self):
        self.retriever = HybridRetriever()
        self.reranker = Reranker()
        self.generator = AnswerGenerator()

    def generate_answers(self, eval_data: list) -> list:
        """Runs the eval dataset through the pipeline to generate answers."""
        results = []
        
        for item in eval_data:
            question = item["question"]
            
            docs = self.retriever.retrieve(question, top_k=20)
            reranked = self.reranker.rerank(question, docs, top_k=5)
            
            response = self.generator.generate(question, reranked)
            
            contexts = [d["text"] for d in reranked]
            
            results.append({
                "question": question,
                "answer": response["answer"],
                "contexts": contexts,
                "ground_truth": item["ground_truth"]
            })
            
        return results

    def run_evaluation(self) -> Dict[str, Any]:
        """Runs full eval loop and prints results."""
        EvaluationDatasetLoader.create_dummy_dataset()
        data = EvaluationDatasetLoader.load()
        
        if not data:
            logger.error("No evaluation data found.")
            return {}
            
        logger.info(f"Generating answers for {len(data)} evaluation questions...")
        generated_data = self.generate_answers(data)
        
        dataset = Dataset.from_list(generated_data)
        
        logger.info("Running Ragas Evaluation...")
        
        # Override openai key check specifically for Ragas if missing in its env scope
        os.environ["OPENAI_API_KEY"] = settings.openai_api_key
        
        try:
            result = evaluate(
                dataset,
                metrics=[
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall
                ]
            )
        except Exception as e:
            logger.error(f"Ragas evaluation failed: {e}")
            return {}
            
        # Parse output properly avoiding Series conversion issues common with older ragas versions
        metrics = {}
        for metric_name, value in result.items():
            metrics[metric_name] = float(value)
            
        self._print_and_verify(metrics)
        return dict(metrics)

    def _print_and_verify(self, metrics: Dict[str, float]):
        logger.info("\n=== Ragas Evaluation Results ===")
        all_passed = True
        
        for name, score in metrics.items():
            threshold = self.EXPECTED_THRESHOLDS.get(name, 0.0)
            status = "PASS" if score >= threshold else "FAIL"
            if status == "FAIL":
                all_passed = False
                
            logger.info(f"{name:20}: {score:.4f} (Threshold: {threshold:.2f}) [{status}]")
            
        if not all_passed:
            logger.error("\nEvaluation FAILED. Some metrics are below thresholds.")
        else:
            logger.info("\nEvaluation PASSED. All metrics exceed thresholds.")
