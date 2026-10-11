"""Unified Python API for DuiZhang."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .core.config import Config
from .core.ollama_client import OllamaClient
from .evaluator.evaluator import CoupletEvaluator
from .evaluator.metrics import RuleBasedMetrics
from .pdf_rag.pipeline import PDFRAGPipeline


@dataclass
class ToolResult:
    """Standard result object for all DuiZhang operations."""
    success: bool
    data: Any = None
    error: str = None
    metrics: Dict[str, float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "metrics": self.metrics,
        }


def evaluate_couplet(
    input_line: str,
    expected: str,
    generated: str,
    config: Config | None = None,
) -> ToolResult:
    """Evaluate a single couplet generation result.

    Args:
        input_line: The input couplet line (upper or lower).
        expected: The expected matching line.
        generated: The model-generated line.
        config: Optional configuration.

    Returns:
        ToolResult with evaluation metrics.
    """
    try:
        rule_metrics = RuleBasedMetrics.compute_all(input_line, expected, generated)
        base_metrics = RuleBasedMetrics.compute_base(input_line, expected, generated)
        all_metrics = {**rule_metrics, **base_metrics}
        return ToolResult(success=True, data=generated, metrics=all_metrics)
    except Exception as e:
        return ToolResult(success=False, error=str(e))


def index_documents(
    pdf_paths: List[str],
    config: Config | None = None,
    force_rebuild: bool = False,
) -> ToolResult:
    """Index PDF documents into knowledge bases.

    Args:
        pdf_paths: List of PDF file paths to index.
        config: Optional configuration.
        force_rebuild: Whether to force rebuild existing knowledge bases.

    Returns:
        ToolResult with indexing results.
    """
    try:
        pipeline = PDFRAGPipeline(config)
        results = []
        for pdf_path in pdf_paths:
            vectordb, doc_name = pipeline._kb_builder.build(pdf_path, force_rebuild=force_rebuild)
            summary = pipeline._summarizer.generate(vectordb, doc_name, force_rebuild)
            results.append({"name": doc_name, "summary": summary})
        return ToolResult(success=True, data=results)
    except Exception as e:
        return ToolResult(success=False, error=str(e))
