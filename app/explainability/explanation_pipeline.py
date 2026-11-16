"""
Explanation Pipeline Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines ExplanationPipeline for high-level sequential orchestration:
Prediction -> Validation -> Cache Lookup -> Explanation Generation -> Validation -> Statistics -> Serialization -> Storage -> Export.
"""

from typing import Dict, Any, List, Optional, Union
import numpy as np

from app.explainability.explanation_config import XAIConfig
from app.explainability.explanation_result import ExplanationResult
from app.explainability.explanation_engine import ExplanationEngine
from app.explainability.explanation_validator import ExplanationValidator
from app.explainability.explanation_serializer import ExplanationSerializer
from app.explainability.explanation_statistics import ExplanationStatistics
from app.explainability.explanation_logger import ExplanationLogger
from app.explainability.explanation_cache import ExplanationCache
from app.core.logging import logger


class ExplanationPipeline:
    """
    End-to-End Orchestrator Pipeline for XAI Workflows.

    Sequences: Input Verification -> Cache Lookup -> Engine Execution -> Output Validation ->
    Statistical Summary -> Artifact Serialization & Export -> Return ExplanationResult.
    """

    def __init__(
        self,
        config: Optional[XAIConfig] = None,
        engine: Optional[ExplanationEngine] = None,
        cache: Optional[ExplanationCache] = None,
        logger_inst: Optional[ExplanationLogger] = None,
    ):
        self.config = config or XAIConfig()
        self.engine = engine or ExplanationEngine(config=self.config, cache=cache, logger_inst=logger_inst)
        self.cache = self.engine.cache
        self.logger = self.engine.logger
        self.validator = ExplanationValidator()

    def run(
        self,
        model: Any,
        input_data: Any,
        background_data: Optional[Any] = None,
        method: Optional[str] = None,
        output_dir: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> ExplanationResult:
        """
        Executes full explanation lifecycle pipeline.

        Parameters
        ----------
        model : Any
        input_data : Any
        background_data : Optional[Any]
        method : Optional[str]
        output_dir : Optional[str]
        metadata : Optional[Dict[str, Any]]

        Returns
        -------
        ExplanationResult
        """
        cfg = self.config.copy(output_dir=output_dir) if output_dir else self.config
        method_name = method or cfg.method

        # 1 & 2 & 3 & 4. Engine handles Prediction, Validation, Cache Lookup, and Generation
        result = self.engine.explain_prediction(
            model=model,
            instance=input_data,
            background_data=background_data,
            method=method_name,
            config=cfg,
            metadata=metadata,
            **kwargs,
        )

        # 5. Validate Explanation
        if cfg.validation_mode != "off":
            val_report = self.validator.validate(result, config=cfg)
            result.warnings.extend(val_report.warnings)
            result.errors.extend(val_report.errors)

        # 6. Compute Statistics
        stats_dict = ExplanationStatistics.compute_summary(result, top_k=cfg.top_k_features)
        result.metadata["statistics"] = stats_dict

        # 7 & 8 & 9. Serialize, Store & Export Artifacts
        if cfg.visualization_enabled or cfg.export_formats:
            out_path = cfg.output_dir
            if "json" in cfg.export_formats:
                ExplanationSerializer.export_json(result, f"{out_path}/explanation.json", pretty=True)
            if "csv" in cfg.export_formats:
                ExplanationSerializer.export_csv(result, f"{out_path}/explanation.csv")
            if "markdown" in cfg.export_formats or "md" in cfg.export_formats:
                ExplanationSerializer.export_markdown(result, f"{out_path}/explanation.md")
            if "html" in cfg.export_formats:
                ExplanationSerializer.export_html(result, f"{out_path}/explanation.html")

        # Log Stats
        req_id = self.logger.history[-1]["request_id"] if self.logger.history else "pipeline"
        self.logger.log_statistics(req_id, stats_dict)

        return result

    def execute_batch(
        self,
        model: Any,
        batch_data: Any,
        method: Optional[str] = None,
        output_dir: Optional[str] = None,
        **kwargs,
    ) -> List[ExplanationResult]:
        """Executes pipeline over a batch or dataset."""
        results = self.engine.explain_batch(model, batch_data, method=method, config=self.config, **kwargs)
        if output_dir:
            self.engine.generate_reports(results, output_dir=output_dir)
        return results
