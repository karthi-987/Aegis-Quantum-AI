"""
LIME Explainer Interface Module for Aegis Quantum AI (Task 7.3).

Defines LIMEExplainer as the primary user-facing entry point for computing local LIME attributions,
batching datasets, generating reports, and visual artifacts.
"""

import os
from typing import Dict, Any, List, Optional, Union
import numpy as np
import torch
from torch.utils.data import DataLoader

from app.explainability.explanation_result import ExplanationResult
from app.explainability.lime.lime_config import LIMEConfig
from app.explainability.lime.lime_engine import LIMEEngine
from app.explainability.lime.lime_visualizer import LIMEVisualizer
from app.explainability.lime.lime_report import LIMEReportGenerator
from app.explainability.lime.lime_cache import LIMECache
from app.explainability.lime.lime_utils import LIMEUtils
from app.explainability.xai_utils import to_numpy, normalize_importance_scores, rank_importance_scores


class LIMEExplainer:
    """
    High-Level LIME Explanation Interface for Aegis Quantum AI Models.

    Supports local prediction explanations, batch processing, dataset explanations,
    global coefficient aggregations, publication figure generation, and report exports.
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        config: Optional[LIMEConfig] = None,
        cache: Optional[LIMECache] = None,
    ):
        self.model = model
        self.config = config or LIMEConfig()
        self.engine = LIMEEngine(config=self.config, cache=cache)
        self.cache = self.engine.cache

    def explain_prediction(
        self,
        instance: Union[torch.Tensor, np.ndarray, List[float]],
        model: Optional[Any] = None,
        config: Optional[LIMEConfig] = None,
        output_dir: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> ExplanationResult:
        """
        Computes LIME explanation for a single prediction instance.

        Parameters
        ----------
        instance : Union[torch.Tensor, np.ndarray, List[float]]
        model : Optional[Any]
        config : Optional[LIMEConfig]
        output_dir : Optional[str]
        metadata : Optional[Dict[str, Any]]

        Returns
        -------
        ExplanationResult
        """
        target_model = model or self.model
        if target_model is None:
            raise ValueError("Model instance must be provided to explain_prediction.")

        cfg = (config or self.config).copy(output_dir=output_dir) if output_dir else (config or self.config)

        # Execute Engine
        result = self.engine.compute_explanation(
            model=target_model,
            instance=instance,
            config=cfg,
            metadata=metadata,
            **kwargs,
        )

        # Generate Visualizations & Reports if enabled
        if cfg.visualization_enabled or cfg.export_formats:
            out_dir = cfg.output_dir
            os.makedirs(out_dir, exist_ok=True)

            dists = np.array(result.metadata.get("distances", [1.0]))
            wts = np.array(result.metadata.get("weights", [1.0]))

            plot_paths = LIMEVisualizer.generate_all_plots(
                coefficients=result.feature_importance,
                distances=dists,
                weights=wts,
                feature_names=metadata.get("feature_names") if metadata else None,
                output_dir=out_dir,
                top_k=cfg.top_k_features,
            )
            result.visualization_paths = list(plot_paths.values())

            report_paths = LIMEReportGenerator.generate_all_reports(
                result=result,
                stats_dict=result.metadata.get("statistics"),
                config=cfg,
                output_dir=out_dir,
            )
            result.generated_reports = report_paths

        return result

    def explain_batch(
        self,
        batch_data: Union[DataLoader, torch.Tensor, np.ndarray],
        model: Optional[Any] = None,
        config: Optional[LIMEConfig] = None,
        output_dir: Optional[str] = None,
        **kwargs,
    ) -> List[ExplanationResult]:
        """Generates LIME explanations across a batch or DataLoader of instances."""
        target_model = model or self.model
        if target_model is None:
            raise ValueError("Model instance must be provided to explain_batch.")

        cfg = config or self.config
        results = []

        if isinstance(batch_data, DataLoader):
            for batch in batch_data:
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                x_np = to_numpy(x)
                for i in range(x_np.shape[0]):
                    res = self.explain_prediction(
                        instance=x_np[i : i + 1],
                        model=target_model,
                        config=cfg,
                        output_dir=output_dir,
                        **kwargs,
                    )
                    results.append(res)
        else:
            batch_np = to_numpy(batch_data)
            if batch_np.ndim == 1:
                batch_np = batch_np.reshape(1, -1)
            for i in range(batch_np.shape[0]):
                res = self.explain_prediction(
                    instance=batch_np[i : i + 1],
                    model=target_model,
                    config=cfg,
                    output_dir=output_dir,
                    **kwargs,
                )
                results.append(res)

        return results

    def explain_dataset(
        self,
        dataset: Any,
        model: Optional[Any] = None,
        config: Optional[LIMEConfig] = None,
        output_dir: Optional[str] = None,
        **kwargs,
    ) -> List[ExplanationResult]:
        """Alias wrapper for explaining an entire dataset."""
        return self.explain_batch(
            batch_data=dataset,
            model=model,
            config=config,
            output_dir=output_dir,
            **kwargs,
        )

    def explain_model(
        self,
        sample_data: Union[DataLoader, torch.Tensor, np.ndarray],
        model: Optional[Any] = None,
        config: Optional[LIMEConfig] = None,
        output_dir: Optional[str] = None,
    ) -> ExplanationResult:
        """Computes global model-level aggregated LIME feature coefficients."""
        batch_results = self.explain_batch(
            batch_data=sample_data,
            model=model,
            config=config,
            output_dir=output_dir,
        )

        if not batch_results:
            return ExplanationResult(explanation_method="lime_global")

        all_feats = list(batch_results[0].feature_importance.keys())
        avg_imp = {
            f: float(np.mean([r.feature_importance.get(f, 0.0) for r in batch_results]))
            for f in all_feats
        }
        abs_coeffs = np.abs(list(avg_imp.values()))
        norm_scores = normalize_importance_scores(abs_coeffs)
        norm_dict = {f: float(v) for f, v in zip(all_feats, norm_scores)}
        top_feats = rank_importance_scores(norm_scores, feature_names=all_feats)

        return ExplanationResult(
            prediction="lime_global_aggregated",
            confidence=float(np.mean([r.confidence for r in batch_results])),
            feature_importance=avg_imp,
            normalized_importance=norm_dict,
            top_features=top_feats,
            explanation_method="lime_global",
            execution_time=sum(r.execution_time for r in batch_results),
            metadata={"num_samples_aggregated": len(batch_results)},
        )

    def explain_experiment(
        self,
        experiment_id: str,
        sample_data: Union[DataLoader, torch.Tensor, np.ndarray],
        model: Optional[Any] = None,
    ) -> ExplanationResult:
        """Explains model associated with a specific experiment ID."""
        res = self.explain_model(sample_data=sample_data, model=model)
        res.experiment_id = experiment_id
        return res
