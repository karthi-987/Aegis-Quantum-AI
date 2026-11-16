"""
SHAP Explainer Interface Module for Aegis Quantum AI (Task 7.2).

Defines SHAPExplainer as the primary user-facing entry point for computing local/global
SHAP explanations, batching datasets, generating reports, and visual artifacts.
"""

import os
from typing import Dict, Any, List, Optional, Union
import numpy as np
import torch
from torch.utils.data import DataLoader

from app.explainability.explanation_result import ExplanationResult
from app.explainability.shap.shap_config import SHAPConfig
from app.explainability.shap.shap_engine import SHAPEngine
from app.explainability.shap.shap_visualizer import SHAPVisualizer
from app.explainability.shap.shap_report import SHAPReportGenerator
from app.explainability.shap.shap_cache import SHAPCache
from app.explainability.shap.shap_utils import SHAPUtils
from app.explainability.xai_utils import to_numpy, normalize_importance_scores, rank_importance_scores
from app.core.logging import logger


class SHAPExplainer:
    """
    High-Level SHAP Explanation Interface for Aegis Quantum AI Models.

    Supports automatic explainer selection, batch explanations, dataset explanations,
    global feature attributions, publication figure generation, and report exports.
    """

    def __init__(
        self,
        model: Optional[Any] = None,
        background_data: Optional[Union[torch.Tensor, np.ndarray]] = None,
        config: Optional[SHAPConfig] = None,
        cache: Optional[SHAPCache] = None,
    ):
        self.model = model
        self.background_data = background_data
        self.config = config or SHAPConfig()
        self.engine = SHAPEngine(config=self.config, cache=cache)
        self.cache = self.engine.cache

    def explain_prediction(
        self,
        instance: Union[torch.Tensor, np.ndarray, List[float]],
        model: Optional[Any] = None,
        background_data: Optional[Union[torch.Tensor, np.ndarray]] = None,
        config: Optional[SHAPConfig] = None,
        output_dir: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> ExplanationResult:
        """
        Computes SHAP explanation for a single prediction instance.

        Parameters
        ----------
        instance : Union[torch.Tensor, np.ndarray, List[float]]
        model : Optional[Any]
        background_data : Optional[Union[torch.Tensor, np.ndarray]]
        config : Optional[SHAPConfig]
        output_dir : Optional[str]
        metadata : Optional[Dict[str, Any]]

        Returns
        -------
        ExplanationResult
        """
        target_model = model or self.model
        if target_model is None:
            raise ValueError("Model instance must be provided to explain_prediction.")

        target_bg = background_data if background_data is not None else self.background_data
        cfg = (config or self.config).copy(output_dir=output_dir) if output_dir else (config or self.config)

        # Execute Engine
        result = self.engine.compute_explanation(
            model=target_model,
            instance=instance,
            background_data=target_bg,
            config=cfg,
            metadata=metadata,
            **kwargs,
        )

        # Generate Visualizations & Reports if enabled
        if cfg.visualization_enabled or cfg.export_formats:
            out_dir = cfg.output_dir
            os.makedirs(out_dir, exist_ok=True)

            inst_np = to_numpy(instance)
            if inst_np.ndim == 1:
                inst_np = inst_np.reshape(1, -1)

            expected_v = result.metadata.get("expected_value", 0.5)
            shap_values = result.shap_summary.get("shap_values", np.array([]))

            plot_paths = SHAPVisualizer.generate_all_plots(
                expected_value=expected_v,
                shap_values=shap_values,
                features=inst_np,
                feature_names=metadata.get("feature_names") if metadata else None,
                output_dir=out_dir,
                top_k=cfg.top_k_features,
            )
            result.visualization_paths = list(plot_paths.values())

            report_paths = SHAPReportGenerator.generate_all_reports(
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
        background_data: Optional[Union[torch.Tensor, np.ndarray]] = None,
        config: Optional[SHAPConfig] = None,
        output_dir: Optional[str] = None,
        **kwargs,
    ) -> List[ExplanationResult]:
        """Generates SHAP explanations across a batch or DataLoader of instances."""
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
                        background_data=background_data,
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
                    background_data=background_data,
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
        background_data: Optional[Union[torch.Tensor, np.ndarray]] = None,
        config: Optional[SHAPConfig] = None,
        output_dir: Optional[str] = None,
        **kwargs,
    ) -> List[ExplanationResult]:
        """Alias wrapper for explaining an entire dataset."""
        return self.explain_batch(
            batch_data=dataset,
            model=model,
            background_data=background_data,
            config=config,
            output_dir=output_dir,
            **kwargs,
        )

    def explain_model(
        self,
        sample_data: Union[DataLoader, torch.Tensor, np.ndarray],
        model: Optional[Any] = None,
        background_data: Optional[Union[torch.Tensor, np.ndarray]] = None,
        config: Optional[SHAPConfig] = None,
        output_dir: Optional[str] = None,
    ) -> ExplanationResult:
        """Computes global model-level aggregated SHAP feature importance."""
        batch_results = self.explain_batch(
            batch_data=sample_data,
            model=model,
            background_data=background_data,
            config=config,
            output_dir=output_dir,
        )

        if not batch_results:
            return ExplanationResult(explanation_method="shap_global")

        all_feats = list(batch_results[0].feature_importance.keys())
        avg_imp = {
            f: float(np.mean([r.feature_importance.get(f, 0.0) for r in batch_results]))
            for f in all_feats
        }
        norm_scores = normalize_importance_scores(list(avg_imp.values()))
        norm_dict = {f: float(v) for f, v in zip(all_feats, norm_scores)}
        top_feats = rank_importance_scores(norm_scores, feature_names=all_feats)

        return ExplanationResult(
            prediction="shap_global_aggregated",
            confidence=float(np.mean([r.confidence for r in batch_results])),
            feature_importance=avg_imp,
            normalized_importance=norm_dict,
            top_features=top_feats,
            explanation_method="shap_global",
            execution_time=sum(r.execution_time for r in batch_results),
            metadata={"num_samples_aggregated": len(batch_results)},
        )

    def explain_experiment(
        self,
        experiment_id: str,
        sample_data: Union[DataLoader, torch.Tensor, np.ndarray],
        model: Optional[Any] = None,
        background_data: Optional[Union[torch.Tensor, np.ndarray]] = None,
    ) -> ExplanationResult:
        """Explains model associated with a specific experiment ID."""
        res = self.explain_model(sample_data=sample_data, model=model, background_data=background_data)
        res.experiment_id = experiment_id
        return res
