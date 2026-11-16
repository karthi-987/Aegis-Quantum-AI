"""
Explanation Engine Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines ExplanationEngine class, the primary orchestration interface for running
local/global explanations, batch datasets, caching, validation, logger tracking, and async support.
"""

import asyncio
import time
from typing import Dict, Any, List, Optional, Union, Callable, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.explainability.explanation_config import XAIConfig
from app.explainability.explanation_result import ExplanationResult
from app.explainability.explanation_registry import ExplanationRegistry
from app.explainability.explanation_cache import ExplanationCache
from app.explainability.explanation_validator import ExplanationValidator
from app.explainability.explanation_logger import ExplanationLogger
from app.explainability.xai_utils import to_numpy, to_tensor, rank_importance_scores, normalize_importance_scores
from app.core.logging import logger


class ExplanationEngine:
    """
    Primary Explainable AI Engine for Aegis Quantum AI.

    Coordinates explanation generation across models, datasets, single predictions,
    and batches with caching, validation, performance timing, and logger tracking.
    """

    def __init__(
        self,
        config: Optional[XAIConfig] = None,
        cache: Optional[ExplanationCache] = None,
        logger_inst: Optional[ExplanationLogger] = None,
    ):
        self.config = config or XAIConfig()
        self.cache = cache or ExplanationCache()
        self.logger = logger_inst or ExplanationLogger()
        self.validator = ExplanationValidator()
        self.cache_hits = 0
        self.cache_misses = 0

    def explain_prediction(
        self,
        model: Any,
        instance: Union[torch.Tensor, np.ndarray, List[float]],
        background_data: Optional[Union[torch.Tensor, np.ndarray]] = None,
        method: Optional[str] = None,
        config: Optional[XAIConfig] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> ExplanationResult:
        """
        Generates local explanation for a single prediction instance.

        Parameters
        ----------
        model : Any
        instance : Union[torch.Tensor, np.ndarray, List[float]]
        background_data : Optional[Union[torch.Tensor, np.ndarray]]
        method : Optional[str]
        config : Optional[XAIConfig]
        metadata : Optional[Dict[str, Any]]

        Returns
        -------
        ExplanationResult
        """
        cfg = config or self.config
        method_name = method or cfg.method
        metadata = metadata or {}
        start_time = time.perf_counter()

        req_id = self.logger.log_request(method=method_name, model_info=str(type(model).__name__))

        inst_np = to_numpy(instance)
        if inst_np.ndim == 1:
            inst_np = inst_np.reshape(1, -1)

        # Check Cache
        if cfg.cache_enabled:
            cache_key = self.cache.hash_input(model, inst_np, method_name)
            cached_result = self.cache.get(cache_key)
            if cached_result is not None:
                self.cache_hits += 1
                self.logger.log_cache_hit(req_id, cache_key)
                return cached_result
            self.cache_misses += 1
            self.logger.log_cache_miss(req_id, cache_key)

        # Get Model Prediction & Confidence
        pred_label, pred_prob, confidence = self._get_prediction_and_confidence(model, inst_np, cfg)

        # Execute Explainer from Registry or Fallback Gradient/Default
        importance_vec = self._execute_explainer(model, inst_np, background_data, method_name, **kwargs)

        # Post-process importance
        if cfg.absolute_importance:
            importance_vec = np.abs(importance_vec)

        norm_vec = importance_vec
        if cfg.normalize_importance:
            norm_vec = normalize_importance_scores(importance_vec)

        feat_names = metadata.get("feature_names", [f"feature_{i}" for i in range(len(importance_vec))])
        top_feats = rank_importance_scores(norm_vec, feature_names=feat_names)[: cfg.top_k_features]

        feat_imp_dict = {f: float(v) for f, v in zip(feat_names, importance_vec)}
        norm_imp_dict = {f: float(v) for f, v in zip(feat_names, norm_vec)}

        exec_time = time.perf_counter() - start_time

        result = ExplanationResult(
            prediction=pred_label,
            prediction_probability=pred_prob,
            confidence=confidence,
            class_label=str(pred_label),
            feature_importance=feat_imp_dict,
            normalized_importance=norm_imp_dict,
            top_features=top_feats,
            explanation_method=method_name,
            execution_time=exec_time,
            metadata=metadata,
            experiment_id=metadata.get("experiment_id"),
            model_version=metadata.get("model_version"),
            dataset_version=metadata.get("dataset_version"),
        )

        # Validation
        if cfg.validation_mode != "off":
            val_report = self.validator.validate(result, config=cfg)
            result.warnings.extend(val_report.warnings)
            result.errors.extend(val_report.errors)

        # Caching
        if cfg.cache_enabled:
            cache_key = self.cache.hash_input(model, inst_np, method_name)
            self.cache.put(cache_key, result)

        self.logger.log_execution(req_id, exec_time, success=len(result.errors) == 0)
        return result

    async def async_explain_prediction(
        self,
        model: Any,
        instance: Union[torch.Tensor, np.ndarray, List[float]],
        background_data: Optional[Union[torch.Tensor, np.ndarray]] = None,
        method: Optional[str] = None,
        config: Optional[XAIConfig] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> ExplanationResult:
        """Asynchronous coroutine wrapper for explain_prediction."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.explain_prediction(
                model=model,
                instance=instance,
                background_data=background_data,
                method=method,
                config=config,
                metadata=metadata,
                **kwargs,
            ),
        )

    def explain_batch(
        self,
        model: Any,
        batch_data: Union[DataLoader, torch.Tensor, np.ndarray],
        method: Optional[str] = None,
        config: Optional[XAIConfig] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> List[ExplanationResult]:
        """Generates explanations across a batch or DataLoader of instances."""
        cfg = config or self.config
        results = []

        if isinstance(batch_data, DataLoader):
            for batch in batch_data:
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                x_np = to_numpy(x)
                for i in range(x_np.shape[0]):
                    res = self.explain_prediction(model, x_np[i : i + 1], method=method, config=cfg, metadata=metadata, **kwargs)
                    results.append(res)
        else:
            batch_np = to_numpy(batch_data)
            if batch_np.ndim == 1:
                batch_np = batch_np.reshape(1, -1)
            for i in range(batch_np.shape[0]):
                res = self.explain_prediction(model, batch_np[i : i + 1], method=method, config=cfg, metadata=metadata, **kwargs)
                results.append(res)

        return results

    def explain_dataset(
        self,
        model: Any,
        dataset: Any,
        method: Optional[str] = None,
        config: Optional[XAIConfig] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> List[ExplanationResult]:
        """Alias wrapper for explaining an entire dataset."""
        return self.explain_batch(model, dataset, method=method, config=config, metadata=metadata, **kwargs)

    def explain_model(
        self,
        model: Any,
        sample_inputs: Union[DataLoader, torch.Tensor, np.ndarray],
        method: Optional[str] = None,
        config: Optional[XAIConfig] = None,
    ) -> ExplanationResult:
        """Computes global model-level aggregated feature importance explanation."""
        batch_results = self.explain_batch(model, sample_inputs, method=method, config=config)
        if not batch_results:
            return ExplanationResult(explanation_method=method or "global_model")

        # Aggregate feature importance
        all_feats = list(batch_results[0].feature_importance.keys())
        avg_imp = {
            f: float(np.mean([r.feature_importance.get(f, 0.0) for r in batch_results]))
            for f in all_feats
        }
        avg_norm = normalize_importance_scores(list(avg_imp.values()))
        norm_dict = {f: float(v) for f, v in zip(all_feats, avg_norm)}
        top_feats = rank_importance_scores(avg_norm, feature_names=all_feats)

        return ExplanationResult(
            prediction="global_aggregated",
            confidence=float(np.mean([r.confidence for r in batch_results])),
            feature_importance=avg_imp,
            normalized_importance=norm_dict,
            top_features=top_feats,
            explanation_method=method or "global_model",
            execution_time=sum(r.execution_time for r in batch_results),
            metadata={"num_samples_aggregated": len(batch_results)},
        )

    def explain_experiment(
        self,
        experiment_id: str,
        model: Any,
        dataset: Any,
        method: Optional[str] = None,
    ) -> ExplanationResult:
        """Explains model predictions associated with a specific experiment ID."""
        res = self.explain_model(model, dataset, method=method)
        res.experiment_id = experiment_id
        return res

    def compare_explanations(
        self,
        explanation_a: ExplanationResult,
        explanation_b: ExplanationResult,
    ) -> Dict[str, Any]:
        """Directly compares two ExplanationResult instances."""
        from app.explainability.explanation_comparator import ExplanationComparator

        return ExplanationComparator.compare_results(explanation_a, explanation_b)

    def generate_summaries(self, results: List[ExplanationResult]) -> Dict[str, Any]:
        """Generates statistical summary dictionary across multiple ExplanationResults."""
        from app.explainability.explanation_statistics import ExplanationStatistics

        return ExplanationStatistics.compute_batch_summary(results)

    def generate_reports(
        self,
        results: Union[ExplanationResult, List[ExplanationResult]],
        output_dir: str = "results/xai",
    ) -> Dict[str, str]:
        """Exports JSON, CSV, and summary reports for explanation results."""
        from app.explainability.explanation_serializer import ExplanationSerializer

        os.makedirs(output_dir, exist_ok=True)
        paths = {}
        if isinstance(results, ExplanationResult):
            paths["json"] = os.path.join(output_dir, "explanation.json")
            paths["csv"] = os.path.join(output_dir, "explanation.csv")
            ExplanationSerializer.export_json(results, paths["json"])
            results.to_csv(paths["csv"])
        else:
            paths["json"] = os.path.join(output_dir, "batch_explanations.json")
            ExplanationSerializer.export_batch_json(results, paths["json"])
        return paths

    def _get_prediction_and_confidence(self, model: Any, instance_np: np.ndarray, config: XAIConfig) -> Tuple[Any, Any, float]:
        """Utility to evaluate prediction and probability/confidence for an instance."""
        try:
            if isinstance(model, torch.nn.Module):
                model.eval()
                with torch.no_grad():
                    t_in = to_tensor(instance_np, device=config.device)
                    outputs = model(t_in)
                    if isinstance(outputs, (tuple, list)):
                        outputs = outputs[0]
                    if outputs.ndim > 1 and outputs.shape[1] > 1:
                        probs = torch.softmax(outputs, dim=-1).cpu().numpy().squeeze()
                        pred_class = int(np.argmax(probs))
                        confidence = float(np.max(probs))
                        return pred_class, probs, confidence
                    else:
                        val = float(outputs.cpu().numpy().squeeze())
                        return int(val > 0.5), val, abs(val - 0.5) * 2.0
            elif hasattr(model, "predict_proba"):
                probs = model.predict_proba(instance_np).squeeze()
                pred_class = int(np.argmax(probs))
                confidence = float(np.max(probs))
                return pred_class, probs, confidence
            elif hasattr(model, "predict"):
                pred = model.predict(instance_np).squeeze()
                return pred, pred, 1.0
        except Exception as e:
            logger.warning(f"Could not compute model prediction: {e}")
        return 0, 0.0, 1.0

    def _execute_explainer(
        self,
        model: Any,
        instance_np: np.ndarray,
        background_data: Optional[Union[torch.Tensor, np.ndarray]],
        method_name: str,
        **kwargs,
    ) -> np.ndarray:
        """Finds explainer in ExplanationRegistry or computes default gradient importance."""
        try:
            target = ExplanationRegistry.lookup(method_name)
            if hasattr(target, "explain_instance"):
                obj = target(model, background_data) if inspect_wants_bg(target) else target(model)
                res = obj.explain_instance(instance_np, **kwargs)
                if isinstance(res, np.ndarray):
                    return res.squeeze()
                elif isinstance(res, dict) and "importance" in res:
                    return np.array(res["importance"])
            elif callable(target):
                res = target(model, instance_np, background_data=background_data, **kwargs)
                if isinstance(res, np.ndarray):
                    return res.squeeze()
        except Exception as e:
            logger.debug(f"Registry explainer '{method_name}' not invoked: {e}. Using fallback gradient importance.")

        # Default Fallback: Gradient-based Saliency / Perturbation Importance
        return self._compute_fallback_importance(model, instance_np)

    def _compute_fallback_importance(self, model: Any, instance_np: np.ndarray) -> np.ndarray:
        """Fallback feature importance calculation using input gradients or finite differences."""
        if isinstance(model, torch.nn.Module):
            model.eval()
            t_in = torch.tensor(instance_np, dtype=torch.float32, requires_grad=True)
            output = model(t_in)
            if isinstance(output, (tuple, list)):
                output = output[0]
            loss = output.sum()
            loss.backward()
            if t_in.grad is not None:
                return np.abs(t_in.grad.cpu().numpy().squeeze())

        # Perturbation fallback
        num_features = instance_np.shape[1]
        importance = np.zeros(num_features, dtype=np.float32)
        base_pred, _, _ = self._get_prediction_and_confidence(model, instance_np, self.config)

        for i in range(num_features):
            perturbed = instance_np.copy()
            perturbed[0, i] += 0.1
            p_pred, _, _ = self._get_prediction_and_confidence(model, perturbed, self.config)
            importance[i] = abs(base_pred - p_pred) if isinstance(base_pred, (int, float)) else 0.05

        return importance


def inspect_wants_bg(target: Type) -> bool:
    """Helper checking if class __init__ accepts background_data parameter."""
    try:
        sig = inspect.signature(target.__init__)
        return "background_data" in sig.parameters or "bg_data" in sig.parameters
    except Exception:
        return False
