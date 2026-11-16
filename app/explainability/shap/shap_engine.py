"""
SHAP Engine Module for Aegis Quantum AI (Task 7.2).

Defines SHAPEngine execution coordinator responsible for baseline selection, SHAP value computation,
normalization, ranking, performance timing, metadata generation, and returning unified ExplanationResult objects.
"""

import time
from typing import Dict, Any, List, Optional, Union
import numpy as np
import shap
import torch

from app.explainability.explanation_result import ExplanationResult
from app.explainability.shap.shap_config import SHAPConfig
from app.explainability.shap.shap_background import SHAPBackgroundSelector
from app.explainability.shap.shap_wrapper import SHAPModelWrapper
from app.explainability.shap.shap_statistics import SHAPStatistics
from app.explainability.shap.shap_cache import SHAPCache
from app.explainability.shap.shap_utils import SHAPUtils
from app.explainability.xai_utils import to_numpy, normalize_importance_scores, rank_importance_scores
from app.core.logging import logger


class SHAPEngine:
    """
    Core Computation and Execution Engine for SHAP Explanations.
    """

    def __init__(self, config: Optional[SHAPConfig] = None, cache: Optional[SHAPCache] = None):
        self.config = config or SHAPConfig()
        self.cache = cache or SHAPCache()

    def compute_explanation(
        self,
        model: Any,
        instance: Union[torch.Tensor, np.ndarray, List[float]],
        background_data: Optional[Union[torch.Tensor, np.ndarray]] = None,
        config: Optional[SHAPConfig] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> ExplanationResult:
        """
        Executes SHAP value computation lifecycle for a single prediction or batch.

        Parameters
        ----------
        model : Any
        instance : Union[torch.Tensor, np.ndarray, List[float]]
        background_data : Optional[Union[torch.Tensor, np.ndarray]]
        config : Optional[SHAPConfig]
        metadata : Optional[Dict[str, Any]]

        Returns
        -------
        ExplanationResult
        """
        cfg = config or self.config
        metadata = metadata or {}
        start_time = time.perf_counter()

        inst_np = to_numpy(instance)
        if inst_np.ndim == 1:
            inst_np = inst_np.reshape(1, -1)

        # 1. Background Selection
        bg_np = SHAPBackgroundSelector.select_background(
            data=background_data,
            strategy=cfg.sampling_strategy,
            background_size=cfg.background_size,
            random_seed=cfg.random_seed,
            user_background=background_data if cfg.sampling_strategy == "user" else None,
        )

        bg_hash = SHAPUtils.aggregate_shap_values(bg_np).tobytes().hex()[:16] if bg_np is not None else ""

        # 2. Check Cache
        if cfg.cache_enabled:
            cache_key = self.cache.hash_key(model, inst_np, bg_hash=bg_hash, explainer_type=cfg.explainer_type, metadata=metadata)
            cached_data = self.cache.get(cache_key)
            if cached_data is not None:
                return ExplanationResult.from_dict(cached_data)

        # 3. Model Wrapper Setup
        wrapper = SHAPModelWrapper(model, device=cfg.device)
        predict_fn = wrapper.get_predict_fn()

        # Get prediction and confidence
        probs = wrapper.predict_proba(inst_np)
        pred_label = int(np.argmax(probs[0])) if probs.ndim == 2 else int(probs[0] > 0.5)
        confidence = float(np.max(probs[0])) if probs.ndim == 2 else float(abs(probs[0] - 0.5) * 2.0)

        # 4. Execute SHAP Explainer
        shap_values, expected_value = self._run_shap_algorithm(wrapper, predict_fn, inst_np, bg_np, cfg, **kwargs)

        # 5. Post-Process SHAP Values
        agg_importance = SHAPUtils.aggregate_shap_values(shap_values)
        if cfg.absolute_values:
            agg_importance = np.abs(agg_importance)

        norm_importance = agg_importance
        if cfg.normalize_values:
            norm_importance = normalize_importance_scores(agg_importance)

        num_features = inst_np.shape[1]
        feat_names = metadata.get("feature_names", [f"feature_{i}" for i in range(num_features)])
        if len(feat_names) != num_features:
            feat_names = [f"feature_{i}" for i in range(num_features)]

        top_feats = rank_importance_scores(norm_importance, feature_names=feat_names)[: cfg.top_k_features]

        feat_imp_dict = {f: float(v) for f, v in zip(feat_names, agg_importance)}
        norm_imp_dict = {f: float(v) for f, v in zip(feat_names, norm_importance)}

        exec_time = time.perf_counter() - start_time

        # Compute SHAP Statistics
        stats_dict = SHAPStatistics.compute_shap_statistics(shap_values, feature_names=feat_names, top_k=cfg.top_k_features)

        result = ExplanationResult(
            prediction=pred_label,
            prediction_probability=probs.tolist(),
            confidence=confidence,
            class_label=str(pred_label),
            feature_importance=feat_imp_dict,
            normalized_importance=norm_imp_dict,
            top_features=top_feats,
            explanation_method=f"shap_{cfg.explainer_type}",
            execution_time=exec_time,
            metadata={
                **metadata,
                "explainer_type": cfg.explainer_type,
                "expected_value": expected_value,
                "background_size": len(bg_np),
                "sampling_strategy": cfg.sampling_strategy,
                "statistics": stats_dict,
            },
            shap_summary={"expected_value": expected_value, "shap_values": to_numpy(shap_values).tolist()},
            experiment_id=metadata.get("experiment_id"),
            model_version=metadata.get("model_version"),
            dataset_version=metadata.get("dataset_version"),
        )

        # 6. Cache Result
        if cfg.cache_enabled:
            cache_key = self.cache.hash_key(model, inst_np, bg_hash=bg_hash, explainer_type=cfg.explainer_type, metadata=metadata)
            self.cache.put(cache_key, result.to_dict())

        return result

    def _run_shap_algorithm(
        self,
        wrapper: SHAPModelWrapper,
        predict_fn: Any,
        inst_np: np.ndarray,
        bg_np: np.ndarray,
        config: SHAPConfig,
        **kwargs,
    ) -> Tuple[np.ndarray, float]:
        """Dispatches to KernelExplainer, TreeExplainer, DeepExplainer, or ExactExplainer."""
        explainer_type = config.explainer_type.lower()

        try:
            if explainer_type in ("tree", "auto") and hasattr(wrapper.model, "tree_explanation"):
                explainer = shap.TreeExplainer(wrapper.model)
                shap_vals = explainer.shap_values(inst_np)
                expected_v = float(np.mean(explainer.expected_value)) if hasattr(explainer, "expected_value") else 0.5
                return np.asarray(shap_vals), expected_v
        except Exception:
            pass

        # KernelExplainer Default
        try:
            explainer = shap.KernelExplainer(predict_fn, bg_np)
            nsamples = kwargs.get("nsamples", config.nsamples)
            shap_vals = explainer.shap_values(inst_np, nsamples=nsamples)

            exp_val = explainer.expected_value
            if isinstance(exp_val, (list, np.ndarray)):
                expected_v = float(exp_val[0])
            else:
                expected_v = float(exp_val)

            return np.asarray(shap_vals), expected_v
        except Exception as e:
            logger.warning(f"[SHAPEngine] KernelExplainer failed: {e}. Returning fallback gradient/perturbation SHAP values.")
            return self._fallback_shap_computation(wrapper, inst_np, bg_np)

    def _fallback_shap_computation(
        self, wrapper: SHAPModelWrapper, inst_np: np.ndarray, bg_np: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Fallback perturbation SHAP computation if SHAP package encounters error."""
        num_features = inst_np.shape[1]
        base_probs = wrapper.predict_proba(inst_np)
        bg_probs = wrapper.predict_proba(bg_np)

        expected_v = float(np.mean(bg_probs[:, 0])) if bg_probs.ndim == 2 else 0.5
        shap_vals = np.zeros((inst_np.shape[0], num_features), dtype=np.float32)

        for i in range(num_features):
            perturbed = inst_np.copy()
            perturbed[:, i] = np.mean(bg_np[:, i])
            p_probs = wrapper.predict_proba(perturbed)
            if base_probs.ndim == 2 and p_probs.ndim == 2:
                shap_vals[:, i] = base_probs[:, 0] - p_probs[:, 0]
            else:
                shap_vals[:, i] = 0.05

        return shap_vals, expected_v
