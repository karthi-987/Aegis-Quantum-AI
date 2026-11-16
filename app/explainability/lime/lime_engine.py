"""
LIME Engine Module for Aegis Quantum AI (Task 7.3).

Defines LIMEEngine execution coordinator responsible for neighborhood perturbation, distance weighting,
surrogate model fitting, coefficient extraction, performance timing, metadata generation, and returning unified ExplanationResult objects.
"""

import time
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import torch

from app.explainability.explanation_result import ExplanationResult
from app.explainability.lime.lime_config import LIMEConfig
from app.explainability.lime.neighborhood_generator import NeighborhoodGenerator
from app.explainability.lime.surrogate_model import InterpretableSurrogateModel
from app.explainability.lime.lime_wrapper import LIMEModelWrapper
from app.explainability.lime.lime_statistics import LIMEStatistics
from app.explainability.lime.lime_cache import LIMECache
from app.explainability.lime.lime_utils import LIMEUtils
from app.explainability.xai_utils import to_numpy, normalize_importance_scores, rank_importance_scores


class LIMEEngine:
    """
    Core Computation and Execution Engine for LIME Explanations.
    """

    def __init__(self, config: Optional[LIMEConfig] = None, cache: Optional[LIMECache] = None):
        self.config = config or LIMEConfig()
        self.cache = cache or LIMECache()

    def compute_explanation(
        self,
        model: Any,
        instance: Union[torch.Tensor, np.ndarray, List[float]],
        config: Optional[LIMEConfig] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> ExplanationResult:
        """
        Executes LIME explanation pipeline for a single prediction or batch instance.

        Parameters
        ----------
        model : Any
        instance : Union[torch.Tensor, np.ndarray, List[float]]
        config : Optional[LIMEConfig]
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

        # 1. Check Cache
        if cfg.cache_enabled:
            cache_key = self.cache.hash_key(
                model=model,
                instance=inst_np,
                sampling_strategy=cfg.sampling_strategy,
                num_samples=cfg.neighborhood_size,
                top_k_features=cfg.top_k_features,
                metadata=metadata,
            )
            cached_data = self.cache.get(cache_key)
            if cached_data is not None:
                return ExplanationResult.from_dict(cached_data)

        # 2. Model Wrapper Setup & Prediction
        wrapper = LIMEModelWrapper(model, device="cpu")
        probs = wrapper.predict_proba(inst_np)
        pred_label = int(np.argmax(probs[0])) if probs.ndim == 2 else int(probs[0] > 0.5)
        confidence = float(np.max(probs[0])) if probs.ndim == 2 else float(abs(probs[0] - 0.5) * 2.0)

        # 3. Generate Neighborhood Perturbations
        neighborhood = NeighborhoodGenerator.generate_neighborhood(
            instance=inst_np,
            num_samples=cfg.neighborhood_size,
            strategy=cfg.sampling_strategy,
            random_seed=cfg.random_seed,
        )

        # 4. Compute Distance & Exponential Kernel Weights
        distances, weights = NeighborhoodGenerator.compute_kernel_weights(
            instance=inst_np,
            neighborhood=neighborhood,
            kernel_width=cfg.kernel_width,
        )

        # 5. Predict Neighborhood Targets
        neigh_probs = wrapper.predict_proba(neighborhood)
        if neigh_probs.ndim == 2 and neigh_probs.shape[1] > pred_label:
            y_targets = neigh_probs[:, pred_label]
        else:
            y_targets = neigh_probs.flatten()

        # 6. Fit Interpretable Surrogate Model
        surrogate = InterpretableSurrogateModel(model_type="ridge", alpha=1.0)
        surrogate.fit(neighborhood, y_targets, sample_weights=weights)

        coefficients = surrogate.coefficients_
        r2_score = surrogate.r2_score_
        abs_coeffs = np.abs(coefficients)
        norm_importance = normalize_importance_scores(abs_coeffs)

        num_features = inst_np.shape[1]
        feat_names = metadata.get("feature_names", [f"feature_{i}" for i in range(num_features)])
        if len(feat_names) != num_features:
            feat_names = [f"feature_{i}" for i in range(num_features)]

        top_feats = rank_importance_scores(norm_importance, feature_names=feat_names)[: cfg.top_k_features]
        feat_imp_dict = {f: float(v) for f, v in zip(feat_names, coefficients)}
        norm_imp_dict = {f: float(v) for f, v in zip(feat_names, norm_importance)}

        exec_time = time.perf_counter() - start_time

        # 7. Compute LIME Statistics
        stats_dict = LIMEStatistics.compute_lime_statistics(
            lime_values=coefficients,
            feature_names=feat_names,
            top_k=cfg.top_k_features,
            r2_score=r2_score,
        )

        result = ExplanationResult(
            prediction=pred_label,
            prediction_probability=probs.tolist(),
            confidence=confidence,
            class_label=str(pred_label),
            feature_importance=feat_imp_dict,
            normalized_importance=norm_imp_dict,
            top_features=top_feats,
            explanation_method=f"lime_{cfg.sampling_strategy}",
            execution_time=exec_time,
            metadata={
                **metadata,
                "sampling_strategy": cfg.sampling_strategy,
                "neighborhood_size": cfg.neighborhood_size,
                "r2_score": r2_score,
                "mse": surrogate.mse_,
                "intercept": surrogate.intercept_,
                "statistics": stats_dict,
                "distances": distances.tolist()[:100],  # Subsample for JSON safety
                "weights": weights.tolist()[:100],
            },
            lime_explanation={"coefficients": feat_imp_dict, "r2_score": r2_score, "intercept": surrogate.intercept_},
            experiment_id=metadata.get("experiment_id"),
            model_version=metadata.get("model_version"),
            dataset_version=metadata.get("dataset_version"),
        )

        # 8. Cache Result
        if cfg.cache_enabled:
            cache_key = self.cache.hash_key(
                model=model,
                instance=inst_np,
                sampling_strategy=cfg.sampling_strategy,
                num_samples=cfg.neighborhood_size,
                metadata=metadata,
            )
            self.cache.put(cache_key, result.to_dict())

        return result
