"""
Feature Importance Analyzer Module for Aegis Quantum AI (Task 5.1 & Task 5.4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Gradient-Based Saliency & Attribution for Threat Identification:
Computes global and local feature importance by calculating average absolute input gradients E[|x * grad_x f(x)|],
ranking top-K threat indicators and normalizing importance scores.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.explainability.xai_utils import to_numpy, to_tensor, normalize_importance_scores, rank_importance_scores, validate_feature_names


class FeatureImportanceAnalyzer:
    """
    Feature Importance Analyzer.

    Computes global, per-class, and local feature attribution scores using input-gradient saliency analysis.
    """

    @classmethod
    def compute_local_importance(
        cls,
        model: nn.Module,
        x: Union[torch.Tensor, np.ndarray],
        target_class: Optional[int] = None,
        feature_names: Optional[List[str]] = None,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """
        Computes local feature importance for a single sample x.

        Parameters
        ----------
        model : nn.Module
        x : Union[torch.Tensor, np.ndarray]
        target_class : Optional[int], default=None
        feature_names : Optional[List[str]], default=None
        device : str, default='cpu'

        Returns
        -------
        Dict[str, Any]
        """
        model.eval()
        model.to(device)

        tensor_x = to_tensor(x, device=device)
        if tensor_x.ndim == 1:
            tensor_x = tensor_x.unsqueeze(0)

        tensor_x.requires_grad_(True)
        num_features = tensor_x.shape[1]
        feature_names = validate_feature_names(feature_names, num_features)

        logits = model(tensor_x)
        if target_class is None:
            target_class = int(torch.argmax(logits, dim=-1)[0].item())

        score = logits[0, target_class]
        model.zero_grad()
        score.backward()

        grad = tensor_x.grad[0].abs().cpu().numpy()
        arr_x = tensor_x[0].detach().cpu().numpy()
        attribution = grad * np.abs(arr_x)
        norm_attr = normalize_importance_scores(attribution)

        ranked = rank_importance_scores(norm_attr, feature_names=feature_names)

        return {
            "target_class": target_class,
            "raw_attribution": attribution.tolist(),
            "normalized_importance": norm_attr.tolist(),
            "feature_ranking": ranked,
            "top_10_features": ranked[:10],
        }

    @classmethod
    def compute_global_importance(
        cls,
        model: nn.Module,
        dataloader: DataLoader,
        feature_names: Optional[List[str]] = None,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """
        Computes global and per-class feature importance scores over DataLoader.

        Parameters
        ----------
        model : nn.Module
        dataloader : DataLoader
        feature_names : Optional[List[str]], default=None
        device : str, default='cpu'

        Returns
        -------
        Dict[str, Any]
            Importance dictionary containing global_importance, per_class_importance, and top_10_features.
        """
        model.eval()
        model.to(device)

        sample_batch = next(iter(dataloader))
        sample_x = sample_batch[0] if isinstance(sample_batch, (list, tuple)) else sample_batch
        num_features = sample_x.shape[1]
        feature_names = validate_feature_names(feature_names, num_features)

        num_classes = model.classifier.num_classes if hasattr(model, "classifier") else 5

        global_grads = np.zeros(num_features, dtype=np.float64)
        per_class_grads = {c: np.zeros(num_features, dtype=np.float64) for c in range(num_classes)}
        per_class_counts = {c: 0 for c in range(num_classes)}

        total_samples = 0

        for batch in dataloader:
            if isinstance(batch, (list, tuple)):
                x = batch[0]
                y = batch[1] if len(batch) > 1 else None
            else:
                x = batch
                y = None

            x = x.to(device).requires_grad_(True)
            batch_size = x.size(0)

            logits = model(x)
            probs = torch.softmax(logits, dim=-1)

            # Compute gradients w.r.t max output class or target
            for i in range(batch_size):
                model.zero_grad()
                if x.grad is not None:
                    x.grad.zero_()

                target_c = int(y[i].item()) if y is not None else int(torch.argmax(probs[i]).item())
                score = logits[i, target_c]
                score.backward(retain_graph=True)

                grad = x.grad[i].abs().cpu().numpy()
                attr = grad * np.abs(x[i].detach().cpu().numpy())

                global_grads += attr
                per_class_grads[target_c] += attr
                per_class_counts[target_c] += 1
                total_samples += 1

        # Average and normalize
        if total_samples > 0:
            global_grads /= float(total_samples)

        norm_global = normalize_importance_scores(global_grads)
        ranked_global = rank_importance_scores(norm_global, feature_names=feature_names)

        per_class_dict = {}
        for c in range(num_classes):
            cnt = per_class_counts[c]
            if cnt > 0:
                per_class_grads[c] /= float(cnt)
            c_norm = normalize_importance_scores(per_class_grads[c])
            per_class_dict[f"Class_{c}"] = rank_importance_scores(c_norm, feature_names=feature_names)

        return {
            "global_importance": dict(zip(feature_names, norm_global.tolist())),
            "top_10_features": ranked_global[:10],
            "per_class_importance": per_class_dict,
        }

    @classmethod
    def get_top_k_features(
        cls,
        importance_scores: np.ndarray,
        feature_names: Optional[List[str]] = None,
        k: int = 10,
    ) -> List[Tuple[str, float]]:
        """Returns top-K features ranked by importance score."""
        num_features = len(importance_scores)
        feature_names = validate_feature_names(feature_names, num_features)
        norm_scores = normalize_importance_scores(importance_scores)
        ranked = rank_importance_scores(norm_scores, feature_names=feature_names)
        return ranked[:k]
