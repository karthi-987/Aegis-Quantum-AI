"""
Master Inference Engine Module for Aegis Quantum AI (Production Inference Engine).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Master Production Inference Engine:
Provides the primary public API surface (`predict`, `predict_batch`, `predict_proba`, `predict_topk`)
for serving hybrid quantum-classical intrusion detection models in real-time or batch modes across
CPU, CUDA GPU, and Quantum Simulator backends.
"""

from typing import Dict, Any, List, Optional, Union, Tuple
import numpy as np
import torch
import torch.nn as nn

from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.inference.model_loader import ModelLoader
from app.inference.prediction_pipeline import PredictionPipeline
from app.inference.realtime_inference import RealtimeInferenceEngine
from app.inference.batch_inference import BatchInferenceEngine
from app.inference.inference_utils import detect_device, set_inference_seed
from app.core.logging import logger


class InferenceEngine:
    """
    Master Production Inference Engine for Aegis Quantum AI.

    Parameters
    ----------
    checkpoint_or_model : Union[str, nn.Module]
        Path to saved checkpoint file (.pt/.pth) OR pre-instantiated PyTorch model.
    device : str, default='auto'
        Compute device ('auto', 'cpu', 'cuda', etc.).
    input_dim : int, default=40
        Expected input feature vector size.
    class_labels : Optional[List[str]], default=None
        Custom class category labels.
    cache_size : int, default=1000
        Size of LRU prediction cache for real-time mode.

    Examples
    --------
    >>> engine = InferenceEngine("checkpoints/best_model.pt")
    >>> result = engine.predict([0.1] * 40)
    >>> print(result["label"], result["confidence"])
    'DoS', 0.982
    """

    def __init__(
        self,
        checkpoint_or_model: Union[str, nn.Module],
        device: str = "auto",
        input_dim: int = 40,
        class_labels: Optional[List[str]] = None,
        cache_size: int = 1000,
    ) -> None:
        self.target_device = detect_device(device)
        self.input_dim = input_dim

        # Load model and metadata
        self.model, self.metadata = ModelLoader.load_model(
            checkpoint_or_model,
            device=self.target_device,
        )

        # Pipelines
        self.pipeline = PredictionPipeline(
            model=self.model,
            device=self.target_device,
            input_dim=input_dim,
            class_labels=class_labels,
        )

        self.realtime_engine = RealtimeInferenceEngine(
            model=self.model,
            device=self.target_device,
            input_dim=input_dim,
            cache_size=cache_size,
        )

        self.batch_engine = BatchInferenceEngine(
            model=self.model,
            device=self.target_device,
            input_dim=input_dim,
        )

    # ── Public APIs ───────────────────────────────────────────────────────────

    def predict(self, x: Any, use_cache: bool = True) -> Dict[str, Any]:
        """
        Executes single-instance threat prediction.

        Parameters
        ----------
        x : Any
            1D vector feature input (list, numpy array, Series, or Tensor).
        use_cache : bool, default=True
            Whether to use prediction LRU cache.

        Returns
        -------
        Dict[str, Any]
            Standardized production prediction payload dictionary.
        """
        return self.realtime_engine.predict_realtime(x, use_cache=use_cache)

    def predict_batch(
        self,
        x_batch: Any,
        batch_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes batch threat prediction for 2D datasets.

        Parameters
        ----------
        x_batch : Any
            2D dataset (NumPy array, DataFrame, list of lists, or 2D Tensor).
        batch_size : Optional[int], default=None
            Mini-batch chunk processing size.

        Returns
        -------
        List[Dict[str, Any]]
            List of standardized production prediction payload dictionaries.
        """
        return self.batch_engine.predict_batch(x_batch, batch_size=batch_size)

    def predict_proba(self, x: Any) -> np.ndarray:
        """
        Returns raw probability vector or 2D probability matrix.

        Parameters
        ----------
        x : Any
            1D or 2D feature input.

        Returns
        -------
        np.ndarray
            NumPy array of class probabilities summing to 1.0 per row.
        """
        tensor_x = self.pipeline.preprocessor.preprocess(x, device=self.target_device)
        with torch.no_grad():
            logits = self.model(tensor_x)
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

        if tensor_x.shape[0] == 1:
            return probs.squeeze(0)
        return probs

    def predict_topk(self, x: Any, k: int = 3) -> Dict[str, Any]:
        """
        Returns top-k predicted classes with ranks, labels, and probabilities.

        Parameters
        ----------
        x : Any
            Single feature vector.
        k : int, default=3
            Number of top predictions to retrieve.

        Returns
        -------
        Dict[str, Any]
            Top-k prediction dictionary.
        """
        probs = self.predict_proba(x)
        if probs.ndim > 1:
            probs = probs[0]

        top_k_indices = np.argsort(probs)[::-1][:k]
        top_k_results = []

        labels = self.pipeline.postprocessor.class_labels
        for rank, idx in enumerate(top_k_indices, start=1):
            lbl = labels[idx] if idx < len(labels) else f"Class_{idx}"
            top_k_results.append({
                "rank": rank,
                "class_index": int(idx),
                "label": lbl,
                "probability": round(float(probs[idx]), 6),
            })

        top1_idx = top_k_indices[0]
        top1_label = labels[top1_idx] if top1_idx < len(labels) else f"Class_{top1_idx}"

        return {
            "top_class": int(top1_idx),
            "top_label": top1_label,
            "top_confidence": round(float(probs[top1_idx]), 4),
            "top_k": top_k_results,
            "device": str(self.target_device),
        }

    def set_seed(self, seed: int = 42) -> None:
        """Sets random seed for deterministic inference."""
        set_inference_seed(seed)

    def clear_cache(self) -> None:
        """Clears realtime engine LRU prediction cache."""
        self.realtime_engine.clear_cache()
