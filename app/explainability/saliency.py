"""
Gradient Saliency Analysis Module for Aegis Quantum AI (Task 5.4).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Gradient Attribution & Saliency Methods:
Calculates feature-level gradient saliency maps using Vanilla Gradients, Integrated Gradients (Sundararajan et al., 2017),
and SmoothGrad (Smilkov et al., 2017) to measure exact input sensitivity towards cyber threat classification decisions.
"""

from typing import Dict, Any, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn

from app.explainability.xai_utils import to_numpy, to_tensor, normalize_importance_scores
from app.core.logging import logger


class GradientSaliencyAnalyzer:
    """
    Gradient Saliency & Attribution Analyzer.

    Computes input saliency attribution maps using Vanilla Gradients, Integrated Gradients, and SmoothGrad.
    """

    @staticmethod
    def compute_vanilla_saliency(
        model: nn.Module,
        x: Union[torch.Tensor, np.ndarray],
        target_class: Optional[int] = None,
        device: str = "cpu",
    ) -> np.ndarray:
        """
        Computes Vanilla Saliency map: |S(x)| = |d(f_c(x)) / dx|.

        Parameters
        ----------
        model : nn.Module
        x : Union[torch.Tensor, np.ndarray]
            Input feature tensor or array of shape (1, N) or (B, N).
        target_class : Optional[int], default=None
            Target class index. Uses predicted class if None.
        device : str, default='cpu'

        Returns
        -------
        np.ndarray
            Saliency attribution scores array of shape (B, N).
        """
        model.eval()
        model.to(device)

        tensor_x = to_tensor(x, device=device)
        tensor_x.requires_grad_(True)

        logits = model(tensor_x)
        if target_class is None:
            target_class = int(torch.argmax(logits, dim=-1)[0].item())

        score = logits[:, target_class].sum()
        model.zero_grad()
        score.backward()

        saliency = tensor_x.grad.abs()
        return to_numpy(saliency)

    @staticmethod
    def compute_integrated_gradients(
        model: nn.Module,
        x: Union[torch.Tensor, np.ndarray],
        target_class: Optional[int] = None,
        steps: int = 20,
        baseline: Optional[Union[torch.Tensor, np.ndarray]] = None,
        device: str = "cpu",
    ) -> np.ndarray:
        """
        Computes Integrated Gradients: IG_i(x) = (x_i - x'_i) * integral_0^1 [df(x' + alpha*(x-x')) / dx_i] d_alpha.

        Parameters
        ----------
        model : nn.Module
        x : Union[torch.Tensor, np.ndarray]
        target_class : Optional[int], default=None
        steps : int, default=20
        baseline : Optional[Union[torch.Tensor, np.ndarray]], default=None
        device : str, default='cpu'

        Returns
        -------
        np.ndarray
            Integrated gradients array of shape (B, N).
        """
        model.eval()
        model.to(device)

        tensor_x = to_tensor(x, device=device)

        if baseline is None:
            tensor_baseline = torch.zeros_like(tensor_x)
        else:
            tensor_baseline = to_tensor(baseline, device=device)

        if target_class is None:
            with torch.no_grad():
                logits = model(tensor_x)
                target_class = int(torch.argmax(logits, dim=-1)[0].item())

        # Generate interpolated path
        alphas = torch.linspace(0.0, 1.0, steps=steps, device=device)
        grads_list = []

        for alpha in alphas:
            interpolated = tensor_baseline + alpha * (tensor_x - tensor_baseline)
            interpolated.requires_grad_(True)

            logits = model(interpolated)
            score = logits[:, target_class].sum()

            model.zero_grad()
            score.backward()

            grads_list.append(interpolated.grad.detach())

        avg_grads = torch.stack(grads_list, dim=0).mean(dim=0)
        integrated_grads = (tensor_x - tensor_baseline) * avg_grads

        return to_numpy(integrated_grads.abs())

    @staticmethod
    def compute_smoothgrad(
        model: nn.Module,
        x: Union[torch.Tensor, np.ndarray],
        target_class: Optional[int] = None,
        n_samples: int = 15,
        stdev_spread: float = 0.15,
        device: str = "cpu",
    ) -> np.ndarray:
        """
        Computes SmoothGrad: SG(x) = (1/N) * sum_{i=1}^N S(x + N(0, sigma^2)).

        Parameters
        ----------
        model : nn.Module
        x : Union[torch.Tensor, np.ndarray]
        target_class : Optional[int], default=None
        n_samples : int, default=15
        stdev_spread : float, default=0.15
        device : str, default='cpu'

        Returns
        -------
        np.ndarray
            SmoothGrad saliency array of shape (B, N).
        """
        model.eval()
        model.to(device)

        tensor_x = to_tensor(x, device=device)
        stdev = stdev_spread * (tensor_x.max() - tensor_x.min()).item()
        stdev = max(stdev, 1e-4)

        if target_class is None:
            with torch.no_grad():
                logits = model(tensor_x)
                target_class = int(torch.argmax(logits, dim=-1)[0].item())

        total_saliency = torch.zeros_like(tensor_x)

        for _ in range(n_samples):
            noise = torch.randn_like(tensor_x) * stdev
            noisy_x = (tensor_x + noise).detach()
            noisy_x.requires_grad_(True)

            logits = model(noisy_x)
            score = logits[:, target_class].sum()

            model.zero_grad()
            score.backward()

            total_saliency += noisy_x.grad.abs().detach()

        avg_saliency = total_saliency / float(n_samples)
        return to_numpy(avg_saliency)

    @classmethod
    def analyze_all_saliency(
        cls,
        model: nn.Module,
        x: Union[torch.Tensor, np.ndarray],
        target_class: Optional[int] = None,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """
        Computes Vanilla, Integrated Gradients, and SmoothGrad saliency maps.

        Parameters
        ----------
        model : nn.Module
        x : Union[torch.Tensor, np.ndarray]
        target_class : Optional[int], default=None
        device : str, default='cpu'

        Returns
        -------
        Dict[str, Any]
        """
        vanilla = cls.compute_vanilla_saliency(model, x, target_class=target_class, device=device)
        ig = cls.compute_integrated_gradients(model, x, target_class=target_class, device=device)
        sg = cls.compute_smoothgrad(model, x, target_class=target_class, device=device)

        v_mean = np.mean(vanilla, axis=0) if vanilla.ndim > 1 else vanilla
        ig_mean = np.mean(ig, axis=0) if ig.ndim > 1 else ig
        sg_mean = np.mean(sg, axis=0) if sg.ndim > 1 else sg

        return {
            "vanilla_saliency": v_mean.tolist(),
            "integrated_gradients": ig_mean.tolist(),
            "smoothgrad": sg_mean.tolist(),
            "vanilla_normalized": normalize_importance_scores(v_mean).tolist(),
            "ig_normalized": normalize_importance_scores(ig_mean).tolist(),
            "sg_normalized": normalize_importance_scores(sg_mean).tolist(),
        }
