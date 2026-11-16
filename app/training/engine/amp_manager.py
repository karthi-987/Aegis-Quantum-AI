"""
Automatic Mixed Precision (AMP) Manager Module for Aegis Quantum AI (Task 4.3).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Why Mixed Precision (AMP) Improves GPU Performance:
AMP executes matrix multiplications in FP16/BF16 while maintaining FP32 master weights for stability,
doubling GPU memory throughput and accelerating Tensor Core execution without loss of convergence accuracy.
Provides automatic CPU fallback when CUDA is unavailable.
"""

from typing import Dict, Any, Optional
import torch
from app.core.logging import logger


class AMPManager:
    """
    Automatic Mixed Precision (AMP) Manager.

    Manages torch.cuda.amp.autocast and GradScaler with automatic CPU FP32 fallback.
    """

    def __init__(
        self,
        use_amp: bool = False,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.device_str = str(device)
        self.is_cuda = "cuda" in self.device_str and torch.cuda.is_available()
        self.enabled = use_amp and self.is_cuda

        if use_amp and not self.is_cuda:
            logger.warning("[AMPManager] AMP requested but CUDA GPU is unavailable. Falling back to FP32.")

        # PyTorch GradScaler
        if self.enabled:
            self.scaler = torch.amp.GradScaler("cuda")
        else:
            self.scaler = None

    def autocast_context(self):
        """Returns PyTorch autocast context manager."""
        if self.enabled:
            return torch.amp.autocast("cuda", enabled=True)
        else:
            return torch.amp.autocast("cpu", enabled=False)

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """Scales loss for AMP gradient calculation."""
        if self.enabled and self.scaler is not None:
            return self.scaler.scale(loss)
        return loss

    def step_optimizer(
        self,
        optimizer: torch.optim.Optimizer,
        clip_fn: Optional[Any] = None,
    ) -> None:
        """Steps optimizer with scaler unscaling and optional gradient clipping."""
        if self.enabled and self.scaler is not None:
            if clip_fn is not None:
                self.scaler.unscale_(optimizer)
                clip_fn()
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            if clip_fn is not None:
                clip_fn()
            optimizer.step()

    def get_amp_status(self) -> Dict[str, Any]:
        """Returns AMP status metadata."""
        return {
            "amp_enabled": self.enabled,
            "cuda_available": self.is_cuda,
            "precision_mode": "FP16_AMP" if self.enabled else "FP32_FULL",
            "scaler_scale": self.scaler.get_scale() if (self.enabled and self.scaler is not None) else 1.0,
        }
