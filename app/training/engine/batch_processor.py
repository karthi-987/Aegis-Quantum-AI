"""
Batch Processor Module for Aegis Quantum AI (Task 4.3).

Executes mini-batch forward passes, loss computation, AMP scaling, backward passes,
gradient clipping, and optimizer updates.
"""

from typing import Dict, Any, Optional, Tuple, Callable
import torch
import torch.nn as nn
from app.training.engine.amp_manager import AMPManager
from app.training.engine.gradient_manager import GradientManager
from app.training.engine.training_utils import move_to_device


class BatchProcessor:
    """
    Batch Processor.

    Manages single mini-batch execution across Training, Validation, and Inference modes.

    Parameters
    ----------
    model : nn.Module
        Target PyTorch model.
    device : torch.device
        Target compute device.
    criterion : Optional[Callable], default=None
        Loss function callable. Defaults to nn.CrossEntropyLoss() if None.
    amp_manager : Optional[AMPManager], default=None
        Automatic Mixed Precision manager.
    gradient_manager : Optional[GradientManager], default=None
        Gradient clipping and norm manager.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        criterion: Optional[Callable] = None,
        amp_manager: Optional[AMPManager] = None,
        gradient_manager: Optional[GradientManager] = None,
    ) -> None:
        self.model = model
        self.device = device
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.amp_manager = amp_manager or AMPManager(use_amp=False, device=device)
        self.gradient_manager = gradient_manager or GradientManager(max_grad_norm=1.0)

    def process_train_batch(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, Any],
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, Any]:
        """
        Executes single training mini-batch step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, Any]
            (features, labels, metadata)
        optimizer : torch.optim.Optimizer

        Returns
        -------
        Dict[str, Any]
            Batch results dictionary containing:
            - loss: float
            - logits: torch.Tensor
            - targets: torch.Tensor
            - grad_norm: float
        """
        self.model.train()
        optimizer.zero_grad()

        feats, labels = batch[0], batch[1]
        feats = move_to_device(feats, self.device)
        labels = move_to_device(labels, self.device)

        # 1. Forward pass with AMP autocast context
        with self.amp_manager.autocast_context():
            logits = self.model(feats)
            loss = self.criterion(logits, labels)

        # 2. Backward pass with AMP loss scaling
        scaled_loss = self.amp_manager.scale_loss(loss)
        scaled_loss.backward()

        # 3. Clip gradients & step optimizer
        grad_norm = 0.0
        def clip_fn():
            nonlocal grad_norm
            grad_norm = self.gradient_manager.clip_gradients(self.model)

        self.amp_manager.step_optimizer(optimizer, clip_fn=clip_fn)

        return {
            "loss": float(loss.item()),
            "logits": logits.detach(),
            "targets": labels,
            "grad_norm": float(grad_norm),
        }

    def process_val_batch(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, Any],
    ) -> Dict[str, Any]:
        """
        Executes single validation mini-batch step (no gradients).

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, Any]

        Returns
        -------
        Dict[str, Any]
            Batch results dictionary.
        """
        self.model.eval()

        feats, labels = batch[0], batch[1]
        feats = move_to_device(feats, self.device)
        labels = move_to_device(labels, self.device)

        with torch.no_grad():
            with self.amp_manager.autocast_context():
                logits = self.model(feats)
                loss = self.criterion(logits, labels)

        return {
            "loss": float(loss.item()),
            "logits": logits,
            "targets": labels,
        }

    def process_inference_batch(
        self,
        batch: Tuple[torch.Tensor, Any],
    ) -> Dict[str, Any]:
        """
        Executes single inference mini-batch step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, Any]

        Returns
        -------
        Dict[str, Any]
            Inference results containing logits and probabilities.
        """
        self.model.eval()

        if isinstance(batch, (list, tuple)):
            feats = batch[0]
        else:
            feats = batch

        feats = move_to_device(feats, self.device)

        with torch.no_grad():
            with self.amp_manager.autocast_context():
                logits = self.model(feats)
                probs = torch.softmax(logits, dim=-1)

        return {
            "logits": logits,
            "probabilities": probs,
        }
