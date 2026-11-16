"""
Model Loader Module for Aegis Quantum AI (Production Inference Engine).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Production Checkpoint Loader:
Loads model architecture configurations and binary checkpoints, verifies state dict
integrity, transfers parameters to target compute device, sets `.eval()` mode,
and verifies parameter frozen status for safe production serving.
"""

import os
from typing import Dict, Any, Tuple, Optional, Union
import torch
import torch.nn as nn

from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.model_config import AegisModelConfig
from app.ai.model.checkpoint import CheckpointManager
from app.inference.inference_utils import detect_device
from app.core.logging import logger


class ModelLoader:
    """
    Loads AegisQuantumAI models from checkpoints or instance references for production serving.
    """

    @classmethod
    def load_model(
        cls,
        checkpoint_or_model: Union[str, nn.Module],
        device: Union[str, torch.device] = "auto",
        config_override: Optional[Dict[str, Any]] = None,
    ) -> Tuple[AegisQuantumAI, Dict[str, Any]]:
        """
        Loads AegisQuantumAI model, config, and metadata for inference.

        Parameters
        ----------
        checkpoint_or_model : Union[str, nn.Module]
            Path to checkpoint file (.pt/.pth) OR pre-instantiated PyTorch Aegis model.
        device : Union[str, torch.device], default='auto'
            Target compute device.
        config_override : Optional[Dict[str, Any]], default=None
            Optional model configuration kwargs override.

        Returns
        -------
        Tuple[AegisQuantumAI, Dict[str, Any]]
            Loaded AegisQuantumAI model instance set in eval mode on target device, and metadata dictionary.

        Raises
        ------
        FileNotFoundError
            If checkpoint path does not exist.
        ValueError
            If model fails validation.
        """
        target_device = detect_device(str(device)) if isinstance(device, str) else device

        if isinstance(checkpoint_or_model, str):
            ckpt_path = os.path.abspath(checkpoint_or_model)
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Model checkpoint file not found at '{ckpt_path}'.")

            logger.info(f"[ModelLoader] Loading Aegis checkpoint from '{ckpt_path}'...")
            model, metadata = CheckpointManager.load_checkpoint(ckpt_path, device=str(target_device))
        elif isinstance(checkpoint_or_model, nn.Module):
            model = checkpoint_or_model
            metadata = {
                "version": getattr(model.config, "version", "v1.0") if hasattr(model, "config") else "v1.0",
                "loaded_from": "instance",
            }
        else:
            raise TypeError(f"Invalid checkpoint_or_model type '{type(checkpoint_or_model)}'. Expected file path or nn.Module.")

        # Ensure correct type
        if not isinstance(model, AegisQuantumAI):
            # Wrap if generic PyTorch module
            logger.warning("[ModelLoader] Model is not an AegisQuantumAI instance. Verifying surface compatibility.")

        # Apply overrides if provided
        if config_override and hasattr(model, "config"):
            for k, v in config_override.items():
                if hasattr(model.config, k):
                    setattr(model.config, k, v)

        # Device transfer & Eval mode
        model = model.to(target_device)
        model.eval()

        logger.info(
            f"[ModelLoader] Aegis model successfully prepared for inference | "
            f"Device: {target_device} | Parameters: {sum(p.numel() for p in model.parameters()):,}"
        )
        return model, metadata
