"""
Checkpoint Manager Module for Aegis Quantum AI (Task 3.9).

Handles model saving, loading, configuration persistence, and training state checkpointing.
"""

from datetime import datetime, timezone
import os
from typing import Dict, Any, Tuple, Optional
import torch

from app.ai.model.model_config import AegisModelConfig
from app.core.logging import logger


class CheckpointManager:
    """
    Checkpoint Manager for Aegis Quantum AI.

    Saves and loads PyTorch model state dicts, AegisModelConfig objects, optimizer states,
    and metadata for experiment reproducibility.
    """

    @staticmethod
    def save_checkpoint(
        model: torch.nn.Module,
        save_path: str,
        epoch: int = 0,
        best_val_score: float = 0.0,
        optimizer_state: Optional[Dict[str, Any]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Saves model checkpoint file (.pt / .pth).

        Parameters
        ----------
        model : torch.nn.Module
            Instantiated AegisQuantumAI model.
        save_path : str
            File path destination for checkpoint.
        epoch : int, default=0
            Training epoch index.
        best_val_score : float, default=0.0
            Best validation accuracy/score metric.
        optimizer_state : Optional[Dict[str, Any]], default=None
            Optimizer state dict.
        extra_metadata : Optional[Dict[str, Any]], default=None
            Additional metadata dictionary.
        """
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        config_dict = model.config.to_dict() if hasattr(model, "config") else {}

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "config": config_dict,
            "epoch": epoch,
            "best_val_score": float(best_val_score),
            "optimizer_state_dict": optimizer_state,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": getattr(model, "model_version", "v1.0-Research"),
            "extra_metadata": extra_metadata or {},
        }

        torch.save(checkpoint, save_path)
        logger.info(f"[CheckpointManager] Saved model checkpoint to '{save_path}' (Epoch {epoch}).")

    @staticmethod
    def load_checkpoint(
        save_path: str,
        device: str = "cpu",
    ) -> Tuple[torch.nn.Module, Dict[str, Any]]:
        """
        Loads AegisQuantumAI model instance and checkpoint metadata from file.

        Parameters
        ----------
        save_path : str
            File path to checkpoint.
        device : str, default='cpu'
            Target PyTorch device ('cpu', 'cuda').

        Returns
        -------
        Tuple[torch.nn.Module, Dict[str, Any]]
            - Reconstructed AegisQuantumAI PyTorch model with loaded weights.
            - Checkpoint metadata dictionary.
        """
        from app.ai.model.aegis_quantum_ai import AegisQuantumAI

        if not os.path.exists(save_path):
            raise FileNotFoundError(f"Checkpoint file not found at '{save_path}'.")

        checkpoint = torch.load(save_path, map_location=device, weights_only=False)

        config_dict = checkpoint.get("config", {})
        config = AegisModelConfig.from_dict(config_dict)

        model = AegisQuantumAI(config=config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)

        metadata = {
            "epoch": checkpoint.get("epoch", 0),
            "best_val_score": checkpoint.get("best_val_score", 0.0),
            "timestamp": checkpoint.get("timestamp"),
            "model_version": checkpoint.get("model_version"),
            "optimizer_state_dict": checkpoint.get("optimizer_state_dict"),
            "extra_metadata": checkpoint.get("extra_metadata", {}),
        }

        logger.info(f"[CheckpointManager] Loaded model checkpoint from '{save_path}'.")
        return model, metadata

    @staticmethod
    def save_config(config: AegisModelConfig, save_path: str) -> None:
        """Saves AegisModelConfig to JSON file."""
        config.to_json_file(save_path)

    @staticmethod
    def load_config(save_path: str) -> AegisModelConfig:
        """Loads AegisModelConfig from JSON file."""
        return AegisModelConfig.from_json_file(save_path)
