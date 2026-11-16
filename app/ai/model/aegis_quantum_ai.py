"""
Aegis Quantum AI Master Hybrid Model (Task 3.9).

RESEARCH CONTRIBUTION & ARCHITECTURAL OVERVIEW:
------------------------------------------------
1. Complete Model Architecture:
   AegisQuantumAI is a unified 8-stage hybrid quantum-classical deep learning architecture
   specifically designed for cybersecurity threat intelligence. It bridges high-capacity classical
   feature representation learning with non-linear quantum Hilbert space feature rotations.

2. Classical-to-Quantum Processing Flow:
   Raw Tabular Features (B, input_dim)
        │
        ▼
   Stage 1: FeatureEmbedding (Linear -> LayerNorm -> GELU -> Dropout)
        │
        ▼
   Stage 2: Custom TransformerEncoder (Multi-Head Self-Attention + FFN)
        │
        ▼
   Stage 3: AdaptiveFeatureCompression (Feature Attention + Residual Skip)
        │
        ▼
   Stage 4: QuantumFeatureEncoder (Feature Normalization -> Qubit Mapping -> Rotation Angles)
        │
        ▼
   Stage 5: VariationalQuantumCircuit (PennyLane Strongly Entangling QNode -> PauliZ Expectation Values)
        │
        ▼
   Stage 6: ResidualHybridFusion (Trainable Fusion Gate g ⊙ Classical + (1-g) ⊙ Quantum + Shortcut)
        │
        ▼
   Stage 7: ThreatAttentionRefinement (Multi-Head Feature Softmax Attention + Refinement FFN)
        │
        ▼
   Stage 8: IntelligentThreatClassifier (MLP -> Logits + Probabilities + SOC Confidence Metadata)

3. Extensibility for Future Research:
   Every module is decoupled and adheres to clean SOLID principles. Future researchers can easily swap
   or extend individual stages (e.g. testing Amplitude encoding in QFE, adding new entangling topologies
   in VQC, or adding custom loss heads) without altering the main model API wrapper.

4. Checkpoints & Reproducibility:
   The model integrates with AegisModelConfig and CheckpointManager to support deterministic JSON configuration
   serialization, state dict saving/loading, and complete experiment tracking.
"""

from typing import Dict, Any, Optional, Tuple, Union
import torch
import torch.nn as nn

from app.ai.embeddings import FeatureEmbedding
from app.ai.transformer import TransformerEncoder
from app.ai.compression import AdaptiveFeatureCompression
from app.ai.quantum import QuantumFeatureEncoder, VariationalQuantumCircuit
from app.ai.fusion import ResidualHybridFusion
from app.ai.attention import ThreatAttentionRefinement
from app.ai.classifier import IntelligentThreatClassifier

from app.ai.model.model_config import AegisModelConfig
from app.ai.model.pipeline import AegisPipeline, format_model_summary
from app.core.logging import logger


class AegisQuantumAI(nn.Module):
    """
    Aegis Quantum AI Master Hybrid Model.

    Parameters
    ----------
    config : Optional[AegisModelConfig], default=None
        Configuration object. If None, uses default AegisModelConfig().
    kwargs
        Configuration overrides if config is None.
    """

    def __init__(
        self,
        config: Optional[AegisModelConfig] = None,
        **kwargs,
    ) -> None:
        super().__init__()

        if config is None:
            config = AegisModelConfig(**kwargs)

        self.config = config
        self.model_version = config.model_version

        # Stage 1: Feature Embedding Layer
        self.feature_embedding = FeatureEmbedding(
            input_dim=config.input_dim,
            embedding_dim=config.embedding_dim,
            dropout=config.dropout,
        )

        # Stage 2: Custom Transformer Encoder
        self.transformer_encoder = TransformerEncoder(
            embedding_dim=config.embedding_dim,
            num_heads=config.transformer_heads,
            num_layers=config.transformer_layers,
            dropout=config.dropout,
        )

        # Stage 3: Adaptive Feature Compression (AFC)
        self.adaptive_compression = AdaptiveFeatureCompression(
            input_dim=config.embedding_dim,
            compressed_dim=config.compression_dim,
            dropout=config.dropout,
            use_residual=True,
        )

        # Stage 4: Quantum Feature Encoder (QFE)
        self.quantum_encoder = QuantumFeatureEncoder(
            input_dim=config.compression_dim,
            num_qubits=config.num_qubits,
            encoding_method="angle",
            normalization_mode="pi",
        )

        # Stage 5: Variational Quantum Circuit (VQC)
        self.vqc = VariationalQuantumCircuit(
            num_qubits=config.num_qubits,
            num_layers=config.quantum_layers,
            device_name=config.device_name,
            shots=config.shots,
            entanglement_strategy="ring",
            measurement_type="pauliz",
            seed=config.random_seed,
        )

        # Stage 6: Residual Hybrid Fusion (RHF)
        self.hybrid_fusion = ResidualHybridFusion(
            classical_dim=config.compression_dim,
            quantum_dim=config.num_qubits,
            fusion_dim=config.fusion_dim,
            dropout=config.dropout,
            use_residual=True,
        )

        # Stage 7: Threat Attention Refinement (TAR)
        self.threat_refinement = ThreatAttentionRefinement(
            input_dim=config.fusion_dim,
            num_heads=config.attention_heads,
            dropout=config.dropout,
            use_residual=True,
        )

        # Stage 8: Intelligent Threat Classification Head (ITCH)
        self.classifier = IntelligentThreatClassifier(
            input_dim=config.fusion_dim,
            hidden_dim=config.classifier_hidden_dim,
            num_classes=config.num_classes,
            dropout=config.dropout,
            model_version=config.model_version,
        )

        logger.info(
            f"[AegisQuantumAI] Initialized hybrid model '{config.model_version}' "
            f"| total_params={self.parameter_count():,} | qubits={config.num_qubits}"
        )

    def forward(
        self,
        x: torch.Tensor,
        return_intermediate: bool = False,
        return_metadata: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]],
        Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, Any]],
    ]:
        """
        Forward pass for complete Aegis Quantum AI architecture.

        Parameters
        ----------
        x : torch.Tensor
            Raw dataset features tensor of shape (B, input_dim).
        return_intermediate : bool, default=False
            If True, returns intermediate stage feature tensors.
        return_metadata : bool, default=False
            If True, returns prediction metadata dictionary.

        Returns
        -------
        Union[torch.Tensor, Tuple[...]]
            - Logits tensor of shape (B, num_classes).
            - (Optional) Probabilities tensor of shape (B, num_classes).
            - (Optional) Prediction metadata dictionary.
            - (Optional) Intermediate stage features dictionary.
        """
        logits, probs, metadata, intermediate = AegisPipeline.execute_forward_pipeline(
            model=self,
            x=x,
            return_intermediate=return_intermediate,
            return_metadata=return_metadata,
        )

        if return_intermediate and return_metadata:
            return logits, probs, metadata, intermediate
        elif return_intermediate:
            return logits, probs, intermediate
        elif return_metadata:
            return logits, probs, metadata

        return logits

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Executes inference and returns predicted class indices tensor of shape (B,).

        Parameters
        ----------
        x : torch.Tensor
            Raw input feature tensor.

        Returns
        -------
        torch.Tensor
            Predicted class indices tensor (argmax).
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Executes inference and returns Softmax probabilities tensor of shape (B, num_classes).

        Parameters
        ----------
        x : torch.Tensor
            Raw input feature tensor.

        Returns
        -------
        torch.Tensor
            Softmax probabilities tensor.
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=-1)

    def parameter_count(self) -> int:
        """Returns total parameter count across classical and quantum components."""
        return sum(p.numel() for p in self.parameters())

    def trainable_parameter_count(self) -> int:
        """Returns trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def quantum_parameter_count(self) -> int:
        """Returns total parameter count of Variational Quantum Circuit (VQC)."""
        return sum(p.numel() for p in self.vqc.parameters())

    def classical_parameter_count(self) -> int:
        """Returns total parameter count of all classical neural network layers."""
        return self.parameter_count() - self.quantum_parameter_count()

    def freeze_quantum_layers(self) -> None:
        """Freezes trainable weights of Variational Quantum Circuit (VQC)."""
        for param in self.vqc.parameters():
            param.requires_grad = False
        logger.info("[AegisQuantumAI] Frozen VQC quantum parameters.")

    def unfreeze_quantum_layers(self) -> None:
        """Unfreezes trainable weights of Variational Quantum Circuit (VQC)."""
        for param in self.vqc.parameters():
            param.requires_grad = True
        logger.info("[AegisQuantumAI] Unfrozen VQC quantum parameters.")

    def freeze_transformer(self) -> None:
        """Freezes trainable weights of Custom Transformer Encoder."""
        for param in self.transformer_encoder.parameters():
            param.requires_grad = False
        logger.info("[AegisQuantumAI] Frozen Transformer Encoder parameters.")

    def unfreeze_transformer(self) -> None:
        """Unfreezes trainable weights of Custom Transformer Encoder."""
        for param in self.transformer_encoder.parameters():
            param.requires_grad = True
        logger.info("[AegisQuantumAI] Unfrozen Transformer Encoder parameters.")

    def summary(self) -> str:
        """Generates detailed ASCII architectural summary table."""
        return format_model_summary(self)

    def model_info(self) -> Dict[str, Any]:
        """Returns structured model metadata dictionary."""
        return {
            "model_name": "AegisQuantumAI",
            "model_version": self.model_version,
            "total_parameters": self.parameter_count(),
            "trainable_parameters": self.trainable_parameter_count(),
            "classical_parameters": self.classical_parameter_count(),
            "quantum_parameters": self.quantum_parameter_count(),
            "active_device": self.config.device_name,
            "num_qubits": self.config.num_qubits,
            "num_classes": self.config.num_classes,
            "configuration": self.config.to_dict(),
        }

    def __repr__(self) -> str:
        return (
            f"AegisQuantumAI("
            f"input_dim={self.config.input_dim}, "
            f"qubits={self.config.num_qubits}, "
            f"num_classes={self.config.num_classes}, "
            f"params={self.parameter_count():,}"
            f")"
        )
