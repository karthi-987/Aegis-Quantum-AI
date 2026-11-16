"""
Pipeline Utilities and Model Summary Formatter for Aegis Quantum AI (Task 3.9).

Executes end-to-end forward pipeline and formats detailed layer-by-layer architectural summaries.
"""

import time
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn

from app.core.logging import logger


class AegisPipeline:
    """
    Forward Execution Pipeline.

    Orchestrates the 8-stage hybrid quantum-classical forward pass:
    Stage 1: FeatureEmbedding
    Stage 2: Custom TransformerEncoder
    Stage 3: AdaptiveFeatureCompression (AFC)
    Stage 4: QuantumFeatureEncoder (QFE)
    Stage 5: VariationalQuantumCircuit (VQC)
    Stage 6: ResidualHybridFusion (RHF)
    Stage 7: ThreatAttentionRefinement (TAR)
    Stage 8: IntelligentThreatClassifier (ITCH)
    """

    @staticmethod
    def execute_forward_pipeline(
        model: nn.Module,
        x: torch.Tensor,
        return_intermediate: bool = False,
        return_metadata: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, Any]]:
        """
        Executes complete 8-stage forward pipeline.

        Parameters
        ----------
        model : nn.Module
            AegisQuantumAI model instance.
        x : torch.Tensor
            Raw input dataset tensor of shape (B, input_dim).
        return_intermediate : bool, default=False
            Whether to collect intermediate stage feature tensors.
        return_metadata : bool, default=False
            Whether to collect full prediction metadata.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, Any]]
            - Logits tensor (B, num_classes)
            - Probabilities tensor (B, num_classes)
            - Prediction Metadata dictionary
            - Intermediate feature dictionary
        """
        t_start = time.perf_counter()
        intermediate: Dict[str, Any] = {}

        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Input x must be a torch.Tensor, got {type(x).__name__}.")

        if x.dim() not in (2, 3):
            raise ValueError(f"Input x must be a 2D (B, input_dim) or 3D (B, S, input_dim) tensor, got shape {tuple(x.shape)}.")

        if x.shape[-1] != model.config.input_dim:
            raise ValueError(
                f"Feature dimension mismatch: model configured for input_dim={model.config.input_dim}, "
                f"got {x.shape[-1]}."
            )

        # Stage 1: Feature Embedding
        e1 = model.feature_embedding(x)
        if return_intermediate:
            intermediate["stage1_embedding"] = e1

        # Stage 2: Custom Transformer Encoder
        e2 = model.transformer_encoder(e1)
        if return_intermediate:
            intermediate["stage2_transformer"] = e2

        # Stage 3: Adaptive Feature Compression
        e3 = model.adaptive_compression(e2)
        if return_intermediate:
            intermediate["stage3_compression"] = e3

        # Stage 4: Quantum Feature Encoder
        q_params, qfe_meta = model.quantum_encoder(e3)
        if return_intermediate:
            intermediate["stage4_quantum_params"] = q_params
            intermediate["qfe_metadata"] = qfe_meta

        # Stage 5: Variational Quantum Circuit
        q_features, vqc_meta = model.vqc(q_params)
        if return_intermediate:
            intermediate["stage5_quantum_features"] = q_features
            intermediate["vqc_metadata"] = vqc_meta

        # Stage 6: Residual Hybrid Fusion
        fused_features, gate, fusion_meta = model.hybrid_fusion(
            e3, q_features, return_gate=True, return_confidence=True
        )
        if return_intermediate:
            intermediate["stage6_fused_features"] = fused_features
            intermediate["fusion_gate"] = gate
            intermediate["fusion_metadata"] = fusion_meta

        # Stage 7: Threat Attention Refinement
        refined_features, attn_map, threat_metrics = model.threat_refinement(
            fused_features, return_attention=True, return_metrics=True
        )
        if return_intermediate:
            intermediate["stage7_refined_features"] = refined_features
            intermediate["attention_map"] = attn_map
            intermediate["threat_metrics"] = threat_metrics

        # Stage 8: Intelligent Threat Classifier
        logits, probs, pred_metadata = model.classifier(
            refined_features, return_probabilities=True, return_metadata=True
        )

        total_time_ms = round((time.perf_counter() - t_start) * 1000, 2)
        pred_metadata["total_pipeline_inference_time_ms"] = total_time_ms

        return logits, probs, pred_metadata, intermediate


def format_model_summary(model: nn.Module) -> str:
    """
    Generates detailed ASCII layer-by-layer architectural summary table.

    Parameters
    ----------
    model : nn.Module
        Instantiated AegisQuantumAI model.

    Returns
    -------
    str
        Formatted architectural summary string.
    """
    lines = [
        "=" * 85,
        f" AEGIS QUANTUM AI — HYBRID MODEL SUMMARY ({model.config.model_version})",
        "=" * 85,
        f"{'Stage / Layer Name':<35} | {'Type / Details':<25} | {'Params':<10} | {'Status':<8}",
        "-" * 85,
    ]

    stages = [
        ("1. FeatureEmbedding", model.feature_embedding, f"Linear -> GELU (dim={model.config.embedding_dim})"),
        ("2. TransformerEncoder", model.transformer_encoder, f"{model.config.transformer_layers} layers, {model.config.transformer_heads} heads"),
        ("3. AdaptiveCompression", model.adaptive_compression, f"Compression (dim={model.config.compression_dim})"),
        ("4. QuantumFeatureEncoder", model.quantum_encoder, f"{model.config.num_qubits} qubits, Angle Encoding"),
        ("5. VariationalQuantumCircuit", model.vqc, f"{model.config.num_qubits} qubits, {model.config.quantum_layers} VQC layers"),
        ("6. ResidualHybridFusion", model.hybrid_fusion, f"RHF Gate (fusion_dim={model.config.fusion_dim})"),
        ("7. ThreatAttentionRefinement", model.threat_refinement, f"TAR {model.config.attention_heads} heads"),
        ("8. IntelligentClassifier", model.classifier, f"MLP ({model.config.classifier_hidden_dim} -> {model.config.num_classes})"),
    ]

    for name, module, detail in stages:
        p_count = sum(p.numel() for p in module.parameters())
        trainable = any(p.requires_grad for p in module.parameters())
        status = "Trainable" if trainable else "Frozen"
        lines.append(f"{name:<35} | {detail:<25} | {p_count:<10} | {status:<8}")

    lines.extend([
        "-" * 85,
        f"Total Parameters      : {model.parameter_count():,}",
        f"Trainable Parameters  : {model.trainable_parameter_count():,}",
        f"Classical Parameters  : {model.classical_parameter_count():,}",
        f"Quantum Parameters    : {model.quantum_parameter_count():,}",
        f"Active Device         : {model.config.device_name}",
        "=" * 85,
    ])

    return "\n".join(lines)
