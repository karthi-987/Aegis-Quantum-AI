"""
Aegis Quantum AI — CIC-IDS2017 Adapted Architecture (Task 4).
Composes the 8 canonical stages of Aegis Quantum AI via clean object composition:
1. FeatureEmbedding
2. TransformerEncoder
3. AdaptiveFeatureCompression
4. QuantumFeatureEncoder
5. VariationalQuantumCircuit
6. ResidualHybridFusion
7. ThreatAttentionRefinement
8. IntelligentThreatClassifier

Adapted specifically for CIC-IDS2017 input dimension and 12-class threat taxonomy.
Existing NSL-KDD architecture and checkpoints are completely untouched.
"""
from typing import Dict, Any, Optional, Tuple, Union
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.ai.embeddings import FeatureEmbedding
from app.ai.transformer import TransformerEncoder
from app.ai.compression import AdaptiveFeatureCompression
from app.ai.quantum import QuantumFeatureEncoder, VariationalQuantumCircuit
from app.ai.fusion import ResidualHybridFusion
from app.ai.attention import ThreatAttentionRefinement
from app.ai.classifier import IntelligentThreatClassifier

from ..config.cic_config import CICExperimentConfig, ATTACK_CATEGORIES


class AegisCICQuantumAI(nn.Module):
    """
    Unified 8-stage hybrid quantum-classical architecture adapted for CIC-IDS2017.
    """

    def __init__(self, config: Optional[CICExperimentConfig] = None):
        super().__init__()
        self.config = config or CICExperimentConfig()
        
        input_dim = self.config.selected_feature_dim
        embed_dim = self.config.embedding_dim
        trans_layers = self.config.transformer_layers
        trans_heads = self.config.transformer_heads
        comp_dim = self.config.compression_dim
        num_qubits = self.config.num_qubits
        quantum_layers = self.config.quantum_layers
        fusion_dim = self.config.fusion_dim
        att_heads = self.config.attention_heads
        hidden_dim = self.config.classifier_hidden_dim
        num_classes = self.config.num_classes
        dropout = self.config.dropout

        # Stage 1: Classical Feature Extraction & Embedding
        self.feature_embedding = FeatureEmbedding(
            input_dim=input_dim,
            embedding_dim=embed_dim,
            dropout=dropout
        )

        # Stage 2: Contextual Multi-Head Transformer Encoder
        self.transformer_encoder = TransformerEncoder(
            embedding_dim=embed_dim,
            num_heads=trans_heads,
            num_layers=trans_layers,
            dropout=dropout
        )

        # Stage 3: Adaptive Feature Compression (AFC)
        self.adaptive_compression = AdaptiveFeatureCompression(
            input_dim=embed_dim,
            compressed_dim=comp_dim,
            dropout=dropout,
            use_residual=True,
        )

        # Stage 4: Quantum Feature Encoder (QFE)
        self.quantum_encoder = QuantumFeatureEncoder(
            input_dim=comp_dim,
            num_qubits=num_qubits,
            encoding_method="angle",
            normalization_mode="pi",
        )

        # Stage 5: Variational Quantum Circuit (VQC)
        self.vqc = VariationalQuantumCircuit(
            num_qubits=num_qubits,
            num_layers=quantum_layers,
            device_name=self.config.device_name,
            entanglement_strategy="ring",
            measurement_type="pauliz",
            seed=self.config.random_seed,
        )

        # Stage 6: Residual Hybrid Fusion (RHF)
        self.hybrid_fusion = ResidualHybridFusion(
            classical_dim=comp_dim,
            quantum_dim=num_qubits,
            fusion_dim=fusion_dim,
            dropout=dropout,
            use_residual=True,
        )

        # Stage 7: Threat Attention Refinement (TAR)
        self.threat_refinement = ThreatAttentionRefinement(
            input_dim=fusion_dim,
            num_heads=att_heads,
            dropout=dropout,
            use_residual=True,
        )

        # Stage 8: Intelligent Threat Classifier (ITCH)
        self.classifier = IntelligentThreatClassifier(
            input_dim=fusion_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        return_intermediates: bool = False
    ) -> Union[torch.Tensor, Dict[str, Any]]:
        """
        Forward processing through all 8 stages.
        """
        # Stage 1
        e1 = self.feature_embedding(x)
        # Stage 2
        e2 = self.transformer_encoder(e1)
        # Stage 3
        e3 = self.adaptive_compression(e2)
        # Stage 4
        q_params, _ = self.quantum_encoder(e3)
        # Stage 5
        q_features, _ = self.vqc(q_params)
        # Stage 6
        if return_intermediates:
            fused_res = self.hybrid_fusion(e3, q_features, return_gate=True)
            fused_features, gate = fused_res[0], fused_res[1]
        else:
            fused_features = self.hybrid_fusion(e3, q_features)
            gate = None

        # Stage 7
        refined_features = self.threat_refinement(fused_features)

        # Stage 8
        if return_intermediates:
            logits, probs, _ = self.classifier(refined_features, return_probabilities=True, return_metadata=True)
            confidences, preds = torch.max(probs, dim=-1)
            return {
                "logits": logits,
                "probabilities": probs,
                "predictions": preds,
                "confidences": confidences,
                "quantum_state": q_features,
                "classical_state": e3,
                "fused_state": fused_features,
                "fusion_gate": gate,
            }
        else:
            logits = self.classifier(refined_features)
            return logits

    def predict(self, x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            if isinstance(x, np.ndarray):
                t = torch.from_numpy(x.astype(np.float32)).to(next(self.parameters()).device)
            else:
                t = x
            logits = self.forward(t)
            return torch.argmax(logits, dim=-1).cpu().numpy()

    def predict_proba(self, x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            if isinstance(x, np.ndarray):
                t = torch.from_numpy(x.astype(np.float32)).to(next(self.parameters()).device)
            else:
                t = x
            logits = self.forward(t)
            return F.softmax(logits, dim=-1).cpu().numpy()

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_checkpoint(self, path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.state_dict(),
            "config": self.config.__dict__,
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    def load_checkpoint(self, path: Union[str, Path]):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.load_state_dict(payload["model_state_dict"])
