"""
Quantum Ablation Study Pipeline for CIC-IDS2017 (Task 9).
Evaluates 5 independent architecture variants:
  Variant A: Classical Transformer Only (no VQC)
  Variant B: Quantum VQC Only (no Transformer)
  Variant C: Transformer + VQC without RHF (simple concatenation)
  Variant D: Transformer + VQC with RHF (trainable gating)
  Variant E: Complete Aegis Quantum AI (Full 8-stage with TAR & ITCH)
Computes empirical metrics from actual prediction runs.
"""
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.cic_config import CICExperimentConfig, ATTACK_CATEGORIES
from ..models.aegis_cic_model import AegisCICQuantumAI
from .metrics import compute_multiclass_metrics


# ── Ablation Variants Definitions ───────────────────────────────

class VariantA_ClassicalOnly(nn.Module):
    """Variant A: Classical Transformer Only (Embedding + Transformer + MLP Classifier)."""
    def __init__(self, config: CICExperimentConfig):
        super().__init__()
        from app.ai.embeddings import FeatureEmbedding
        from app.ai.transformer import TransformerEncoder
        self.embedding = FeatureEmbedding(input_dim=config.selected_feature_dim, embedding_dim=config.embedding_dim, dropout=config.dropout)
        self.transformer = TransformerEncoder(embedding_dim=config.embedding_dim, num_heads=config.transformer_heads, num_layers=config.transformer_layers, dropout=config.dropout)
        self.classifier = nn.Linear(config.embedding_dim, config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedding(x)
        h = self.transformer(h)
        if h.dim() == 3:
            h = h.squeeze(1)
        return self.classifier(h)

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            t = torch.from_numpy(x.astype(np.float32)).to(next(self.parameters()).device)
            logits = self.forward(t)
            return torch.argmax(logits, dim=-1).cpu().numpy()


class VariantB_QuantumOnly(nn.Module):
    """Variant B: Quantum VQC Only (Projection + QFE + VQC + Classifier)."""
    def __init__(self, config: CICExperimentConfig):
        super().__init__()
        from app.ai.quantum import QuantumFeatureEncoder, VariationalQuantumCircuit
        self.proj = nn.Linear(config.selected_feature_dim, config.num_qubits)
        self.qfe = QuantumFeatureEncoder(input_dim=config.num_qubits, num_qubits=config.num_qubits, encoding_method="angle")
        self.vqc = VariationalQuantumCircuit(num_qubits=config.num_qubits, num_layers=config.quantum_layers, device_name=config.device_name)
        self.classifier = nn.Linear(config.num_qubits, config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_proj = self.proj(x)
        angles, _ = self.qfe(h_proj)
        q_out, _ = self.vqc(angles)
        if q_out.dim() == 3:
            q_out = q_out.squeeze(1)
        return self.classifier(q_out)

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            t = torch.from_numpy(x.astype(np.float32)).to(next(self.parameters()).device)
            logits = self.forward(t)
            return torch.argmax(logits, dim=-1).cpu().numpy()


class VariantC_NoRHF(nn.Module):
    """Variant C: Transformer + VQC without RHF (Simple Concatenation)."""
    def __init__(self, config: CICExperimentConfig):
        super().__init__()
        from app.ai.embeddings import FeatureEmbedding
        from app.ai.transformer import TransformerEncoder
        from app.ai.compression import AdaptiveFeatureCompression
        from app.ai.quantum import QuantumFeatureEncoder, VariationalQuantumCircuit
        self.embedding = FeatureEmbedding(input_dim=config.selected_feature_dim, embedding_dim=config.embedding_dim, dropout=config.dropout)
        self.transformer = TransformerEncoder(embedding_dim=config.embedding_dim, num_heads=config.transformer_heads, num_layers=config.transformer_layers, dropout=config.dropout)
        self.compression = AdaptiveFeatureCompression(input_dim=config.embedding_dim, compressed_dim=config.compression_dim, dropout=config.dropout, use_residual=True)
        self.qfe = QuantumFeatureEncoder(input_dim=config.compression_dim, num_qubits=config.num_qubits, encoding_method="angle")
        self.vqc = VariationalQuantumCircuit(num_qubits=config.num_qubits, num_layers=config.quantum_layers, device_name=config.device_name)
        self.classifier = nn.Linear(config.compression_dim + config.num_qubits, config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedding(x)
        h = self.transformer(h)
        h_comp = self.compression(h)
        angles, _ = self.qfe(h_comp)
        h_q, _ = self.vqc(angles)
        if h_comp.dim() == 3:
            h_comp = h_comp.squeeze(1)
        if h_q.dim() == 3:
            h_q = h_q.squeeze(1)
        concat = torch.cat([h_comp, h_q], dim=-1)
        return self.classifier(concat)

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            t = torch.from_numpy(x.astype(np.float32)).to(next(self.parameters()).device)
            logits = self.forward(t)
            return torch.argmax(logits, dim=-1).cpu().numpy()


class VariantD_WithRHF(nn.Module):
    """Variant D: Transformer + VQC with RHF (without TAR refinement)."""
    def __init__(self, config: CICExperimentConfig):
        super().__init__()
        from app.ai.embeddings import FeatureEmbedding
        from app.ai.transformer import TransformerEncoder
        from app.ai.compression import AdaptiveFeatureCompression
        from app.ai.quantum import QuantumFeatureEncoder, VariationalQuantumCircuit
        from app.ai.fusion import ResidualHybridFusion
        self.embedding = FeatureEmbedding(input_dim=config.selected_feature_dim, embedding_dim=config.embedding_dim, dropout=config.dropout)
        self.transformer = TransformerEncoder(embedding_dim=config.embedding_dim, num_heads=config.transformer_heads, num_layers=config.transformer_layers, dropout=config.dropout)
        self.compression = AdaptiveFeatureCompression(input_dim=config.embedding_dim, compressed_dim=config.compression_dim, dropout=config.dropout, use_residual=True)
        self.qfe = QuantumFeatureEncoder(input_dim=config.compression_dim, num_qubits=config.num_qubits, encoding_method="angle")
        self.vqc = VariationalQuantumCircuit(num_qubits=config.num_qubits, num_layers=config.quantum_layers, device_name=config.device_name)
        self.fusion = ResidualHybridFusion(classical_dim=config.compression_dim, quantum_dim=config.num_qubits, fusion_dim=config.fusion_dim, dropout=config.dropout, use_residual=True)
        self.classifier = nn.Linear(config.fusion_dim, config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embedding(x)
        h = self.transformer(h)
        h_comp = self.compression(h)
        angles, _ = self.qfe(h_comp)
        h_q, _ = self.vqc(angles)
        fused = self.fusion(h_comp, h_q)
        if fused.dim() == 3:
            fused = fused.squeeze(1)
        return self.classifier(fused)

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            t = torch.from_numpy(x.astype(np.float32)).to(next(self.parameters()).device)
            logits = self.forward(t)
            return torch.argmax(logits, dim=-1).cpu().numpy()


class QuantumAblationStudy:
    """Ablation Study Controller."""

    def __init__(self, config: Optional[CICExperimentConfig] = None):
        self.config = config or CICExperimentConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run_study(
        self,
        full_aegis_model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        results_dir: Optional[Path] = None,
        train_epochs: int = 4
    ) -> pd.DataFrame:
        """Trains and tests all ablation variants on identical test partition."""
        n_sub = min(len(X_train), 800)
        idx = np.random.RandomState(self.config.random_seed).choice(len(X_train), n_sub, replace=False)
        X_tr = X_train[idx]
        y_tr = y_train[idx]

        variants = {
            "Variant A: Classical Transformer Only": VariantA_ClassicalOnly(self.config).to(self.device),
            "Variant B: Quantum VQC Only": VariantB_QuantumOnly(self.config).to(self.device),
            "Variant C: Transformer + VQC (no RHF)": VariantC_NoRHF(self.config).to(self.device),
            "Variant D: Transformer + VQC (with RHF)": VariantD_WithRHF(self.config).to(self.device),
            "Variant E: Complete Aegis Quantum AI": full_aegis_model,
        }

        records = []
        criterion = nn.CrossEntropyLoss()

        for name, model in variants.items():
            print(f"[*] Evaluating Ablation: {name}...")
            # If not full model (already trained), train briefly
            if name != "Variant E: Complete Aegis Quantum AI":
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr.astype(np.float32)), torch.from_numpy(y_tr.astype(np.int64)))
                ld = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
                model.train()
                for _ in range(train_epochs):
                    for bx, by in ld:
                        bx, by = bx.to(self.device), by.to(self.device)
                        opt.zero_grad()
                        logits = model(bx)
                        loss = criterion(logits, by)
                        loss.backward()
                        opt.step()

            # Predict on test
            if hasattr(model, "predict"):
                preds = model.predict(X_test)
                if isinstance(preds, torch.Tensor):
                    preds = preds.cpu().numpy()
            else:
                model.eval()
                with torch.no_grad():
                    logits = model(torch.from_numpy(X_test.astype(np.float32)).to(self.device))
                    preds = torch.argmax(logits, dim=-1).cpu().numpy()

            metrics = compute_multiclass_metrics(y_test, preds, ATTACK_CATEGORIES)
            
            # Param count
            if hasattr(model, "get_parameter_count"):
                p_cnt = model.get_parameter_count()
            else:
                p_cnt = sum(p.numel() for p in model.parameters())

            records.append({
                "variant": name,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "parameters": p_cnt,
                "quantum_enabled": "VQC" in name or "Quantum" in name,
                "fusion_mechanism": "RHF" if "with RHF" in name or "Complete" in name else ("Concatenation" if "no RHF" in name else "None"),
            })

        df = pd.DataFrame(records)
        
        # Calculate quantum contribution delta
        if len(df) >= 2:
            base_f1 = df.loc[df["variant"].str.contains("Classical"), "macro_f1"].values[0]
            df["delta_f1_vs_classical"] = (df["macro_f1"] - base_f1).round(4)

        if results_dir is not None:
            results_dir = Path(results_dir)
            results_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(results_dir / "ablation_study_results.csv", index=False)

        return df
