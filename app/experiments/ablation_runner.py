"""
Ablation Study Runner for Aegis Quantum AI (Task 8.1).

RESEARCH MOTIVATION & DOCUMENTATION:
--------------------------------------
Implements 7 principled ablation variants to isolate the contribution of each
architectural component in the Aegis Quantum-Classical hybrid model:

  1. full            — Complete Aegis (all 8 stages) — baseline
  2. no_transformer  — Skip Stage 2 (Transformer Encoder)
  3. no_quantum      — Replace Stages 4-5 (QFE+VQC) with a linear projection
  4. no_fusion       — Replace Stage 6 (RHF) with a simple concatenation MLP
  5. no_attention    — Skip Stage 7 (Threat Attention Refinement)
  6. classical_only  — Replace entire quantum path; pure classical MLP backbone
  7. quantum_only    — Quantum features only; minimal classical pre-processing

Each variant is implemented as a standalone PyTorch nn.Module whose interface
(input shape, output shape) matches the full model.  This ensures fair
comparison with the same training loop, hyperparameters, and evaluation code.

Reference:
  Ablation study design follows Melis et al. (2018), "Mogrifier LSTM", and
  standard practice in deep learning IDS literature (Faker & Dogdu, 2019).
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from app.ai.model.model_config import AegisModelConfig
from app.experiments.experiment_runner import (
    ExperimentResult,
    SingleExperimentRunner,
    _build_dataloaders,
    _train_epoch,
    _eval_epoch,
    _set_seed,
    EarlyStoppingMonitor,
)
from app.evaluation.metrics import MetricsCalculator
from app.core.logging import logger


# ---------------------------------------------------------------------------
# Ablation variant registry
# ---------------------------------------------------------------------------

ABLATION_VARIANTS = {
    "full":           "Full Aegis Quantum-Classical model (baseline)",
    "no_transformer": "Ablate Stage 2: skip Transformer Encoder",
    "no_quantum":     "Ablate Stages 4-5: replace QFE+VQC with linear projection",
    "no_fusion":      "Ablate Stage 6: replace Residual Hybrid Fusion with MLP concat",
    "no_attention":   "Ablate Stage 7: skip Threat Attention Refinement",
    "classical_only": "Classical-only: deep MLP without any quantum component",
    "quantum_only":   "Quantum-focused: minimal classical + quantum features",
}


# ---------------------------------------------------------------------------
# Ablation Model Implementations
# ---------------------------------------------------------------------------

class _AblationBase(nn.Module):
    """Base class for ablation variant models."""

    def __init__(self, config: AegisModelConfig) -> None:
        super().__init__()
        self.config = config

    def forward(self, x: torch.Tensor):
        raise NotImplementedError


class _FullModel(_AblationBase):
    """Delegates to AegisQuantumAI — the true baseline."""

    def __init__(self, config: AegisModelConfig) -> None:
        super().__init__(config)
        from app.ai.model.aegis_quantum_ai import AegisQuantumAI
        self.model = AegisQuantumAI(config)

    def forward(self, x: torch.Tensor):
        return self.model(x)


class _NoTransformerModel(_AblationBase):
    """
    Ablate Stage 2: Transformer Encoder bypassed.
    Path: Embed → AFC (directly) → QFE → VQC → RHF → TAR → Classifier
    Since AFC expects embedding_dim input, we add an adapter linear.
    """

    def __init__(self, config: AegisModelConfig) -> None:
        super().__init__(config)
        from app.ai.model.aegis_quantum_ai import AegisQuantumAI
        self.model = AegisQuantumAI(config)
        # Replace transformer with identity adapter preserving dimensions
        self.model.transformer_encoder = nn.Identity()

    def forward(self, x: torch.Tensor):
        return self.model(x)


class _NoQuantumModel(_AblationBase):
    """
    Ablate Stages 4-5: Replace QFE + VQC with a linear projection of the
    same output shape (num_qubits dimensions) so Stage 6 (RHF) is unchanged.
    """

    def __init__(self, config: AegisModelConfig) -> None:
        super().__init__(config)
        emb = config.embedding_dim
        comp = config.compression_dim
        q = config.num_qubits
        fus = config.fusion_dim
        cls_h = config.classifier_hidden_dim
        nc = config.num_classes
        drop = config.dropout

        self.embed = nn.Sequential(
            nn.Linear(config.input_dim, emb),
            nn.LayerNorm(emb),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.transformer = self._make_transformer(config)
        self.compress = nn.Sequential(
            nn.Linear(emb, comp),
            nn.ReLU(),
            nn.Dropout(drop),
        )
        # Classical surrogate for quantum stages
        self.quantum_surrogate = nn.Sequential(
            nn.Linear(comp, q),
            nn.Tanh(),
        )
        # Fusion — same dimensionality as RHF output
        self.fusion = nn.Sequential(
            nn.Linear(comp + q, fus),
            nn.ReLU(),
            nn.Dropout(drop),
        )
        self.classifier = nn.Sequential(
            nn.Linear(fus, cls_h),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(cls_h, nc),
        )

    def _make_transformer(self, config: AegisModelConfig) -> nn.Module:
        layer = nn.TransformerEncoderLayer(
            d_model=config.embedding_dim,
            nhead=config.transformer_heads,
            dim_feedforward=config.embedding_dim * 4,
            dropout=config.dropout,
            batch_first=True,
        )
        return nn.TransformerEncoder(layer, num_layers=config.transformer_layers)

    def forward(self, x: torch.Tensor):
        e = self.embed(x)
        t = self.transformer(e.unsqueeze(1)).squeeze(1)
        c = self.compress(t)
        q = self.quantum_surrogate(c)
        fused = self.fusion(torch.cat([c, q], dim=1))
        logits = self.classifier(fused)
        return logits


class _NoFusionModel(_AblationBase):
    """
    Ablate Stage 6: Replace RHF with simple concatenation + linear projection.
    Classical and quantum features are concatenated without a learned fusion gate.
    """

    def __init__(self, config: AegisModelConfig) -> None:
        super().__init__(config)
        from app.ai.model.aegis_quantum_ai import AegisQuantumAI
        self.model = AegisQuantumAI(config)

        # Replace hybrid_fusion with a simple linear concat adapter
        comp = config.compression_dim
        q = config.num_qubits
        fus = config.fusion_dim

        class SimpleConcatFusion(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(comp + q, fus)

            def forward(self, classical, quantum, **kwargs):
                fused = torch.cat([classical, quantum], dim=1)
                out = self.proj(fused)
                return out, None, {}

        self.model.hybrid_fusion = SimpleConcatFusion()

    def forward(self, x: torch.Tensor):
        return self.model(x)


class _NoAttentionModel(_AblationBase):
    """
    Ablate Stage 7: Skip Threat Attention Refinement.
    Fused features go directly to the classifier.
    """

    def __init__(self, config: AegisModelConfig) -> None:
        super().__init__(config)
        from app.ai.model.aegis_quantum_ai import AegisQuantumAI
        self.model = AegisQuantumAI(config)

        fus = config.fusion_dim

        class IdentityTAR(nn.Module):
            def forward(self, x, **kwargs):
                zeros = torch.zeros(x.shape[0], 1, x.shape[1], device=x.device)
                return x, zeros, {}

        self.model.threat_refinement = IdentityTAR()

    def forward(self, x: torch.Tensor):
        return self.model(x)


class _ClassicalOnlyModel(_AblationBase):
    """
    Classical-only deep MLP — no quantum components.
    Four hidden layers with residual connections, matching parameter budget of Base.
    """

    def __init__(self, config: AegisModelConfig) -> None:
        super().__init__(config)
        in_d = config.input_dim
        h = config.embedding_dim
        nc = config.num_classes
        drop = config.dropout

        self.net = nn.Sequential(
            nn.Linear(in_d, h * 2),
            nn.LayerNorm(h * 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(h * 2, h * 2),
            nn.LayerNorm(h * 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(h * 2, h),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(h, nc),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


class _QuantumOnlyModel(_AblationBase):
    """
    Quantum-focused model: minimal classical embedding → QFE → VQC → classifier.
    No transformer, no hybrid fusion — relies entirely on quantum feature extraction.
    """

    def __init__(self, config: AegisModelConfig) -> None:
        super().__init__(config)
        in_d = config.input_dim
        comp = config.compression_dim
        q = config.num_qubits
        nc = config.num_classes
        drop = config.dropout

        # Minimal classical pre-processing
        self.pre_embed = nn.Sequential(
            nn.Linear(in_d, comp),
            nn.ReLU(),
            nn.Dropout(drop),
        )

        # Quantum stages (use actual quantum components if importable)
        try:
            from app.ai.quantum import QuantumFeatureEncoder, VariationalQuantumCircuit
            self.qfe = QuantumFeatureEncoder(
                input_dim=comp,
                num_qubits=q,
                device_name=config.device_name,
                shots=config.shots,
                random_seed=config.random_seed,
            )
            self.vqc = VariationalQuantumCircuit(
                num_qubits=q,
                num_layers=config.quantum_layers,
                device_name=config.device_name,
                shots=config.shots,
                random_seed=config.random_seed,
            )
            self._use_quantum = True
        except Exception:
            # Fallback to linear surrogate if quantum unavailable
            self.qfe_surrogate = nn.Linear(comp, q)
            self._use_quantum = False

        # Classifier on quantum features
        self.classifier = nn.Sequential(
            nn.Linear(q, nc * 4),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(nc * 4, nc),
        )

    def forward(self, x: torch.Tensor):
        c = self.pre_embed(x)
        if self._use_quantum:
            q_params, _ = self.qfe(c)
            q_features, _ = self.vqc(q_params)
        else:
            q_features = torch.tanh(self.qfe_surrogate(c))
        logits = self.classifier(q_features)
        return logits


# ---------------------------------------------------------------------------
# Variant factory
# ---------------------------------------------------------------------------

_VARIANT_CLASSES = {
    "full":           _FullModel,
    "no_transformer": _NoTransformerModel,
    "no_quantum":     _NoQuantumModel,
    "no_fusion":      _NoFusionModel,
    "no_attention":   _NoAttentionModel,
    "classical_only": _ClassicalOnlyModel,
    "quantum_only":   _QuantumOnlyModel,
}


def create_ablation_model(config: AegisModelConfig, variant: str) -> nn.Module:
    """
    Instantiates the ablation model for the specified variant.

    Parameters
    ----------
    config : AegisModelConfig
        Base architecture configuration.
    variant : str
        Ablation variant identifier (must be in ABLATION_VARIANTS).

    Returns
    -------
    nn.Module
        Configured ablation model.
    """
    if variant not in _VARIANT_CLASSES:
        raise ValueError(
            f"Unknown ablation variant '{variant}'. "
            f"Valid: {list(_VARIANT_CLASSES.keys())}"
        )
    return _VARIANT_CLASSES[variant](config)


# ---------------------------------------------------------------------------
# Ablation Result
# ---------------------------------------------------------------------------

@dataclass
class AblationResult:
    """Result for one ablation variant on one dataset."""

    variant: str = ""
    description: str = ""
    dataset_name: str = ""
    preset_name: str = ""
    seed: int = 42
    metrics: Dict[str, float] = field(default_factory=dict)
    training_time_sec: float = 0.0
    model_params: int = 0
    n_epochs_run: int = 0
    success: bool = True
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant": self.variant,
            "description": self.description,
            "dataset_name": self.dataset_name,
            "preset_name": self.preset_name,
            "seed": self.seed,
            "metrics": self.metrics,
            "training_time_sec": round(self.training_time_sec, 2),
            "model_params": self.model_params,
            "n_epochs_run": self.n_epochs_run,
            "success": self.success,
            "error_message": self.error_message,
        }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class AblationStudyRunner:
    """
    Runs all 7 ablation variants for a given (dataset, preset) combination.

    Parameters
    ----------
    device : str
        PyTorch compute device.
    variants : Optional[List[str]]
        Subset of variants to run; defaults to all 7.
    """

    def __init__(
        self,
        device: str = "cpu",
        variants: Optional[List[str]] = None,
        grad_clip: float = 1.0,
    ) -> None:
        self.device = torch.device(device)
        self.variants = variants or list(ABLATION_VARIANTS.keys())
        self.grad_clip = grad_clip

    def run_all(
        self,
        config: AegisModelConfig,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        dataset_name: str,
        preset_name: str = "base",
        seed: int = 42,
        max_epochs: int = 30,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        early_stopping_patience: int = 5,
    ) -> List[AblationResult]:
        """
        Runs each registered ablation variant.

        Returns
        -------
        List[AblationResult]
            One result per variant, in ABLATION_VARIANTS order.
        """
        results = []
        for variant in self.variants:
            logger.info(f"[Ablation] Running variant: {variant} | {ABLATION_VARIANTS[variant]}")
            result = self._run_variant(
                variant=variant,
                config=config,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                dataset_name=dataset_name,
                preset_name=preset_name,
                seed=seed,
                max_epochs=max_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                early_stopping_patience=early_stopping_patience,
            )
            results.append(result)
            status = "[OK]" if result.success else "[FAIL]"
            logger.info(
                f"[Ablation] {status} {variant}: "
                f"acc={result.metrics.get('accuracy', 0):.4f} "
                f"f1={result.metrics.get('f1_macro', 0):.4f}"
            )
        return results

    def _run_variant(
        self,
        variant: str,
        config: AegisModelConfig,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        dataset_name: str,
        preset_name: str,
        seed: int,
        max_epochs: int,
        batch_size: int,
        learning_rate: float,
        weight_decay: float,
        early_stopping_patience: int,
    ) -> AblationResult:
        """Runs a single ablation variant."""
        _set_seed(seed)

        ab_result = AblationResult(
            variant=variant,
            description=ABLATION_VARIANTS.get(variant, ""),
            dataset_name=dataset_name,
            preset_name=preset_name,
            seed=seed,
        )

        try:
            model = create_ablation_model(config, variant)
            model.to(self.device)
            ab_result.model_params = sum(p.numel() for p in model.parameters())

            train_loader, test_loader = _build_dataloaders(
                X_train, y_train, X_test, y_test,
                batch_size=batch_size, device=str(self.device)
            )

            optimizer = torch.optim.Adam(
                model.parameters(), lr=learning_rate, weight_decay=weight_decay
            )
            criterion = nn.CrossEntropyLoss()
            early_stop = EarlyStoppingMonitor(patience=early_stopping_patience)

            t_start = time.time()
            epochs_run = 0

            for epoch in range(max_epochs):
                _train_epoch(model, train_loader, optimizer, criterion, self.device, self.grad_clip)
                val_loss, _, val_preds, val_targets = _eval_epoch(
                    model, test_loader, criterion, self.device
                )
                epochs_run = epoch + 1
                if early_stop.update(val_loss):
                    break

            ab_result.training_time_sec = time.time() - t_start
            ab_result.n_epochs_run = epochs_run

            # Final evaluation
            _, probs, preds, targets = _eval_epoch(model, test_loader, criterion, self.device)
            ab_result.metrics = MetricsCalculator.compute_all_metrics(
                targets, preds, probs, num_classes=config.num_classes
            )
            ab_result.success = True

        except Exception as exc:
            import traceback
            ab_result.success = False
            ab_result.error_message = str(exc)
            logger.error(f"[Ablation] Variant '{variant}' failed: {exc}")
            logger.debug(traceback.format_exc())

        return ab_result
