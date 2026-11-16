"""
Quantum Profiler Module for Aegis Quantum AI (Task 5.7).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Quantum Resource Estimation for NISQ Hardware:
A critical contribution of this work is characterising the quantum overhead
of the hybrid architecture.  This profiler measures:

  1. Quantum circuit execution time — wall-clock time for the PennyLane
     QNode to execute the VQC on the target simulator device.
  2. Encoding time — wall-clock time for QuantumFeatureEncoder to map
     classical compressed features to rotation angles.
  3. Measurement time — estimated time for PauliZ expectation value
     extraction (isolated from circuit evolution time).
  4. Circuit depth — total number of gate layers in the VQC as reported
     by the ``VariationalQuantumCircuit.circuit_depth`` attribute.
  5. Trainable quantum parameters — total number of variational weights θ.
  6. Quantum-to-classical parameter ratio — fraction of all parameters
     that are quantum, relevant for NISQ deployment planning.

These metrics map directly to quantum hardware resource requirements when
the model is migrated from simulation (``default.qubit``) to real QPU
backends (``ibm_quantum``, ``aws_braket``).
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from app.benchmark.benchmark_runner import BenchmarkRunner, BenchmarkResult
from app.core.logging import logger


@dataclass
class QuantumProfileResult:
    """
    Container for quantum profiling outcomes.

    Attributes
    ----------
    num_qubits : int
        Number of logical qubits in the VQC.
    num_quantum_layers : int
        Number of variational layers in the VQC.
    circuit_depth : int
        Estimated total gate depth of the VQC.
    quantum_parameters : int
        Number of trainable quantum variational parameters θ.
    classical_parameters : int
        Number of classical neural network parameters.
    total_parameters : int
        Sum of quantum + classical parameters.
    quantum_ratio : float
        Fraction of quantum parameters (quantum_parameters / total_parameters).
    vqc_execution_ms : BenchmarkResult
        Timing statistics for the full VQC forward pass.
    encoding_ms : BenchmarkResult
        Timing statistics for the QuantumFeatureEncoder forward pass.
    device_name : str
        PennyLane device identifier used during profiling.
    extra : Dict[str, Any]
        Auxiliary quantum metadata.
    """

    num_qubits: int
    num_quantum_layers: int
    circuit_depth: int
    quantum_parameters: int
    classical_parameters: int
    total_parameters: int
    quantum_ratio: float
    vqc_execution_ms: BenchmarkResult
    encoding_ms: BenchmarkResult
    device_name: str = "default.qubit"
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts result to a JSON-serialisable dictionary."""
        return {
            "num_qubits": self.num_qubits,
            "num_quantum_layers": self.num_quantum_layers,
            "circuit_depth": self.circuit_depth,
            "quantum_parameters": self.quantum_parameters,
            "classical_parameters": self.classical_parameters,
            "total_parameters": self.total_parameters,
            "quantum_ratio": round(self.quantum_ratio, 6),
            "device_name": self.device_name,
            "vqc_mean_ms": round(self.vqc_execution_ms.mean_ms, 4),
            "vqc_std_ms": round(self.vqc_execution_ms.std_ms, 4),
            "encoding_mean_ms": round(self.encoding_ms.mean_ms, 4),
            **self.extra,
        }


class QuantumProfiler:
    """
    Quantum Circuit Execution Profiler for AegisQuantumAI.

    Profiles the VQC and QFE modules in isolation to provide accurate quantum
    resource estimates independent of the classical pipeline overhead.

    Parameters
    ----------
    model : nn.Module
        AegisQuantumAI model instance containing ``vqc`` and
        ``quantum_encoder`` sub-modules.
    device : str, default='cpu'
        Torch device string ('cpu' or 'cuda').
    warmup_iterations : int, default=3
        Warmup iterations before timing.
    timed_iterations : int, default=8
        Timed iterations for statistical aggregation.

    Examples
    --------
    >>> profiler = QuantumProfiler(model)
    >>> result = profiler.profile(batch_size=4)
    >>> print(result.vqc_execution_ms.mean_ms)
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        warmup_iterations: int = 3,
        timed_iterations: int = 8,
    ) -> None:
        self.model = model
        self.device = device
        self.runner = BenchmarkRunner(
            warmup_iterations=warmup_iterations,
            timed_iterations=timed_iterations,
            device=device,
        )

    def profile(self, batch_size: int = 4) -> QuantumProfileResult:
        """
        Profile the quantum components of AegisQuantumAI.

        This method isolates the ``quantum_encoder`` (QFE) and ``vqc`` (VQC)
        sub-modules and benchmarks them independently.

        Parameters
        ----------
        batch_size : int, default=4
            Number of samples in the synthetic profiling batch.

        Returns
        -------
        QuantumProfileResult
            Populated quantum profiling result container.

        Raises
        ------
        AttributeError
            If the model does not expose ``vqc`` and ``quantum_encoder``
            sub-modules (i.e., is not AegisQuantumAI).
        """
        if not hasattr(self.model, "vqc"):
            raise AttributeError(
                "Model must have a 'vqc' sub-module.  "
                "Only AegisQuantumAI is supported."
            )
        if not hasattr(self.model, "quantum_encoder"):
            raise AttributeError(
                "Model must have a 'quantum_encoder' sub-module.  "
                "Only AegisQuantumAI is supported."
            )

        vqc = self.model.vqc
        qfe = self.model.quantum_encoder
        cfg = self.model.config

        num_qubits = cfg.num_qubits
        compression_dim = cfg.compression_dim

        # Synthetic compressed feature tensor (output of AdaptiveFeatureCompression)
        x_compressed = torch.randn(batch_size, compression_dim).to(self.device)

        # ── QFE encoding timing ──────────────────────────────────────────────
        def _encode() -> None:
            with torch.no_grad():
                qfe(x_compressed)

        encoding_result = self.runner.run("qfe_encoding", _encode)

        # ── VQC execution timing — feed QFE output ───────────────────────────
        # QFE returns (params_dict, metadata_dict); VQC expects the params dict.
        with torch.no_grad():
            qfe_output = qfe(x_compressed)
        encoded_params = qfe_output[0] if isinstance(qfe_output, tuple) else qfe_output

        def _vqc_forward() -> None:
            with torch.no_grad():
                vqc(encoded_params)

        vqc_result = self.runner.run("vqc_forward", _vqc_forward)

        # ── Parameter counts ─────────────────────────────────────────────────
        q_params = sum(p.numel() for p in vqc.parameters())
        total_params = sum(p.numel() for p in self.model.parameters())
        c_params = total_params - q_params
        q_ratio = q_params / max(total_params, 1)

        # ── Circuit depth ─────────────────────────────────────────────────────
        circuit_depth = getattr(vqc, "circuit_depth", 0)

        logger.info(
            f"[QuantumProfiler] qubits={num_qubits} | depth={circuit_depth} "
            f"| q_params={q_params} | q_ratio={q_ratio:.4f} "
            f"| vqc={vqc_result.mean_ms:.2f}ms | enc={encoding_result.mean_ms:.2f}ms"
        )

        return QuantumProfileResult(
            num_qubits=num_qubits,
            num_quantum_layers=cfg.quantum_layers,
            circuit_depth=circuit_depth,
            quantum_parameters=q_params,
            classical_parameters=c_params,
            total_parameters=total_params,
            quantum_ratio=q_ratio,
            vqc_execution_ms=vqc_result,
            encoding_ms=encoding_result,
            device_name=cfg.device_name,
        )

    def profile_qubit_scaling(
        self,
        qubit_range: Optional[list] = None,
        batch_size: int = 4,
    ) -> Dict[int, QuantumProfileResult]:
        """
        Profile VQC execution time across a range of qubit counts.

        Creates fresh model instances for each qubit count using the base
        config of ``self.model``.

        Parameters
        ----------
        qubit_range : Optional[list], default=[2, 4, 6, 8]
            List of qubit counts to profile.
        batch_size : int, default=4

        Returns
        -------
        Dict[int, QuantumProfileResult]
            Mapping from qubit count → QuantumProfileResult.
        """
        from app.ai.model.aegis_quantum_ai import AegisQuantumAI
        from app.ai.model.model_config import AegisModelConfig

        if qubit_range is None:
            qubit_range = [2, 4, 6, 8]

        base_cfg = self.model.config
        results: Dict[int, QuantumProfileResult] = {}

        for nq in qubit_range:
            compression_dim = max(nq, base_cfg.compression_dim)
            cfg = AegisModelConfig(
                input_dim=base_cfg.input_dim,
                embedding_dim=base_cfg.embedding_dim,
                transformer_layers=base_cfg.transformer_layers,
                transformer_heads=base_cfg.transformer_heads,
                compression_dim=compression_dim,
                num_qubits=nq,
                quantum_layers=base_cfg.quantum_layers,
                fusion_dim=base_cfg.fusion_dim,
                attention_heads=base_cfg.attention_heads,
                classifier_hidden_dim=base_cfg.classifier_hidden_dim,
                num_classes=base_cfg.num_classes,
            )
            fresh_model = AegisQuantumAI(config=cfg)
            profiler = QuantumProfiler(
                model=fresh_model,
                device=self.device,
                warmup_iterations=self.runner.warmup_iterations,
                timed_iterations=self.runner.timed_iterations,
            )
            results[nq] = profiler.profile(batch_size=batch_size)

        return results
