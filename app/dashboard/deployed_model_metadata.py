"""
Centralized Metadata Source for Deployed Aegis Quantum AI Model (Task 9.21).

Single source of truth for deployed model specifications across all frontend dashboard tabs.
"""

from typing import Dict, Any, List

DEPLOYED_MODEL_METADATA: Dict[str, Any] = {
    "model_name": "Aegis Quantum AI",
    "model_version": "v1.0-Base",
    "checkpoint_path": "experiments/task_9_13_final_locked/checkpoints/aegis_quantum_ai_base.pt",
    "parameter_count": 647234,
    "parameter_count_formatted": "647,234",
    "logical_qubits": 4,
    "vqc_layers": 2,
    "trainable_quantum_params": 24,
    "classical_params": 535813,
    "quantum_backend": "default.qubit",
    "dataset": "NSL-KDD Unified 5-Class Benchmark",
    "train_samples": 72619,
    "val_samples": 15562,
    "test_samples": 37792,
    "preprocessing": "StandardScaler (fitted on 88,181 training samples)",
    "input_dim": 40,
    "num_classes": 5,
    "threat_classes": [
        "Normal Traffic",
        "Denial of Service (DoS)",
        "Port Probe Scan",
        "Remote-to-Local (R2L)",
        "User-to-Root (U2R)",
    ],
    "model_size_mb": "2.59 MB",
    "estimated_flops": "12.8 MFLOPs",
    "inference_latency_ms": "9.44 ms / batch",
}


def get_deployed_model_metadata() -> Dict[str, Any]:
    """Returns a copy of the centralized deployed model metadata dictionary."""
    return DEPLOYED_MODEL_METADATA.copy()
