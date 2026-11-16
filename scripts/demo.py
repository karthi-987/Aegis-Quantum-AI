"""
Lightweight Project Demonstration Script for Aegis Quantum AI (Task 8.6, Step 15).

Demonstrates forward pass, prediction, confidence estimation, and latency profiling on synthetic sample inputs.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.model_config import AegisModelConfig
from app.version import PROJECT_NAME, VERSION


def run_demo():
    print("\n" + "=" * 70)
    print(f"AEGIS QUANTUM AI — DEMONSTRATION MODE (v{VERSION})")
    print("=" * 70 + "\n")

    # 1. Instantiate model
    print("[1] Initializing Aegis Quantum AI Model (Preset: Small)...")
    config = AegisModelConfig.from_preset("small")
    model = AegisQuantumAI(config)
    model.eval()
    print(f"    - Model Version: {config.model_version}")
    print(f"    - Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"    - Logical Qubits: {config.num_qubits}")

    # 2. Generate small synthetic input batch
    print("\n[2] Generating Synthetic Intrusion Features (1 sample x 40 features)...")
    torch.manual_seed(42)
    dummy_x = torch.randn(1, 40)
    class_names = ["Normal / Benign", "DoS / DDoS", "Probe / PortScan", "R2L / BruteForce", "U2R / Injection"]

    # 3. Perform inference
    print("\n[3] Executing Hybrid Quantum-Classical Forward Pass...")
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, probs, metadata = model(dummy_x, return_metadata=True)
    t1 = time.perf_counter()

    pred_class_idx = int(probs.argmax(dim=1).item())
    confidence = float(probs[0, pred_class_idx].item())


    # 4. Display results
    print("\n" + "-" * 50)
    print("DEMONSTRATION INFERENCE RESULT")
    print("-" * 50)
    print(f"  Predicted Threat Class : {class_names[pred_class_idx]} (Class {pred_class_idx})")
    print(f"  Confidence Score       : {confidence * 100:.2f}%")
    print(f"  Inference Latency      : {(t1 - t0) * 1000:.2f} ms")
    print("-" * 50)
    print("\nPer-Class Probabilities:")
    for i, name in enumerate(class_names):
        p = float(probs[0, i].item())
        bar = "#" * int(p * 20)
        print(f"  Class {i} [{name:<20}] : {p * 100:6.2f}% | {bar}")

    print("\n" + "=" * 70)
    print("DEMONSTRATION COMPLETE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_demo()
