"""
Task 9.1 Project & Environment Inspector Script.
Collects all actual values from codebase, environment, hardware, datasets, and git metadata.
"""

import hashlib
import json
import os
import platform
import sys
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.model.model_config import AegisModelConfig, AEGIS_PRESETS
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.experiments.hardware_reporter import collect_hardware_info


def inspect_git():
    git_info = {}
    try:
        git_info["branch"] = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
        git_info["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        git_info["commit_short"] = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        git_info["last_commit"] = subprocess.check_output(["git", "log", "-1", "--oneline"], text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        git_info["working_tree_clean"] = len(status) == 0
    except Exception as e:
        git_info["error"] = str(e)
    return git_info


def inspect_model():
    base_cfg = AegisModelConfig.from_preset("base")
    model = AegisQuantumAI(base_cfg)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    quantum_params = 0
    if hasattr(model, "vqc") and hasattr(model.vqc, "vqc_layer"):
        quantum_params = sum(p.numel() for p in model.vqc.vqc_layer.parameters())
    elif hasattr(model, "quantum_encoder"):
        # Let's check quantum layers
        for name, param in model.named_parameters():
            if "vqc" in name or "quantum" in name:
                quantum_params += param.numel()

    return {
        "model_name": "AegisQuantumAI",
        "preset_used": "base",
        "input_dim": base_cfg.input_dim,
        "embedding_dim": base_cfg.embedding_dim,
        "transformer_layers": base_cfg.transformer_layers,
        "transformer_heads": base_cfg.transformer_heads,
        "compressed_dim": base_cfg.compression_dim,
        "num_qubits": base_cfg.num_qubits,
        "vqc_layers": base_cfg.vqc_layers,
        "quantum_device": base_cfg.quantum_device,
        "encoding_method": base_cfg.encoding_method,
        "fusion_dim": base_cfg.fusion_dim,
        "threat_attention_heads": base_cfg.threat_attention_heads,
        "num_classes": base_cfg.num_classes,
        "dropout": base_cfg.dropout,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "quantum_parameters": quantum_params,
    }


def inspect_datasets():
    data_dir = PROJECT_ROOT / "data"
    datasets_dir = PROJECT_ROOT / "datasets"
    
    found_files = []
    for d in [data_dir, datasets_dir]:
        if d.exists():
            for root, dirs, files in os.walk(d):
                for f in files:
                    if f.endswith((".csv", ".parquet", ".npt", ".npz", ".json")):
                        found_files.append(os.path.join(root, f))
    return found_files


def main():
    print("=== GIT METADATA ===")
    print(json.dumps(inspect_git(), indent=2))
    
    print("\n=== MODEL CONFIGURATION ===")
    print(json.dumps(inspect_model(), indent=2))
    
    print("\n=== FOUND DATASETS ===")
    print(inspect_datasets())
    
    print("\n=== HARDWARE INFO ===")
    print(json.dumps(collect_hardware_info(), indent=2))


if __name__ == "__main__":
    main()
