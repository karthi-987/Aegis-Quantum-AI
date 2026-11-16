"""
Local Setup Script for Aegis Quantum AI (Task 8.6, Step 7).

Validates environment, dependencies, hardware, PyTorch, PennyLane, and creates required project directories.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def setup_environment():
    print("\n" + "=" * 70)
    print("Aegis Quantum AI — Local Environment Setup")
    print("=" * 70 + "\n")

    # 1. Check Python version
    py_ver = sys.version_info
    print(f"[*] Python Version: {py_ver.major}.{py_ver.minor}.{py_ver.micro}")
    if py_ver.major < 3 or (py_ver.major == 3 and py_ver.minor < 10):
        print("[!] Warning: Aegis Quantum AI requires Python 3.10+.")

    # 2. Check PyTorch & CUDA
    try:
        import torch
        print(f"[+] PyTorch: {torch.__version__}")
        print(f"[*] CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"[*] GPU Model: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("[-] PyTorch not installed. Please run: pip install torch")

    # 3. Check PennyLane
    try:
        import pennylane as qml
        print(f"[+] PennyLane: {qml.__version__}")
    except ImportError:
        print("[-] PennyLane not installed. Please run: pip install pennylane")

    # 4. Check PySide6
    try:
        import PySide6
        print(f"[+] PySide6 (Dashboard): {PySide6.__version__}")
    except ImportError:
        print("[-] PySide6 not installed. Please run: pip install PySide6")

    # 5. Create directories
    dirs = [
        "results/hardware",
        "results/datasets",
        "results/experiments",
        "results/baselines",
        "results/ablation",
        "results/benchmarks",
        "results/statistics",
        "results/publication/figures",
        "results/publication/tables",
        "results/reproducibility",
        "docs/final",
        "docs/defense",
        "docs/paper",
        "docs/thesis",
        "checkpoints",
        "logs",
    ]

    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("[+] Project directories created successfully.")

    print("\n" + "=" * 70)
    print("Environment setup check complete!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    setup_environment()
