"""
Configuration for CIC-IDS2017 Comparative Evaluation Module.
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any

# Root directory of this experimental module
MODULE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = MODULE_ROOT.parent.parent

# 12 Target classes requested
ATTACK_CATEGORIES: List[str] = [
    "BENIGN",
    "DoS Slowloris",
    "DoS Slowhttptest",
    "DoS Hulk",
    "DoS GoldenEye",
    "Heartbleed",
    "FTP-Patator",
    "SSH-Patator",
    "Web Attack – Brute Force",
    "Infiltration",
    "PortScan",
    "DDoS",
]

LABEL_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(ATTACK_CATEGORIES)}
ID_TO_LABEL: Dict[int, str] = {idx: name for idx, name in enumerate(ATTACK_CATEGORIES)}

# Canonical CICFlowMeter 78 feature columns
CIC_FEATURES: List[str] = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
    "Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Header Length.1", "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min"
]

@dataclass
class CICExperimentConfig:
    """Experiment Configuration Parameters."""
    random_seed: int = 42
    n_samples: int = 24000
    test_size: float = 0.15
    val_size: float = 0.15
    train_size: float = 0.70
    
    # Feature dimensions
    raw_feature_dim: int = len(CIC_FEATURES)
    selected_feature_dim: int = 40  # compressed / top features aligned for quantum embedding
    num_classes: int = len(ATTACK_CATEGORIES)
    
    # Architecture hyperparameters for Aegis-CIC
    embedding_dim: int = 128
    transformer_layers: int = 2
    transformer_heads: int = 8
    compression_dim: int = 64
    num_qubits: int = 8
    quantum_layers: int = 2
    fusion_dim: int = 64
    attention_heads: int = 4
    classifier_hidden_dim: int = 128
    dropout: float = 0.1
    device_name: str = "default.qubit"
    
    # Training
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    
    # Paths
    raw_data_dir: Path = MODULE_ROOT / "datasets" / "raw"
    processed_data_dir: Path = MODULE_ROOT / "datasets" / "processed"
    artifacts_dir: Path = MODULE_ROOT / "preprocessing" / "artifacts"
    checkpoints_dir: Path = MODULE_ROOT / "checkpoints"
    results_dir: Path = MODULE_ROOT / "results"
    reports_dir: Path = MODULE_ROOT / "reports"
