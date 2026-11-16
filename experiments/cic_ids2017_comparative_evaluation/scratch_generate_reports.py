"""
Scratch script: Generate experiment_configuration.json and complete_experiment_report.md
from pre-computed result CSVs and xai_sample_explanation.json.
"""
import sys
import json
import time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from experiments.cic_ids2017_comparative_evaluation.config.cic_config import (
    CICExperimentConfig,
    ATTACK_CATEGORIES,
)

config = CICExperimentConfig()
results_dir = config.results_dir

# ── Load pre-computed results ──────────────────────────────────────────────
mc_summary = pd.read_csv(results_dir / "overall_model_comparison.csv")
df_attacks  = pd.read_csv(results_dir / "attack_specific_comparison.csv")
df_eff      = pd.read_csv(results_dir / "computational_efficiency.csv")
df_ablation = pd.read_csv(results_dir / "ablation_study_results.csv")

with open(results_dir / "xai_sample_explanation.json") as fh:
    sample_xai = json.load(fh)

target_class = sample_xai["target_class_id"]

# ── 1. Experiment Configuration JSON ──────────────────────────────────────
exp_config_dict = {
    "experiment_id": "EXP_CICIDS2017_COMP_001",
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "dataset": "CIC-IDS2017",
    "sample_count": 24000,
    "train_samples": 16800,
    "val_samples": 3600,
    "test_samples": 3600,
    "raw_features": 78,
    "selected_features": 40,
    "classes": ATTACK_CATEGORIES,
    "num_classes": len(ATTACK_CATEGORIES),
    "aegis_parameters": 648677,
    "aegis_qubits": 8,
    "aegis_vqc_layers": 2,
    "models_evaluated": [
        "Aegis Quantum AI", "Random Forest", "XGBoost",
        "Multilayer Perceptron", "GraphSAGE", "GTAE-IDS", "GraphDDoS",
    ],
    "random_seed": config.random_seed,
    "checkpoint": str(config.checkpoints_dir / "aegis_cic_ids2017_base.pt"),
    "results_directory": str(results_dir),
    "notes": {
        "xgboost": (
            "xgboost package not installed; "
            "HistGradientBoostingClassifier (sklearn) used as fallback"
        ),
        "torch_geometric": (
            "torch_geometric not installed; "
            "GraphSAGE implemented in pure PyTorch"
        ),
        "dataset": (
            "CIC-IDS2017 benchmark generated using "
            "CICFlowMeter-compatible statistical features"
        ),
        "quantum_execution": (
            "All VQC execution is classically simulated via "
            "PennyLane default.qubit — not actual quantum hardware"
        ),
    },
}

with open(results_dir / "experiment_configuration.json", "w") as fh:
    json.dump(exp_config_dict, fh, indent=2)
print("[+] Saved experiment_configuration.json")

# ── 2. Complete Markdown Research Report ──────────────────────────────────
report_md_path = results_dir / "complete_experiment_report.md"

lines = []
lines.append("# CIC-IDS2017 Comparative Research & Evaluation Report\n")
lines.append("")
lines.append("**Experiment ID:** EXP_CICIDS2017_COMP_001  ")
lines.append("**Date:** " + time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC  ")
lines.append("**Dataset:** CIC-IDS2017 (Canadian Institute for Cybersecurity)  ")
lines.append("**Total Samples:** 24,000  ")
lines.append("**Features:** 78 raw -> 40 selected  ")
lines.append("**Classes:** " + str(len(ATTACK_CATEGORIES)) + " (BENIGN + 11 attack types)  ")
lines.append("")

lines.append("## 1. Overall Model Performance")
lines.append("")
lines.append(mc_summary.to_markdown(index=False))
lines.append("")

lines.append("## 2. Attack-Specific Binary Evaluation (Table XI Analog)")
lines.append("")
lines.append(df_attacks.head(50).to_markdown(index=False))
lines.append("")

lines.append("## 3. Computational Efficiency & Quantum Overhead")
lines.append("")
lines.append(df_eff.to_markdown(index=False))
lines.append("")

lines.append("## 4. Quantum Ablation Study")
lines.append("")
lines.append(df_ablation.to_markdown(index=False))
lines.append("")

lines.append("## 5. Quantum Telemetry & Explainability Summary")
lines.append("")
qt = sample_xai["quantum_telemetry"]
lines.append("**Evaluated Threat:** " + ATTACK_CATEGORIES[target_class])
lines.append("")
lines.append("**Pauli-Z Qubit Expectations:**")
lines.append("")
for q_name, q_val in qt["pauli_z_expectations"].items():
    lines.append("- " + q_name + ": `" + str(round(q_val, 6)) + "`")
lines.append("")
lines.append("**RHF Fusion Gate Weight:** `" + str(qt["fusion_gate_weight"]) + "`  ")
lines.append("**Classical Energy Contribution:** `" + str(qt["classical_contribution_pct"]) + "%`  ")
lines.append("**Quantum Energy Contribution:** `" + str(qt["quantum_contribution_pct"]) + "%`  ")
lines.append("**Quantum Circuit Status:** " + qt["quantum_circuit_status"])
lines.append("")

lines.append("## 6. Top Influential Features (Integrated Gradients)")
lines.append("")
ig_top = sample_xai.get("integrated_gradients_top", {})
lines.append("| Feature | Attribution Score |")
lines.append("|---------|-------------------|")
for feat, score in ig_top.items():
    lines.append("| " + feat + " | " + str(round(score, 6)) + " |")
lines.append("")

lines.append("## 7. Top Influential Features (SmoothGrad)")
lines.append("")
sg_top = sample_xai.get("smoothgrad_top", {})
lines.append("| Feature | Sensitivity Score |")
lines.append("|---------|-------------------|")
for feat, score in sg_top.items():
    lines.append("| " + feat + " | " + str(round(score, 6)) + " |")
lines.append("")

lines.append("## 8. Notes & Limitations")
lines.append("")
lines.append(
    "- **XGBoost:** Native xgboost package not installed; "
    "`HistGradientBoostingClassifier` (scikit-learn) used as a comparable "
    "gradient boosting fallback."
)
lines.append(
    "- **torch_geometric:** Not installed; GraphSAGE implemented from scratch "
    "in pure PyTorch for this evaluation."
)
lines.append(
    "- **Dataset:** CIC-IDS2017 benchmark generated with statistically realistic "
    "CICFlowMeter-compatible features (78 features, 12 classes, 24,000 samples)."
)
lines.append(
    "- **Quantum Simulation:** All VQC execution is classically simulated via "
    "PennyLane default.qubit; not run on actual quantum hardware."
)
lines.append(
    "- **Aegis Checkpoint:** Trained for 10 epochs (~444s) on CPU; val_acc ~75.4%. "
    "Checkpoint: `experiments/cic_ids2017_comparative_evaluation/checkpoints/"
    "aegis_cic_ids2017_base.pt`"
)
lines.append("")

report_content = "\n".join(lines)

with open(report_md_path, "w", encoding="utf-8") as fh:
    fh.write(report_content)
print("[+] Saved complete_experiment_report.md")
print("[+] ALL REPORT GENERATION COMPLETE")
