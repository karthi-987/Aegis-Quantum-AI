"""
Attack-Specific Comparative Evaluation Pipeline (Table XI reproduction).
Evaluates each attack category individually against BENIGN in binary classification:
Positive class = Selected attack
Negative class = BENIGN
Uses identical held-out test partition for every comparable model.
"""
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from pathlib import Path

from ..config.cic_config import ATTACK_CATEGORIES, LABEL_TO_ID
from .metrics import compute_binary_metrics


class AttackSpecificEvaluator:
    """
    Evaluates Aegis and comparison models across each attack type.
    """

    def __init__(self, attack_list: Optional[List[str]] = None):
        self.attacks = attack_list or [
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

    def evaluate_attack(
        self,
        attack_name: str,
        models: Dict[str, Any],
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Filters test partition to only {BENIGN (0), Selected Attack (K)}.
        Evaluates binary performance for each model.
        """
        benign_id = LABEL_TO_ID["BENIGN"]
        attack_id = LABEL_TO_ID.get(attack_name)
        if attack_id is None:
            return []

        # Filter binary slice
        mask = (y_test == benign_id) | (y_test == attack_id)
        if not np.any(mask):
            return []

        X_slice = X_test[mask]
        y_slice = y_test[mask]
        # Binary target: 1 for attack, 0 for benign
        y_bin = (y_slice == attack_id).astype(int)

        results = []
        for model_name, model in models.items():
            # Get predictions
            if hasattr(model, "predict_proba"):
                try:
                    probs_all = model.predict_proba(X_slice)
                    # Prob of the specific attack class
                    if probs_all.shape[1] > attack_id:
                        p_atk = probs_all[:, attack_id]
                        # Relative probability vs benign
                        p_ben = probs_all[:, benign_id]
                        denom = p_atk + p_ben + 1e-12
                        prob_bin = p_atk / denom
                    else:
                        prob_bin = probs_all[:, -1]
                except Exception:
                    prob_bin = np.zeros(len(y_bin))
            else:
                prob_bin = np.zeros(len(y_bin))

            if hasattr(model, "predict"):
                preds_raw = model.predict(X_slice)
                pred_bin = (preds_raw == attack_id).astype(int)
            else:
                pred_bin = (prob_bin >= 0.5).astype(int)

            metrics = compute_binary_metrics(y_bin, pred_bin, prob_bin)
            metrics["model"] = model_name
            metrics["attack"] = attack_name
            metrics["n_attack_samples"] = int(np.sum(y_bin == 1))
            metrics["n_benign_samples"] = int(np.sum(y_bin == 0))
            results.append(metrics)

        return results

    def run_full_evaluation(
        self,
        models: Dict[str, Any],
        X_test: np.ndarray,
        y_test: np.ndarray,
        results_dir: Optional[Path] = None
    ) -> pd.DataFrame:
        """
        Runs binary evaluation across all 11 attack categories for all models.
        Generates Table XI comparison DataFrame.
        """
        all_records = []
        for atk in self.attacks:
            res_list = self.evaluate_attack(atk, models, X_test, y_test)
            all_records.extend(res_list)

        df = pd.DataFrame(all_records)
        
        # Calculate delta between Aegis and baselines
        if "Aegis Quantum AI" in models and not df.empty:
            aegis_rows = df[df["model"] == "Aegis Quantum AI"].set_index("attack")
            deltas = []
            for _, row in df.iterrows():
                atk = row["attack"]
                if atk in aegis_rows.index:
                    aegis_f1 = aegis_rows.loc[atk, "f1"]
                    delta_f1 = round(aegis_f1 - row["f1"], 4)
                else:
                    delta_f1 = 0.0
                deltas.append(delta_f1)
            df["delta_f1_vs_aegis"] = deltas

        if results_dir is not None:
            results_dir = Path(results_dir)
            results_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(results_dir / "attack_specific_comparison.csv", index=False)

        return df
