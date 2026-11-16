"""
Multiclass Evaluation Pipeline for CIC-IDS2017.
Evaluates BENIGN and all 11 attack categories simultaneously across all models.
"""
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from pathlib import Path

from ..config.cic_config import ATTACK_CATEGORIES
from .metrics import compute_multiclass_metrics


class MulticlassEvaluator:
    """Multiclass evaluator across all 12 classes."""

    def __init__(self, class_names: Optional[List[str]] = None):
        self.class_names = class_names or ATTACK_CATEGORIES

    def evaluate_all(
        self,
        models: Dict[str, Any],
        X_test: np.ndarray,
        y_test: np.ndarray,
        results_dir: Optional[Path] = None
    ) -> Dict[str, Any]:
        """
        Runs multiclass evaluation across all models.
        """
        summary_records = []
        per_class_records = []
        confusion_records = []

        for model_name, model in models.items():
            if hasattr(model, "predict"):
                preds = model.predict(X_test)
            elif hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test)
                preds = np.argmax(probs, axis=-1)
            else:
                continue

            metrics = compute_multiclass_metrics(y_test, preds, self.class_names)
            
            summary_records.append({
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
            })

            # Per class breakdown
            rep = metrics["classification_report"]
            for cls_name in self.class_names:
                if cls_name in rep:
                    per_class_records.append({
                        "model": model_name,
                        "class_name": cls_name,
                        "precision": round(rep[cls_name]["precision"], 4),
                        "recall": round(rep[cls_name]["recall"], 4),
                        "f1-score": round(rep[cls_name]["f1-score"], 4),
                        "support": int(rep[cls_name]["support"]),
                    })

            # Confusion matrix
            cm = metrics["confusion_matrix"]
            for r_idx, r_name in enumerate(self.class_names):
                for c_idx, c_name in enumerate(self.class_names):
                    confusion_records.append({
                        "model": model_name,
                        "true_class": r_name,
                        "predicted_class": c_name,
                        "count": int(cm[r_idx][c_idx]),
                    })

        df_summary = pd.DataFrame(summary_records)
        df_per_class = pd.DataFrame(per_class_records)
        df_cm = pd.DataFrame(confusion_records)

        if results_dir is not None:
            results_dir = Path(results_dir)
            results_dir.mkdir(parents=True, exist_ok=True)
            df_summary.to_csv(results_dir / "overall_model_comparison.csv", index=False)
            df_per_class.to_csv(results_dir / "multiclass_classification_report.csv", index=False)
            df_cm.to_csv(results_dir / "confusion_matrices.csv", index=False)

        return {
            "summary_df": df_summary,
            "per_class_df": df_per_class,
            "confusion_df": df_cm,
        }
