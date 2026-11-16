"""
Metrics Tracker Module for Aegis Quantum AI (Task 4.3).

Tracks loss, accuracy, precision, recall, F1 score, gradient norm, and throughput per epoch.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import torch


class MetricsTracker:
    """
    Epoch Metrics Tracker.

    Accumulates mini-batch predictions and targets to compute classification metrics:
    - Loss
    - Accuracy
    - Macro Precision
    - Macro Recall
    - Macro F1 Score
    - Sample Throughput (samples/sec)
    """

    def __init__(self, num_classes: int = 5) -> None:
        self.num_classes = num_classes
        self.reset()

    def reset(self) -> None:
        """Resets metric aggregators for new epoch."""
        self.losses: List[float] = []
        self.all_predictions: List[np.ndarray] = []
        self.all_targets: List[np.ndarray] = []
        self.total_samples: int = 0

    def update(
        self,
        logits_or_probs: torch.Tensor,
        targets: torch.Tensor,
        loss_val: float,
    ) -> None:
        """
        Accumulates mini-batch predictions and target labels.

        Parameters
        ----------
        logits_or_probs : torch.Tensor
            Model output tensor of shape (B, num_classes).
        targets : torch.Tensor
            Target labels tensor of shape (B,).
        loss_val : float
            Mini-batch loss value.
        """
        with torch.no_grad():
            self.losses.append(float(loss_val))
            preds = torch.argmax(logits_or_probs, dim=-1).cpu().numpy()
            targs = targets.cpu().numpy()

            self.all_predictions.append(preds)
            self.all_targets.append(targs)
            self.total_samples += len(targs)

    def compute_epoch_metrics(self, elapsed_sec: float = 0.0) -> Dict[str, float]:
        """
        Computes aggregated classification metrics for current epoch.

        Parameters
        ----------
        elapsed_sec : float, default=0.0
            Total elapsed epoch duration in seconds.

        Returns
        -------
        Dict[str, float]
            Epoch metrics dictionary.
        """
        if not self.losses or self.total_samples == 0:
            return {
                "loss": 0.0,
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "throughput": 0.0,
            }

        avg_loss = float(np.mean(self.losses))

        preds = np.concatenate(self.all_predictions)
        targs = np.concatenate(self.all_targets)

        # Accuracy
        acc = float(np.mean(preds == targs))

        # Precision, Recall, F1 per class (Macro Average)
        precisions = []
        recalls = []
        f1s = []

        for c in range(self.num_classes):
            tp = int(np.sum((preds == c) & (targs == c)))
            fp = int(np.sum((preds == c) & (targs != c)))
            fn = int(np.sum((preds != c) & (targs == c)))

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

        macro_prec = float(np.mean(precisions))
        macro_rec = float(np.mean(recalls))
        macro_f1 = float(np.mean(f1s))

        throughput = float(self.total_samples / elapsed_sec) if elapsed_sec > 0 else 0.0

        return {
            "loss": round(avg_loss, 4),
            "accuracy": round(acc, 4),
            "precision": round(macro_prec, 4),
            "recall": round(macro_rec, 4),
            "f1_score": round(macro_f1, 4),
            "throughput": round(throughput, 2),
        }
