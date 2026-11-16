"""
Predictions Exporter — Aegis Quantum AI (Task 8.3, Step 9).

Saves per-sample predictions to:
  results/experiments/<dataset>/<model>/seed_<seed>/predictions.csv

Columns:
  sample_id, true_label, predicted_label, prob_class_0..N

Required for: ROC curves, PR curves, calibration curves, confusion matrices,
              statistical analysis, McNemar tests.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np


def save_predictions(
    output_dir: str,
    y_true: Union[np.ndarray, List[int]],
    y_pred: Union[np.ndarray, List[int]],
    y_prob: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    split: str = "test",
) -> str:
    """
    Saves per-sample ground-truth labels and model predictions to CSV.

    Parameters
    ----------
    output_dir : str
        Directory path for this experiment seed (e.g. results/experiments/NSL-KDD/small/seed_42/).
    y_true : array-like of int
        True class labels.
    y_pred : array-like of int
        Predicted class labels.
    y_prob : np.ndarray, shape (N, C), optional
        Predicted class probabilities. If None, saves only predicted labels.
    class_names : List[str], optional
        Human-readable class names for column headers.
    split : str
        Split identifier ('test', 'val', 'train').

    Returns
    -------
    str
        Absolute path of the saved predictions CSV.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    n_samples = len(y_true)
    n_classes  = y_prob.shape[1] if y_prob is not None else int(max(y_true.max(), y_pred.max()) + 1)

    if class_names is None:
        class_names = [f"class_{i}" for i in range(n_classes)]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / f"predictions_{split}.csv"
    prob_headers = [f"prob_{class_names[i].replace(' ', '_')}" for i in range(n_classes)]

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        header = ["sample_id", "true_label", "predicted_label"] + prob_headers
        writer.writerow(header)

        for i in range(n_samples):
            row = [i, int(y_true[i]), int(y_pred[i])]
            if y_prob is not None:
                row.extend([round(float(y_prob[i, c]), 6) for c in range(n_classes)])
            else:
                row.extend([0.0] * n_classes)
            writer.writerow(row)

    # Save a compact metadata sidecar
    meta = {
        "split":      split,
        "n_samples":  n_samples,
        "n_classes":  n_classes,
        "class_names": class_names,
        "accuracy":   float((y_true == y_pred).mean()),
        "csv_path":   str(csv_path.resolve()),
    }
    meta_path = out / f"predictions_{split}_meta.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return str(csv_path.resolve())


def load_predictions(csv_path: str):
    """
    Loads a predictions CSV back into numpy arrays.

    Returns
    -------
    y_true, y_pred, y_prob, class_names
    """
    rows = []
    with open(csv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        headers = reader.fieldnames or []
        prob_cols = [h for h in headers if h.startswith("prob_")]
        for row in reader:
            rows.append(row)

    y_true = np.array([int(r["true_label"]) for r in rows])
    y_pred = np.array([int(r["predicted_label"]) for r in rows])
    y_prob = np.array([[float(r[c]) for c in prob_cols] for r in rows]) if prob_cols else None
    class_names = [c.replace("prob_", "").replace("_", " ") for c in prob_cols]
    return y_true, y_pred, y_prob, class_names
