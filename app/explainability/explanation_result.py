"""
Explanation Result Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines ExplanationResult dataclass for encapsulating prediction outputs, feature attributions,
confidence scores, metadata, warnings, visualization artifacts, and export options.
"""

from dataclasses import dataclass, field, asdict
import datetime
import json
import os
import csv
import io
from typing import Dict, Any, List, Optional, Union, Tuple
import numpy as np


def _safe_serialize(val: Any) -> Any:
    """Recursively converts NumPy arrays, Tensors, and datetimes to JSON-safe structures."""
    if isinstance(val, (np.ndarray, np.generic)):
        return val.tolist()
    elif isinstance(val, (list, tuple)):
        return [_safe_serialize(v) for v in val]
    elif isinstance(val, dict):
        return {str(k): _safe_serialize(v) for k, v in val.items()}
    elif isinstance(val, (datetime.datetime, datetime.date)):
        return val.isoformat()
    return val


@dataclass
class ExplanationResult:
    """
    Container for XAI explanation results, feature attributions, and metadata.

    Supports JSON, CSV, Dictionary export/import, pretty printing, hashing,
    and 100% backward compatibility with legacy Aegis XAI modules.
    """

    prediction: Any = None
    prediction_probability: Any = None
    confidence: float = 0.0
    class_label: Optional[Union[str, int]] = None
    feature_importance: Union[Dict[str, float], List[float], np.ndarray] = field(default_factory=dict)
    normalized_importance: Union[Dict[str, float], List[float], np.ndarray] = field(default_factory=dict)
    top_features: List[Tuple[str, float]] = field(default_factory=list)
    explanation_method: str = "default"
    execution_time: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    visualization_paths: List[str] = field(default_factory=list)
    experiment_id: Optional[str] = None
    model_version: Optional[str] = None
    dataset_version: Optional[str] = None

    # Legacy backward-compatibility fields
    shap_summary: Dict[str, Any] = field(default_factory=dict)
    lime_explanation: Dict[str, Any] = field(default_factory=dict)
    attention_weights: Dict[str, Any] = field(default_factory=dict)
    quantum_importance: Dict[str, Any] = field(default_factory=dict)
    generated_reports: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts ExplanationResult to dictionary with serializable structures."""
        res = {
            "prediction": _safe_serialize(self.prediction),
            "prediction_probability": _safe_serialize(self.prediction_probability),
            "confidence": float(self.confidence),
            "class_label": self.class_label,
            "feature_importance": _safe_serialize(self.feature_importance),
            "normalized_importance": _safe_serialize(self.normalized_importance),
            "top_features": _safe_serialize(self.top_features),
            "explanation_method": self.explanation_method,
            "execution_time": float(self.execution_time),
            "timestamp": self.timestamp,
            "metadata": _safe_serialize(self.metadata),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "visualization_paths": list(self.visualization_paths),
            "experiment_id": self.experiment_id,
            "model_version": self.model_version,
            "dataset_version": self.dataset_version,
            "shap_summary": _safe_serialize(self.shap_summary),
            "lime_explanation": _safe_serialize(self.lime_explanation),
            "attention_weights": _safe_serialize(self.attention_weights),
            "quantum_importance": _safe_serialize(self.quantum_importance),
            "generated_reports": dict(self.generated_reports),
        }
        return res

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExplanationResult":
        """Reconstructs ExplanationResult from dictionary."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        if "top_features" in filtered and filtered["top_features"] is not None:
            filtered["top_features"] = [tuple(item) for item in filtered["top_features"]]
        return cls(**filtered)

    def to_json(self, indent: int = 2) -> str:
        """Serializes result to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "ExplanationResult":
        """Deserializes ExplanationResult from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)

    def to_csv(self, file_path: Optional[str] = None) -> str:
        """
        Exports feature importances to CSV format.

        Parameters
        ----------
        file_path : Optional[str], default=None

        Returns
        -------
        str
            CSV formatted string.
        """
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["feature_name", "importance_score", "normalized_score", "rank"])

        if isinstance(self.top_features, list) and len(self.top_features) > 0:
            for rank, (feat, score) in enumerate(self.top_features, 1):
                norm_score = 0.0
                if isinstance(self.normalized_importance, dict):
                    norm_score = self.normalized_importance.get(feat, 0.0)
                writer.writerow([feat, score, norm_score, rank])
        elif isinstance(self.feature_importance, dict):
            for rank, (feat, score) in enumerate(self.feature_importance.items(), 1):
                norm_score = 0.0
                if isinstance(self.normalized_importance, dict):
                    norm_score = self.normalized_importance.get(feat, 0.0)
                writer.writerow([feat, score, norm_score, rank])

        csv_str = output.getvalue()
        if file_path:
            os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(csv_str)
        return csv_str

    @classmethod
    def from_csv(cls, file_path: str, explanation_method: str = "csv_imported") -> "ExplanationResult":
        """Imports ExplanationResult from a feature importance CSV file."""
        feat_imp = {}
        norm_imp = {}
        top_feats = []

        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                feat = row.get("feature_name", "")
                score = float(row.get("importance_score", 0.0))
                norm = float(row.get("normalized_score", 0.0))
                feat_imp[feat] = score
                norm_imp[feat] = norm
                top_feats.append((feat, score))

        return cls(
            feature_importance=feat_imp,
            normalized_importance=norm_imp,
            top_features=top_feats,
            explanation_method=explanation_method,
        )

    def pretty_print(self) -> str:
        """Generates human-readable summary string of explanation results."""
        lines = [
            "=" * 60,
            f"EXPLANATION RESULT SUMMARY [{self.explanation_method.upper()}]",
            "=" * 60,
            f"Timestamp:          {self.timestamp}",
            f"Execution Time:     {self.execution_time:.4f}s",
            f"Confidence:         {self.confidence:.4f}",
            f"Class Label:        {self.class_label}",
            f"Experiment ID:      {self.experiment_id}",
            f"Model Version:      {self.model_version}",
            "-" * 60,
            "TOP FEATURE IMPORTANCES:",
        ]

        top_list = self.top_features
        if not top_list and isinstance(self.feature_importance, dict):
            sorted_imp = sorted(self.feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
            top_list = sorted_imp[:10]

        for rank, (feat, val) in enumerate(top_list[:10], 1):
            lines.append(f"  {rank:2d}. {feat:<25s}: {val:+.6f}")

        if self.warnings:
            lines.append("-" * 60)
            lines.append(f"WARNINGS ({len(self.warnings)}):")
            for w in self.warnings:
                lines.append(f"  - {w}")

        lines.append("=" * 60)
        return "\n".join(lines)

    def serialize(self) -> str:
        """Alias for to_json()."""
        return self.to_json()

    @classmethod
    def deserialize(cls, json_str: str) -> "ExplanationResult":
        """Alias for from_json()."""
        return cls.from_json(json_str)

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, ExplanationResult):
            return False
        return (
            self.explanation_method == other.explanation_method
            and abs(self.confidence - other.confidence) < 1e-6
            and self.experiment_id == other.experiment_id
            and self.model_version == other.model_version
            and self.top_features == other.top_features
        )

    def __hash__(self) -> int:
        return hash((self.explanation_method, self.confidence, self.timestamp, self.experiment_id))
