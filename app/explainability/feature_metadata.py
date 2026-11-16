"""
Feature Metadata Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines FeatureMetadata class for managing dataset feature metadata, descriptions,
data types, units, categories, statistical distributions, missing value ratios, and domain context.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Union


@dataclass
class FeatureMetadata:
    """
    Metadata container and manager for input features in Aegis models.

    Provides feature lookup, category filtering, grouping, statistical summaries,
    preprocessing history, and domain metadata association.
    """

    feature_names: List[str] = field(default_factory=list)
    descriptions: Dict[str, str] = field(default_factory=dict)
    units: Dict[str, str] = field(default_factory=dict)
    data_types: Dict[str, str] = field(default_factory=dict)
    categories: Dict[str, str] = field(default_factory=dict)
    preprocessing: Dict[str, str] = field(default_factory=dict)
    scaling: Dict[str, str] = field(default_factory=dict)
    encoding: Dict[str, str] = field(default_factory=dict)
    importance_ranking: List[str] = field(default_factory=list)
    statistics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    missing_value_ratio: Dict[str, float] = field(default_factory=dict)
    correlation: Dict[str, Dict[str, float]] = field(default_factory=dict)
    domain_info: Dict[str, Any] = field(default_factory=dict)

    def lookup_feature(self, feature_name: str) -> Dict[str, Any]:
        """
        Retrieves complete metadata dictionary for a specific feature.

        Parameters
        ----------
        feature_name : str

        Returns
        -------
        Dict[str, Any]
        """
        if feature_name not in self.feature_names:
            raise KeyError(f"Feature '{feature_name}' not found in FeatureMetadata.")

        return {
            "name": feature_name,
            "description": self.descriptions.get(feature_name, ""),
            "unit": self.units.get(feature_name, ""),
            "data_type": self.data_types.get(feature_name, "float32"),
            "category": self.categories.get(feature_name, "general"),
            "preprocessing": self.preprocessing.get(feature_name, "none"),
            "scaling": self.scaling.get(feature_name, "none"),
            "encoding": self.encoding.get(feature_name, "raw"),
            "statistics": self.statistics.get(feature_name, {}),
            "missing_value_ratio": self.missing_value_ratio.get(feature_name, 0.0),
            "correlation": self.correlation.get(feature_name, {}),
        }

    def filter_features(
        self,
        category: Optional[str] = None,
        data_type: Optional[str] = None,
        max_missing_ratio: Optional[float] = None,
    ) -> List[str]:
        """
        Filters feature names according to criteria.

        Parameters
        ----------
        category : Optional[str]
        data_type : Optional[str]
        max_missing_ratio : Optional[float]

        Returns
        -------
        List[str]
        """
        filtered = []
        for name in self.feature_names:
            if category is not None and self.categories.get(name, "general") != category:
                continue
            if data_type is not None and self.data_types.get(name, "float32") != data_type:
                continue
            if max_missing_ratio is not None and self.missing_value_ratio.get(name, 0.0) > max_missing_ratio:
                continue
            filtered.append(name)
        return filtered

    def group_features_by(self, field_name: str = "category") -> Dict[str, List[str]]:
        """
        Groups feature names by specified metadata field (e.g. category, data_type, scaling).

        Parameters
        ----------
        field_name : str

        Returns
        -------
        Dict[str, List[str]]
        """
        plural_key = f"{field_name}s"
        if field_name == "category":
            plural_key = "categories"
        elif field_name.endswith("y"):
            plural_key = field_name[:-1] + "ies"

        attr_dict = getattr(self, plural_key, getattr(self, f"{field_name}s", getattr(self, field_name, {})))
        if not isinstance(attr_dict, dict):
            attr_dict = {}

        grouped: Dict[str, List[str]] = {}
        for name in self.feature_names:
            group_val = attr_dict.get(name, "unspecified")
            grouped.setdefault(group_val, []).append(name)
        return grouped

    def get_summary(self) -> Dict[str, Any]:
        """Returns aggregate summary of metadata across all features."""
        return {
            "total_features": len(self.feature_names),
            "categories": list(set(self.categories.values())),
            "data_types": list(set(self.data_types.values())),
            "avg_missing_ratio": (
                sum(self.missing_value_ratio.values()) / max(1, len(self.missing_value_ratio))
                if self.missing_value_ratio
                else 0.0
            ),
            "domain_info": self.domain_info,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Converts FeatureMetadata to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureMetadata":
        """Constructs FeatureMetadata from dictionary."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)
