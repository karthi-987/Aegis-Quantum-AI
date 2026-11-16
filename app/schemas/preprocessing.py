"""
Pydantic schemas for the Data Preprocessing Module — Task 2.3.

All schemas follow strict typing and provide sensible defaults aligned
with the pipeline configuration documented in the implementation plan.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ─────────────────────────────────────────────────────────────────────────────
# Sub-configuration schemas (building blocks for PipelineConfiguration)
# ─────────────────────────────────────────────────────────────────────────────

class MissingValueConfig(BaseModel):
    """Configuration for missing value imputation step."""

    numeric_strategy: str = Field(
        default="mean",
        description=(
            "Imputation strategy for numeric columns. "
            "Options: 'mean', 'median', 'constant', 'drop'"
        ),
    )
    categorical_strategy: str = Field(
        default="most_frequent",
        description=(
            "Imputation strategy for categorical columns. "
            "Options: 'most_frequent', 'constant', 'drop'"
        ),
    )
    numeric_fill_value: float = Field(
        default=0.0,
        description="Constant fill value used when numeric_strategy='constant'.",
    )
    categorical_fill_value: str = Field(
        default="missing",
        description="Constant fill value used when categorical_strategy='constant'.",
    )

    @field_validator("numeric_strategy")
    @classmethod
    def validate_numeric_strategy(cls, v: str) -> str:
        allowed = {"mean", "median", "constant", "drop"}
        if v not in allowed:
            raise ValueError(f"numeric_strategy must be one of {allowed}")
        return v

    @field_validator("categorical_strategy")
    @classmethod
    def validate_categorical_strategy(cls, v: str) -> str:
        allowed = {"most_frequent", "constant", "drop"}
        if v not in allowed:
            raise ValueError(f"categorical_strategy must be one of {allowed}")
        return v


class DuplicateConfig(BaseModel):
    """Configuration for duplicate row removal step."""

    keep: str = Field(
        default="first",
        description=(
            "Strategy for handling duplicates. "
            "Options: 'first' (keep first occurrence), "
            "'last' (keep last occurrence), "
            "'none' (drop all duplicates including originals)."
        ),
    )

    @field_validator("keep")
    @classmethod
    def validate_keep(cls, v: str) -> str:
        allowed = {"first", "last", "none"}
        if v not in allowed:
            raise ValueError(f"keep must be one of {allowed}")
        return v


class EncoderConfiguration(BaseModel):
    """Configuration for categorical encoding step."""

    method: str = Field(
        default="label",
        description=(
            "Encoding strategy. "
            "Options: 'label' (LabelEncoder), "
            "'onehot' (OneHotEncoder via pd.get_dummies), "
            "'ordinal' (OrdinalEncoder)."
        ),
    )
    columns: List[str] = Field(
        default_factory=list,
        description=(
            "Explicit list of columns to encode. "
            "Leave empty to auto-detect all object/category columns."
        ),
    )

    @field_validator("method")
    @classmethod
    def validate_method(cls, v: str) -> str:
        allowed = {"label", "onehot", "ordinal"}
        if v not in allowed:
            raise ValueError(f"Encoding method must be one of {allowed}")
        return v


class ScalerConfiguration(BaseModel):
    """Configuration for feature scaling step."""

    method: str = Field(
        default="standard",
        description=(
            "Scaling strategy. "
            "Options: 'standard' (StandardScaler), "
            "'minmax' (MinMaxScaler), "
            "'robust' (RobustScaler), "
            "'normalizer' (Normalizer)."
        ),
    )
    columns: List[str] = Field(
        default_factory=list,
        description=(
            "Explicit list of numeric columns to scale. "
            "Leave empty to auto-scale all numeric columns."
        ),
    )

    @field_validator("method")
    @classmethod
    def validate_method(cls, v: str) -> str:
        allowed = {"standard", "minmax", "robust", "normalizer"}
        if v not in allowed:
            raise ValueError(f"Scaling method must be one of {allowed}")
        return v


class OutlierConfig(BaseModel):
    """Configuration for optional outlier detection and handling step."""

    enabled: bool = Field(
        default=False,
        description="Enable or disable the outlier handling step.",
    )
    method: str = Field(
        default="iqr",
        description=(
            "Outlier detection method. "
            "Options: 'iqr' (Interquartile Range), 'zscore' (Z-Score)."
        ),
    )
    action: str = Field(
        default="clip",
        description=(
            "Action to take on detected outliers. "
            "Options: 'remove' (drop rows), 'clip' (clamp values), "
            "'ignore' (detect only, no transformation)."
        ),
    )
    threshold: float = Field(
        default=1.5,
        gt=0,
        description=(
            "Detection threshold. "
            "IQR method: IQR multiplier (default 1.5). "
            "Z-Score method: standard deviation cutoff (default 3.0)."
        ),
    )

    @field_validator("method")
    @classmethod
    def validate_method(cls, v: str) -> str:
        allowed = {"iqr", "zscore"}
        if v not in allowed:
            raise ValueError(f"Outlier method must be one of {allowed}")
        return v

    @field_validator("action")
    @classmethod
    def validate_action(cls, v: str) -> str:
        allowed = {"remove", "clip", "ignore"}
        if v not in allowed:
            raise ValueError(f"Outlier action must be one of {allowed}")
        return v


class FeatureSelectionConfig(BaseModel):
    """Configuration for optional feature selection step."""

    enabled: bool = Field(
        default=False,
        description="Enable or disable the feature selection step.",
    )
    method: str = Field(
        default="variance",
        description=(
            "Feature selection strategy. "
            "Options: 'variance' (VarianceThreshold), "
            "'correlation' (remove highly correlated features), "
            "'manual' (keep only specified columns)."
        ),
    )
    variance_threshold: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Minimum variance a feature must have to be retained "
            "(used with method='variance')."
        ),
    )
    correlation_threshold: float = Field(
        default=0.95,
        gt=0.0,
        le=1.0,
        description=(
            "Pearson correlation coefficient above which one of a feature pair "
            "is removed (used with method='correlation')."
        ),
    )
    manual_columns: List[str] = Field(
        default_factory=list,
        description=(
            "Explicit list of columns to KEEP "
            "(required when method='manual')."
        ),
    )

    @field_validator("method")
    @classmethod
    def validate_method(cls, v: str) -> str:
        allowed = {"variance", "correlation", "manual"}
        if v not in allowed:
            raise ValueError(f"Feature selection method must be one of {allowed}")
        return v


class SplitConfiguration(BaseModel):
    """Configuration for train / validation / test dataset split."""

    train_ratio: float = Field(
        default=0.70,
        gt=0.0,
        lt=1.0,
        description="Fraction of data for the training set.",
    )
    val_ratio: float = Field(
        default=0.15,
        gt=0.0,
        lt=1.0,
        description="Fraction of data for the validation set.",
    )
    test_ratio: float = Field(
        default=0.15,
        gt=0.0,
        lt=1.0,
        description="Fraction of data for the test set.",
    )
    random_seed: int = Field(
        default=42,
        description="Random seed for reproducible splits.",
    )
    stratify: bool = Field(
        default=False,
        description=(
            "If True, stratify the split on the auto-detected target column. "
            "Falls back to random split if target column is not suitable."
        ),
    )

    @field_validator("test_ratio")
    @classmethod
    def validate_ratios_sum(cls, test_ratio: float, info: Any) -> float:
        data = info.data
        train = data.get("train_ratio", 0.70)
        val = data.get("val_ratio", 0.15)
        total = round(train + val + test_ratio, 6)
        if abs(total - 1.0) > 0.01:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total}."
            )
        return test_ratio


# ─────────────────────────────────────────────────────────────────────────────
# Top-level Pipeline Configuration
# ─────────────────────────────────────────────────────────────────────────────

class PipelineConfiguration(BaseModel):
    """
    Master configuration schema for the preprocessing pipeline.
    All sub-configurations use sensible defaults and are individually overridable.
    """

    missing_values: MissingValueConfig = Field(
        default_factory=MissingValueConfig,
        description="Missing value imputation configuration.",
    )
    duplicates: DuplicateConfig = Field(
        default_factory=DuplicateConfig,
        description="Duplicate row removal configuration.",
    )
    encoding: EncoderConfiguration = Field(
        default_factory=EncoderConfiguration,
        description="Categorical feature encoding configuration.",
    )
    scaling: ScalerConfiguration = Field(
        default_factory=ScalerConfiguration,
        description="Feature scaling configuration.",
    )
    outliers: OutlierConfig = Field(
        default_factory=OutlierConfig,
        description="Outlier detection and handling configuration.",
    )
    feature_selection: FeatureSelectionConfig = Field(
        default_factory=FeatureSelectionConfig,
        description="Feature selection configuration.",
    )
    split: SplitConfiguration = Field(
        default_factory=SplitConfiguration,
        description="Train / validation / test split configuration.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# API Request / Response schemas
# ─────────────────────────────────────────────────────────────────────────────

class PreprocessingRequest(BaseModel):
    """
    Request body for POST /api/v1/datasets/{dataset_id}/preprocess.
    All configuration fields are optional — defaults produce a standard pipeline.
    """

    config: PipelineConfiguration = Field(
        default_factory=PipelineConfiguration,
        description=(
            "Full pipeline configuration. Submit an empty body {} to run "
            "the pipeline with default settings."
        ),
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "config": {
                    "missing_values": {
                        "numeric_strategy": "mean",
                        "categorical_strategy": "most_frequent",
                    },
                    "duplicates": {"keep": "first"},
                    "encoding": {"method": "label"},
                    "scaling": {"method": "standard"},
                    "outliers": {"enabled": False},
                    "feature_selection": {"enabled": False},
                    "split": {
                        "train_ratio": 0.70,
                        "val_ratio": 0.15,
                        "test_ratio": 0.15,
                        "random_seed": 42,
                        "stratify": False,
                    },
                }
            }
        }
    }


class OutputPaths(BaseModel):
    """File system paths for all generated preprocessing outputs."""

    processed_dataset: str = Field(description="Full processed dataset CSV path.")
    training_set: str = Field(description="Training split CSV path.")
    validation_set: str = Field(description="Validation split CSV path.")
    test_set: str = Field(description="Test split CSV path.")
    artifacts_dir: str = Field(description="Directory containing serialised artifacts.")
    report: str = Field(description="Preprocessing report JSON path.")


class PreprocessingResponse(BaseModel):
    """Response for POST /api/v1/datasets/{dataset_id}/preprocess."""

    dataset_id: str = Field(description="Dataset identifier.")
    status: str = Field(description="Pipeline execution status (e.g. 'COMPLETED').")
    processing_time_ms: float = Field(
        description="Total preprocessing wall-clock time in milliseconds."
    )

    # Shape summary
    rows_before: int = Field(description="Total rows in the original dataset.")
    rows_after: int = Field(description="Rows remaining after deduplication/outlier removal.")
    columns_before: int = Field(description="Column count before feature selection.")
    columns_after: int = Field(description="Column count after feature selection.")

    # Split sizes
    train_rows: int = Field(description="Row count in the training split.")
    val_rows: int = Field(description="Row count in the validation split.")
    test_rows: int = Field(description="Row count in the test split.")

    # Pipeline summary
    encoding_method: str = Field(description="Categorical encoding method applied.")
    scaling_method: str = Field(description="Feature scaling method applied.")
    pipeline_version: str = Field(
        default="1.0.0", description="Preprocessing pipeline version."
    )

    # Paths
    output_paths: OutputPaths = Field(description="Generated output file paths.")


class PreprocessingReport(BaseModel):
    """
    Full JSON report returned by GET /api/v1/datasets/{dataset_id}/preprocessing-report.
    Mirrors the JSON file saved to datasets/reports/.
    """

    dataset_id: str
    pipeline_version: str
    preprocessing_date: str
    processing_time_ms: float

    # Dataset shape
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int

    # Step-level details
    missing_values_report: Dict[str, Any]
    duplicates_report: Dict[str, Any]
    data_types_report: Dict[str, Any]
    encoding_report: Dict[str, Any]
    scaling_report: Dict[str, Any]
    outlier_report: Optional[Dict[str, Any]] = None
    feature_selection_report: Optional[Dict[str, Any]] = None
    split_report: Dict[str, Any]

    # Paths
    output_paths: Dict[str, str]

    # Configuration used
    pipeline_config: Dict[str, Any]


class ProcessedDatasetResponse(BaseModel):
    """
    Response for GET /api/v1/datasets/{dataset_id}/processed.
    Returns metadata about the processed outputs without reloading the CSVs.
    """

    dataset_id: str
    original_dataset_name: str
    preprocessing_date: str
    pipeline_version: str

    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int

    train_rows: int
    val_rows: int
    test_rows: int

    encoding_method: str
    scaling_method: str

    output_paths: OutputPaths
