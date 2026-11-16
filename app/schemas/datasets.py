"""
Pydantic schemas for the Aegis Quantum AI Dataset Management Module.

Covers:
    Upload response, validation results, metadata, per-column statistics,
    missing-value reports, duplicate analysis, feature-type summary,
    memory usage, target/class distribution, quality scoring, and
    frontend-optimised preview and detail responses.
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# 1. Upload Response
# ─────────────────────────────────────────────────────────────────────────────

class DatasetUploadResponse(BaseModel):
    """Response schema returned immediately after uploading a dataset."""
    dataset_id: str = Field(..., description="Unique generated identifier for dataset")
    filename: str = Field(..., description="Original filename of uploaded CSV")
    upload_time: str = Field(..., description="ISO 8601 timestamp of upload")
    file_size_bytes: int = Field(..., description="File size in bytes")
    file_size_formatted: str = Field(..., description="Human-readable file size")
    status: str = Field(..., description="Current dataset status (e.g. uploaded)")
    rows: int = Field(..., description="Total row count")
    columns: int = Field(..., description="Total column count")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Validation Result
# ─────────────────────────────────────────────────────────────────────────────

class DatasetValidationResult(BaseModel):
    """Schema representing dataset validation results."""
    is_valid: bool = Field(..., description="Overall validity flag")
    is_empty: bool = Field(..., description="True if dataset has 0 rows")
    dimensions: Dict[str, int] = Field(..., description="Row and column counts")
    file_size_bytes: int = Field(..., description="Raw file size in bytes")
    encoding: str = Field(..., description="Detected file encoding")
    total_missing_values: int = Field(..., description="Total count of missing values")
    missing_by_column: Dict[str, int] = Field(
        ..., description="Per-column missing value counts (only columns with > 0)"
    )
    duplicate_rows_count: int = Field(..., description="Number of duplicate rows")
    empty_columns: List[str] = Field(..., description="Columns where all values are NaN")
    invalid_column_names: List[str] = Field(..., description="Malformed column names")
    warnings: List[str] = Field(..., description="Non-critical issues detected")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Metadata Schema (existing — preserved for backward compat)
# ─────────────────────────────────────────────────────────────────────────────

class DatasetMetadataSchema(BaseModel):
    """Full dataset metadata schema."""
    dataset_id: str
    dataset_name: str
    file_name: str
    upload_date: str
    rows: int
    columns: int
    feature_names: List[str]
    feature_types: Dict[str, str]
    memory_usage_bytes: int
    memory_usage_formatted: str
    file_size_bytes: int
    file_size_formatted: str
    encoding: str
    target_column: Optional[str] = None
    class_count: Optional[int] = None
    status: str


# ─────────────────────────────────────────────────────────────────────────────
# 4. Legacy Statistics Schema (backward compat — DO NOT REMOVE)
# ─────────────────────────────────────────────────────────────────────────────

class DatasetStatisticsSchema(BaseModel):
    """
    Detailed statistical metrics for a dataset.
    Preserved for backward compatibility with existing endpoints.
    """
    total_rows: int
    total_columns: int
    missing_value_count: int
    duplicate_row_count: int
    numeric_features: List[str]
    categorical_features: List[str]
    data_type_summary: Dict[str, Any]
    class_distribution: Optional[Dict[str, int]] = None
    numeric_summary: Optional[Dict[str, Any]] = None


# ─────────────────────────────────────────────────────────────────────────────
# 5. Preview Schema (existing — preserved for backward compat)
# ─────────────────────────────────────────────────────────────────────────────

class DatasetPreviewSchema(BaseModel):
    """Frontend-optimised dataset preview schema."""
    shape: Dict[str, int] = Field(
        ..., description="Dataset dimensions: {rows, columns}"
    )
    preview_row_count: int = Field(
        ..., description="Number of rows included in this preview"
    )
    columns: List[str] = Field(..., description="Ordered list of column names")
    data_types: Dict[str, str] = Field(
        ..., description="Mapping of column name → pandas dtype string"
    )
    rows: List[Dict[str, Any]] = Field(
        ..., description="List of row records (list-of-dicts, NaN → null)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. Summary Schema (existing — preserved for backward compat)
# ─────────────────────────────────────────────────────────────────────────────

class DatasetSummarySchema(BaseModel):
    """Summary schema for the list-datasets endpoint."""
    dataset_id: str
    name: str
    upload_date: str
    rows: int
    columns: int
    file_size_formatted: str
    status: str


# ─────────────────────────────────────────────────────────────────────────────
# 7. Legacy Detail Response (existing — preserved for backward compat)
# ─────────────────────────────────────────────────────────────────────────────

class DatasetDetailResponse(BaseModel):
    """
    Complete dataset details containing metadata, validation summary,
    and statistics. Used by GET /datasets/{id}.
    """
    metadata: DatasetMetadataSchema
    validation: DatasetValidationResult
    statistics: DatasetStatisticsSchema


# ─────────────────────────────────────────────────────────────────────────────
# 8. NEW — Column-level Statistics
# ─────────────────────────────────────────────────────────────────────────────

class ColumnStatistics(BaseModel):
    """Per-column statistical profile."""
    column_name: str = Field(..., description="Column name")
    data_type: str = Field(..., description="Pandas dtype string (e.g. int64, object)")
    null_count: int = Field(..., description="Number of null/NaN values in this column")
    null_percentage: float = Field(
        ..., description="Percentage of rows that are null (0.0–100.0)"
    )
    unique_values: int = Field(..., description="Count of unique non-null values")
    sample_value: Optional[str] = Field(
        None, description="First non-null value (coerced to string)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 9. NEW — Missing Values Report
# ─────────────────────────────────────────────────────────────────────────────

class MissingValuesReport(BaseModel):
    """Dataset-level missing value summary."""
    total_missing_values: int = Field(
        ..., description="Total count of missing cells across the whole dataset"
    )
    missing_per_column: Dict[str, int] = Field(
        ...,
        description=(
            "Mapping of column name → missing count "
            "(only columns with at least one missing value)"
        ),
    )
    missing_percentage: float = Field(
        ...,
        description=(
            "Percentage of ALL cells (rows × columns) that are missing (0.0–100.0)"
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 10. NEW — Duplicate Analysis
# ─────────────────────────────────────────────────────────────────────────────

class DuplicateReport(BaseModel):
    """Duplicate row analysis."""
    duplicate_rows: int = Field(..., description="Number of exact duplicate rows")
    duplicate_percentage: float = Field(
        ..., description="Percentage of rows that are duplicates (0.0–100.0)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 11. NEW — Feature Type Summary
# ─────────────────────────────────────────────────────────────────────────────

class FeatureTypeSummary(BaseModel):
    """Breakdown of dataset columns by inferred feature type."""
    numeric_count: int = Field(..., description="Count of numeric (int/float) columns")
    categorical_count: int = Field(..., description="Count of object/string columns")
    boolean_count: int = Field(..., description="Count of boolean columns")
    datetime_count: int = Field(..., description="Count of datetime columns")
    numeric_features: List[str] = Field(..., description="Names of numeric columns")
    categorical_features: List[str] = Field(..., description="Names of categorical columns")
    boolean_features: List[str] = Field(..., description="Names of boolean columns")
    datetime_features: List[str] = Field(..., description="Names of datetime columns")


# ─────────────────────────────────────────────────────────────────────────────
# 12. NEW — Memory Usage Report
# ─────────────────────────────────────────────────────────────────────────────

class MemoryUsageReport(BaseModel):
    """In-memory footprint of the loaded dataset."""
    memory_bytes: int = Field(..., description="Memory usage in bytes")
    memory_kb: float = Field(..., description="Memory usage in kilobytes")
    memory_mb: float = Field(..., description="Memory usage in megabytes")


# ─────────────────────────────────────────────────────────────────────────────
# 13. NEW — Target / Class Analysis
# ─────────────────────────────────────────────────────────────────────────────

class TargetAnalysis(BaseModel):
    """
    Target column and class distribution analysis.

    If no target column is detected, `found` is False and `warning` explains why.
    """
    found: bool = Field(..., description="True if a target/label column was detected")
    target_column: Optional[str] = Field(None, description="Name of the target column")
    num_classes: Optional[int] = Field(
        None, description="Number of unique classes in the target column"
    )
    class_names: List[str] = Field(
        default_factory=list, description="Ordered list of class names"
    )
    class_counts: Dict[str, int] = Field(
        default_factory=dict,
        description="Mapping of class name → row count",
    )
    class_percentages: Dict[str, float] = Field(
        default_factory=dict,
        description="Mapping of class name → percentage of total rows",
    )
    warning: Optional[str] = Field(
        None,
        description=(
            "Warning message when no target column is found. "
            "Not raised as an error — dataset analysis continues normally."
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 14. NEW — Quality Score
# ─────────────────────────────────────────────────────────────────────────────

class QualityScore(BaseModel):
    """
    Dataset quality score between 0 and 100 with an associated grade.

    Grades:
        Excellent — 90 to 100
        Good      — 75 to 89
        Average   — 50 to 74
        Poor      — 0 to 49
    """
    score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Quality score between 0.0 and 100.0",
    )
    grade: str = Field(
        ...,
        description="Qualitative grade: Excellent | Good | Average | Poor",
    )
    penalty_breakdown: Dict[str, float] = Field(
        ...,
        description=(
            "Per-category penalty points applied: "
            "missing_values, duplicate_rows, empty_columns, "
            "small_dataset, invalid_column_names"
        ),
    )
    total_penalty: float = Field(
        ..., description="Sum of all applied penalties"
    )
    explanation: str = Field(
        ..., description="Human-readable summary of the scoring rationale"
    )


# ─────────────────────────────────────────────────────────────────────────────
# 15. NEW — Full Extended Statistics Schema
# ─────────────────────────────────────────────────────────────────────────────

class DatasetStatistics(BaseModel):
    """
    Comprehensive dataset statistics schema produced by the Analysis Engine.

    Returned by GET /api/v1/datasets/{dataset_id}/statistics.
    """
    # General
    dataset_id: str = Field(..., description="Unique dataset identifier")
    dataset_name: str = Field(..., description="Dataset display name (stem of filename)")
    upload_date: str = Field(..., description="ISO 8601 upload timestamp")
    file_size_bytes: int = Field(..., description="Raw CSV file size in bytes")
    file_size_formatted: str = Field(..., description="Human-readable file size")
    total_rows: int = Field(..., description="Number of rows in the dataset")
    total_columns: int = Field(..., description="Number of columns in the dataset")
    num_features: int = Field(
        ..., description="Number of feature columns (= total_columns)"
    )
    analysis_time_ms: float = Field(
        ..., description="Time taken to compute statistics (milliseconds)"
    )

    # Column-level
    column_statistics: List[ColumnStatistics] = Field(
        ..., description="Per-column statistical profile for every column"
    )

    # Missing values
    missing_values: MissingValuesReport = Field(
        ..., description="Dataset-level missing value metrics"
    )

    # Duplicates
    duplicates: DuplicateReport = Field(
        ..., description="Duplicate row analysis"
    )

    # Feature types
    feature_types: FeatureTypeSummary = Field(
        ..., description="Column count and names by inferred feature type"
    )

    # Memory
    memory: MemoryUsageReport = Field(
        ..., description="Dataset in-memory footprint"
    )

    # Target / class distribution
    target_analysis: TargetAnalysis = Field(
        ..., description="Target column detection and class distribution"
    )

    # Quality score
    quality_score: QualityScore = Field(
        ..., description="Dataset quality score (0–100) with grade and breakdown"
    )

    # Numeric descriptive statistics
    numeric_summary: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Descriptive statistics (mean, std, min, p25, median, p75, max) "
            "for each numeric column"
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 16. NEW — API Response Wrappers
# ─────────────────────────────────────────────────────────────────────────────

class StatisticsResponse(BaseModel):
    """
    Top-level response schema for GET /api/v1/datasets/{dataset_id}/statistics.
    """
    dataset_id: str = Field(..., description="Unique dataset identifier")
    dataset_name: str = Field(..., description="Dataset display name")
    statistics: DatasetStatistics = Field(
        ..., description="Full computed statistics object"
    )


class PreviewResponse(BaseModel):
    """
    Enhanced response schema for GET /api/v1/datasets/{dataset_id}/preview.
    Adds dataset identification fields alongside the preview data.
    """
    dataset_id: str = Field(..., description="Dataset identifier")
    dataset_name: str = Field(..., description="Dataset display name")
    preview: DatasetPreviewSchema = Field(
        ..., description="Row-level preview data"
    )


class MetadataResponse(BaseModel):
    """
    Full-detail response schema for GET /api/v1/datasets/{dataset_id}.

    Combines:
        - Core metadata (shape, types, dates, encoding)
        - Validation report
        - Statistics summary
        - Quality score
        - Upload information
        - Dataset status
    """
    # Identity & Upload Info
    dataset_id: str = Field(..., description="Unique dataset identifier")
    dataset_name: str = Field(..., description="Dataset display name")
    file_name: str = Field(..., description="Original uploaded filename")
    upload_date: str = Field(..., description="ISO 8601 upload timestamp")
    status: str = Field(..., description="Dataset lifecycle status (e.g. READY)")

    # File Info
    file_size_bytes: int = Field(..., description="Raw CSV file size in bytes")
    file_size_formatted: str = Field(..., description="Human-readable file size")
    encoding: str = Field(..., description="Detected file encoding")

    # Shape
    rows: int = Field(..., description="Number of rows")
    columns: int = Field(..., description="Number of columns")

    # Features
    feature_names: List[str] = Field(..., description="Ordered list of column names")
    feature_types: Dict[str, str] = Field(
        ..., description="Mapping of column name → feature type"
    )
    target_column: Optional[str] = Field(None, description="Detected target column name")
    class_count: Optional[int] = Field(
        None, description="Number of unique classes in target column"
    )

    # Memory
    memory_usage_bytes: int = Field(..., description="In-memory footprint in bytes")
    memory_usage_formatted: str = Field(..., description="Human-readable memory usage")

    # Quality Score Summary
    quality_score: QualityScore = Field(
        ..., description="Dataset quality score with grade and breakdown"
    )

    # Validation Report
    validation: DatasetValidationResult = Field(
        ..., description="Full CSV validation report"
    )

    # Statistics Summary
    statistics_summary: DatasetStatisticsSchema = Field(
        ...,
        description="Summary statistics (legacy format for quick dashboard display)",
    )
