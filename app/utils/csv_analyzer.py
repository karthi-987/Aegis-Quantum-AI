"""
CSVAnalyzer — Core Dataset Analysis Engine for Aegis Quantum AI.

Provides static/class methods for:
    - Loading CSV files with multi-encoding fallback
    - Dataset validation (empty, malformed, encoding errors)
    - Metadata extraction (shape, dtypes, target column detection)
    - Full statistical analysis (per-column, missing, duplicates, memory, target)
    - Dataset Quality Score calculation (0–100 with grade)
    - Frontend-optimised preview generation

All methods are pure functions (no side effects) and operate on an already-loaded
pandas DataFrame wherever possible to avoid redundant I/O.
"""
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.core.exceptions import DatasetValidationException, InvalidFileException
from app.core.logging import logger


class CSVAnalyzer:
    """
    Utility class for validating CSV files, extracting metadata,
    calculating statistical metrics, and generating frontend previews.

    All public methods are @classmethods or @staticmethods so the class
    can be used without instantiation.
    """

    SUPPORTED_ENCODINGS: List[str] = ["utf-8", "latin1", "iso-8859-1", "cp1252"]

    # Common names for the supervised-learning target column
    TARGET_COLUMN_CANDIDATES: List[str] = [
        "target", "label", "class", "y", "output",
        "response", "outcome", "status",
    ]

    # ──────────────────────────────────────────────────────────────────────────
    # 1. Loading
    # ──────────────────────────────────────────────────────────────────────────

    @classmethod
    def load_dataframe(cls, file_path: Path) -> Tuple[pd.DataFrame, str]:
        """
        Attempts to read CSV file using various supported encodings.

        Returns
        -------
        Tuple[pd.DataFrame, str]
            The loaded DataFrame and the encoding that succeeded.

        Raises
        ------
        InvalidFileException
            If the file does not exist, is empty, or cannot be decoded.
        """
        if not file_path.exists():
            raise InvalidFileException(f"File not found at path: {file_path}")

        file_size = file_path.stat().st_size
        if file_size == 0:
            raise InvalidFileException("Uploaded file is empty (0 bytes).")

        last_error: Optional[Exception] = None
        for encoding in cls.SUPPORTED_ENCODINGS:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                logger.info(f"Successfully loaded CSV with encoding: {encoding}")
                return df, encoding
            except Exception as exc:
                last_error = exc

        logger.error(
            f"Failed to read CSV with encodings {cls.SUPPORTED_ENCODINGS}: "
            f"{str(last_error)}"
        )
        raise InvalidFileException(
            f"Unsupported or corrupted CSV file encoding. "
            f"Could not parse file. Details: {str(last_error)}"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # 2. Validation
    # ──────────────────────────────────────────────────────────────────────────

    @classmethod
    def validate(
        cls,
        df: pd.DataFrame,
        file_size: int,
        encoding: str,
    ) -> Dict[str, Any]:
        """
        Performs thorough validation checks on the dataset.

        Returns
        -------
        Dict[str, Any]
            Validation summary including is_valid flag, warnings list,
            missing/duplicate/empty-column metrics.

        Raises
        ------
        DatasetValidationException
            If the dataset is completely empty (0 rows).
        """
        is_empty = df.empty
        rows, cols = df.shape

        if is_empty or rows == 0:
            raise DatasetValidationException(
                message="Dataset has 0 rows.",
                details={"is_valid": False, "error": "EMPTY_DATASET"},
            )

        # Missing values
        null_counts = df.isnull().sum()
        total_missing = int(null_counts.sum())
        missing_by_column: Dict[str, int] = {
            col: int(count) for col, count in null_counts.items() if count > 0
        }

        # Duplicate rows
        duplicate_rows = int(df.duplicated().sum())

        # Completely-empty columns (all NaN)
        empty_columns: List[str] = [
            col for col in df.columns if df[col].isnull().all()
        ]

        # Invalid column names (Unnamed or whitespace-only)
        invalid_column_names: List[str] = [
            str(col) for col in df.columns
            if str(col).startswith("Unnamed:") or not str(col).strip()
        ]

        is_valid = (
            rows > 0
            and cols > 0
            and len(empty_columns) == 0
            and len(invalid_column_names) == 0
        )

        warnings: List[str] = []
        if duplicate_rows > 0:
            warnings.append(f"Found {duplicate_rows} duplicate rows.")
        if total_missing > 0:
            warnings.append(
                f"Found {total_missing} missing values across columns."
            )
        if empty_columns:
            warnings.append(
                f"Columns with all missing values: {empty_columns}"
            )
        if invalid_column_names:
            warnings.append(
                f"Invalid column names found: {invalid_column_names}"
            )

        return {
            "is_valid": is_valid,
            "is_empty": is_empty,
            "dimensions": {"rows": rows, "columns": cols},
            "file_size_bytes": file_size,
            "encoding": encoding,
            "total_missing_values": total_missing,
            "missing_by_column": missing_by_column,
            "duplicate_rows_count": duplicate_rows,
            "empty_columns": empty_columns,
            "invalid_column_names": invalid_column_names,
            "warnings": warnings,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # 3. Target-column detection
    # ──────────────────────────────────────────────────────────────────────────

    @classmethod
    def detect_target_column(cls, df: pd.DataFrame) -> Optional[str]:
        """
        Heuristically detects the target/label column.

        Strategy:
            1. Match column name against known candidates (case-insensitive).
            2. Fall back to the last column if it has ≤ 20 unique values
               (reasonable cardinality for a classification target).

        Returns None if no suitable column is found.
        """
        for col in df.columns:
            if str(col).lower() in cls.TARGET_COLUMN_CANDIDATES:
                return str(col)

        last_col = df.columns[-1]
        if df[last_col].nunique() <= min(20, len(df)):
            return str(last_col)

        return None

    # ──────────────────────────────────────────────────────────────────────────
    # 4. Single-responsibility analysis methods
    # ──────────────────────────────────────────────────────────────────────────

    @classmethod
    def detect_feature_types(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Classify every column into one of four feature types:
        numeric, categorical, boolean, or datetime.

        Returns a dict with per-type column lists and counts.
        """
        numeric_cols: List[str] = []
        categorical_cols: List[str] = []
        boolean_cols: List[str] = []
        datetime_cols: List[str] = []

        # Build a feature-type mapping per column
        feature_type_map: Dict[str, str] = {}
        for col in df.columns:
            col_str = str(col)
            dtype_str = str(df[col].dtype)

            if "bool" in dtype_str:
                boolean_cols.append(col_str)
                feature_type_map[col_str] = "boolean"
            elif "datetime" in dtype_str:
                datetime_cols.append(col_str)
                feature_type_map[col_str] = "datetime"
            elif "int" in dtype_str or "float" in dtype_str:
                numeric_cols.append(col_str)
                feature_type_map[col_str] = "numeric"
            else:
                categorical_cols.append(col_str)
                feature_type_map[col_str] = "categorical"

        return {
            "feature_type_map": feature_type_map,
            "numeric_features": numeric_cols,
            "categorical_features": categorical_cols,
            "boolean_features": boolean_cols,
            "datetime_features": datetime_cols,
            "numeric_count": len(numeric_cols),
            "categorical_count": len(categorical_cols),
            "boolean_count": len(boolean_cols),
            "datetime_count": len(datetime_cols),
        }

    @classmethod
    def calculate_column_statistics(cls, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Generate per-column statistics for every column in the DataFrame.

        For each column returns:
            column_name, data_type, null_count, null_percentage,
            unique_values, sample_value
        """
        rows = len(df)
        column_stats: List[Dict[str, Any]] = []

        for col in df.columns:
            series = df[col]
            null_count = int(series.isnull().sum())
            null_pct = round((null_count / rows * 100), 2) if rows > 0 else 0.0
            unique_count = int(series.nunique(dropna=True))

            # Pick first non-null value as sample, coerce to str for JSON safety
            non_null = series.dropna()
            sample_value = str(non_null.iloc[0]) if len(non_null) > 0 else None

            column_stats.append({
                "column_name": str(col),
                "data_type": str(series.dtype),
                "null_count": null_count,
                "null_percentage": null_pct,
                "unique_values": unique_count,
                "sample_value": sample_value,
            })

        return column_stats

    @classmethod
    def calculate_missing_values(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute dataset-wide missing value metrics.

        Returns
        -------
        Dict containing:
            total_missing_values  : int
            missing_per_column    : Dict[str, int]   (only columns with > 0 missing)
            missing_percentage    : float             (% of all cells that are missing)
        """
        rows, cols = df.shape
        total_cells = rows * cols
        null_counts = df.isnull().sum()
        total_missing = int(null_counts.sum())
        missing_pct = round((total_missing / total_cells * 100), 4) if total_cells > 0 else 0.0

        missing_per_column: Dict[str, int] = {
            str(col): int(count)
            for col, count in null_counts.items()
            if count > 0
        }

        return {
            "total_missing_values": total_missing,
            "missing_per_column": missing_per_column,
            "missing_percentage": missing_pct,
        }

    @classmethod
    def calculate_duplicates(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute duplicate row metrics.

        Returns
        -------
        Dict containing:
            duplicate_rows       : int
            duplicate_percentage : float
        """
        total_rows = len(df)
        dup_count = int(df.duplicated().sum())
        dup_pct = round((dup_count / total_rows * 100), 4) if total_rows > 0 else 0.0

        return {
            "duplicate_rows": dup_count,
            "duplicate_percentage": dup_pct,
        }

    @classmethod
    def calculate_memory_usage(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute DataFrame in-memory footprint.

        Uses deep=True so object columns reflect actual string memory.

        Returns
        -------
        Dict containing:
            memory_bytes : int
            memory_kb    : float
            memory_mb    : float
        """
        mem_bytes = int(df.memory_usage(deep=True).sum())
        mem_kb = round(mem_bytes / 1024, 4)
        mem_mb = round(mem_bytes / (1024 ** 2), 4)

        return {
            "memory_bytes": mem_bytes,
            "memory_kb": mem_kb,
            "memory_mb": mem_mb,
        }

    @classmethod
    def calculate_class_distribution(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str],
    ) -> Dict[str, Any]:
        """
        Compute class distribution for the target column.

        Returns a dict with:
            found           : bool      — whether a target column was identified
            target_column   : str|None
            num_classes     : int|None
            class_names     : List[str]
            class_counts    : Dict[str, int]
            class_percentages: Dict[str, float]
            warning         : str|None  — populated if no target column found
        """
        if not target_column or target_column not in df.columns:
            return {
                "found": False,
                "target_column": None,
                "num_classes": None,
                "class_names": [],
                "class_counts": {},
                "class_percentages": {},
                "warning": (
                    "No target/label column detected. "
                    "Expected column names: "
                    + ", ".join(cls.TARGET_COLUMN_CANDIDATES)
                    + "."
                ),
            }

        series = df[target_column]
        total = len(series.dropna())
        value_counts = series.value_counts(dropna=False).head(50)

        class_names: List[str] = [str(k) for k in value_counts.index]
        class_counts: Dict[str, int] = {
            str(k): int(v) for k, v in value_counts.items()
        }
        class_percentages: Dict[str, float] = {
            cls_name: round((count / total * 100), 2) if total > 0 else 0.0
            for cls_name, count in class_counts.items()
        }

        return {
            "found": True,
            "target_column": str(target_column),
            "num_classes": int(series.nunique(dropna=True)),
            "class_names": class_names,
            "class_counts": class_counts,
            "class_percentages": class_percentages,
            "warning": None,
        }

    @classmethod
    def calculate_quality_score(
        cls,
        df: pd.DataFrame,
        validation_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Compute a dataset quality score between 0 and 100.

        Scoring logic (all penalties are subtracted from a base of 100):

        Penalty 1 — Missing values
            -0.5 per 1 % of total cells that are missing.
            Capped at -30 points.
            Rationale: sparse datasets degrade model quality significantly.

        Penalty 2 — Duplicate rows
            -1.0 per 1 % of rows that are duplicates.
            Capped at -20 points.
            Rationale: duplicates inflate training counts and skew metrics.

        Penalty 3 — Empty columns (100 % NaN)
            -10 points per empty column.
            Capped at -20 points.
            Rationale: empty columns are useless features.

        Penalty 4 — Dataset too small (< 10 rows)
            -15 points flat.
            Rationale: insufficient data for any meaningful analysis.

        Penalty 5 — Invalid column names (Unnamed / whitespace)
            -5 points per invalid name.
            Capped at -15 points.
            Rationale: unnamed columns indicate parser artefacts.

        Grade thresholds:
            90–100 → Excellent
            75–89  → Good
            50–74  → Average
            0–49   → Poor
        """
        rows, cols = df.shape
        total_cells = rows * cols

        penalty_breakdown: Dict[str, float] = {}

        # ── Penalty 1: Missing values ─────────────────────────────────────────
        total_missing = int(df.isnull().sum().sum())
        missing_pct = (total_missing / total_cells * 100) if total_cells > 0 else 0.0
        missing_penalty = min(missing_pct * 0.5, 30.0)
        penalty_breakdown["missing_values"] = round(missing_penalty, 2)

        # ── Penalty 2: Duplicate rows ─────────────────────────────────────────
        dup_count = int(df.duplicated().sum())
        dup_pct = (dup_count / rows * 100) if rows > 0 else 0.0
        dup_penalty = min(dup_pct * 1.0, 20.0)
        penalty_breakdown["duplicate_rows"] = round(dup_penalty, 2)

        # ── Penalty 3: Empty columns ──────────────────────────────────────────
        empty_cols = [c for c in df.columns if df[c].isnull().all()]
        empty_col_penalty = min(len(empty_cols) * 10.0, 20.0)
        penalty_breakdown["empty_columns"] = round(empty_col_penalty, 2)

        # ── Penalty 4: Dataset too small ──────────────────────────────────────
        small_dataset_penalty = 15.0 if rows < 10 else 0.0
        penalty_breakdown["small_dataset"] = round(small_dataset_penalty, 2)

        # ── Penalty 5: Invalid column names ───────────────────────────────────
        invalid_cols = validation_result.get("invalid_column_names", [])
        invalid_name_penalty = min(len(invalid_cols) * 5.0, 15.0)
        penalty_breakdown["invalid_column_names"] = round(invalid_name_penalty, 2)

        # ── Final score ───────────────────────────────────────────────────────
        total_penalty = sum(penalty_breakdown.values())
        raw_score = max(0.0, 100.0 - total_penalty)
        score = round(raw_score, 2)

        # ── Grade ─────────────────────────────────────────────────────────────
        if score >= 90:
            grade = "Excellent"
        elif score >= 75:
            grade = "Good"
        elif score >= 50:
            grade = "Average"
        else:
            grade = "Poor"

        return {
            "score": score,
            "grade": grade,
            "penalty_breakdown": penalty_breakdown,
            "total_penalty": round(total_penalty, 2),
            "explanation": (
                f"Score {score}/100 ({grade}). "
                f"Total penalty applied: {round(total_penalty, 2)} points. "
                f"Breakdown — Missing values: -{penalty_breakdown['missing_values']}, "
                f"Duplicates: -{penalty_breakdown['duplicate_rows']}, "
                f"Empty columns: -{penalty_breakdown['empty_columns']}, "
                f"Small dataset: -{penalty_breakdown['small_dataset']}, "
                f"Invalid column names: -{penalty_breakdown['invalid_column_names']}."
            ),
        }

    # ──────────────────────────────────────────────────────────────────────────
    # 5. Orchestrated statistics (calls all sub-methods above)
    # ──────────────────────────────────────────────────────────────────────────

    @classmethod
    def calculate_statistics(
        cls,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        validation_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Orchestrates all analysis sub-methods and returns a comprehensive
        statistics dictionary.

        Sub-results are keyed so they can be extracted individually by the
        service layer or persisted as-is in the metadata JSON.
        """
        t0 = time.perf_counter()
        rows, cols = df.shape

        # ── Feature types ─────────────────────────────────────────────────────
        feature_types = cls.detect_feature_types(df)

        # ── Per-column statistics ─────────────────────────────────────────────
        column_statistics = cls.calculate_column_statistics(df)

        # ── Missing values ────────────────────────────────────────────────────
        missing_values = cls.calculate_missing_values(df)

        # ── Duplicate analysis ────────────────────────────────────────────────
        duplicates = cls.calculate_duplicates(df)

        # ── Memory analysis ───────────────────────────────────────────────────
        memory = cls.calculate_memory_usage(df)

        # ── Target / class distribution ───────────────────────────────────────
        class_distribution = cls.calculate_class_distribution(df, target_column)

        # ── Quality score (requires validation_result for invalid col names) ──
        _validation = validation_result or {}
        quality_score = cls.calculate_quality_score(df, _validation)

        # ── Legacy numeric summary (backward compat) ──────────────────────────
        numeric_cols = feature_types["numeric_features"]
        numeric_summary: Dict[str, Any] = {}
        if numeric_cols:
            desc = df[numeric_cols].describe().T
            for col in numeric_cols:
                if col in desc.index:
                    stats = desc.loc[col]
                    numeric_summary[str(col)] = {
                        "mean": (
                            float(stats["mean"])
                            if not np.isnan(stats["mean"]) else None
                        ),
                        "std": (
                            float(stats["std"])
                            if not np.isnan(stats["std"]) else None
                        ),
                        "min": (
                            float(stats["min"])
                            if not np.isnan(stats["min"]) else None
                        ),
                        "p25": (
                            float(stats["25%"])
                            if not np.isnan(stats["25%"]) else None
                        ),
                        "median": (
                            float(stats["50%"])
                            if not np.isnan(stats["50%"]) else None
                        ),
                        "p75": (
                            float(stats["75%"])
                            if not np.isnan(stats["75%"]) else None
                        ),
                        "max": (
                            float(stats["max"])
                            if not np.isnan(stats["max"]) else None
                        ),
                    }

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            f"Statistics generated in {elapsed_ms} ms "
            f"(rows={rows}, cols={cols}, quality={quality_score['grade']})"
        )

        return {
            # ── General ───────────────────────────────────────────────────────
            "total_rows": rows,
            "total_columns": cols,
            "num_features": cols,
            "analysis_time_ms": elapsed_ms,
            # ── Feature types ─────────────────────────────────────────────────
            "feature_types": feature_types,
            # ── Per-column stats ──────────────────────────────────────────────
            "column_statistics": column_statistics,
            # ── Missing values ────────────────────────────────────────────────
            "missing_values": missing_values,
            # ── Duplicates ────────────────────────────────────────────────────
            "duplicates": duplicates,
            # ── Memory ───────────────────────────────────────────────────────
            "memory": memory,
            # ── Target analysis ───────────────────────────────────────────────
            "target_analysis": class_distribution,
            # ── Quality score ─────────────────────────────────────────────────
            "quality_score": quality_score,
            # ── Legacy / backward-compat fields ──────────────────────────────
            "missing_value_count": missing_values["total_missing_values"],
            "duplicate_row_count": duplicates["duplicate_rows"],
            "numeric_features": feature_types["numeric_features"],
            "categorical_features": feature_types["categorical_features"],
            "data_type_summary": {
                "numeric_count": feature_types["numeric_count"],
                "categorical_count": feature_types["categorical_count"],
                "boolean_count": feature_types["boolean_count"],
                "datetime_count": feature_types["datetime_count"],
                "dtypes": feature_types["feature_type_map"],
            },
            "class_distribution": (
                class_distribution["class_counts"]
                if class_distribution["found"] else None
            ),
            "numeric_summary": numeric_summary,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # 6. Metadata extraction
    # ──────────────────────────────────────────────────────────────────────────

    @classmethod
    def extract_metadata(
        cls,
        dataset_id: str,
        dataset_name: str,
        file_path: Path,
        df: pd.DataFrame,
        encoding: str,
    ) -> Dict[str, Any]:
        """
        Generates the full metadata dictionary for a dataset.

        Persisted as ``datasets/metadata/<dataset_id>.json``.
        """
        file_size = file_path.stat().st_size
        upload_date = pd.Timestamp.now().isoformat()
        rows, cols = df.shape
        feature_names: List[str] = [str(col) for col in df.columns]

        # Use unified detect_feature_types for consistency
        feature_types_info = cls.detect_feature_types(df)
        feature_types: Dict[str, str] = feature_types_info["feature_type_map"]

        memory_info = cls.calculate_memory_usage(df)
        memory_usage_bytes = memory_info["memory_bytes"]

        target_column = cls.detect_target_column(df)
        class_count: Optional[int] = None
        if target_column and target_column in df.columns:
            class_count = int(df[target_column].nunique())

        return {
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "file_name": file_path.name,
            "upload_date": upload_date,
            "rows": rows,
            "columns": cols,
            "feature_names": feature_names,
            "feature_types": feature_types,
            "memory_usage_bytes": memory_usage_bytes,
            "memory_usage_formatted": cls.format_bytes(memory_usage_bytes),
            "file_size_bytes": file_size,
            "file_size_formatted": cls.format_bytes(file_size),
            "encoding": encoding,
            "target_column": target_column,
            "class_count": class_count,
            "status": "READY",
        }

    # ──────────────────────────────────────────────────────────────────────────
    # 7. Preview generation
    # ──────────────────────────────────────────────────────────────────────────

    @classmethod
    def generate_preview(cls, df: pd.DataFrame, limit: int = 10) -> Dict[str, Any]:
        """
        Generates a clean JSON-serialisable preview of the first N rows,
        optimised for frontend table rendering.

        NaN values are replaced with None for JSON compliance.
        """
        preview_df = df.head(limit).copy()
        preview_df = preview_df.where(pd.notnull(preview_df), None)

        rows_data: List[Dict[str, Any]] = preview_df.to_dict(orient="records")
        columns: List[str] = [str(c) for c in df.columns]
        data_types: Dict[str, str] = {
            str(col): str(dtype) for col, dtype in df.dtypes.items()
        }

        return {
            "shape": {"rows": df.shape[0], "columns": df.shape[1]},
            "preview_row_count": len(rows_data),
            "columns": columns,
            "data_types": data_types,
            "rows": rows_data,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # 8. Utilities
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def format_bytes(size_bytes: int) -> str:
        """
        Formats a byte count into a human-readable string (e.g. ``1.25 MB``).
        """
        if size_bytes == 0:
            return "0 B"
        size_name = ("B", "KB", "MB", "GB", "TB")
        i = int(np.floor(np.log(size_bytes) / np.log(1024)))
        p = np.power(1024, i)
        s = round(size_bytes / p, 2)
        return f"{s} {size_name[i]}"
