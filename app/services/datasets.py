"""
DatasetService — Service Layer for the Dataset Management Module.

Responsibilities:
    - Dataset upload orchestration (validation, persistence, auto-analysis)
    - Comprehensive dataset analysis (statistics, quality scoring, previews)
    - Metadata persistence and retrieval
    - Dataset listing and deletion

Every public method has a single responsibility and delegates all
file I/O to StorageManager and all analysis logic to CSVAnalyzer.
"""
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import UploadFile

from app.core.config import get_settings as _get_settings
from app.core.exceptions import InvalidFileException, DatasetValidationException
from app.core.logging import logger
from app.storage.manager import StorageManager, storage_manager
from app.utils.csv_analyzer import CSVAnalyzer
from app.utils.dataset_id_generator import generate_dataset_id
from app.schemas.datasets import (
    # Legacy / upload response schemas
    DatasetUploadResponse,
    DatasetValidationResult,
    DatasetMetadataSchema,
    DatasetStatisticsSchema,
    DatasetPreviewSchema,
    DatasetSummarySchema,
    DatasetDetailResponse,
    # NEW — extended schemas
    ColumnStatistics,
    MissingValuesReport,
    DuplicateReport,
    FeatureTypeSummary,
    MemoryUsageReport,
    TargetAnalysis,
    QualityScore,
    DatasetStatistics,
    StatisticsResponse,
    MetadataResponse,
)

import pandas as pd


class DatasetService:
    """
    Service layer for the Dataset Management module.

    Handles upload processing, CSV validation, comprehensive statistical
    analysis, quality scoring, metadata persistence, preview generation,
    and dataset deletion.

    All heavy computation is delegated to CSVAnalyzer; this class provides
    the orchestration logic and schema marshalling.
    """

    def __init__(self, storage: StorageManager = storage_manager) -> None:
        self.storage = storage

    # ──────────────────────────────────────────────────────────────────────────
    # Upload (entry point — auto-triggers full analysis)
    # ──────────────────────────────────────────────────────────────────────────

    async def upload_dataset(self, file: UploadFile) -> DatasetUploadResponse:
        """
        Processes dataset file upload end-to-end:

        1. Validates filename and file extension (.csv only).
        2. Validates file size against configured MAX_UPLOAD_SIZE_MB limit.
        3. Saves raw bytes to datasets/raw/.
        4. Loads DataFrame via multi-encoding fallback.
        5. Validates dataset shape and content.
        6. **Automatically triggers full analysis** via analyze_dataset().
        7. Persists metadata + statistics JSON to datasets/metadata/.
        8. Returns upload summary response.
        """
        # ── Guard: filename must be present ──────────────────────────────────
        if not file.filename or not file.filename.strip():
            raise InvalidFileException("No filename provided with upload request.")

        # ── Guard: extension must be .csv ─────────────────────────────────────
        if not file.filename.lower().endswith(".csv"):
            logger.warning(f"Rejected non-CSV file upload: {file.filename}")
            raise InvalidFileException(
                f"Invalid file type '{Path(file.filename).suffix}'. "
                "Only .csv files are accepted."
            )

        # ── Read content and validate size BEFORE touching disk ───────────────
        content = await file.read()

        if len(content) == 0:
            raise InvalidFileException("Uploaded CSV file is empty (0 bytes).")

        _settings = _get_settings()
        max_bytes = _settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if len(content) > max_bytes:
            raise InvalidFileException(
                f"File size {len(content):,} bytes exceeds the maximum allowed "
                f"size of {_settings.MAX_UPLOAD_SIZE_MB} MB ({max_bytes:,} bytes)."
            )

        # ── Generate structured Dataset ID (DS_YYYYMMDD_XXX) ─────────────────
        dataset_id = generate_dataset_id()
        raw_file_path = self.storage.get_raw_file_path(dataset_id, file.filename)

        logger.info(
            f"Processing upload: filename='{file.filename}' "
            f"size={len(content):,}B assigned_id='{dataset_id}'"
        )

        try:
            # ── Persist raw file ──────────────────────────────────────────────
            raw_file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(raw_file_path, "wb") as fh:
                fh.write(content)

            # ── Load DataFrame ────────────────────────────────────────────────
            df, encoding = CSVAnalyzer.load_dataframe(raw_file_path)

            # ── Validate dataset ──────────────────────────────────────────────
            validation_res = CSVAnalyzer.validate(df, len(content), encoding)

            # ── Auto-trigger full analysis ────────────────────────────────────
            logger.info(f"Dataset analysis started for: {dataset_id}")
            t_start = time.perf_counter()

            metadata = self.analyze_dataset(
                dataset_id=dataset_id,
                dataset_name=Path(file.filename).stem,
                file_path=raw_file_path,
                df=df,
                encoding=encoding,
                validation_result=validation_res,
            )

            elapsed = round((time.perf_counter() - t_start) * 1000, 2)
            logger.info(
                f"Analysis complete in {elapsed} ms: "
                f"id='{dataset_id}' "
                f"rows={metadata['rows']} cols={metadata['columns']} "
                f"quality={metadata['statistics']['quality_score']['grade']}"
            )

            # ── Persist metadata JSON ─────────────────────────────────────────
            self.save_metadata(dataset_id, metadata)

            logger.info(
                f"Upload complete: id='{dataset_id}' "
                f"size={metadata['file_size_formatted']}"
            )

            return DatasetUploadResponse(
                dataset_id=dataset_id,
                filename=file.filename,
                upload_time=metadata["upload_date"],
                file_size_bytes=metadata["file_size_bytes"],
                file_size_formatted=metadata["file_size_formatted"],
                # 'uploaded' is the transport-level status returned to the caller;
                # the storage-level status ('READY') is persisted in metadata JSON.
                status="uploaded",
                rows=metadata["rows"],
                columns=metadata["columns"],
            )

        except Exception as exc:
            # Cleanup raw file on error so disk is not polluted
            if raw_file_path.exists():
                try:
                    raw_file_path.unlink()
                except Exception:
                    pass
            logger.error(f"Error during dataset upload processing: {str(exc)}")
            if isinstance(exc, (InvalidFileException, DatasetValidationException)):
                raise exc
            raise InvalidFileException(
                f"Failed to process dataset file: {str(exc)}"
            )

    # ──────────────────────────────────────────────────────────────────────────
    # Core Analysis Orchestrator
    # ──────────────────────────────────────────────────────────────────────────

    def analyze_dataset(
        self,
        dataset_id: str,
        dataset_name: str,
        file_path: Path,
        df: pd.DataFrame,
        encoding: str,
        validation_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Orchestrates the full dataset analysis pipeline:

        1. Extract base metadata (shape, feature names, dtypes, target column).
        2. Generate comprehensive statistics (calls all sub-methods below).
        3. Attach quality score to metadata.

        Returns the complete metadata dict ready for JSON persistence.
        """
        logger.info(f"Running full analysis for dataset: {dataset_id}")

        # ── Base metadata ─────────────────────────────────────────────────────
        metadata = CSVAnalyzer.extract_metadata(
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            file_path=file_path,
            df=df,
            encoding=encoding,
        )

        # ── Full statistics (includes quality score internally) ───────────────
        stats = self.generate_statistics(
            df=df,
            target_column=metadata.get("target_column"),
            validation_result=validation_result,
        )

        # ── Attach to metadata ────────────────────────────────────────────────
        metadata["validation"] = validation_result or {}
        metadata["statistics"] = stats

        logger.info(
            f"Statistics generated for dataset {dataset_id}: "
            f"quality_score={stats['quality_score']['score']} "
            f"grade={stats['quality_score']['grade']}"
        )
        return metadata

    # ──────────────────────────────────────────────────────────────────────────
    # Single-Responsibility Analysis Methods
    # ──────────────────────────────────────────────────────────────────────────

    def generate_statistics(
        self,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        validation_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generates the complete statistics dictionary by delegating to
        CSVAnalyzer.calculate_statistics().

        Includes: column stats, missing values, duplicates, feature types,
        memory usage, target analysis, quality score, and numeric summary.
        """
        return CSVAnalyzer.calculate_statistics(
            df=df,
            target_column=target_column,
            validation_result=validation_result,
        )

    def calculate_memory_usage(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Returns in-memory footprint of the DataFrame: bytes, KB, and MB.
        """
        return CSVAnalyzer.calculate_memory_usage(df)

    def calculate_missing_values(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Returns total missing values, per-column breakdown, and missing percentage.
        """
        return CSVAnalyzer.calculate_missing_values(df)

    def calculate_duplicates(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Returns duplicate row count and duplicate percentage.
        """
        return CSVAnalyzer.calculate_duplicates(df)

    def detect_feature_types(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Returns classification of columns into numeric, categorical,
        boolean, and datetime feature types.
        """
        return CSVAnalyzer.detect_feature_types(df)

    def calculate_class_distribution(
        self,
        df: pd.DataFrame,
        target_column: Optional[str],
    ) -> Dict[str, Any]:
        """
        Returns class distribution for the target column including
        class names, counts, and percentage breakdown.
        """
        return CSVAnalyzer.calculate_class_distribution(df, target_column)

    def calculate_quality_score(
        self,
        df: pd.DataFrame,
        validation_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Computes the dataset quality score (0–100) and assigns a letter grade.
        """
        return CSVAnalyzer.calculate_quality_score(df, validation_result or {})

    def generate_preview(
        self,
        df: pd.DataFrame,
        limit: int = 10,
    ) -> Dict[str, Any]:
        """
        Generates a JSON-serialisable preview of the first `limit` rows,
        optimised for frontend table rendering.
        """
        return CSVAnalyzer.generate_preview(df, limit=limit)

    def save_metadata(
        self,
        dataset_id: str,
        metadata: Dict[str, Any],
    ) -> Path:
        """
        Persists the metadata dictionary as a JSON file to
        datasets/metadata/<dataset_id>.json.

        Returns the resolved Path of the written file.
        """
        path = self.storage.save_metadata(dataset_id, metadata)
        logger.info(f"Metadata saved for dataset {dataset_id} → {path}")
        return path

    # ──────────────────────────────────────────────────────────────────────────
    # Public Read Methods
    # ──────────────────────────────────────────────────────────────────────────

    def get_dataset_statistics(self, dataset_id: str) -> DatasetStatistics:
        """
        Loads persisted metadata for a dataset and returns a fully-typed
        DatasetStatistics schema.

        Called by GET /api/v1/datasets/{dataset_id}/statistics.

        Raises EntityNotFoundException if the dataset metadata is not found.
        """
        logger.info(f"Loading statistics for dataset: {dataset_id}")
        meta_dict = self.storage.load_metadata(dataset_id)
        stats_raw = meta_dict.get("statistics", {})
        validation_raw = meta_dict.get("validation", {})

        # ── Marshal column statistics ─────────────────────────────────────────
        column_stats = [
            ColumnStatistics(**col)
            for col in stats_raw.get("column_statistics", [])
        ]

        # ── Marshal missing values report ─────────────────────────────────────
        missing_raw = stats_raw.get("missing_values", {})
        missing_report = MissingValuesReport(
            total_missing_values=missing_raw.get("total_missing_values", 0),
            missing_per_column=missing_raw.get("missing_per_column", {}),
            missing_percentage=missing_raw.get("missing_percentage", 0.0),
        )

        # ── Marshal duplicate report ──────────────────────────────────────────
        dup_raw = stats_raw.get("duplicates", {})
        dup_report = DuplicateReport(
            duplicate_rows=dup_raw.get("duplicate_rows", 0),
            duplicate_percentage=dup_raw.get("duplicate_percentage", 0.0),
        )

        # ── Marshal feature type summary ──────────────────────────────────────
        ft_raw = stats_raw.get("feature_types", {})
        feature_type_summary = FeatureTypeSummary(
            numeric_count=ft_raw.get("numeric_count", 0),
            categorical_count=ft_raw.get("categorical_count", 0),
            boolean_count=ft_raw.get("boolean_count", 0),
            datetime_count=ft_raw.get("datetime_count", 0),
            numeric_features=ft_raw.get("numeric_features", []),
            categorical_features=ft_raw.get("categorical_features", []),
            boolean_features=ft_raw.get("boolean_features", []),
            datetime_features=ft_raw.get("datetime_features", []),
        )

        # ── Marshal memory usage report ───────────────────────────────────────
        mem_raw = stats_raw.get("memory", {})
        memory_report = MemoryUsageReport(
            memory_bytes=mem_raw.get("memory_bytes", 0),
            memory_kb=mem_raw.get("memory_kb", 0.0),
            memory_mb=mem_raw.get("memory_mb", 0.0),
        )

        # ── Marshal target analysis ───────────────────────────────────────────
        ta_raw = stats_raw.get("target_analysis", {})
        target_analysis = TargetAnalysis(
            found=ta_raw.get("found", False),
            target_column=ta_raw.get("target_column"),
            num_classes=ta_raw.get("num_classes"),
            class_names=ta_raw.get("class_names", []),
            class_counts=ta_raw.get("class_counts", {}),
            class_percentages=ta_raw.get("class_percentages", {}),
            warning=ta_raw.get("warning"),
        )

        # ── Marshal quality score ─────────────────────────────────────────────
        qs_raw = stats_raw.get("quality_score", {})
        quality_score = QualityScore(
            score=qs_raw.get("score", 0.0),
            grade=qs_raw.get("grade", "Poor"),
            penalty_breakdown=qs_raw.get("penalty_breakdown", {}),
            total_penalty=qs_raw.get("total_penalty", 0.0),
            explanation=qs_raw.get("explanation", ""),
        )

        logger.info(
            f"Statistics loaded for dataset {dataset_id}: "
            f"quality={quality_score.grade} ({quality_score.score})"
        )

        return DatasetStatistics(
            dataset_id=meta_dict.get("dataset_id", dataset_id),
            dataset_name=meta_dict.get("dataset_name", ""),
            upload_date=meta_dict.get("upload_date", ""),
            file_size_bytes=meta_dict.get("file_size_bytes", 0),
            file_size_formatted=meta_dict.get("file_size_formatted", "0 B"),
            total_rows=stats_raw.get("total_rows", 0),
            total_columns=stats_raw.get("total_columns", 0),
            num_features=stats_raw.get("num_features", 0),
            analysis_time_ms=stats_raw.get("analysis_time_ms", 0.0),
            column_statistics=column_stats,
            missing_values=missing_report,
            duplicates=dup_report,
            feature_types=feature_type_summary,
            memory=memory_report,
            target_analysis=target_analysis,
            quality_score=quality_score,
            numeric_summary=stats_raw.get("numeric_summary"),
        )

    def get_dataset_preview(self, dataset_id: str, limit: int = 10) -> DatasetPreviewSchema:
        """
        Reads the raw CSV file and returns the first `limit` rows formatted
        for frontend table rendering.
        """
        logger.info(
            f"Generating preview for dataset: {dataset_id} (limit={limit})"
        )
        raw_file = self.storage.find_raw_file(dataset_id)
        df, _ = CSVAnalyzer.load_dataframe(raw_file)
        preview_dict = self.generate_preview(df, limit=limit)
        logger.info(
            f"Preview generated: {dataset_id} — {preview_dict['preview_row_count']} rows"
        )
        return DatasetPreviewSchema(**preview_dict)

    def get_dataset_info(self, dataset_id: str) -> DatasetDetailResponse:
        """
        Retrieves the complete stored metadata, validation report, and
        statistical metrics for a dataset.

        Returns the legacy DatasetDetailResponse for the GET /{id} endpoint.
        """
        logger.info(f"Retrieving dataset info for: {dataset_id}")
        meta_dict = self.storage.load_metadata(dataset_id)

        metadata = DatasetMetadataSchema(**{
            k: v for k, v in meta_dict.items()
            if k in DatasetMetadataSchema.model_fields
        })
        validation = DatasetValidationResult(**meta_dict.get("validation", {}))
        statistics = DatasetStatisticsSchema(**meta_dict.get("statistics", {}))

        return DatasetDetailResponse(
            metadata=metadata,
            validation=validation,
            statistics=statistics,
        )

    def get_dataset_metadata_response(self, dataset_id: str) -> MetadataResponse:
        """
        Returns the rich MetadataResponse including quality score, feature types,
        validation report, and statistics summary.

        Intended for the enhanced GET /{id} endpoint.
        """
        logger.info(f"Retrieving full metadata response for: {dataset_id}")
        meta_dict = self.storage.load_metadata(dataset_id)
        stats_raw = meta_dict.get("statistics", {})
        validation_raw = meta_dict.get("validation", {})

        # Marshal quality score
        qs_raw = stats_raw.get("quality_score", {})
        quality_score = QualityScore(
            score=qs_raw.get("score", 0.0),
            grade=qs_raw.get("grade", "Poor"),
            penalty_breakdown=qs_raw.get("penalty_breakdown", {}),
            total_penalty=qs_raw.get("total_penalty", 0.0),
            explanation=qs_raw.get("explanation", ""),
        )

        # Validation
        validation = DatasetValidationResult(**validation_raw)

        # Statistics summary (legacy format)
        statistics_summary = DatasetStatisticsSchema(**stats_raw)

        return MetadataResponse(
            dataset_id=meta_dict.get("dataset_id", dataset_id),
            dataset_name=meta_dict.get("dataset_name", ""),
            file_name=meta_dict.get("file_name", ""),
            upload_date=meta_dict.get("upload_date", ""),
            status=meta_dict.get("status", "READY"),
            file_size_bytes=meta_dict.get("file_size_bytes", 0),
            file_size_formatted=meta_dict.get("file_size_formatted", "0 B"),
            encoding=meta_dict.get("encoding", "utf-8"),
            rows=meta_dict.get("rows", 0),
            columns=meta_dict.get("columns", 0),
            feature_names=meta_dict.get("feature_names", []),
            feature_types=meta_dict.get("feature_types", {}),
            target_column=meta_dict.get("target_column"),
            class_count=meta_dict.get("class_count"),
            memory_usage_bytes=meta_dict.get("memory_usage_bytes", 0),
            memory_usage_formatted=meta_dict.get("memory_usage_formatted", "0 B"),
            quality_score=quality_score,
            validation=validation,
            statistics_summary=statistics_summary,
        )

    def list_datasets(self) -> List[DatasetSummarySchema]:
        """
        Lists all uploaded datasets with summary metrics.
        """
        logger.info("Listing all datasets")
        raw_datasets = self.storage.list_all_metadata()
        summaries = []
        for d in raw_datasets:
            summaries.append(
                DatasetSummarySchema(
                    dataset_id=d.get("dataset_id", ""),
                    name=d.get("dataset_name", ""),
                    upload_date=d.get("upload_date", ""),
                    rows=d.get("rows", 0),
                    columns=d.get("columns", 0),
                    file_size_formatted=d.get("file_size_formatted", "0 B"),
                    status=d.get("status", "UNKNOWN"),
                )
            )
        return summaries

    def delete_dataset(self, dataset_id: str) -> bool:
        """
        Deletes the raw file, metadata file, and all associated artifacts
        for the given dataset.
        """
        logger.info(f"Deleting dataset: {dataset_id}")
        return self.storage.delete_dataset(dataset_id)


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

dataset_service = DatasetService()
