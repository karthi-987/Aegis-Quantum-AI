"""
PreprocessingService — Service Layer for the Data Preprocessing Module.

Responsibilities:
    - Orchestrate the full preprocessing pipeline
    - Delegate all computation to PreprocessingEngine (stateless utility)
    - Persist processed CSVs, sklearn artifacts (.pkl), and report JSON
    - Expose typed getter methods for API retrieval

Single Responsibility Principle:
    Each public method owns exactly one pipeline step or I/O concern.
    No method does both computation AND persistence.

Pipeline Execution Order
------------------------
1.  handle_missing_values()
2.  remove_duplicates()
3.  correct_data_types()
4.  encode_features()
5.  scale_features()
6.  handle_outliers()      (if config.outliers.enabled)
7.  select_features()      (if config.feature_selection.enabled)
8.  split_dataset()
9.  save_processed_dataset()
10. save_pipeline_artifacts()
11. generate_preprocessing_report()
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import pandas as pd

from app.core.exceptions import (
    DatasetValidationException,
    EntityNotFoundException,
    StorageException,
)
from app.core.logging import logger
from app.schemas.preprocessing import (
    OutputPaths,
    PipelineConfiguration,
    PreprocessingReport,
    PreprocessingResponse,
    ProcessedDatasetResponse,
)
from app.storage.manager import StorageManager, storage_manager
from app.utils.csv_analyzer import CSVAnalyzer
from app.utils.preprocessing_engine import PreprocessingEngine

PIPELINE_VERSION = "1.0.0"


class PreprocessingService:
    """
    Service layer for the Data Preprocessing Module.

    All heavy computation is delegated to PreprocessingEngine.
    This class is responsible only for orchestration, parameter wiring,
    persistence, and schema marshalling.
    """

    def __init__(self, storage: StorageManager = storage_manager) -> None:
        self.storage = storage

    # ──────────────────────────────────────────────────────────────────────────
    # Primary Orchestrator
    # ──────────────────────────────────────────────────────────────────────────

    def preprocess_dataset(
        self,
        dataset_id: str,
        config: PipelineConfiguration,
    ) -> PreprocessingResponse:
        """
        Runs the full preprocessing pipeline for the given dataset.

        Steps:
            1.  Load raw CSV from storage
            2.  Record shape before
            3.  handle_missing_values()
            4.  remove_duplicates()
            5.  correct_data_types()
            6.  encode_features()
            7.  scale_features()
            8.  handle_outliers()           (if enabled)
            9.  select_features()           (if enabled)
            10. split_dataset()
            11. save_processed_dataset()
            12. save_pipeline_artifacts()
            13. generate_preprocessing_report()

        Returns
        -------
        PreprocessingResponse with job summary and output paths.
        """
        t_start = time.perf_counter()
        logger.info(
            f"[Preprocessing] START: dataset_id={dataset_id} | "
            f"encoding={config.encoding.method} | scaling={config.scaling.method}"
        )

        # ── Ensure output directories exist ───────────────────────────────────
        self.storage.ensure_preprocessing_dirs(dataset_id)

        # ── Load dataset ──────────────────────────────────────────────────────
        raw_file = self.storage.find_raw_file(dataset_id)
        df, _ = CSVAnalyzer.load_dataframe(raw_file)
        rows_before = len(df)
        columns_before = len(df.columns)

        logger.info(
            f"[Preprocessing] Loaded dataset: rows={rows_before} cols={columns_before}"
        )

        # ── Detect target column from persisted metadata ──────────────────────
        try:
            meta = self.storage.load_metadata(dataset_id)
            target_column: Optional[str] = meta.get("target_column")
        except Exception:
            target_column = None

        # Step reports accumulator
        step_reports: Dict[str, Any] = {}

        # ── Step 1: Missing value handling ────────────────────────────────────
        logger.info("[Preprocessing] Step 1/9 — Missing value handling")
        df, missing_report = self.handle_missing_values(df, config)
        step_reports["missing_values_report"] = missing_report

        # ── Step 2: Duplicate removal ─────────────────────────────────────────
        logger.info("[Preprocessing] Step 2/9 — Duplicate removal")
        df, dup_report = self.remove_duplicates(df, config)
        step_reports["duplicates_report"] = dup_report

        # ── Step 3: Data type correction ──────────────────────────────────────
        logger.info("[Preprocessing] Step 3/9 — Data type correction")
        df, dtype_report = self.correct_data_types(df)
        step_reports["data_types_report"] = dtype_report

        # ── Step 4: Categorical encoding ──────────────────────────────────────
        logger.info(
            f"[Preprocessing] Step 4/9 — Categorical encoding ({config.encoding.method})"
        )
        df, encoder_artifacts, encoding_report = self.encode_features(df, config)
        step_reports["encoding_report"] = encoding_report

        # ── Step 5: Feature scaling ───────────────────────────────────────────
        logger.info(
            f"[Preprocessing] Step 5/9 — Feature scaling ({config.scaling.method})"
        )
        df, scaler_artifacts, scaling_report = self.scale_features(df, config)
        step_reports["scaling_report"] = scaling_report

        # ── Step 6: Outlier handling (optional) ───────────────────────────────
        outlier_report: Optional[Dict[str, Any]] = None
        if config.outliers.enabled:
            logger.info(
                f"[Preprocessing] Step 6/9 — Outlier handling "
                f"({config.outliers.method}, action={config.outliers.action})"
            )
            df, outlier_report = self.handle_outliers(df, config)
            step_reports["outlier_report"] = outlier_report
        else:
            logger.info("[Preprocessing] Step 6/9 — Outlier handling SKIPPED (disabled)")

        # ── Step 7: Feature selection (optional) ──────────────────────────────
        feature_selection_report: Optional[Dict[str, Any]] = None
        if config.feature_selection.enabled:
            logger.info(
                f"[Preprocessing] Step 7/9 — Feature selection "
                f"({config.feature_selection.method})"
            )
            df, feature_selection_report = self.select_features(
                df, config, target_column
            )
            step_reports["feature_selection_report"] = feature_selection_report
        else:
            logger.info("[Preprocessing] Step 7/9 — Feature selection SKIPPED (disabled)")

        rows_after = len(df)
        columns_after = len(df.columns)

        # ── Step 8: Dataset split ─────────────────────────────────────────────
        logger.info("[Preprocessing] Step 8/9 — Train/Validation/Test split")
        train_df, val_df, test_df, split_report = self.split_dataset(
            df, config, target_column
        )
        step_reports["split_report"] = split_report

        # ── Step 9a: Save processed CSVs ──────────────────────────────────────
        logger.info("[Preprocessing] Step 9/9 — Saving processed datasets")
        output_paths = self.save_processed_dataset(
            dataset_id, df, train_df, val_df, test_df
        )

        # ── Step 9b: Save artifacts (scalers / encoders) ──────────────────────
        all_artifacts = {**encoder_artifacts, **scaler_artifacts}
        artifact_paths = self.save_pipeline_artifacts(
            dataset_id, all_artifacts, config
        )

        # ── Generate & persist preprocessing report ───────────────────────────
        processing_time_ms = round(
            (time.perf_counter() - t_start) * 1000, 2
        )
        report_dict = self.generate_preprocessing_report(
            dataset_id=dataset_id,
            config=config,
            rows_before=rows_before,
            rows_after=rows_after,
            columns_before=columns_before,
            columns_after=columns_after,
            step_reports=step_reports,
            output_paths=output_paths,
            processing_time_ms=processing_time_ms,
        )

        logger.info(
            f"[Preprocessing] COMPLETE: dataset_id={dataset_id} | "
            f"time={processing_time_ms}ms | "
            f"rows {rows_before}->{rows_after} | "
            f"cols {columns_before}->{columns_after}"
        )

        return PreprocessingResponse(
            dataset_id=dataset_id,
            status="COMPLETED",
            processing_time_ms=processing_time_ms,
            rows_before=rows_before,
            rows_after=rows_after,
            columns_before=columns_before,
            columns_after=columns_after,
            train_rows=split_report["train_rows"],
            val_rows=split_report["val_rows"],
            test_rows=split_report["test_rows"],
            encoding_method=config.encoding.method,
            scaling_method=config.scaling.method,
            pipeline_version=PIPELINE_VERSION,
            output_paths=OutputPaths(
                processed_dataset=output_paths["processed_dataset"],
                training_set=output_paths["training_set"],
                validation_set=output_paths["validation_set"],
                test_set=output_paths["test_set"],
                artifacts_dir=output_paths["artifacts_dir"],
                report=output_paths["report"],
            ),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Single-Responsibility Pipeline Steps
    # ──────────────────────────────────────────────────────────────────────────

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        config: PipelineConfiguration,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Delegates missing value imputation to PreprocessingEngine."""
        cfg = config.missing_values
        return PreprocessingEngine.handle_missing_values(
            df=df,
            numeric_strategy=cfg.numeric_strategy,
            categorical_strategy=cfg.categorical_strategy,
            numeric_fill_value=cfg.numeric_fill_value,
            categorical_fill_value=cfg.categorical_fill_value,
        )

    def remove_duplicates(
        self,
        df: pd.DataFrame,
        config: PipelineConfiguration,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Delegates duplicate row removal to PreprocessingEngine."""
        return PreprocessingEngine.remove_duplicates(
            df=df,
            keep=config.duplicates.keep,
        )

    def correct_data_types(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Delegates data type auto-correction to PreprocessingEngine."""
        return PreprocessingEngine.correct_data_types(df=df)

    def encode_features(
        self,
        df: pd.DataFrame,
        config: PipelineConfiguration,
    ) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
        """Delegates categorical encoding to PreprocessingEngine."""
        cfg = config.encoding
        return PreprocessingEngine.encode_features(
            df=df,
            method=cfg.method,
            columns=cfg.columns if cfg.columns else None,
        )

    def scale_features(
        self,
        df: pd.DataFrame,
        config: PipelineConfiguration,
    ) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
        """Delegates feature scaling to PreprocessingEngine."""
        cfg = config.scaling
        return PreprocessingEngine.scale_features(
            df=df,
            method=cfg.method,
            columns=cfg.columns if cfg.columns else None,
        )

    def handle_outliers(
        self,
        df: pd.DataFrame,
        config: PipelineConfiguration,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Delegates outlier handling to PreprocessingEngine."""
        cfg = config.outliers
        return PreprocessingEngine.handle_outliers(
            df=df,
            method=cfg.method,
            action=cfg.action,
            threshold=cfg.threshold,
        )

    def select_features(
        self,
        df: pd.DataFrame,
        config: PipelineConfiguration,
        target_column: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Delegates feature selection to PreprocessingEngine."""
        cfg = config.feature_selection
        return PreprocessingEngine.select_features(
            df=df,
            method=cfg.method,
            variance_threshold=cfg.variance_threshold,
            correlation_threshold=cfg.correlation_threshold,
            manual_columns=cfg.manual_columns if cfg.manual_columns else None,
            target_column=target_column,
        )

    def split_dataset(
        self,
        df: pd.DataFrame,
        config: PipelineConfiguration,
        target_column: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Delegates dataset splitting to PreprocessingEngine."""
        cfg = config.split
        stratify_col = target_column if cfg.stratify else None
        return PreprocessingEngine.split_dataset(
            df=df,
            train_ratio=cfg.train_ratio,
            val_ratio=cfg.val_ratio,
            test_ratio=cfg.test_ratio,
            random_seed=cfg.random_seed,
            stratify_column=stratify_col,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Persistence Methods
    # ──────────────────────────────────────────────────────────────────────────

    def save_processed_dataset(
        self,
        dataset_id: str,
        df_full: pd.DataFrame,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Dict[str, str]:
        """
        Saves all four processed CSV files to datasets/processed/{dataset_id}/.

        Files saved:
            processed_dataset.csv  — full processed dataset (before split)
            training.csv           — training split
            validation.csv         — validation split
            testing.csv            — test split

        Returns a dict of absolute path strings keyed by logical name.
        """
        out_dir = self.storage.get_processed_dir(dataset_id)
        artifacts_dir = self.storage.get_artifacts_dir(dataset_id)
        report_path = self.storage.get_report_path(dataset_id)

        file_map = {
            "processed_dataset": out_dir / "processed_dataset.csv",
            "training_set": out_dir / "training.csv",
            "validation_set": out_dir / "validation.csv",
            "test_set": out_dir / "testing.csv",
        }

        try:
            df_full.to_csv(file_map["processed_dataset"], index=False)
            train_df.to_csv(file_map["training_set"], index=False)
            val_df.to_csv(file_map["validation_set"], index=False)
            test_df.to_csv(file_map["test_set"], index=False)
        except Exception as exc:
            logger.error(f"[Preprocessing] Failed to save CSVs: {exc}")
            raise StorageException(f"Could not save processed datasets: {exc}")

        paths = {k: str(v) for k, v in file_map.items()}
        paths["artifacts_dir"] = str(artifacts_dir)
        paths["report"] = str(report_path)

        logger.info(
            f"[Preprocessing] Saved CSVs: "
            f"full={len(df_full)} train={len(train_df)} "
            f"val={len(val_df)} test={len(test_df)}"
        )
        return paths

    def save_pipeline_artifacts(
        self,
        dataset_id: str,
        artifacts: Dict[str, Any],
        config: PipelineConfiguration,
    ) -> Dict[str, str]:
        """
        Persists sklearn encoder/scaler objects as .pkl files and saves
        the pipeline configuration as a JSON file.

        All artifacts are saved to:
            datasets/processed/{dataset_id}/artifacts/

        Returns a dict mapping artifact name to saved file path.
        """
        artifacts_dir = self.storage.get_artifacts_dir(dataset_id)
        saved_paths: Dict[str, str] = {}

        # ── Save sklearn objects via joblib ───────────────────────────────────
        for name, obj in artifacts.items():
            # Skip non-serialisable entries (e.g. list of column names)
            if isinstance(obj, list):
                continue
            artifact_path = artifacts_dir / f"{name}.pkl"
            try:
                joblib.dump(obj, artifact_path)
                saved_paths[name] = str(artifact_path)
            except Exception as exc:
                logger.warning(
                    f"[Preprocessing] Could not serialise artifact '{name}': {exc}"
                )

        # ── Save pipeline configuration JSON ──────────────────────────────────
        config_path = artifacts_dir / "pipeline_config.json"
        try:
            with open(config_path, "w", encoding="utf-8") as fh:
                json.dump(
                    config.model_dump(),
                    fh,
                    indent=2,
                    default=str,
                )
            saved_paths["pipeline_config"] = str(config_path)
        except Exception as exc:
            logger.warning(f"[Preprocessing] Could not save pipeline config: {exc}")

        logger.info(
            f"[Preprocessing] Artifacts saved: {list(saved_paths.keys())}"
        )
        return saved_paths

    def generate_preprocessing_report(
        self,
        dataset_id: str,
        config: PipelineConfiguration,
        rows_before: int,
        rows_after: int,
        columns_before: int,
        columns_after: int,
        step_reports: Dict[str, Any],
        output_paths: Dict[str, str],
        processing_time_ms: float,
    ) -> Dict[str, Any]:
        """
        Builds and persists the preprocessing report JSON.

        Report is saved to: datasets/reports/{dataset_id}_preprocessing_report.json

        Returns the report dict (also returned to the caller for the response).
        """
        report: Dict[str, Any] = {
            "dataset_id": dataset_id,
            "pipeline_version": PIPELINE_VERSION,
            "preprocessing_date": datetime.now(timezone.utc).isoformat(),
            "processing_time_ms": processing_time_ms,
            "rows_before": rows_before,
            "rows_after": rows_after,
            "columns_before": columns_before,
            "columns_after": columns_after,
            "missing_values_report": step_reports.get("missing_values_report", {}),
            "duplicates_report": step_reports.get("duplicates_report", {}),
            "data_types_report": step_reports.get("data_types_report", {}),
            "encoding_report": step_reports.get("encoding_report", {}),
            "scaling_report": step_reports.get("scaling_report", {}),
            "outlier_report": step_reports.get("outlier_report"),
            "feature_selection_report": step_reports.get("feature_selection_report"),
            "split_report": step_reports.get("split_report", {}),
            "output_paths": output_paths,
            "pipeline_config": config.model_dump(),
        }

        report_path = self.storage.get_report_path(dataset_id)
        try:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, default=str)
            logger.info(
                f"[Preprocessing] Report saved: {report_path}"
            )
        except Exception as exc:
            logger.error(
                f"[Preprocessing] Failed to save report: {exc}"
            )
            raise StorageException(f"Could not save preprocessing report: {exc}")

        return report

    # ──────────────────────────────────────────────────────────────────────────
    # Public Read Methods (API retrieval)
    # ──────────────────────────────────────────────────────────────────────────

    def get_preprocessing_report(self, dataset_id: str) -> PreprocessingReport:
        """
        Loads and returns the persisted preprocessing report.

        Called by GET /api/v1/datasets/{dataset_id}/preprocessing-report.

        Raises EntityNotFoundException if no report exists.
        """
        logger.info(
            f"[Preprocessing] Loading report for dataset: {dataset_id}"
        )
        raw = self.storage.load_preprocessing_report(dataset_id)
        return PreprocessingReport(
            dataset_id=raw["dataset_id"],
            pipeline_version=raw.get("pipeline_version", PIPELINE_VERSION),
            preprocessing_date=raw.get("preprocessing_date", ""),
            processing_time_ms=raw.get("processing_time_ms", 0.0),
            rows_before=raw.get("rows_before", 0),
            rows_after=raw.get("rows_after", 0),
            columns_before=raw.get("columns_before", 0),
            columns_after=raw.get("columns_after", 0),
            missing_values_report=raw.get("missing_values_report", {}),
            duplicates_report=raw.get("duplicates_report", {}),
            data_types_report=raw.get("data_types_report", {}),
            encoding_report=raw.get("encoding_report", {}),
            scaling_report=raw.get("scaling_report", {}),
            outlier_report=raw.get("outlier_report"),
            feature_selection_report=raw.get("feature_selection_report"),
            split_report=raw.get("split_report", {}),
            output_paths=raw.get("output_paths", {}),
            pipeline_config=raw.get("pipeline_config", {}),
        )

    def get_processed_metadata(self, dataset_id: str) -> ProcessedDatasetResponse:
        """
        Returns metadata about the processed dataset without reloading CSVs.

        Called by GET /api/v1/datasets/{dataset_id}/processed.

        Raises EntityNotFoundException if no report exists (i.e. preprocessing
        has not been run yet).
        """
        logger.info(
            f"[Preprocessing] Loading processed metadata for: {dataset_id}"
        )
        raw = self.storage.load_preprocessing_report(dataset_id)

        # Load original dataset name from metadata
        try:
            meta = self.storage.load_metadata(dataset_id)
            dataset_name = meta.get("dataset_name", "")
        except Exception:
            dataset_name = ""

        paths = raw.get("output_paths", {})
        split = raw.get("split_report", {})

        return ProcessedDatasetResponse(
            dataset_id=raw["dataset_id"],
            original_dataset_name=dataset_name,
            preprocessing_date=raw.get("preprocessing_date", ""),
            pipeline_version=raw.get("pipeline_version", PIPELINE_VERSION),
            rows_before=raw.get("rows_before", 0),
            rows_after=raw.get("rows_after", 0),
            columns_before=raw.get("columns_before", 0),
            columns_after=raw.get("columns_after", 0),
            train_rows=split.get("train_rows", 0),
            val_rows=split.get("val_rows", 0),
            test_rows=split.get("test_rows", 0),
            encoding_method=raw.get("encoding_report", {}).get("method", "N/A"),
            scaling_method=raw.get("scaling_report", {}).get("method", "N/A"),
            output_paths=OutputPaths(
                processed_dataset=paths.get("processed_dataset", ""),
                training_set=paths.get("training_set", ""),
                validation_set=paths.get("validation_set", ""),
                test_set=paths.get("test_set", ""),
                artifacts_dir=paths.get("artifacts_dir", ""),
                report=paths.get("report", ""),
            ),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton
# ─────────────────────────────────────────────────────────────────────────────

preprocessing_service = PreprocessingService()
