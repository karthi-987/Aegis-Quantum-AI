"""
Datasets router — Dataset Management Module endpoints (v1).

Endpoints:
    POST   /upload                          — Upload a CSV dataset
    GET    /                                — List all datasets
    GET    /{dataset_id}/statistics         — Full statistics for a dataset
    GET    /{dataset_id}/preview            — Row preview (optimised for tables)
    GET    /{dataset_id}                    — Full metadata + quality score
    DELETE /{dataset_id}                    — Permanently delete a dataset

Route ordering note:
    Sub-resource routes (/{dataset_id}/statistics, /{dataset_id}/preview)
    MUST be declared BEFORE the bare /{dataset_id} route so FastAPI does
    not treat the sub-resource path segment as a dataset_id value.
"""
from typing import List

from fastapi import APIRouter, File, Query, UploadFile, status

from app.core.logging import logger
from app.schemas.common import APIResponse
from app.schemas.datasets import (
    DatasetUploadResponse,
    DatasetPreviewSchema,
    DatasetSummarySchema,
    MetadataResponse,
    StatisticsResponse,
)
from app.schemas.preprocessing import (
    PreprocessingRequest,
    PreprocessingResponse,
    PreprocessingReport,
    ProcessedDatasetResponse,
)
from app.services.datasets import dataset_service
from app.services.preprocessing import preprocessing_service

router = APIRouter()


# ─────────────────────────────────────────────────────────────────────────────
# POST /upload — Upload a dataset
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/upload",
    response_model=APIResponse[DatasetUploadResponse],
    status_code=status.HTTP_201_CREATED,
    summary="Upload Dataset",
    description=(
        "Upload a CSV dataset file to the Aegis Quantum AI platform.\n\n"
        "**Automatically performs on every upload:**\n"
        "- File type and content validation\n"
        "- Unique Dataset ID generation (`DS_YYYYMMDD_XXX`)\n"
        "- Saves raw CSV to `datasets/raw/`\n"
        "- Detects encoding, shape, feature types, and target column\n"
        "- Computes full statistics (missing values, duplicates, memory, "
        "class distribution, per-column analysis)\n"
        "- Calculates Dataset Quality Score (0–100) with grade and breakdown\n"
        "- Persists metadata + statistics JSON to `datasets/metadata/`\n\n"
        "Only `.csv` files are accepted. Maximum file size is defined by "
        "server configuration (`MAX_UPLOAD_SIZE_MB`)."
    ),
    responses={
        201: {
            "description": "Dataset uploaded and fully analysed successfully",
            "content": {
                "application/json": {
                    "example": {
                        "success": True,
                        "message": "Dataset 'iris.csv' uploaded and processed successfully.",
                        "data": {
                            "dataset_id": "DS_20260804_001",
                            "filename": "iris.csv",
                            "upload_time": "2026-08-04T12:00:00.000000",
                            "file_size_bytes": 4551,
                            "file_size_formatted": "4.44 KB",
                            "status": "uploaded",
                            "rows": 150,
                            "columns": 5,
                        },
                    }
                }
            },
        },
        400: {"description": "Invalid or unsupported file type / empty file"},
        413: {"description": "File exceeds configured size limit"},
        422: {"description": "Dataset validation failed (empty rows, corrupt, invalid encoding)"},
        500: {"description": "Internal server error during file processing"},
    },
)
async def upload_dataset(
    file: UploadFile = File(..., description="CSV file to upload (max size defined by server config)"),
) -> APIResponse[DatasetUploadResponse]:
    """
    Upload and automatically analyse a CSV dataset.

    The analysis pipeline runs synchronously on upload so that statistics
    are immediately available via the `/statistics` and metadata endpoints.
    """
    logger.info(f"Upload request received for file: {file.filename}")
    result = await dataset_service.upload_dataset(file)
    return APIResponse(
        success=True,
        message=f"Dataset '{file.filename}' uploaded and processed successfully.",
        data=result,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GET / — List all datasets
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "",
    response_model=APIResponse[List[DatasetSummarySchema]],
    summary="List All Datasets",
    description=(
        "Returns a summary list of all uploaded datasets, ordered by upload "
        "date (newest first).\n\n"
        "Each entry includes Dataset ID, name, upload date, row/column counts, "
        "file size, and lifecycle status."
    ),
    responses={
        200: {"description": "Dataset list retrieved successfully"},
        500: {"description": "Internal server error"},
    },
)
async def list_datasets() -> APIResponse[List[DatasetSummarySchema]]:
    """
    List all datasets available on the platform with summary metadata.
    """
    datasets = dataset_service.list_datasets()
    return APIResponse(
        success=True,
        message=f"Found {len(datasets)} dataset(s).",
        data=datasets,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GET /{dataset_id}/statistics — Full statistics (NEW)
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/{dataset_id}/statistics",
    response_model=APIResponse[StatisticsResponse],
    summary="Get Dataset Statistics",
    description=(
        "Retrieves the **complete statistical analysis** for a specific dataset.\n\n"
        "Statistics are generated automatically during upload and returned from "
        "persisted metadata — no re-computation occurs on retrieval.\n\n"
        "**Returned data includes:**\n"
        "- General information (rows, columns, features, upload date, file size)\n"
        "- Per-column analysis (data type, null count/%, unique values, sample value)\n"
        "- Missing values report (total, per-column, overall percentage)\n"
        "- Duplicate row analysis (count and percentage)\n"
        "- Feature type breakdown (numeric, categorical, boolean, datetime)\n"
        "- Memory usage (bytes, KB, MB)\n"
        "- Target/class distribution (classes, counts, percentages)\n"
        "- Dataset Quality Score (0–100, grade, penalty breakdown)\n"
        "- Numeric summary statistics (mean, std, min, p25, median, p75, max)"
    ),
    responses={
        200: {
            "description": "Statistics retrieved successfully",
            "content": {
                "application/json": {
                    "example": {
                        "success": True,
                        "message": "Statistics retrieved successfully for DS_20260804_001.",
                        "data": {
                            "dataset_id": "DS_20260804_001",
                            "dataset_name": "iris",
                            "statistics": {
                                "total_rows": 150,
                                "total_columns": 5,
                                "quality_score": {
                                    "score": 95.0,
                                    "grade": "Excellent",
                                },
                            },
                        },
                    }
                }
            },
        },
        404: {"description": "Dataset not found — no metadata file exists for this ID"},
        500: {"description": "Internal server error while loading statistics"},
    },
)
async def get_dataset_statistics(
    dataset_id: str,
) -> APIResponse[StatisticsResponse]:
    """
    Returns the full persisted statistical analysis for a dataset.

    Includes column-level stats, missing/duplicate analysis, feature types,
    memory footprint, target class distribution, and the Dataset Quality Score.
    """
    logger.info(f"Statistics request for dataset: {dataset_id}")
    statistics = dataset_service.get_dataset_statistics(dataset_id)
    response = StatisticsResponse(
        dataset_id=statistics.dataset_id,
        dataset_name=statistics.dataset_name,
        statistics=statistics,
    )
    return APIResponse(
        success=True,
        message=f"Statistics retrieved successfully for {dataset_id}.",
        data=response,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GET /{dataset_id}/preview — Row preview
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/{dataset_id}/preview",
    response_model=APIResponse[DatasetPreviewSchema],
    summary="Preview Dataset",
    description=(
        "Returns the first N rows of the dataset (default: 10, max: 100) "
        "formatted for **frontend table rendering**.\n\n"
        "Response includes:\n"
        "- Column names and inferred data types\n"
        "- Dataset shape (total rows × columns)\n"
        "- Row data as a list of JSON objects (NaN values normalised to `null`)"
    ),
    responses={
        200: {"description": "Preview generated successfully"},
        404: {"description": "Dataset file not found"},
        500: {"description": "Could not read dataset file"},
    },
)
async def preview_dataset(
    dataset_id: str,
    limit: int = Query(
        default=10,
        ge=1,
        le=100,
        description="Number of rows to include in the preview response (1–100)",
    ),
) -> APIResponse[DatasetPreviewSchema]:
    """
    Returns a paginated row preview of the dataset optimised for frontend tables.
    """
    logger.info(f"Preview request for dataset: {dataset_id} (limit={limit})")
    preview = dataset_service.get_dataset_preview(dataset_id, limit=limit)
    return APIResponse(
        success=True,
        message=f"Preview generated with {preview.preview_row_count} rows.",
        data=preview,
    )


# ─────────────────────────────────────────────────────────────────────────────
# POST /{dataset_id}/preprocess — Run Preprocessing Engine
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/{dataset_id}/preprocess",
    response_model=APIResponse[PreprocessingResponse],
    status_code=status.HTTP_200_OK,
    summary="Preprocess Dataset",
    description=(
        "Executes the **automated dataset preprocessing engine** for a specified dataset.\n\n"
        "**Pipeline Execution Sequence:**\n"
        "1. **Missing Value Handling**: Impute numeric (mean, median, constant, drop) "
        "and categorical (most_frequent, constant, drop) columns\n"
        "2. **Duplicate Removal**: Drop duplicates (keep first, last, or drop all)\n"
        "3. **Data Type Correction**: Infer and convert int, float, bool, datetime, category types\n"
        "4. **Categorical Encoding**: Encode features using `label`, `onehot`, or `ordinal`\n"
        "5. **Feature Scaling**: Scale numeric features using `standard`, `minmax`, `robust`, or `normalizer`\n"
        "6. **Outlier Handling** *(optional)*: IQR or Z-Score detection with clip, remove, or ignore\n"
        "7. **Feature Selection** *(optional)*: Variance threshold, correlation filter, or manual selection\n"
        "8. **Train / Val / Test Split**: Configurable ratios (default 70 / 15 / 15) with random seed\n"
        "9. **Artifact & Report Persistence**: Saves processed CSVs (`training.csv`, `validation.csv`, `testing.csv`), "
        "fitted sklearn objects (`scaler.pkl`, `encoder.pkl`), and JSON execution report."
    ),
    responses={
        200: {
            "description": "Preprocessing pipeline executed successfully",
            "content": {
                "application/json": {
                    "example": {
                        "success": True,
                        "message": "Preprocessing completed successfully for DS_20260804_001.",
                        "data": {
                            "dataset_id": "DS_20260804_001",
                            "status": "COMPLETED",
                            "processing_time_ms": 142.5,
                            "rows_before": 150,
                            "rows_after": 150,
                            "columns_before": 5,
                            "columns_after": 5,
                            "train_rows": 105,
                            "val_rows": 22,
                            "test_rows": 23,
                            "encoding_method": "label",
                            "scaling_method": "standard",
                            "pipeline_version": "1.0.0",
                            "output_paths": {
                                "processed_dataset": "datasets/processed/DS_20260804_001/processed_dataset.csv",
                                "training_set": "datasets/processed/DS_20260804_001/training.csv",
                                "validation_set": "datasets/processed/DS_20260804_001/validation.csv",
                                "test_set": "datasets/processed/DS_20260804_001/testing.csv",
                                "artifacts_dir": "datasets/processed/DS_20260804_001/artifacts",
                                "report": "datasets/reports/DS_20260804_001_preprocessing_report.json",
                            },
                        },
                    }
                }
            },
        },
        404: {"description": "Dataset not found"},
        422: {"description": "Validation error in pipeline configuration parameters"},
        500: {"description": "Internal server error during preprocessing pipeline execution"},
    },
)
async def preprocess_dataset(
    dataset_id: str,
    payload: PreprocessingRequest = PreprocessingRequest(),
) -> APIResponse[PreprocessingResponse]:
    """
    Run automated data preprocessing pipeline on an uploaded dataset.
    """
    logger.info(f"Preprocessing request received for dataset: {dataset_id}")
    response = preprocessing_service.preprocess_dataset(dataset_id, payload.config)
    return APIResponse(
        success=True,
        message=f"Preprocessing completed successfully for {dataset_id}.",
        data=response,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GET /{dataset_id}/preprocessing-report — Preprocessing Execution Report
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/{dataset_id}/preprocessing-report",
    response_model=APIResponse[PreprocessingReport],
    summary="Get Preprocessing Report",
    description=(
        "Retrieves the **complete execution report** for a previously preprocessed dataset.\n\n"
        "Includes step-by-step audit logs, missing value stats, duplicate removal counts, "
        "encoding/scaling mappings, outlier statistics, split parameters, and file paths."
    ),
    responses={
        200: {"description": "Preprocessing report retrieved successfully"},
        404: {"description": "Dataset or preprocessing report not found — run preprocessing first"},
        500: {"description": "Internal server error while loading report"},
    },
)
async def get_preprocessing_report(
    dataset_id: str,
) -> APIResponse[PreprocessingReport]:
    """
    Returns full execution report JSON for a preprocessed dataset.
    """
    logger.info(f"Preprocessing report requested for dataset: {dataset_id}")
    report = preprocessing_service.get_preprocessing_report(dataset_id)
    return APIResponse(
        success=True,
        message=f"Preprocessing report retrieved successfully for {dataset_id}.",
        data=report,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GET /{dataset_id}/processed — Processed Dataset Metadata
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/{dataset_id}/processed",
    response_model=APIResponse[ProcessedDatasetResponse],
    summary="Get Processed Dataset Metadata",
    description=(
        "Retrieves **summary metadata** for a processed dataset including shapes, "
        "split sizes, applied pipeline techniques, and output file locations."
    ),
    responses={
        200: {"description": "Processed dataset metadata retrieved successfully"},
        404: {"description": "Dataset or processed metadata not found — run preprocessing first"},
        500: {"description": "Internal server error"},
    },
)
async def get_processed_dataset_metadata(
    dataset_id: str,
) -> APIResponse[ProcessedDatasetResponse]:
    """
    Returns summary metadata for a preprocessed dataset.
    """
    logger.info(f"Processed dataset metadata requested for: {dataset_id}")
    metadata = preprocessing_service.get_processed_metadata(dataset_id)
    return APIResponse(
        success=True,
        message=f"Processed dataset metadata retrieved successfully for {dataset_id}.",
        data=metadata,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GET /{dataset_id} — Full metadata with quality score
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/{dataset_id}",
    response_model=APIResponse[MetadataResponse],
    summary="Get Dataset Metadata",
    description=(
        "Retrieves **complete metadata** for a specific dataset.\n\n"
        "**Returned data includes:**\n"
        "- Upload information (filename, date, file size, encoding)\n"
        "- Dataset shape and feature names\n"
        "- Feature type classification (numeric, categorical, boolean, datetime)\n"
        "- Target column and class count (if detected)\n"
        "- Memory usage\n"
        "- Dataset Quality Score (0–100) with grade and penalty breakdown\n"
        "- Full validation report (missing values, duplicates, warnings)\n"
        "- Statistics summary for quick dashboard display\n\n"
        "For the full per-column statistics, use "
        "`GET /datasets/{dataset_id}/statistics`."
    ),
    responses={
        200: {"description": "Dataset metadata retrieved successfully"},
        404: {"description": "Dataset metadata not found for the given ID"},
        500: {"description": "Internal server error"},
    },
)
async def get_dataset_metadata(
    dataset_id: str,
) -> APIResponse[MetadataResponse]:
    """
    Returns full metadata, validation results, quality score, and
    statistics summary for a dataset.
    """
    logger.info(f"Metadata request for dataset: {dataset_id}")
    metadata_response = dataset_service.get_dataset_metadata_response(dataset_id)
    return APIResponse(
        success=True,
        message=f"Metadata retrieved successfully for {dataset_id}.",
        data=metadata_response,
    )


# ─────────────────────────────────────────────────────────────────────────────
# DELETE /{dataset_id} — Delete a dataset
# ─────────────────────────────────────────────────────────────────────────────

@router.delete(
    "/{dataset_id}",
    response_model=APIResponse[None],
    summary="Delete Dataset",
    description=(
        "**Permanently deletes** a dataset and all associated files:\n"
        "- Raw CSV (`datasets/raw/`)\n"
        "- Metadata JSON (`datasets/metadata/`)\n"
        "- Processed artifacts (`datasets/processed/`)\n"
        "- Temporary files (`datasets/temp/`)\n\n"
        "⚠️ **This action cannot be undone.**"
    ),
    responses={
        200: {"description": "Dataset and all associated files deleted successfully"},
        404: {"description": "Dataset not found"},
        500: {"description": "Error occurred during deletion"},
    },
)
async def delete_dataset(dataset_id: str) -> APIResponse[None]:
    """
    Permanently removes a dataset and all its associated storage artifacts.
    """
    logger.info(f"Delete request for dataset: {dataset_id}")
    dataset_service.delete_dataset(dataset_id)
    return APIResponse(
        success=True,
        message=f"Dataset '{dataset_id}' deleted successfully.",
        data=None,
    )
