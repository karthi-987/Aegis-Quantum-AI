"""
Preprocessing router — Dataset Preprocessing Module endpoints (v1).

Endpoints under /api/v1/preprocessing:
    POST   /{dataset_id}                — Run preprocessing on a dataset
    GET    /{dataset_id}/report         — Get execution report
    GET    /{dataset_id}/processed      — Get processed metadata
"""
from fastapi import APIRouter, status

from app.core.logging import logger
from app.schemas.common import APIResponse
from app.schemas.preprocessing import (
    PreprocessingRequest,
    PreprocessingResponse,
    PreprocessingReport,
    ProcessedDatasetResponse,
)
from app.services.preprocessing import preprocessing_service

router = APIRouter()


@router.post(
    "/{dataset_id}",
    response_model=APIResponse[PreprocessingResponse],
    status_code=status.HTTP_200_OK,
    summary="Run Preprocessing",
    description="Run automated data preprocessing pipeline on a specified dataset.",
)
async def run_preprocessing(
    dataset_id: str,
    payload: PreprocessingRequest = PreprocessingRequest(),
) -> APIResponse[PreprocessingResponse]:
    """Execute preprocessing engine."""
    logger.info(f"Preprocessing request received via /preprocessing endpoint for: {dataset_id}")
    response = preprocessing_service.preprocess_dataset(dataset_id, payload.config)
    return APIResponse(
        success=True,
        message=f"Preprocessing completed successfully for {dataset_id}.",
        data=response,
    )


@router.get(
    "/{dataset_id}/report",
    response_model=APIResponse[PreprocessingReport],
    summary="Get Preprocessing Report",
    description="Retrieve execution report for a preprocessed dataset.",
)
async def get_report(dataset_id: str) -> APIResponse[PreprocessingReport]:
    """Get preprocessing report."""
    report = preprocessing_service.get_preprocessing_report(dataset_id)
    return APIResponse(
        success=True,
        message=f"Preprocessing report retrieved successfully for {dataset_id}.",
        data=report,
    )


@router.get(
    "/{dataset_id}/processed",
    response_model=APIResponse[ProcessedDatasetResponse],
    summary="Get Processed Metadata",
    description="Retrieve summary metadata for a preprocessed dataset.",
)
async def get_processed_metadata(dataset_id: str) -> APIResponse[ProcessedDatasetResponse]:
    """Get processed dataset metadata."""
    metadata = preprocessing_service.get_processed_metadata(dataset_id)
    return APIResponse(
        success=True,
        message=f"Processed dataset metadata retrieved successfully for {dataset_id}.",
        data=metadata,
    )
