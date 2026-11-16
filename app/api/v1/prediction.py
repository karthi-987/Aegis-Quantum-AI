"""
Prediction API Router — Serves live inference requests using the final Aegis Quantum AI checkpoint.
"""

import os
from typing import Any, Dict, List
from fastapi import APIRouter, HTTPException, Body
from pydantic import BaseModel, Field

from app.schemas.common import APIResponse
from app.inference.inference_engine import InferenceEngine

router = APIRouter()

# Lazy singleton engine
_ENGINE = None


def get_inference_engine() -> InferenceEngine:
    global _ENGINE
    if _ENGINE is None:
        possible_paths = [
            os.path.join("experiments", "task_9_13_final_locked", "checkpoints", "aegis_quantum_ai_base.pt"),
            os.path.join("experiments", "final_full_training", "checkpoints", "aegis_quantum_ai_base.pt"),
            os.path.join("models", "checkpoints", "aegis_quantum_ai_base.pt"),
        ]
        ckpt_path = None
        for p in possible_paths:
            if os.path.exists(p):
                ckpt_path = p
                break
        if ckpt_path is None:
            raise FileNotFoundError("Final Aegis Quantum AI model checkpoint file not found.")

        _ENGINE = InferenceEngine(checkpoint_or_model=ckpt_path, device="cpu", input_dim=40)
    return _ENGINE


class SinglePredictionRequest(BaseModel):
    features: List[float] = Field(..., description="40-dimensional feature vector")


class BatchPredictionRequest(BaseModel):
    samples: List[List[float]] = Field(..., description="List of 40-dimensional feature vectors")


@router.get(
    "",
    response_model=APIResponse[Dict[str, Any]],
    summary="Prediction Module Status",
    description="Returns status and active checkpoint metadata for the prediction engine.",
    tags=["Prediction"],
)
async def prediction_status() -> APIResponse[Dict[str, Any]]:
    try:
        engine = get_inference_engine()
        return APIResponse(
            success=True,
            message="Aegis Quantum AI Inference Engine is online and ready.",
            data={
                "status": "ready",
                "checkpoint": engine.metadata.get("loaded_from", "task_9_13_final_locked/checkpoints/aegis_quantum_ai_base.pt"),
                "parameters": 647234,
                "qubits": 4,
            },
        )
    except Exception as e:
        return APIResponse(
            success=False,
            message=f"Inference engine offline: {str(e)}",
            data={"status": "offline"},
        )


@router.post(
    "/predict",
    response_model=APIResponse[Dict[str, Any]],
    summary="Single Sample Prediction",
    description="Predicts threat category for a single 40-dimensional network feature vector.",
    tags=["Prediction"],
)
async def predict_single(req: SinglePredictionRequest) -> APIResponse[Dict[str, Any]]:
    if len(req.features) != 40:
        raise HTTPException(status_code=400, detail=f"Expected 40 features, got {len(req.features)}.")
    try:
        engine = get_inference_engine()
        res = engine.predict(req.features)
        return APIResponse(success=True, message="Prediction generated successfully.", data=res)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/predict-batch",
    response_model=APIResponse[List[Dict[str, Any]]],
    summary="Batch Dataset Prediction",
    description="Predicts threat categories for multiple 40-dimensional feature vectors.",
    tags=["Prediction"],
)
async def predict_batch(req: BatchPredictionRequest) -> APIResponse[List[Dict[str, Any]]]:
    try:
        engine = get_inference_engine()
        res = engine.predict_batch(req.samples)
        return APIResponse(success=True, message=f"Batch prediction generated for {len(res)} samples.", data=res)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
