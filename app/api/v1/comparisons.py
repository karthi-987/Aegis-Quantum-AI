"""
API Router for CIC-IDS2017 Comparative Evaluation (Add-Only Module).
"""
import json
from pathlib import Path
from typing import Dict, Any, List
from fastapi import APIRouter, HTTPException
import pandas as pd

router = APIRouter()

MODULE_ROOT = Path(__file__).resolve().parent.parent.parent.parent / "experiments" / "cic_ids2017_comparative_evaluation"
RESULTS_DIR = MODULE_ROOT / "results"


@router.get("/")
def get_comparison_summary() -> Dict[str, Any]:
    """Returns overall multiclass model comparison metrics."""
    cfg_p = RESULTS_DIR / "experiment_configuration.json"
    summ_p = RESULTS_DIR / "overall_model_comparison.csv"
    
    config = {}
    if cfg_p.exists():
        with open(cfg_p, "r") as f:
            config = json.load(f)

    models = []
    if summ_p.exists():
        df = pd.read_csv(summ_p)
        models = df.to_dict(orient="records")

    return {
        "status": "success",
        "dataset": "CIC-IDS2017",
        "config": config,
        "models": models,
    }


@router.get("/attack-specific")
def get_attack_specific_comparison() -> Dict[str, Any]:
    """Returns Table XI binary evaluation results for all 11 attacks."""
    atk_p = RESULTS_DIR / "attack_specific_comparison.csv"
    if not atk_p.exists():
        return {"status": "not_ready", "data": []}
    df = pd.read_csv(atk_p)
    return {"status": "success", "data": df.to_dict(orient="records")}


@router.get("/efficiency")
def get_computational_efficiency() -> Dict[str, Any]:
    """Returns inference latency, throughput, and quantum overhead."""
    eff_p = RESULTS_DIR / "computational_efficiency.csv"
    if not eff_p.exists():
        return {"status": "not_ready", "data": []}
    df = pd.read_csv(eff_p)
    return {"status": "success", "data": df.to_dict(orient="records")}


@router.get("/ablation")
def get_quantum_ablation() -> Dict[str, Any]:
    """Returns 5-variant quantum architecture ablation study."""
    abl_p = RESULTS_DIR / "ablation_study_results.csv"
    if not abl_p.exists():
        return {"status": "not_ready", "data": []}
    df = pd.read_csv(abl_p)
    return {"status": "success", "data": df.to_dict(orient="records")}


@router.get("/xai")
def get_sample_xai() -> Dict[str, Any]:
    """Returns Pauli-Z expectations, RHF fusion weights, and feature saliencies."""
    xai_p = RESULTS_DIR / "xai_sample_explanation.json"
    if not xai_p.exists():
        return {"status": "not_ready", "data": {}}
    with open(xai_p, "r") as f:
        data = json.load(f)
    return {"status": "success", "data": data}
