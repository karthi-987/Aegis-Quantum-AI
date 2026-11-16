"""
Pytest Unit Test Suite for Task 9.21 — Live XAI Dashboard & Explanation Modules.
Verifies genuine model-driven SHAP, LIME, Gradient Saliency, and Feature Importance execution.
"""

from __future__ import annotations

import os
from pathlib import Path
import pytest
import numpy as np
import torch

from app.dashboard.prediction_dashboard import get_final_aegis_model, get_fitted_scaler, CLASS_LABELS
from app.explainability.feature_importance import FeatureImportanceAnalyzer
from app.explainability.saliency import GradientSaliencyAnalyzer
from app.explainability.shap_explainer import AegisSHAPExplainer
from app.explainability.lime_explainer import AegisLIMEExplainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

NSL_KDD_FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate"
]


def test_absence_of_static_xai_telemetry():
    xai_file = PROJECT_ROOT / "app" / "dashboard" / "xai_dashboard.py"
    code = xai_file.read_text(encoding="utf-8")

    # Assert no legacy hardcoded static artifacts remain
    assert "f[1] - 0.05" not in code, "Found legacy hardcoded SHAP offset in xai_dashboard.py."
    assert "f[1] * 0.9" not in code, "Found legacy hardcoded Saliency multiplier in xai_dashboard.py."
    assert "np.random.uniform" not in code, "Found random attention matrix in xai_dashboard.py."
    assert "96.4%" not in code, "Found hardcoded LIME fidelity string in xai_dashboard.py."


def test_live_local_feature_importance():
    model, _ = get_final_aegis_model()
    scaler = get_fitted_scaler()

    sample_raw = np.random.randn(1, 40).astype(np.float32)
    sample_scaled = scaler.transform(sample_raw)
    sample_tensor = torch.tensor(sample_scaled, dtype=torch.float32)

    local_imp = FeatureImportanceAnalyzer.compute_local_importance(
        model, sample_tensor, target_class=0, feature_names=NSL_KDD_FEATURE_NAMES
    )
    assert "top_10_features" in local_imp
    assert len(local_imp["top_10_features"]) == 10
    assert local_imp["top_10_features"][0][0] in NSL_KDD_FEATURE_NAMES


def test_live_gradient_saliency():
    model, _ = get_final_aegis_model()
    scaler = get_fitted_scaler()

    sample1 = scaler.transform(np.random.randn(1, 40).astype(np.float32))
    sample2 = scaler.transform(np.random.randn(1, 40).astype(np.float32))

    sal1 = GradientSaliencyAnalyzer.compute_vanilla_saliency(model, sample1, target_class=0)
    sal2 = GradientSaliencyAnalyzer.compute_vanilla_saliency(model, sample2, target_class=0)

    assert sal1.shape == (1, 40)
    assert sal2.shape == (1, 40)
    assert not np.array_equal(sal1, sal2), "Saliency scores must change dynamically when input sample changes."


def test_live_shap_explainer():
    model, _ = get_final_aegis_model()
    scaler = get_fitted_scaler()

    bg_scaled = scaler.transform(np.random.randn(20, 40).astype(np.float32))
    sample_scaled = scaler.transform(np.random.randn(1, 40).astype(np.float32))

    shap_exp = AegisSHAPExplainer(model, background_data=bg_scaled, feature_names=NSL_KDD_FEATURE_NAMES)
    shap_vals = shap_exp.explain_instance(sample_scaled, nsamples=30)
    assert shap_vals is not None


def test_live_lime_explainer():
    model, _ = get_final_aegis_model()
    scaler = get_fitted_scaler()

    bg_scaled = scaler.transform(np.random.randn(20, 40).astype(np.float32))
    sample_scaled = scaler.transform(np.random.randn(1, 40).astype(np.float32))

    lime_exp = AegisLIMEExplainer(
        model=model, background_data=bg_scaled, feature_names=NSL_KDD_FEATURE_NAMES, class_names=CLASS_LABELS
    )
    lime_res = lime_exp.explain_instance(sample_scaled[0])

    assert "top_features" in lime_res
    assert len(lime_res["top_features"]) > 0
    assert 0 <= lime_res["predicted_class"] < 5
