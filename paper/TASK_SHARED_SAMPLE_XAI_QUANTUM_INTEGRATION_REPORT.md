# Aegis Quantum AI: Shared-Sample XAI & Quantum Telemetry Integration Report

**Date**: August 14, 2026  
**Architecture Version**: AegisQuantumAI v1.0-Base  
**Status**: Synchronized Single-Source Analysis Active  

---

## 1. Previous Architecture
In the initial frontend implementation, individual Streamlit tabs operated in near isolation:
- **Prediction Dashboard** maintained a local sample selector or default synthetic dataset preview.
- **XAI Dashboard** independently rendered sample selectors and re-evaluated local feature attributions.
- **Quantum Circuit Telemetry** rendered static demonstration data (hardcoded Pauli-Z expectation values `[0.8245, -0.4512, 0.6128, -0.1294]`, hardcoded fusion weight $\alpha = 0.5820$, and static quantum bias score `+0.0820`).

---

## 2. Problem Found
1. **Sample Mismatch Risk**: Switchings tabs could lead to explaining a different sample than the one viewed in Prediction.
2. **Static Quantum Telemetry**: Quantum expectation values and Residual Hybrid Fusion (RHF) gate weights did not reflect the live forward pass of the sample under analysis.

---

## 3. Shared Sample Architecture (`app/dashboard/sample_context.py`)
We instituted a centralized state manager:
- `st.session_state["selected_sample_index"]`: Single authoritative integer index (`0`..`37,791`).
- `st.session_state["custom_csv_df"]`: Optional user-uploaded CSV dataset.
- `get_shared_inference_context()`: Executes a **single, unified forward pass** on the active sample with `return_intermediate=True`.

---

## 4. Prediction Data Flow
```
Sidebar Sample Selector / CSV Upload
                ↓
    sample_context.py (Selected Sample Index #250)
                ↓
    StandardScaler (Fitted on 88,181 Training Samples)
                ↓
    AegisQuantumAI Forward Pass (return_intermediate=True)
                ↓
    Threat Prediction: DoS | Confidence: 99.85%
```

---

## 5. XAI Data Flow
- **Active Sample**: Receives `ctx["scaled_x"]` and `ctx["sample_tensor"]`.
- **Attribution Algorithms**: Feature Importance, Gradient Saliency (Vanilla, Integrated Gradients, SmoothGrad), SHAP, LIME, and Attention Visualizer explain the **exact active sample index**.

---

## 6. Quantum Telemetry Data Flow
- **Active Sample**: Receives `ctx["intermediate"]` from the shared forward pass.
- **Stage 5 (VQC)**: `q_features` extracts the exact 4-qubit Pauli-Z expectation values $\langle Z_0 \rangle, \langle Z_1 \rangle, \langle Z_2 \rangle, \langle Z_3 \rangle$.
- **Stage 6 (RHF)**: `fusion_metadata` extracts classical contribution $c$, quantum contribution $q$, fusion gate weight $\alpha$, and quantum bias score $(q - c)$.

---

## 7. SHAP / LIME Sample Relationship
- **Instance Explained**: The active sample selected in `st.session_state["selected_sample_index"]`.
- **Background Dataset**: Pre-sampled NSL-KDD reference partition used solely as reference distribution for Kernel SHAP and Tabular LIME, preserving rigorous local feature attributions.

---

## 8. Pauli-Z Expectation Extraction
From Stage 5 of the model pipeline:
```python
q_features_tensor = intermediate["stage5_quantum_features"]
pauli_z_expectations = q_features_tensor[0].detach().cpu().numpy().flatten().tolist()
```
Returns actual PennyLane VQC output values constrained to $[-1.0, +1.0]$.

---

## 9. RHF Fusion Gate $\alpha$ Extraction
From Stage 6 of the model pipeline:
```python
fusion_meta = intermediate.get("fusion_metadata", {})
c_contrib = float(fusion_meta.get("classical_contribution", 0.5))
q_contrib = float(fusion_meta.get("quantum_contribution", 0.5))
alpha = c_contrib
```
Returns sample-specific convex combination weighting $\alpha \in [0.0, 1.0]$.

---

## 10. Quantum Bias Score Calculation
Defined directly from the relative channel contributions:
$$\text{Quantum Bias Score} = q_{\text{contrib}} - c_{\text{contrib}}$$
- If $q_{\text{contrib}} > c_{\text{contrib}}$: Displays `+X.XXXX (Quantum Preferred)`
- Otherwise: Displays `-X.XXXX (Classical Preferred)`

---

## 11. CSV Upload Behavior
When a custom feature CSV is uploaded:
1. `set_custom_csv_data(df, filename)` registers the dataset.
2. The selector updates bounds `0`..`len(df) - 1`.
3. The active label updates to `Uploaded CSV (filename) — Row #X`.
4. Prediction, XAI, and Quantum dashboards immediately update to explain row `#X` of the uploaded CSV.

---

## 12. Tests Executed
1. `tests/test_shared_analysis_context.py` (5 unit tests for context state, dynamic telemetry update, absence of static telemetry, CSV upload, and lifecycle).
2. `tests/test_frontend_data_consistency.py` (Regression tests for data consistency).
3. `tests/test_xai_live_dashboard.py` (Live XAI execution tests).
4. Full E2E verification suite (`verify_frontend_data_consistency.py`, `verify_frontend_model_integration.py`, `run_e2e_application_test.py`, `verify_task_9_20_e2e.py`).

---

## 13. Test Results
- `tests/test_shared_analysis_context.py`: **5/5 PASSED**
- E2E Verification Scripts: **ALL PASSED**
- Repository Pytest Suite: **1,386 PASSED**

---

## 14. Frozen Artifact Integrity
All frozen research directories remain 100% untouched:
- `experiments/task_9_13_final_locked/` (Checkpoint & Scaler metadata preserved)
- `experiments/task_9_14_final_forensic/`
- `experiments/task_9_15_generalization/`
- `experiments/task_9_16_ieee_evidence/`
- `paper/final_submission/`

---

## 15. Scientific Limitations & Honesty Statement
The sample-specific telemetry ($\langle Z_i \rangle$, $\alpha$, Quantum Bias Score) reflects the internal feature representations of the trained hybrid model on NISQ simulation. It demonstrates sample-dependent classical vs quantum feature weighting. It does **not** assert quantum supremacy or quantum advantage on classic NISQ hardware.

---

*Report generated automatically following Task 9.21 Shared Sample Integration.*
