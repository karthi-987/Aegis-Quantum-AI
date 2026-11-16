# AEGIS Quantum AI — Technical Architecture Report (Human-Styled & Publication Ready)

> **Project Name:** AEGIS Quantum AI  
> **Domain:** Hybrid Quantum-Classical Deep Learning for Cybersecurity Threat Intelligence  
> **Target Format:** Project Review, Academic Thesis, IEEE Publication (Clean White Background Diagrams)

---

## 1.0 Master System Architecture Overview

The **AEGIS Quantum AI** platform is structured into four primary operational layers. The system ingests network intrusion detection datasets, processes them through an 8-stage quantum-classical hybrid neural core, performs low-latency explainable inference, and serves results via REST APIs, Streamlit UI dashboards, and automated publication tools.

### High-Level Architecture Overview Diagram (Visio / Draw.io Style)

![1.0 AEGIS Quantum AI - Visio Style Master System Architecture Overview](C:\Users\Karthi\.gemini\antigravity-ide\brain\bac86301-62a1-4838-9221-637cddeb8032\human_visio_master_overview_1786858110945.jpg)

### Matplotlib Vector Overview Diagram (Pure White Background)

![1.0 AEGIS Quantum AI - Matplotlib Vector System Overview](C:\Users\Karthi\.gemini\antigravity-ide\brain\bac86301-62a1-4838-9221-637cddeb8032\human_arch_1_0_overview.png)

---

## 1.1 Data Ingestion, Preprocessing & Feature Embedding Subsystem (Chunk 1.1)

Processes raw network flows from heterogeneous cybersecurity datasets and transforms them into normalized latent vector embeddings.

![1.1 Data Ingestion, Preprocessing & Feature Embedding Subsystem](C:\Users\Karthi\.gemini\antigravity-ide\brain\bac86301-62a1-4838-9221-637cddeb8032\human_arch_1_1_preprocessing.png)

### Key Functional Steps:
1. **Heterogeneous Input Ingestion (`app/training/data/`):**
   - **NSL-KDD:** 41 features (3 categorical, 38 numeric).
   - **CICIDS2017:** 78 flow parameters.
   - **UNSW-NB15:** 49 network metrics.
2. **Preprocessing Engine (`app/utils/preprocessing_engine.py`):**
   - Imputation of missing values via median fill.
   - One-Hot Encoding for categorical attributes.
   - MinMax & StandardScaler normalization.
   - SMOTE oversampling & weighted class balancing for rare attack vectors (U2R, R2L).
3. **Stage 1 Feature Embedding (`app/ai/embeddings/feature_embedding.py`):**
   - Linear projection matrix $\mathbf{W}_e \in \mathbb{R}^{d_{in} \times d_{model}}$ combined with LayerNorm, GELU, and Dropout (0.1).

---

## 1.2 8-Stage Hybrid Quantum-Classical Neural Core (Chunk 1.2)

Combines high-capacity classical representation learning with variational quantum state rotations in Hilbert space.

### Neural Core Architecture Diagram (Draw.io / Visio Top-Down Style)

![1.2 8-Stage Hybrid Neural Core Diagram](C:\Users\Karthi\.gemini\antigravity-ide\brain\bac86301-62a1-4838-9221-637cddeb8032\human_visio_neural_core_1786858180376.jpg)

### Matplotlib Vector Neural Core Diagram

![1.2 8-Stage Hybrid Neural Core Vector Diagram](C:\Users\Karthi\.gemini\antigravity-ide\brain\bac86301-62a1-4838-9221-637cddeb8032\human_arch_1_2_neural_core.png)

### In-Depth Breakdown of the 8 Neural Stages:

```
[STAGE 1: Feature Embedding] 
    └─► Dense Projection Matrix -> LayerNorm -> GELU -> Latent Vectors X_e
[STAGE 2: Transformer Encoder] 
    └─► Multi-Head Self-Attention (MHA) + Feed-Forward Network (FFN)
[STAGE 3: Adaptive Feature Compression (AFC)] 
    └─► Learned Bottleneck Dimensionality Reduction (d_model ──► N_qubits)
[STAGE 4: Quantum Feature Encoder (QFE)] 
    └─► Ry Angle State Preparation |Ψ(x)⟩ = ⊗ Ry(θ_i)|0⟩
[STAGE 5: Variational Quantum Circuit (VQC)] 
    └─► PennyLane Interleaved Entangling Layers + CNOT Gates -> Pauli-Z ⟨Z_i⟩
[STAGE 6: Residual Hybrid Fusion (RHF)] 
    └─► Trainable Gating Matrix α · f_classical + (1 - α) · f_quantum
[STAGE 7: Threat Attention Refinement (TAR)] 
    └─► Softmax Feature Refinement FFN & Anomaly Amplification
[STAGE 8: Intelligent Threat Classifier (ITCH)] 
    └─► Multi-Class Probabilities (DoS, Probe, R2L, U2R, Normal) + SOC Confidence Score
```

---

## 1.3 Inference Engine, Explainable AI (XAI) & HPO Subsystem (Chunk 1.3)

Provides low-latency threat inference, multi-model interpretability, and automated hyperparameter tuning.

![1.3 Inference Engine, XAI & HPO Subsystem](C:\Users\Karthi\.gemini\antigravity-ide\brain\bac86301-62a1-4838-9221-637cddeb8032\human_arch_1_3_inference_xai.png)

### Module Breakdown:
- **Module A — Inference Engine (`app/inference/`):**
  - Real-Time Streaming Inference (<1.25 ms latency per sample).
  - Batch PCAP Processing Engine.
  - Pretrained Checkpoint Registry & Confidence Estimator.
- **Module B — Multi-Model XAI Suite (`app/explainability/`):**
  - **SHAP Explainer:** Kernel & Tree SHAP feature attributions.
  - **LIME Explainer:** Local linear surrogate models.
  - **Integrated Gradients:** Saliency gradient attribution mapping.
  - **Quantum Feature Importance (QFI):** Parameter-shift derivative calculation across VQC rotation gates.
- **Module C — Optimization & Training Engine (`app/optimization/` & `app/training/`):**
  - **Optuna HPO Engine:** Automated Hyperband and Grid search over learning rate, qubit count, and layer depth.
  - **PyTorch AMP Trainer:** Automatic Mixed Precision, Focal/Hybrid Loss functions, and early stopping.

---

## 1.4 Enterprise REST API, Interactive UI Dashboard & Publication Ecosystem (Chunk 1.4)

Exposes platform capabilities for real-time monitoring, enterprise API integration, and automated research publishing.

![1.4 Enterprise REST API, Interactive UI Dashboard & Publication Ecosystem](C:\Users\Karthi\.gemini\antigravity-ide\brain\bac86301-62a1-4838-9221-637cddeb8032\human_arch_1_4_api_dashboard.png)

### Subsystem Components:
1. **Enterprise FastAPI REST API (`app/api/v1/`):**
   - Endpoints: `/prediction`, `/analytics`, `/datasets`, `/experiments`, `/quantum`, `/training`, `/reports`, `/health`.
2. **Interactive UI Console (`app/dashboard/`):**
   - Streamlit & PySide UI containing Real-Time Traffic Monitor, Quantum Viewer, XAI Inspector, and Benchmark Charts.
3. **Experiment Tracking (`app/experiments/`):**
   - WandB, MLflow, TensorBoard, and JSON/CSV Experiment Database.
4. **Automated Publication Toolkit (`app/publication/`):**
   - IEEE Manuscript Generator, LaTeX Table Exporter (10 tables), Figure Renderer (16 figures), and 8-Chapter M.E. Thesis Exporter.

---

## Summary Matrix of Human-Style Diagram Assets

| Diagram Chunk | File Path | Style | Primary Use Case |
|---|---|---|---|
| **1.0 Overview (Visio)** | [`human_visio_master_overview_1786858110945.jpg`](file:///C:/Users/Karthi/.gemini/antigravity-ide/brain/bac86301-62a1-4838-9221-637cddeb8032/human_visio_master_overview_1786858110945.jpg) | Visio / Draw.io White BG | Project Presentation & Review |
| **1.0 Overview (Vector)** | [`human_arch_1_0_overview.png`](file:///C:/Users/Karthi/.gemini/antigravity-ide/brain/bac86301-62a1-4838-9221-637cddeb8032/human_arch_1_0_overview.png) | Matplotlib Pure White Vector | IEEE Paper & Report Figure |
| **1.1 Preprocessing** | [`human_arch_1_1_preprocessing.png`](file:///C:/Users/Karthi/.gemini/antigravity-ide/brain/bac86301-62a1-4838-9221-637cddeb8032/human_arch_1_1_preprocessing.png) | Matplotlib Pure White Vector | Data Pipeline Documentation |
| **1.2 Neural Core (Visio)** | [`human_visio_neural_core_1786858180376.jpg`](file:///C:/Users/Karthi/.gemini/antigravity-ide/brain/bac86301-62a1-4838-9221-637cddeb8032/human_visio_neural_core_1786858180376.jpg) | Draw.io Block Specification | Deep Neural Core Specification |
| **1.2 Neural Core (Vector)** | [`human_arch_1_2_neural_core.png`](file:///C:/Users/Karthi/.gemini/antigravity-ide/brain/bac86301-62a1-4838-9221-637cddeb8032/human_arch_1_2_neural_core.png) | Matplotlib Pure White Vector | IEEE Architecture Figure |
| **1.3 Inference & XAI** | [`human_arch_1_3_inference_xai.png`](file:///C:/Users/Karthi/.gemini/antigravity-ide/brain/bac86301-62a1-4838-9221-637cddeb8032/human_arch_1_3_inference_xai.png) | Matplotlib Pure White Vector | XAI & Optimization Chapter |
| **1.4 API & Dashboard** | [`human_arch_1_4_api_dashboard.png`](file:///C:/Users/Karthi/.gemini/antigravity-ide/brain/bac86301-62a1-4838-9221-637cddeb8032/human_arch_1_4_api_dashboard.png) | Matplotlib Pure White Vector | Deployment & API Specification |

