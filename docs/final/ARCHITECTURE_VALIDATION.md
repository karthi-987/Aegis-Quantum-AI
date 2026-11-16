# Aegis Quantum AI — Architecture Integrity Validation

Generated: 2026-08-08 22:40:27

## Tensor Dimensions & Dataflow Trace

| Stage | Component Name | Input Tensor Shape | Output Tensor Shape | Active Parameters |
|---|---|---|---|---|
| 1 | FeatureEmbedding | `(B, 40)` | `(B, 128)` | 5,376 |
| 2 | TransformerEncoder | `(B, 128)` | `(B, 128)` | 66,304 |
| 3 | AdaptiveFeatureCompression | `(B, 128)` | `(B, 64)` | 8,320 |
| 4 | QuantumFeatureEncoder | `(B, 64)` | `(B, 4)` | Arctan Projection |
| 5 | VariationalQuantumCircuit | `(B, 4)` | `(B, 4)` | 24 (PennyLane QML) |
| 6 | ResidualHybridFusion | `(B, 128) + (B, 4)` | `(B, 128)` | 16,772 |
| 7 | ThreatAttentionRefinement | `(B, 128)` | `(B, 128)` | 2,176 |
| 8 | IntelligentThreatClassifier | `(B, 128)` | `(B, 5)` | 1,765 |

**Total Parameters (Aegis Small):** 100,710 (Trainable: 100,710 | Quantum: 24)  
**Total Parameters (Aegis Base):** 524,100  
**Compute Path:** Auto-detected PyTorch Device (`CPU` / `CUDA`).
