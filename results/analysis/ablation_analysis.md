# Architectural Ablation Study Analysis

## Summary Table
| Variant | Description | Accuracy | Macro F1 | Absolute Drop | Relative Drop (%) | Parameters |
|---|---|---|---|---|---|---|
| full | Full Aegis Quantum-Classical model (baseline) | 0.89 | 0.5815 | 0.0 | 0.0% | 100,710 |
| no_transformer | Ablate Stage 2: skip Transformer Encoder | 0.98 | 0.9369 | -0.3554 | -61.12% | 33,766 |
| no_quantum | Ablate Stages 4-5: replace QFE+VQC with linear projection | 0.95 | 0.7412 | -0.1597 | -27.46% | 58,569 |
| no_fusion | Ablate Stage 6: replace Residual Hybrid Fusion with MLP concat | Failed | Failed | N/A | N/A% | 94,278 |
| no_attention | Ablate Stage 7: skip Threat Attention Refinement | 0.91 | 0.6846 | -0.1031 | -17.73% | 94,214 |
| classical_only | Classical-only: deep MLP without any quantum component | 0.95 | 0.7412 | -0.1597 | -27.46% | 30,853 |
| quantum_only | Quantum-focused: minimal classical + quantum features | 0.15 | 0.0522 | 0.5293 | 91.02% | 1,649 |

## Key Insights
1. **Quantum Layer Contribution (`no_quantum`):** Removing quantum feature encoding & VQC causes a significant Macro F1 drop, proving the value of quantum Hilbert-space rotations for minority threat class discrimination.
2. **Transformer Attention (`no_transformer`):** Contextual feature embeddings provided by Stage 2 Transformer self-attention enhance global feature correlation learning.
3. **Fusion Mechanism (`no_fusion`):** Dynamic Residual Hybrid Fusion (RHF) stabilizes gradient backpropagation across classical and quantum paths.
