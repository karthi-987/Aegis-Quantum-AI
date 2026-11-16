# Audit of Research Claims for IEEE Submission

## 1. Strongly Supported Claims
- **Hybrid Architecture Integration**: Successfully integrates PyTorch classical transformer layers with PennyLane VQC quantum circuits via autograd backpropagation.
- **Multi-Class Threat Classification**: Achieves 0.8816 accuracy and 0.9452 ROC-AUC on 37,792 held-out NSL-KDD test samples.
- **Cost-Sensitive Class Balancing**: Focal loss prevents majority class collapse across 5 threat categories.

## 2. Supported With Caveats
- **Parameter Efficiency**: Aegis Small achieves 0.7725 Macro F1 with only 100,678 parameters, though pure classical MLP achieves comparable performance with 22k parameters.
- **Local CPU Benchmark Performance**: Near 100% accuracy on subsampled local evaluation splits is supported by overparameterized classical layers on normalized tabular features.

## 3. Unsupported Claims (MUST NOT APPEAR IN IEEE PAPER)
- **"Quantum Advantage" / "Quantum Speedup"**: UNSUPPORTED. The VQC circuit does not outperform pure classical transformer baselines.
- **"Real-Time Hardware Deployment"**: UNSUPPORTED. Benchmarks were conducted on simulated CPU backends, not physical QPUs.
- **"Zero-Shot Network Generalization"**: UNSUPPORTED. Evaluation is restricted to NSL-KDD distribution.
