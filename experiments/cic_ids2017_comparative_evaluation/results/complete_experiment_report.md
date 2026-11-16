# CIC-IDS2017 Comparative Research & Evaluation Report

**Experiment ID:** EXP_CICIDS2017_COMP_001  
**Date:** 2026-11-16 09:03:14 UTC  
**Dataset:** CIC-IDS2017 (Canadian Institute for Cybersecurity)  
**Total Samples:** 24,000  

## 1. Overall Model Performance

| model                 |   accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_f1 |
|:----------------------|-----------:|------------------:|---------------:|-----------:|--------------:|
| Aegis Quantum AI      |     0.7686 |            0.5581 |         0.5588 |     0.5346 |        0.7056 |
| Random Forest         |     0.7808 |            0.6053 |         0.626  |     0.6084 |        0.7519 |
| XGBoost               |     0.8017 |            0.6266 |         0.6164 |     0.6186 |        0.7626 |
| Multilayer Perceptron |     0.7903 |            0.6128 |         0.5934 |     0.5935 |        0.7429 |
| GraphSAGE             |     0.5011 |            0.125  |         0.088  |     0.0644 |        0.3357 |
| GTAE-IDS              |     0.7883 |            0.5779 |         0.5903 |     0.5822 |        0.7344 |
| GraphDDoS             |     0.7842 |            0.5841 |         0.5807 |     0.5766 |        0.7346 |

## 2. Attack-Specific Binary Evaluation (Table XI Reproduction)

|    tpr |    fpr |   precision |   recall |     f1 |   specificity |   roc_auc |   pr_auc |   tp |   fp |   tn |   fn | confusion_matrix       | model                 | attack           |   n_attack_samples |   n_benign_samples |   delta_f1_vs_aegis |
|-------:|-------:|------------:|---------:|-------:|--------------:|----------:|---------:|-----:|-----:|-----:|-----:|:-----------------------|:----------------------|:-----------------|-------------------:|-------------------:|--------------------:|
| 0.9792 | 0.0122 |      0.865  |   0.9792 | 0.9186 |        0.9878 |    0.9993 |   0.9923 |  141 |   22 | 1778 |    3 | [[1778, 22], [3, 141]] | Aegis Quantum AI      | DoS Slowloris    |                144 |               1800 |              0      |
| 1      | 0.0006 |      0.9931 |   1      | 0.9965 |        0.9994 |    1      |   1      |  144 |    1 | 1799 |    0 | [[1799, 1], [0, 144]]  | Random Forest         | DoS Slowloris    |                144 |               1800 |             -0.0779 |
| 1      | 0      |      1      |   1      | 1      |        1      |    1      |   1      |  144 |    0 | 1800 |    0 | [[1800, 0], [0, 144]]  | XGBoost               | DoS Slowloris    |                144 |               1800 |             -0.0814 |
| 1      | 0.0039 |      0.9536 |   1      | 0.9763 |        0.9961 |    1      |   0.9998 |  144 |    7 | 1793 |    0 | [[1793, 7], [0, 144]]  | Multilayer Perceptron | DoS Slowloris    |                144 |               1800 |             -0.0577 |
| 0      | 0      |      0      |   0      | 0      |        1      |    0.4328 |   0.0597 |    0 |    0 | 1800 |  144 | [[1800, 0], [144, 0]]  | GraphSAGE             | DoS Slowloris    |                144 |               1800 |              0.9186 |
| 0.9931 | 0.0011 |      0.9862 |   0.9931 | 0.9896 |        0.9989 |    0.9999 |   0.9991 |  143 |    2 | 1798 |    1 | [[1798, 2], [1, 143]]  | GTAE-IDS              | DoS Slowloris    |                144 |               1800 |             -0.071  |
| 0.9931 | 0.0017 |      0.9795 |   0.9931 | 0.9862 |        0.9983 |    0.9999 |   0.9994 |  143 |    3 | 1797 |    1 | [[1797, 3], [1, 143]]  | GraphDDoS             | DoS Slowloris    |                144 |               1800 |             -0.0676 |
| 0      | 0      |      0      |   0      | 0      |        1      |    0.5306 |   0.0828 |    0 |    0 | 1800 |  144 | [[1800, 0], [144, 0]]  | Aegis Quantum AI      | DoS Slowhttptest |                144 |               1800 |              0      |
| 0.0139 | 0.0089 |      0.1111 |   0.0139 | 0.0247 |        0.9911 |    0.5175 |   0.0795 |    2 |   16 | 1784 |  142 | [[1784, 16], [142, 2]] | Random Forest         | DoS Slowhttptest |                144 |               1800 |             -0.0247 |
| 0      | 0      |      0      |   0      | 0      |        1      |    0.5159 |   0.0796 |    0 |    0 | 1800 |  144 | [[1800, 0], [144, 0]]  | XGBoost               | DoS Slowhttptest |                144 |               1800 |              0      |
| 0      | 0      |      0      |   0      | 0      |        1      |    0.4982 |   0.0748 |    0 |    0 | 1800 |  144 | [[1800, 0], [144, 0]]  | Multilayer Perceptron | DoS Slowhttptest |                144 |               1800 |              0      |
| 0      | 0      |      0      |   0      | 0      |        1      |    0.5228 |   0.0776 |    0 |    0 | 1800 |  144 | [[1800, 0], [144, 0]]  | GraphSAGE             | DoS Slowhttptest |                144 |               1800 |              0      |
| 0      | 0      |      0      |   0      | 0      |        1      |    0.4507 |   0.0678 |    0 |    0 | 1800 |  144 | [[1800, 0], [144, 0]]  | GTAE-IDS              | DoS Slowhttptest |                144 |               1800 |              0      |
| 0      | 0      |      0      |   0      | 0      |        1      |    0.4694 |   0.0691 |    0 |    0 | 1800 |  144 | [[1800, 0], [144, 0]]  | GraphDDoS             | DoS Slowhttptest |                144 |               1800 |              0      |
| 0.9549 | 0.0017 |      0.9892 |   0.9549 | 0.9717 |        0.9983 |    0.9996 |   0.9976 |  275 |    3 | 1797 |   13 | [[1797, 3], [13, 275]] | Aegis Quantum AI      | DoS Hulk         |                288 |               1800 |              0      |
| 0.9514 | 0.0011 |      0.9928 |   0.9514 | 0.9716 |        0.9989 |    0.9995 |   0.9962 |  274 |    2 | 1798 |   14 | [[1798, 2], [14, 274]] | Random Forest         | DoS Hulk         |                288 |               1800 |              0.0001 |
| 0.941  | 0.0006 |      0.9963 |   0.941  | 0.9679 |        0.9994 |    0.9997 |   0.9983 |  271 |    1 | 1799 |   17 | [[1799, 1], [17, 271]] | XGBoost               | DoS Hulk         |                288 |               1800 |              0.0038 |
| 0.941  | 0      |      1      |   0.941  | 0.9696 |        1      |    0.9999 |   0.9992 |  271 |    0 | 1800 |   17 | [[1800, 0], [17, 271]] | Multilayer Perceptron | DoS Hulk         |                288 |               1800 |              0.0021 |
| 0      | 0      |      0      |   0      | 0      |        1      |    0.7847 |   0.4655 |    0 |    0 | 1800 |  288 | [[1800, 0], [288, 0]]  | GraphSAGE             | DoS Hulk         |                288 |               1800 |              0.9717 |
| 0.9306 | 0      |      1      |   0.9306 | 0.964  |        1      |    0.9999 |   0.9993 |  268 |    0 | 1800 |   20 | [[1800, 0], [20, 268]] | GTAE-IDS              | DoS Hulk         |                288 |               1800 |              0.0077 |
| 0.8924 | 0      |      1      |   0.8924 | 0.9431 |        1      |    0.9999 |   0.9995 |  257 |    0 | 1800 |   31 | [[1800, 0], [31, 257]] | GraphDDoS             | DoS Hulk         |                288 |               1800 |              0.0286 |
| 0      | 0      |      0      |   0      | 0      |        1      |    0.5117 |   0.0764 |    0 |    0 | 1800 |  144 | [[1800, 0], [144, 0]]  | Aegis Quantum AI      | DoS GoldenEye    |                144 |               1800 |              0      |
| 0.0069 | 0.0083 |      0.0625 |   0.0069 | 0.0125 |        0.9917 |    0.4658 |   0.0704 |    1 |   15 | 1785 |  143 | [[1785, 15], [143, 1]] | Random Forest         | DoS GoldenEye    |                144 |               1800 |             -0.0125 |
| 0      | 0.0006 |      0      |   0      | 0      |        0.9994 |    0.4683 |   0.0681 |    0 |    1 | 1799 |  144 | [[1799, 1], [144, 0]]  | XGBoost               | DoS GoldenEye    |                144 |               1800 |              0      |
| 0      | 0      |      0      |   0      | 0      |        1      |    0.5148 |   0.0771 |    0 |    0 | 1800 |  144 | [[1800, 0], [144, 0]]  | Multilayer Perceptron | DoS GoldenEye    |                144 |               1800 |              0      |

## 3. Computational Efficiency & Quantum Overhead

| model                 |   train_time_sec |   avg_latency_ms |   median_latency_ms |   p95_latency_ms |   throughput_samples_per_sec |   cpu_memory_mb | gpu_memory_mb   |   parameters |   checkpoint_size_kb | execution_mode                    | quantum_simulation_overhead_factor   |
|:----------------------|-----------------:|-----------------:|--------------------:|-----------------:|-----------------------------:|----------------:|:----------------|-------------:|---------------------:|:----------------------------------|:-------------------------------------|
| Aegis Quantum AI      |           444.26 |            8.411 |               8.337 |            8.831 |                        118.9 |          643.09 | N/A             |       648677 |              5085.64 | Simulated (PennyLane statevector) | 1.8x (Statevector QNode)             |
| Random Forest         |             0.32 |           15.173 |              15.087 |           15.921 |                         65.9 |          643.1  | N/A             |            0 |                 0    | Classical Digital                 | 1.0x                                 |
| XGBoost               |             2.32 |            4.826 |               5.067 |            5.626 |                        207.2 |          643.1  | N/A             |            0 |                 0    | Classical Digital                 | 1.0x                                 |
| Multilayer Perceptron |             2.98 |            0.057 |               0.057 |            0.06  |                      17419.8 |          643.1  | N/A             |        14668 |                 0    | Classical Digital                 | 1.0x                                 |
| GraphSAGE             |             0.12 |            0.052 |               0.052 |            0.054 |                      19211.6 |          643.11 | N/A             |        14220 |                 0    | Classical Digital                 | 1.0x                                 |
| GTAE-IDS              |             6.26 |            0.346 |               0.338 |            0.423 |                       2889.7 |          643.11 | N/A             |        85524 |                 0    | Classical Digital                 | 1.0x                                 |
| GraphDDoS             |             2.21 |            0.088 |               0.083 |            0.122 |                      11310.7 |          643.18 | N/A             |        11916 |                 0    | Classical Digital                 | 1.0x                                 |

## 4. Quantum Ablation Study

| variant                                 |   accuracy |   macro_f1 |   weighted_f1 |   parameters | quantum_enabled   | fusion_mechanism   |   delta_f1_vs_classical |
|:----------------------------------------|-----------:|-----------:|--------------:|-------------:|:------------------|:-------------------|------------------------:|
| Variant A: Classical Transformer Only   |     0.7222 |     0.4876 |        0.664  |       536716 | False             | None               |                  0      |
| Variant B: Quantum VQC Only             |     0.0217 |     0.0067 |        0.0035 |          484 | True              | None               |                 -0.4809 |
| Variant C: Transformer + VQC (no RHF)   |     0.6967 |     0.44   |        0.6218 |       586565 | True              | Concatenation      |                 -0.0476 |
| Variant D: Transformer + VQC (with RHF) |     0.7056 |     0.4202 |        0.6214 |       616293 | True              | RHF                |                 -0.0674 |
| Variant E: Complete Aegis Quantum AI    |     0.7686 |     0.5346 |        0.7056 |       648677 | True              | RHF                |                  0.047  |

## 5. Quantum Telemetry & Explainability Summary

- **Evaluated Threat:** Web Attack – Brute Force
- **Pauli-Z Expectations:** `{'Qubit_0': -0.002350965980440378, 'Qubit_1': -0.02861444465816021, 'Qubit_2': 0.002924224128946662, 'Qubit_3': 0.009334232658147812, 'Qubit_4': -0.004628090187907219, 'Qubit_5': -0.006115967407822609, 'Qubit_6': 0.004081131424754858, 'Qubit_7': -0.017375338822603226}`
- **RHF Fusion Gate:** `0.498`
- **Classical Energy Contribution:** `98.87%`
- **Quantum Energy Contribution:** `1.13%`
