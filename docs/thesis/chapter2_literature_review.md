# Chapter 2: Literature Review

## 2.1 Introduction

This chapter reviews three converging research streams: deep learning for
intrusion detection, Transformer architectures, and Quantum Machine Learning.
A synthesis of these streams motivates the Aegis Quantum AI design.

## 2.2 Network Intrusion Detection Systems

### 2.2.1 Traditional Approaches

Early IDS relied on hand-crafted signatures and rule sets (Snort, Suricata).
While effective against known attacks, signature systems cannot detect zero-day
exploits. Statistical anomaly detection methods (e.g., k-NN, k-means, SVM) were
proposed as complements, but suffer from high false-positive rates in
high-dimensional network feature spaces.

### 2.2.2 Machine Learning for IDS

Khraisat *et al.* [1] conducted a comprehensive survey of ML-based IDS
techniques across 50 datasets, identifying Random Forest and SVM as strong
baselines. Faker and Dogdu [2] demonstrated significant accuracy gains from
deep neural networks on the KDD Cup dataset. Thockchom *et al.* [3] proposed a
unified IDS combining outlier detection with gradient boosting on NSL-KDD and
UNSW-NB15, achieving competitive F1 scores.

### 2.2.3 Dataset Landscape

The CIC-IDS2017 dataset [4] provides 80 statistical network flow features across
14 attack classes. UNSW-NB15 [5] covers 9 contemporary attack categories with
rich metadata. NSL-KDD [6] is a refined version of KDD Cup 1999, widely used
for benchmark comparison. TON_IoT [7] targets IoT/IIoT telemetry specifically.

## 2.3 Deep Learning Architectures

### 2.3.1 Convolutional and Recurrent Networks

LeCun *et al.* [8] established deep learning as the dominant paradigm for
feature learning. He *et al.* [9] introduced residual skip connections, enabling
very deep networks without vanishing gradients — a design pattern adopted in our
feature compression module.

### 2.3.2 Transformer Architectures

Vaswani *et al.* [10] proposed the self-attention Transformer, enabling
global context modelling without recurrence. BERT [11] extended this with
bidirectional pre-training. In the security domain, Transformers have shown
promise for modelling sequential flow records and port-scan temporal patterns.
Layer Normalisation [12] stabilises hybrid training.

## 2.4 Quantum Machine Learning

### 2.4.1 Foundational QML

Biamonte *et al.* [13] provided a foundational review of quantum algorithms
applicable to ML, including quantum SVMs and quantum neural networks.
Lloyd *et al.* [14] proposed quantum PCA for exponential dimensionality reduction.
Schuld and Killoran [15] critically assessed the quantum advantage landscape,
cautioning against over-optimistic claims.

### 2.4.2 Variational Quantum Algorithms

Cerezo *et al.* [16] surveyed VQAs as the dominant NISQ-era paradigm.
Mitarai *et al.* [17] and Schuld *et al.* [18] introduced the parameter-shift
rule enabling analytic, hardware-compatible gradient computation. PennyLane [19]
provides the software stack for automatic differentiation of hybrid circuits.

### 2.4.3 Quantum Classification

Havlíček *et al.* [20] demonstrated quantum kernel methods outperforming
classical SVMs on synthetic datasets. Farhi and Neven [21] proposed Quantum
Neural Networks (QNNs) for near-term classification. McClean *et al.* [22]
identified the barren-plateau phenomenon — exponentially vanishing gradients in
deep random quantum circuits — motivating our shallow, structured PQC design.

## 2.5 Explainable AI in Security

Lundberg and Lee [23] proposed SHAP (SHapley Additive exPlanations) as a
unified framework for model-agnostic feature attribution. Ribeiro *et al.* [24]
introduced LIME for local surrogate explanations. Both are integrated into
Aegis Quantum AI for per-decision transparency.

## 2.6 Summary and Research Gap

Existing work applies either classical deep learning **or** quantum circuits to
IDS — not both in a principled hybrid fusion. Furthermore, no prior work
provides an XAI-equipped quantum-classical hybrid IDS with statistical
significance validation across multiple benchmark datasets. Aegis Quantum AI
addresses this gap.

## 2.7 References

[1] A. Khraisat *et al.*, *Cybersecurity*, 2019.
[2] O. Faker and E. Dogdu, ACM SE Conference, 2019.
[3] N.S. Thockchom *et al.*, *Neurocomputing*, 2023.
[4] I. Sharafaldin *et al.*, ICISSP 2018.
[5] N. Moustafa and J. Slay, MilCIS 2015.
[6] M. Tavallaee *et al.*, IEEE CISDA 2009.
[7] A. Alsaedi *et al.*, *IEEE Access*, 2020.
[8] Y. LeCun *et al.*, *Nature*, 2015.
[9] K. He *et al.*, CVPR 2016.
[10] A. Vaswani *et al.*, NeurIPS 2017.
[11] J. Devlin *et al.*, NAACL 2019.
[12] J. Ba *et al.*, arXiv:1607.06450, 2016.
[13] J. Biamonte *et al.*, *Nature*, 2017.
[14] S. Lloyd *et al.*, *Nature Physics*, 2014.
[15] M. Schuld and N. Killoran, *PRX Quantum*, 2022.
[16] M. Cerezo *et al.*, *Nature Reviews Physics*, 2021.
[17] K. Mitarai *et al.*, *Physical Review A*, 2018.
[18] M. Schuld *et al.*, *Physical Review A*, 2019.
[19] V. Bergholm *et al.*, arXiv:1811.04968, 2022.
[20] V. Havlíček *et al.*, *Nature*, 2019.
[21] E. Farhi and H. Neven, arXiv:1802.06002, 2018.
[22] J. McClean *et al.*, *Nature Communications*, 2018.
[23] S. Lundberg and S. Lee, NeurIPS 2017.
[24] M. Ribeiro *et al.*, KDD 2016.
