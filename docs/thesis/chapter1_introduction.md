# Chapter 1: Introduction

## 1.1 Background and Motivation

The rapid expansion of networked infrastructure — encompassing cloud computing,
edge deployments, and Internet-of-Things (IoT) ecosystems — has dramatically
enlarged the attack surface available to malicious actors. Traditional rule-based
and signature-driven Intrusion Detection Systems (IDS) fail to generalise to
novel, zero-day attack patterns, motivating data-driven approaches that can
learn discriminative threat representations directly from network traffic.

Deep learning has transformed the IDS landscape by enabling automatic feature
extraction from high-dimensional flow records. Concurrently, Quantum Machine
Learning (QML) — a nascent field at the intersection of quantum computing and
artificial intelligence — offers theoretical advantages in expressibility and
data encoding through quantum superposition and entanglement. However, near-term
quantum devices (NISQ era) are noise-limited and constrained to relatively few
qubits, necessitating *hybrid* quantum-classical architectures that leverage
both paradigms.

This project proposes **Aegis Quantum AI**, a hybrid quantum-classical IDS
framework integrating a Transformer encoder with an 8-qubit Parameterized
Quantum Circuit (PQC). The framework is validated across four independent public
benchmark datasets with full statistical rigour, and is supplemented by an
Explainable AI (XAI) suite for transparent threat attribution.

## 1.2 Problem Statement

Design and implement a real-time network intrusion detection system that:

1. Achieves state-of-the-art classification accuracy on standard IDS benchmarks.
2. Leverages quantum feature encoding to enhance representational capacity.
3. Provides interpretable, actionable explanations for every detection decision.
4. Maintains sub-10 ms inference latency suitable for operational deployment.

## 1.3 Objectives

1. Survey and critically evaluate existing IDS approaches and QML methods.
2. Design the Aegis Quantum AI hybrid architecture.
3. Implement and train the framework on CIC-IDS2017, UNSW-NB15, NSL-KDD, TON_IoT.
4. Evaluate against classical baselines with statistical significance tests.
5. Integrate SHAP and LIME explainability modules.
6. Produce publication-ready outputs: IEEE paper, thesis, and open-source codebase.

## 1.4 Scope and Limitations

The current implementation simulates the quantum circuit classically using
PennyLane's `default.qubit` backend. Real hardware execution is left as future
work. The framework targets supervised multi-class classification; anomaly
detection (unsupervised) is outside the current scope.

## 1.5 Thesis Organisation

| Chapter | Content |
|---------|---------|
| 2 | Literature Review |
| 3 | Methodology and System Design |
| 4 | Experimental Results and Analysis |
| 5 | Conclusion and Future Work |
| Appendix | Hyperparameters, Dataset Details, Quantum Circuit |

---
*Master of Engineering (M.E.) in Computer Science and Engineering*
*[Institution Name]*
