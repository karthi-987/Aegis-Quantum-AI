# Section II — Related Work

## A. Classical & Machine Learning Intrusion Detection
Intrusion detection research has evolved from rule-based signature matching to statistical learning models [CITATION_NEEDED_01]. Decision tree ensembles such as Random Forests [CITATION_NEEDED_02] and Gradient Boosted Trees [CITATION_NEEDED_03] have traditionally dominated tabular threat classification due to their innate handling of continuous traffic metrics (e.g., source bytes, error rates).

## B. Deep Learning & Attention-Based IDS Models
The application of deep learning architectures to network security was popularized by Autoencoders [CITATION_NEEDED_04] and Convolutional Neural Networks [CITATION_NEEDED_05]. Transformer architectures [CITATION_NEEDED_06] modified for tabular feature spaces have demonstrated state-of-the-art performance by modeling complex feature dependencies through multi-head self-attention.

## C. Quantum Machine Learning & Variational Circuits
Quantum feature spaces offer high-dimensional Hilbert projections using parameterised quantum circuits [CITATION_NEEDED_07]. Early applications of VQCs to classification tasks [CITATION_NEEDED_08] demonstrated that strongly entangling layers can map non-linearly separable data using relatively few trainable parameters ($	heta$).

## D. Hybrid Quantum-Classical Cybersecurity Frameworks
Recent hybrid approaches [CITATION_NEEDED_09], [CITATION_NEEDED_10] combine classical neural networks with variational quantum gates. However, existing studies often lack rigorous statistical controls, reporting high accuracy on small synthetic subsets without assessing whether performance stems from classical pre-processing or quantum entanglement.

## E. Summary of Unresolved Research Gaps
Unlike prior works that report isolated accuracy metrics, this study provides a fully audited baseline comparison across matching capacity baselines, explicit 95% confidence intervals, and a rigorous data leakage audit.