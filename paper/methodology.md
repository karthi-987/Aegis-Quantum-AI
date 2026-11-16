# Section III — Methodology & Mathematical Formulation

## A. Overall Architectural Pipeline
The AEGIS Quantum AI architecture processes raw network traffic vectors $x \in \mathbb{R}^{41}$ through seven sequential transformation stages:

$$\text{Input } x \longrightarrow \text{Embedding} \longrightarrow \text{Compression} \longrightarrow \text{Threat Attention} \longrightarrow \text{Transformer} \longrightarrow \text{VQC} \longrightarrow \text{Hybrid Fusion} \longrightarrow \text{Intelligent Classifier} \longrightarrow \hat{y}$$

## B. Preprocessing & Feature Embedding
Raw tabular inputs undergo categorical ordinal encoding for `protocol_type`, `service`, and `flag`, followed by feature-wise standardization using `StandardScaler` fitted strictly on training data:
$$\bar{x} = \text{StandardScaler}(x_{train})$$

Normalized continuous and discrete features are mapped to a high-dimensional latent space $H_0 \in \mathbb{R}^{d_{model}}$ via PyTorch BatchNorm1d and linear projection.

## C. Adaptive Feature Compression & Spatial Threat Attention
To map high-dimensional latent features into the 4-qubit quantum state space, features pass through an adaptive linear compression layer:
$$z = \mathbf{W}_c H_0 + b_c, \quad z \in \mathbb{R}^{4}$$

The spatial threat attention module calculates feature refinement weights using spatial pooling and non-linear gating:
$$\mathbf{A}_s = \sigma(\text{Conv1d}(\text{MaxPool1d}(z) \parallel \text{AvgPool1d}(z)))$$
$$z_{attn} = z \odot \mathbf{A}_s$$

## D. Transformer Encoder Representation
In parallel, the classical representation path processes features through PyTorch `TransformerEncoderLayer` modules featuring multi-head self-attention:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
$$H_{trans} = \text{LayerNorm}(H_0 + \text{MultiHeadAttention}(H_0))$$

## E. Variational Quantum Circuit (VQC) Branch
The compressed vector $z_{attn} \in \mathbb{R}^4$ is encoded into a 4-qubit quantum state $|\psi_0\rangle = |0000\rangle$ via angle embedding:
$$|\psi(z)\rangle = \bigotimes_{i=1}^{4} R_y(z_i) |0\rangle$$

The parameterized quantum operation $U(\theta)$ consists of 2 layers of `StronglyEntanglingLayers` parameterized by 24 trainable rotation angles $\theta \in \mathbb{R}^{2 \times 4 \times 3}$:
$$|\psi(\theta, z)\rangle = U(\theta) |\psi(z)\rangle$$

Quantum expectation values are measured along the Pauli-Z basis for each qubit:
$$\langle Z_i \rangle = \langle \psi(\theta, z) | Z_i | \psi(\theta, z) \rangle, \quad i \in \{1, 2, 3, 4\}$$
Outputting quantum vector $q_{out} \in \mathbb{R}^4$.

## F. Residual Hybrid Fusion & Intelligent Classifier
Classical transformer representations $H_{trans}$ and quantum expectation vectors $q_{out}$ are merged via gated residual hybrid fusion:
$$g = \sigma(\mathbf{W}_g [H_{trans} \parallel q_{out}] + b_g)$$
$$H_{fused} = g \odot \mathbf{W}_h H_{trans} + (1 - g) \odot \mathbf{W}_q q_{out}$$

The fused representation feeds into the `IntelligentClassifier` head to produce 5-class threat probabilities:
$$\hat{y} = \text{softmax}(\mathbf{W}_{cls} H_{fused} + b_{cls})$$

## G. Loss Function Formulation
To counter extreme class imbalance, training utilizes cost-sensitive Focal Loss:
$$\mathcal{L}_{focal} = -\sum_{c=1}^{5} \alpha_c (1 - p_c)^\gamma \log(p_c)$$
where $\gamma = 2.0$ and $\alpha_c$ represents inverse class frequency weights.