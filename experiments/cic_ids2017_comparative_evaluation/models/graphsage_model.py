"""
GraphSAGE / E-GraphSAGE Flow-Level Graph Neural Network Baseline for CIC-IDS2017.
Constructs flow-interaction affinity graphs and performs mean-neighborhood aggregation.
"""
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphSAGELayer(nn.Module):
    """Mean-aggregator GraphSAGE layer."""
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1):
        super().__init__()
        self.linear_self = nn.Linear(in_features, out_features, bias=False)
        self.linear_neigh = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (N, in_features), adj: (N, N) row-normalized adjacency
        h_self = self.linear_self(x)
        h_neigh = self.linear_neigh(torch.matmul(adj, x))
        out = F.relu(h_self + h_neigh + self.bias)
        return self.dropout(out)


class GraphSAGEClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64):
        super().__init__()
        self.sage1 = GraphSAGELayer(input_dim, hidden_dim)
        self.sage2 = GraphSAGELayer(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h1 = self.sage1(x, adj)
        h2 = self.sage2(h1, adj)
        return self.classifier(h2)


class GraphSAGEBaseline:
    """GraphSAGE flow-to-flow GNN baseline."""

    def __init__(self, input_dim: int, num_classes: int, random_seed: int = 42, k_neighbors: int = 5):
        torch.manual_seed(random_seed)
        self.k_neighbors = k_neighbors
        self.model = GraphSAGEClassifier(input_dim, num_classes)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def _build_adjacency(self, X: np.ndarray) -> torch.Tensor:
        """Constructs k-NN flow similarity adjacency matrix."""
        n = min(len(X), 1000)  # sub-graph block to avoid O(N^2) memory
        X_sub = X[:n]
        # Pairwise distance
        diff = X_sub[:, np.newaxis, :] - X_sub[np.newaxis, :, :]
        dist = np.sum(diff ** 2, axis=-1)
        # Select top k
        adj = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            top_k = np.argsort(dist[i])[1:self.k_neighbors + 1]
            adj[i, top_k] = 1.0
            adj[i, i] = 1.0  # self loop
        # Row normalize
        deg = np.sum(adj, axis=-1, keepdims=True)
        adj = adj / np.maximum(deg, 1.0)
        return torch.from_numpy(adj).to(self.device)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 15):
        n = min(len(X), 1000)
        adj = self._build_adjacency(X)
        x_t = torch.from_numpy(X[:n].astype(np.float32)).to(self.device)
        y_t = torch.from_numpy(y[:n].astype(np.int64)).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            out = self.model(x_t, adj)
            loss = criterion(out, y_t)
            loss.backward()
            optimizer.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            n = len(X)
            # Identity self-loops for inductive test prediction
            adj = torch.eye(n).to(self.device)
            x_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
            out = self.model(x_t, adj)
            return torch.argmax(out, dim=-1).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            n = len(X)
            adj = torch.eye(n).to(self.device)
            x_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
            out = self.model(x_t, adj)
            return F.softmax(out, dim=-1).cpu().numpy()
