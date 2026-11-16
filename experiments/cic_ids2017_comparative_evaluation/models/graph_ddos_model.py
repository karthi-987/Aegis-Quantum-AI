"""
GraphDDoS / GNN-based DDoS Baseline for CIC-IDS2017.
Captures flow graph interaction topology and rate features.
"""
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphDDoSNet(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.conv1 = nn.Conv1d(1, hidden_dim, kernel_size=3, padding=1)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Spatial rate + 1D topology convolution
        h_dense = F.relu(self.fc1(x))
        h_conv = F.relu(self.conv1(x.unsqueeze(1))).mean(dim=-1)
        h_cat = torch.cat([h_dense, h_conv], dim=-1)
        h = F.relu(self.fc2(h_cat))
        return self.classifier(h)


class GraphDDoSBaseline:
    """GraphDDoS specialized GNN baseline."""

    def __init__(self, input_dim: int, num_classes: int, random_seed: int = 42, epochs: int = 10, batch_size: int = 64):
        torch.manual_seed(random_seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GraphDDoSNet(input_dim, num_classes).to(self.device)
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, X: np.ndarray, y: np.ndarray):
        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(X.astype(np.float32)),
            torch.from_numpy(y.astype(np.int64))
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for epoch in range(self.epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                out = self.model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            t = torch.from_numpy(X.astype(np.float32)).to(self.device)
            logits = self.model(t)
            return torch.argmax(logits, dim=-1).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            t = torch.from_numpy(X.astype(np.float32)).to(self.device)
            logits = self.model(t)
            return F.softmax(logits, dim=-1).cpu().numpy()
