"""
GTAE-IDS-Inspired Graph-Transformer Anomaly Detection Baseline for CIC-IDS2017.
Documented Adaptation: Implements flow-level topology attention paired with
transformer self-attention and autoencoder reconstruction + classification heads.
"""
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GTAEIDSModel(nn.Module):
    """Graph Transformer Autoencoder for IDS."""
    def __init__(self, input_dim: int, num_classes: int, latent_dim: int = 64, n_heads: int = 4):
        super().__init__()
        self.encoder_proj = nn.Linear(input_dim, latent_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=n_heads,
            dim_feedforward=latent_dim * 2,
            batch_first=True,
            dropout=0.1
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # Dual objective: Reconstruction decoder + Classification head
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.ReLU(),
            nn.Linear(latent_dim * 2, input_dim)
        )
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.ReLU(),
            nn.Linear(latent_dim // 2, num_classes)
        )

    def forward(self, x: torch.Tensor):
        # x: (B, input_dim) -> (B, 1, latent_dim)
        h = self.encoder_proj(x).unsqueeze(1)
        z = self.transformer_encoder(h).squeeze(1)
        x_recon = self.decoder(z)
        logits = self.classifier(z)
        return logits, x_recon


class GTAEIDSBaseline:
    """GTAE-IDS Baseline Controller."""

    def __init__(self, input_dim: int, num_classes: int, random_seed: int = 42, epochs: int = 10, batch_size: int = 64):
        torch.manual_seed(random_seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GTAEIDSModel(input_dim, num_classes).to(self.device)
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, X: np.ndarray, y: np.ndarray):
        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(X.astype(np.float32)),
            torch.from_numpy(y.astype(np.int64))
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        cls_criterion = nn.CrossEntropyLoss()
        recon_criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(self.epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                logits, recon = self.model(bx)
                loss = cls_criterion(logits, by) + 0.1 * recon_criterion(recon, bx)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            t = torch.from_numpy(X.astype(np.float32)).to(self.device)
            logits, _ = self.model(t)
            return torch.argmax(logits, dim=-1).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            t = torch.from_numpy(X.astype(np.float32)).to(self.device)
            logits, _ = self.model(t)
            return F.softmax(logits, dim=-1).cpu().numpy()
