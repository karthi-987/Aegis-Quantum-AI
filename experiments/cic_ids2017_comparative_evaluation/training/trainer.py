"""
Training Engine for Aegis Quantum AI on CIC-IDS2017.
Saves checkpoints strictly under experiments/cic_ids2017_comparative_evaluation/checkpoints/.
Records complete training metadata, parameter count, quantum circuit hyperparameters, and hardware specs.
"""
import time
import json
import platform
import psutil
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from ..config.cic_config import CICExperimentConfig, ATTACK_CATEGORIES
from ..models.aegis_cic_model import AegisCICQuantumAI


class AegisCICTrainer:
    """Trainer for Aegis Quantum AI on CIC-IDS2017."""

    def __init__(self, config: Optional[CICExperimentConfig] = None):
        self.config = config or CICExperimentConfig()
        self.checkpoints_dir = Path(self.config.checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Executes end-to-end training of AegisCICQuantumAI on CIC-IDS2017.
        """
        num_epochs = epochs or self.config.epochs
        bs = batch_size or self.config.batch_size
        
        torch.manual_seed(self.config.random_seed)
        np.random.seed(self.config.random_seed)

        model = AegisCICQuantumAI(self.config).to(self.device)
        total_params = model.get_parameter_count()

        # Create DataLoaders
        # For efficient quantum circuit simulation, use a representative subset if train size > 2000
        n_train = len(X_train)
        if n_train > 2500:
            indices = np.random.RandomState(self.config.random_seed).choice(n_train, 2500, replace=False)
            X_tr_sub = X_train[indices]
            y_tr_sub = y_train[indices]
        else:
            X_tr_sub, y_tr_sub = X_train, y_train

        train_ds = TensorDataset(torch.from_numpy(X_tr_sub.astype(np.float32)), torch.from_numpy(y_tr_sub.astype(np.int64)))
        val_ds = TensorDataset(torch.from_numpy(X_val[:500].astype(np.float32)), torch.from_numpy(y_val[:500].astype(np.int64)))

        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        criterion = nn.CrossEntropyLoss()

        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        start_time = time.time()
        best_val_loss = float("inf")
        best_state = None

        print(f"[*] Starting Aegis-CIC Training ({num_epochs} epochs, {total_params:,} parameters)...")
        for epoch in range(1, num_epochs + 1):
            model.train()
            total_loss = 0.0
            n_batches = 0

            for bx, by in train_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            scheduler.step()
            avg_train_loss = total_loss / max(1, n_batches)

            # Validation
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(self.device), by.to(self.device)
                    logits = model(bx)
                    loss = criterion(logits, by)
                    val_loss += loss.item()
                    preds = torch.argmax(logits, dim=-1)
                    val_correct += (preds == by).sum().item()
                    val_total += len(by)

            avg_val_loss = val_loss / max(1, len(val_loader))
            val_acc = val_correct / max(1, val_total)

            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["val_acc"].append(val_acc)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            print(f"Epoch {epoch:02d}/{num_epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}")

        training_duration = time.time() - start_time

        # Load best state
        if best_state is not None:
            model.load_state_dict(best_state)

        # Save checkpoint
        checkpoint_path = self.checkpoints_dir / "aegis_cic_ids2017_base.pt"
        metadata = {
            "model_variant": "Aegis Quantum AI (CIC-IDS2017)",
            "architecture": "Unified 8-Stage Quantum-Classical Hybrid",
            "parameter_count": total_params,
            "qubit_count": self.config.num_qubits,
            "vqc_layers": self.config.quantum_layers,
            "optimizer": "AdamW",
            "learning_rate": self.config.learning_rate,
            "batch_size": bs,
            "epochs": num_epochs,
            "training_duration_seconds": round(training_duration, 2),
            "random_seed": self.config.random_seed,
            "device": str(self.device),
            "hardware": {
                "cpu": platform.processor(),
                "cores": psutil.cpu_count(logical=True),
                "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            },
            "checkpoint_path": str(checkpoint_path),
            "history": history,
            "classes": ATTACK_CATEGORIES,
        }

        model.save_checkpoint(checkpoint_path, metadata=metadata)
        
        # Save metadata JSON
        meta_json_path = self.checkpoints_dir / "aegis_cic_metadata.json"
        with open(meta_json_path, "w") as f:
            json.dump(metadata, f, indent=2)

        return {
            "model": model,
            "metadata": metadata,
            "history": history,
            "checkpoint_path": checkpoint_path
        }
