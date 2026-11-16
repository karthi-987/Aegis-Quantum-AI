"""
Cybersecurity Dataset Loader for Aegis Quantum AI (Task 8.1).

RESEARCH MOTIVATION & DOCUMENTATION:
--------------------------------------
Smart dataset loading with a three-level fallback chain:

  1. Real data in ``datasets/raw/<name>/``   → preferred (place CSVs here)
  2. Cached synthetic NPZ                   → fast repeated access
  3. Fresh synthetic generation             → automatic on first run

All datasets are normalised (StandardScaler), split into stratified train/test
partitions, and returned as NumPy float32 arrays compatible with PyTorch DataLoader.
"""

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from app.experiments.dataset_generator import CybersecurityDatasetGenerator


class CybersecurityDatasetLoader:
    """
    Smart Cybersecurity Dataset Loader.

    Supports five benchmark IDS datasets with automatic fallback from real
    to synthetic data. Returns preprocessed (X_train, X_test, y_train, y_test)
    arrays ready for model training and evaluation.

    Parameters
    ----------
    raw_data_dir : str
        Root directory to scan for real datasets (``raw/<name>/``).
    cache_dir : str
        Directory for synthetic dataset NPZ cache.
    test_size : float
        Fraction of data held out as test set.
    random_state : int
        Seed for stratified split reproducibility.
    """

    def __init__(
        self,
        raw_data_dir: str = "datasets/raw",
        cache_dir: str = "datasets/processed",
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> None:
        self.raw_data_dir = raw_data_dir
        self.cache_dir = cache_dir
        self.test_size = test_size
        self.random_state = random_state
        self._generator = CybersecurityDatasetGenerator(cache_dir=cache_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(
        self,
        dataset_name: str,
        n_samples: Optional[int] = None,
        random_state: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Loads dataset with automatic fallback chain.

        Parameters
        ----------
        dataset_name : str
            Benchmark dataset name (e.g., 'NSL-KDD', 'CICIDS2017').
        n_samples : Optional[int]
            Cap on total samples (fast-mode support).
        random_state : Optional[int]
            Override seed for this load call.

        Returns
        -------
        Dict containing:
            ``X_train``, ``X_test``, ``y_train``, ``y_test`` : np.ndarray
            ``dataset_name`` : str
            ``n_classes`` : int
            ``class_names`` : list
            ``n_train``, ``n_test`` : int
            ``source`` : str  ('real' or 'synthetic')
            ``feature_dim`` : int
        """
        seed = random_state if random_state is not None else self.random_state
        X, y, source = self._load_raw_or_synthetic(dataset_name, seed, n_samples)

        # Preprocess
        X_scaled = self._scale(X, seed)
        y_encoded = self._encode_labels(y)

        # Stratified split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled,
            y_encoded,
            test_size=self.test_size,
            random_state=seed,
            stratify=y_encoded,
        )

        spec = CybersecurityDatasetGenerator.spec(dataset_name)
        n_classes = len(np.unique(y_encoded))

        return {
            "X_train": X_train.astype(np.float32),
            "X_test": X_test.astype(np.float32),
            "y_train": y_train.astype(np.int64),
            "y_test": y_test.astype(np.int64),
            "dataset_name": dataset_name,
            "n_classes": n_classes,
            "class_names": spec.get("class_names", [str(i) for i in range(n_classes)]),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "source": source,
            "feature_dim": X_train.shape[1],
        }

    def load_fold(
        self,
        dataset_name: str,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        X_full: np.ndarray,
        y_full: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns a single fold's (X_train, X_val, y_train, y_val) with fresh scaling.

        Scaling is fit on train fold only to avoid data leakage.

        Parameters
        ----------
        dataset_name : str
            Dataset identifier (unused here but kept for API consistency).
        train_idx, val_idx : np.ndarray
            Fold indices from StratifiedKFold.
        X_full, y_full : np.ndarray
            Full pre-split arrays (before scaling).
        """
        X_tr_raw, X_val_raw = X_full[train_idx], X_full[val_idx]
        y_tr, y_val = y_full[train_idx], y_full[val_idx]

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr_raw).astype(np.float32)
        X_val = scaler.transform(X_val_raw).astype(np.float32)

        return X_tr, X_val, y_tr.astype(np.int64), y_val.astype(np.int64)

    def load_unscaled(
        self,
        dataset_name: str,
        n_samples: Optional[int] = None,
        random_state: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Returns raw (unscaled) X and y arrays before train/test split.

        Used by cross_validation_runner to perform per-fold scaling.
        """
        seed = random_state if random_state is not None else self.random_state
        return self._load_raw_or_synthetic(dataset_name, seed, n_samples)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_raw_or_synthetic(
        self,
        dataset_name: str,
        seed: int,
        n_samples: Optional[int],
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """Three-level fallback: real → cached synthetic → fresh synthetic."""

        # Level 1: real data
        real_X, real_y = self._try_load_real(dataset_name, n_samples)
        if real_X is not None:
            return real_X, real_y, "real"

        # Level 2: cached synthetic
        if self._generator.is_cached(dataset_name) and n_samples is None:
            X, y = self._generator.load_cached(dataset_name)
            return X, y, "synthetic_cached"

        # Level 3: generate fresh
        X, y = self._generator.generate(
            dataset_name, random_state=seed, n_samples=n_samples
        )
        if n_samples is None:
            self._generator.generate_and_cache(dataset_name, random_state=seed)
        return X, y, "synthetic_generated"

    def _try_load_real(
        self,
        dataset_name: str,
        n_samples: Optional[int],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Attempts to load real CSV data from ``datasets/raw/<dataset>/``.

        Expects files named ``X.npy``/``y.npy`` or ``data.npz``.
        Returns (None, None) if real data is unavailable.
        """
        dataset_dir = os.path.join(self.raw_data_dir, dataset_name)

        # Check for pre-processed NumPy files
        x_path = os.path.join(dataset_dir, "X.npy")
        y_path = os.path.join(dataset_dir, "y.npy")
        npz_path = os.path.join(dataset_dir, "data.npz")

        if os.path.exists(x_path) and os.path.exists(y_path):
            X = np.load(x_path, allow_pickle=False).astype(np.float32)
            y = np.load(y_path, allow_pickle=False).astype(np.int64)
            if n_samples is not None and len(X) > n_samples:
                idx = np.random.RandomState(42).choice(len(X), n_samples, replace=False)
                X, y = X[idx], y[idx]
            return X, y

        if os.path.exists(npz_path):
            data = np.load(npz_path, allow_pickle=False)
            X = data["X"].astype(np.float32)
            y = data["y"].astype(np.int64)
            if n_samples is not None and len(X) > n_samples:
                idx = np.random.RandomState(42).choice(len(X), n_samples, replace=False)
                X, y = X[idx], y[idx]
            return X, y

        # CSV files (requires pandas)
        csv_files = []
        if os.path.exists(dataset_dir):
            csv_files = [f for f in os.listdir(dataset_dir) if f.endswith(".csv")]

        if csv_files:
            try:
                import pandas as pd
                frames = [
                    pd.read_csv(os.path.join(dataset_dir, f), low_memory=False)
                    for f in csv_files
                ]
                df = pd.concat(frames, ignore_index=True)
                from app.inference.nsl_kdd_preprocessor import preprocess_nsl_kdd_for_inference
                X_proc, extracted_y, _ = preprocess_nsl_kdd_for_inference(df, is_already_scaled=True)
                if extracted_y is not None:
                    le = LabelEncoder()
                    y_enc = le.fit_transform(extracted_y.values).astype(np.int64)
                else:
                    y_raw = df.iloc[:, -1].values
                    le = LabelEncoder()
                    y_enc = le.fit_transform(y_raw).astype(np.int64)

                if n_samples is not None and len(X_proc) > n_samples:
                    idx = np.random.RandomState(42).choice(len(X_proc), n_samples, replace=False)
                    X_proc, y_enc = X_proc[idx], y_enc[idx]

                return X_proc.astype(np.float32), y_enc
            except Exception:
                pass

        return None, None

    @staticmethod
    def _scale(X: np.ndarray, seed: int) -> np.ndarray:
        """Applies StandardScaler to the full dataset."""
        scaler = StandardScaler()
        return scaler.fit_transform(X)

    @staticmethod
    def _encode_labels(y: np.ndarray) -> np.ndarray:
        """Ensures labels are contiguous integers starting from 0."""
        le = LabelEncoder()
        return le.fit_transform(y).astype(np.int64)

    @staticmethod
    def _normalise_features(X: np.ndarray, target_dim: int = 40) -> np.ndarray:
        """Pads with zeros or truncates to target_dim features."""
        n, d = X.shape
        if d == target_dim:
            return X
        if d > target_dim:
            return X[:, :target_dim]
        # Pad with zeros
        pad = np.zeros((n, target_dim - d), dtype=X.dtype)
        return np.hstack([X, pad])
