"""
Random Forest Baseline for CIC-IDS2017 Comparative Evaluation.
"""
from typing import Dict, Any, Optional
import numpy as np
from sklearn.ensemble import RandomForestClassifier


class RandomForestBaseline:
    """Random Forest Classifier (100 trees, balanced class weights)."""

    def __init__(self, random_seed: int = 42, n_estimators: int = 100):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced",
            random_state=random_seed,
            n_jobs=-1
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)
