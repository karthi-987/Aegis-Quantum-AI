"""
XGBoost Baseline (with Scikit-learn HistGradientBoosting Fallback) for CIC-IDS2017.
"""
from typing import Dict, Any, Optional
import numpy as np

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    from sklearn.ensemble import HistGradientBoostingClassifier


class XGBoostBaseline:
    """
    XGBoost Classifier with explicit fallback documentation when library is uninstalled.
    """

    def __init__(self, random_seed: int = 42, max_depth: int = 6, learning_rate: float = 0.1):
        self.random_seed = random_seed
        self.is_native = HAS_XGBOOST
        if HAS_XGBOOST:
            self.model = xgb.XGBClassifier(
                max_depth=max_depth,
                learning_rate=learning_rate,
                n_estimators=100,
                random_state=random_seed,
                n_jobs=-1,
                eval_metric="mlogloss"
            )
            self.model_type = "Native XGBoost"
        else:
            self.model = HistGradientBoostingClassifier(
                max_depth=max_depth,
                learning_rate=learning_rate,
                max_iter=100,
                random_state=random_seed
            )
            self.model_type = "GradientBoosting (HistGradientBoosting sklearn fallback: xgboost not installed)"

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)
