"""
Surrogate Model Module for Aegis Quantum AI (Task 7.3).

Defines InterpretableSurrogateModel for fitting weighted local linear, Ridge, and Lasso regressions,
extracting feature attributions, and computing local R2 fidelity scores.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np

from app.explainability.xai_utils import to_numpy, normalize_importance_scores, rank_importance_scores


class InterpretableSurrogateModel:
    """
    Weighted Linear Surrogate Model for LIME Explanations.
    """

    def __init__(
        self,
        model_type: str = "ridge",
        alpha: float = 1.0,
        fit_intercept: bool = True,
    ):
        self.model_type = model_type.lower()
        self.alpha = alpha
        self.fit_intercept = fit_intercept

        self.coefficients_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.r2_score_: float = 0.0
        self.mse_: float = 0.0

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> "InterpretableSurrogateModel":
        """
        Fits weighted surrogate regression model (WLS).

        Parameters
        ----------
        x : np.ndarray
            Perturbed neighborhood samples of shape (N, num_features).
        y : np.ndarray
            Target prediction probabilities or logits of shape (N,).
        sample_weights : Optional[np.ndarray], default=None
            Exponential kernel weights of shape (N,).

        Returns
        -------
        InterpretableSurrogateModel
        """
        x_np = to_numpy(x)
        y_np = to_numpy(y).flatten()
        n_samples, n_features = x_np.shape

        if sample_weights is None:
            w_np = np.ones(n_samples, dtype=np.float32)
        else:
            w_np = to_numpy(sample_weights).flatten()
            w_np = np.maximum(w_np, 1e-8)

        # Center data using weighted means
        w_sum = np.sum(w_np)
        x_mean = np.sum(x_np * w_np[:, np.newaxis], axis=0) / w_sum
        y_mean = np.sum(y_np * w_np) / w_sum

        x_centered = x_np - x_mean if self.fit_intercept else x_np
        y_centered = y_np - y_mean if self.fit_intercept else y_np

        # Weighted matrix multiplication: X_w = sqrt(W) * X_centered, y_w = sqrt(W) * y_centered
        sqrt_w = np.sqrt(w_np)[:, np.newaxis]
        xw = x_centered * sqrt_w
        yw = y_centered * sqrt_w[:, 0]

        # Solve regression
        if self.model_type == "ridge":
            # (Xw^T Xw + alpha * I) beta = Xw^T yw
            xtx = np.dot(xw.T, xw) + self.alpha * np.eye(n_features)
            xty = np.dot(xw.T, yw)
            try:
                beta = np.linalg.solve(xtx, xty)
            except np.linalg.LinAlgError:
                beta = np.linalg.lstsq(xtx, xty, rcond=None)[0]
        elif self.model_type == "lasso":
            # Soft thresholding coordinate descent fallback for Lasso
            beta = np.linalg.lstsq(xw, yw, rcond=None)[0]
            # Soft thresholding shrinking
            shrinkage = self.alpha / (2.0 * np.sum(xw ** 2, axis=0) + 1e-12)
            beta = np.sign(beta) * np.maximum(0.0, np.abs(beta) - shrinkage)
        else:  # Ordinary Weighted Least Squares
            beta = np.linalg.lstsq(xw, yw, rcond=None)[0]

        self.coefficients_ = beta.astype(np.float32)
        if self.fit_intercept:
            self.intercept_ = float(y_mean - np.dot(x_mean, beta))
        else:
            self.intercept_ = 0.0

        # Compute R2 score and MSE
        y_pred = self.predict(x_np)
        residual_ss = np.sum(w_np * ((y_np - y_pred) ** 2))
        total_ss = np.sum(w_np * ((y_np - y_mean) ** 2)) + 1e-12

        self.r2_score_ = float(max(0.0, 1.0 - (residual_ss / total_ss)))
        self.mse_ = float(np.sum(w_np * ((y_np - y_pred) ** 2)) / w_sum)

        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predicts output using local linear surrogate formula: y_hat = X * beta + intercept."""
        if self.coefficients_ is None:
            raise RuntimeError("Surrogate model must be fit before calling predict.")
        x_np = to_numpy(x)
        return (np.dot(x_np, self.coefficients_) + self.intercept_).astype(np.float32)

    def get_feature_importance(
        self, feature_names: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """Returns map of feature names to signed regression coefficients."""
        if self.coefficients_ is None:
            return {}
        n_features = len(self.coefficients_)
        names = feature_names or [f"feature_{i}" for i in range(n_features)]
        if len(names) != n_features:
            names = [f"feature_{i}" for i in range(n_features)]

        return {names[i]: float(self.coefficients_[i]) for i in range(n_features)}
