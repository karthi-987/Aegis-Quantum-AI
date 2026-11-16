"""
Baseline Model Runner for Aegis Quantum AI (Task 8.1).

RESEARCH MOTIVATION & DOCUMENTATION:
--------------------------------------
Evaluates 7 classical machine learning baselines on each dataset to establish
comparative performance bounds for the Aegis hybrid quantum-classical model.
All baselines use scikit-learn implementations with default or publication-tuned
hyperparameters.

Baselines included:
  1. Random Forest (RF-100)         — ensemble, 100 trees
  2. Gradient Boosting (GBT)        — sklearn GradientBoostingClassifier
  3. Linear SVM (LinSVC)            — fast large-scale linear SVM
  4. MLP Classifier (MLP-3L)        — 3-layer neural network, sklearn
  5. K-Nearest Neighbours (KNN-5)   — 5 neighbours, euclidean
  6. Decision Tree (DT)             — CART with max_depth=15
  7. Logistic Regression (LR)       — L2-regularised, multi-class

Reference baselines follow: Khraisat et al. (2019) "Survey of intrusion detection
systems: techniques, datasets and challenges." Cybersecurity 2(1):20.
"""

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from app.evaluation.metrics import MetricsCalculator
from app.core.logging import logger


# ---------------------------------------------------------------------------
# Baseline registry
# ---------------------------------------------------------------------------

def _get_baselines(random_state: int = 42) -> Dict[str, Any]:
    """Returns an ordered dict of baseline name → sklearn estimator."""
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import LinearSVC
    from sklearn.neural_network import MLPClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.calibration import CalibratedClassifierCV

    return {
        "RF-100": RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_split=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "GBT": GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state,
        ),
        "LinSVC": CalibratedClassifierCV(
            LinearSVC(
                max_iter=2000,
                random_state=random_state,
                C=1.0,
            )
        ),
        "MLP-3L": MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            max_iter=200,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.1,
        ),
        "KNN-5": KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean",
            n_jobs=-1,
        ),
        "DT": DecisionTreeClassifier(
            max_depth=15,
            min_samples_split=2,
            random_state=random_state,
        ),
        "LR": LogisticRegression(
            max_iter=500,
            C=1.0,
            solver="lbfgs",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


BASELINE_DESCRIPTIONS = {
    "RF-100":  "Random Forest (100 trees, sklearn)",
    "GBT":     "Gradient Boosting (100 estimators, depth=5)",
    "LinSVC":  "Linear SVM (calibrated, C=1.0)",
    "MLP-3L":  "MLP (256-128-64, early stopping)",
    "KNN-5":   "K-Nearest Neighbours (k=5, Euclidean)",
    "DT":      "Decision Tree (CART, max_depth=15)",
    "LR":      "Logistic Regression (L2, lbfgs)",
}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class BaselineResult:
    """Result for one baseline model on one dataset."""

    baseline_name: str = ""
    description: str = ""
    dataset_name: str = ""
    seed: int = 42
    metrics: Dict[str, float] = field(default_factory=dict)
    training_time_sec: float = 0.0
    inference_time_ms: float = 0.0
    throughput_samples_per_sec: float = 0.0
    success: bool = True
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline_name": self.baseline_name,
            "description": self.description,
            "dataset_name": self.dataset_name,
            "seed": self.seed,
            "metrics": self.metrics,
            "training_time_sec": round(self.training_time_sec, 3),
            "inference_time_ms": round(self.inference_time_ms, 4),
            "throughput_samples_per_sec": round(self.throughput_samples_per_sec, 1),
            "success": self.success,
            "error_message": self.error_message,
        }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class BaselineModelRunner:
    """
    Evaluates all 7 sklearn baseline models on a dataset split.

    Parameters
    ----------
    random_state : int
        Seed for baseline estimators.
    baselines : Optional[List[str]]
        Subset of baseline names to run; defaults to all 7.
    """

    def __init__(
        self,
        random_state: int = 42,
        baselines: Optional[List[str]] = None,
    ) -> None:
        self.random_state = random_state
        self.requested_baselines = baselines

    def run_all(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        dataset_name: str,
        num_classes: int = 5,
    ) -> List[BaselineResult]:
        """
        Fits and evaluates all baselines on the provided data split.

        Parameters
        ----------
        X_train, y_train : np.ndarray
            Training data.
        X_test, y_test : np.ndarray
            Evaluation data.
        dataset_name : str
            Dataset identifier for logging.
        num_classes : int
            Number of target classes.

        Returns
        -------
        List[BaselineResult]
            One result per baseline.
        """
        all_baselines = _get_baselines(self.random_state)
        if self.requested_baselines:
            all_baselines = {
                k: v for k, v in all_baselines.items()
                if k in self.requested_baselines
            }

        results = []
        for name, estimator in all_baselines.items():
            logger.info(f"[Baseline] Running {name} on {dataset_name}...")
            result = self._run_single(
                name=name,
                estimator=estimator,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                dataset_name=dataset_name,
                num_classes=num_classes,
            )
            results.append(result)
            status = "[OK]" if result.success else "[FAIL]"
            logger.info(
                f"[Baseline] {status} {name}: "
                f"acc={result.metrics.get('accuracy', 0):.4f} "
                f"f1={result.metrics.get('f1_macro', 0):.4f} "
                f"train={result.training_time_sec:.2f}s"
            )

        return results

    def _run_single(
        self,
        name: str,
        estimator: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        dataset_name: str,
        num_classes: int,
    ) -> BaselineResult:
        """Fits one estimator and computes all metrics."""
        result = BaselineResult(
            baseline_name=name,
            description=BASELINE_DESCRIPTIONS.get(name, name),
            dataset_name=dataset_name,
            seed=self.random_state,
        )

        try:
            # Training
            t_train = time.time()
            estimator.fit(X_train.astype(np.float64), y_train)
            result.training_time_sec = time.time() - t_train

            # Inference
            t_infer = time.time()
            if hasattr(estimator, "predict_proba"):
                probs = estimator.predict_proba(X_test.astype(np.float64))
            else:
                # Fallback: one-hot from predictions
                preds_raw = estimator.predict(X_test.astype(np.float64))
                probs = np.eye(num_classes)[preds_raw.astype(int)]

            infer_time = time.time() - t_infer
            preds = np.argmax(probs, axis=1)

            result.inference_time_ms = (infer_time / max(len(X_test), 1)) * 1000
            result.throughput_samples_per_sec = len(X_test) / max(infer_time, 1e-9)

            # Metrics
            result.metrics = MetricsCalculator.compute_all_metrics(
                y_test, preds, probs, num_classes=num_classes
            )
            result.success = True

        except Exception as exc:
            result.success = False
            result.error_message = str(exc)
            logger.error(f"[Baseline] {name} failed: {exc}")
            logger.debug(traceback.format_exc())

        return result
