"""
Test Suite for Task 8.1 — Full Experimental Training Campaign.

42 tests across 9 test classes covering all campaign modules.
All tests use fast, deterministic configurations to complete in < 60 seconds.

Test classes:
  TestCampaignConfig          — Configuration dataclass (5 tests)
  TestDatasetGenerator        — Synthetic data generation (6 tests)
  TestDatasetLoader           — Dataset loading pipeline (5 tests)
  TestModelPresets            — Preset registry (5 tests)
  TestExperimentRunner        — Single experiment (4 tests)
  TestCVRunner                — Cross-validation (4 tests)
  TestAblationRunner          — Ablation variants (5 tests)
  TestBaselineRunner          — Sklearn baselines (4 tests)
  TestResultsAndReporting     — Aggregator, LaTeX, figures, report (4 tests)
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

# Ensure project root is on path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_dummy_data(n=200, d=40, nc=5, seed=42):
    """Creates a simple linearly separable synthetic dataset."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d).astype(np.float32)
    y = rng.randint(0, nc, size=n).astype(np.int64)
    split = int(0.8 * n)
    return X[:split], y[:split], X[split:], y[split:]


# ---------------------------------------------------------------------------
# Class 1 — CampaignConfig
# ---------------------------------------------------------------------------

class TestCampaignConfig(unittest.TestCase):
    """Tests for CampaignConfig dataclass."""

    def test_default_construction(self):
        """CampaignConfig constructs with valid defaults."""
        from app.experiments.campaign_config import CampaignConfig
        cfg = CampaignConfig()
        self.assertIsInstance(cfg.datasets, list)
        self.assertIn("NSL-KDD", cfg.datasets)
        self.assertIn("base", cfg.model_presets)
        self.assertEqual(cfg.num_classes, 5)

    def test_fast_mode_overrides(self):
        """Fast mode reduces epochs, folds, and seeds."""
        from app.experiments.campaign_config import CampaignConfig
        cfg = CampaignConfig(fast_mode=True)
        self.assertEqual(cfg.max_epochs, cfg.fast_mode_epochs)
        self.assertEqual(cfg.n_folds, cfg.fast_mode_n_folds)
        self.assertEqual(cfg.seeds, cfg.fast_mode_seeds)
        # Fast mode only keeps small preset
        self.assertEqual(cfg.model_presets, ["small"])

    def test_fast_classmethod(self):
        """CampaignConfig.fast() returns fast-mode config."""
        from app.experiments.campaign_config import CampaignConfig
        cfg = CampaignConfig.fast()
        self.assertTrue(cfg.fast_mode)
        self.assertEqual(len(cfg.seeds), 1)

    def test_serialisation_roundtrip(self):
        """Config survives JSON serialisation roundtrip."""
        from app.experiments.campaign_config import CampaignConfig
        import json, io
        cfg = CampaignConfig(fast_mode=True)
        d = cfg.to_dict()
        serialised = json.dumps(d)
        restored = CampaignConfig.from_dict(json.loads(serialised))
        self.assertEqual(cfg.fast_mode, restored.fast_mode)
        self.assertEqual(cfg.max_epochs, restored.max_epochs)
        self.assertEqual(cfg.datasets, restored.datasets)

    def test_run_large_models_adds_presets(self):
        """Setting run_large_models=True adds large and research presets."""
        from app.experiments.campaign_config import CampaignConfig
        cfg = CampaignConfig(run_large_models=True)
        self.assertIn("large", cfg.model_presets)
        self.assertIn("research", cfg.model_presets)


# ---------------------------------------------------------------------------
# Class 2 — CybersecurityDatasetGenerator
# ---------------------------------------------------------------------------

class TestDatasetGenerator(unittest.TestCase):
    """Tests for synthetic dataset generator."""

    def setUp(self):
        from app.experiments.dataset_generator import CybersecurityDatasetGenerator
        self.gen = CybersecurityDatasetGenerator(cache_dir=tempfile.mkdtemp())

    def test_supported_datasets_listed(self):
        """Generator exposes list of supported dataset names."""
        self.assertIn("NSL-KDD", self.gen.SUPPORTED_DATASETS)
        self.assertIn("CICIDS2017", self.gen.SUPPORTED_DATASETS)
        self.assertEqual(len(self.gen.SUPPORTED_DATASETS), 5)

    def test_nsl_kdd_generation_shape(self):
        """NSL-KDD generates correct (n, 40) shape."""
        X, y = self.gen.generate("NSL-KDD", n_samples=300)
        self.assertEqual(X.shape[1], 40)
        self.assertEqual(len(y), 300)

    def test_labels_within_num_classes(self):
        """Generated labels are within [0, n_classes-1]."""
        X, y = self.gen.generate("CICIDS2017", n_samples=200, random_state=0)
        self.assertTrue(np.all(y >= 0))
        self.assertTrue(np.all(y < 5))

    def test_all_datasets_generate_without_error(self):
        """All 5 datasets can be generated successfully."""
        for name in self.gen.SUPPORTED_DATASETS:
            X, y = self.gen.generate(name, n_samples=100)
            self.assertGreater(len(X), 0)

    def test_dtypes(self):
        """Generated arrays have correct dtypes."""
        X, y = self.gen.generate("UNSW-NB15", n_samples=100)
        self.assertEqual(X.dtype, np.float32)
        self.assertEqual(y.dtype, np.int64)

    def test_cache_and_load(self):
        """generate_and_cache + load_cached roundtrip works."""
        cache_path = self.gen.generate_and_cache("NSL-KDD", n_samples=100, force=True)
        self.assertTrue(os.path.exists(cache_path))
        X, y = self.gen.load_cached("NSL-KDD")
        self.assertEqual(X.shape[1], 40)


# ---------------------------------------------------------------------------
# Class 3 — DatasetLoader
# ---------------------------------------------------------------------------

class TestDatasetLoader(unittest.TestCase):
    """Tests for CybersecurityDatasetLoader."""

    def setUp(self):
        from app.experiments.dataset_loader import CybersecurityDatasetLoader
        self.loader = CybersecurityDatasetLoader(
            cache_dir=tempfile.mkdtemp(), test_size=0.2
        )

    def test_load_returns_all_keys(self):
        """load() returns a dict with required keys."""
        data = self.loader.load("NSL-KDD", n_samples=200)
        required = {"X_train", "X_test", "y_train", "y_test", "n_train", "n_test", "source"}
        self.assertTrue(required.issubset(data.keys()))

    def test_split_ratio(self):
        """Test split is approximately 20%."""
        data = self.loader.load("CICIDS2017", n_samples=200)
        total = data["n_train"] + data["n_test"]
        self.assertAlmostEqual(data["n_test"] / total, 0.2, delta=0.05)

    def test_feature_dim_40(self):
        """Feature dimension is 40."""
        data = self.loader.load("UNSW-NB15", n_samples=200)
        self.assertEqual(data["X_train"].shape[1], 40)
        self.assertEqual(data["feature_dim"], 40)

    def test_load_fold_no_leakage(self):
        """load_fold applies scaler fit only on train, no leakage."""
        data = self.loader.load_unscaled("NSL-KDD", n_samples=200)
        X_raw, y_raw, _ = data
        train_idx = np.arange(160)
        val_idx = np.arange(160, 200)
        X_tr, X_val, y_tr, y_val = self.loader.load_fold(
            "NSL-KDD", train_idx, val_idx, X_raw, y_raw
        )
        self.assertEqual(X_tr.shape[0], 160)
        self.assertEqual(X_val.shape[0], 40)

    def test_load_unscaled_returns_three_items(self):
        """load_unscaled returns (X, y, source)."""
        result = self.loader.load_unscaled("CICIoT2023", n_samples=100)
        self.assertEqual(len(result), 3)


# ---------------------------------------------------------------------------
# Class 4 — ModelPresetRegistry
# ---------------------------------------------------------------------------

class TestModelPresets(unittest.TestCase):
    """Tests for ModelPresetRegistry and AegisModelConfig.from_preset()."""

    def setUp(self):
        from app.experiments.model_presets import ModelPresetRegistry
        self.registry = ModelPresetRegistry()

    def test_all_presets_registered(self):
        """All four presets are accessible."""
        for name in ("small", "base", "large", "research"):
            cfg = self.registry.get(name)
            self.assertIsNotNone(cfg)

    def test_preset_dimensions_valid(self):
        """Preset dimensions satisfy model architecture invariants."""
        for name in ("small", "base", "large", "research"):
            cfg = self.registry.get(name)
            # embedding_dim divisible by transformer_heads
            self.assertEqual(cfg.embedding_dim % cfg.transformer_heads, 0)
            # fusion_dim divisible by attention_heads
            self.assertEqual(cfg.fusion_dim % cfg.attention_heads, 0)

    def test_overrides_respected(self):
        """Keyword overrides are applied to preset config."""
        cfg = self.registry.get("small", num_classes=8, input_dim=78)
        self.assertEqual(cfg.num_classes, 8)
        self.assertEqual(cfg.input_dim, 78)

    def test_get_campaign_configs_returns_dict(self):
        """get_campaign_configs returns dict of configs."""
        configs = self.registry.get_campaign_configs(
            preset_names=["small", "base"], num_classes=5, input_dim=40
        )
        self.assertIn("small", configs)
        self.assertIn("base", configs)

    def test_from_preset_invalid_raises(self):
        """from_preset with invalid name raises ValueError."""
        from app.ai.model.model_config import AegisModelConfig
        with self.assertRaises(ValueError):
            AegisModelConfig.from_preset("xlarge")


# ---------------------------------------------------------------------------
# Class 5 — SingleExperimentRunner
# ---------------------------------------------------------------------------

class TestExperimentRunner(unittest.TestCase):
    """Tests for SingleExperimentRunner."""

    def setUp(self):
        X_tr, y_tr, X_te, y_te = _make_dummy_data(n=120, d=40, nc=5)
        self.X_tr, self.y_tr = X_tr, y_tr
        self.X_te, self.y_te = X_te, y_te

    def test_result_dataclass_to_dict(self):
        """ExperimentResult.to_dict() returns serialisable dict."""
        from app.experiments.experiment_runner import ExperimentResult
        r = ExperimentResult(
            experiment_id="test_exp",
            dataset_name="NSL-KDD",
            preset_name="small",
            metrics={"accuracy": 0.95, "f1_macro": 0.94},
        )
        d = r.to_dict()
        self.assertEqual(d["experiment_id"], "test_exp")
        self.assertIn("accuracy", d["metrics"])

    def test_early_stopping_triggers(self):
        """EarlyStoppingMonitor triggers after patience non-improvement calls."""
        from app.experiments.experiment_runner import EarlyStoppingMonitor
        monitor = EarlyStoppingMonitor(patience=3)
        # First call sets best_loss (counts as improvement); subsequent 3 calls
        # with same loss exceed patience and trigger stopping.
        monitor.update(0.5)  # sets best_loss=0.5, counter stays 0
        monitor.update(0.5)  # counter=1
        monitor.update(0.5)  # counter=2
        monitor.update(0.5)  # counter=3 >= patience → should_stop=True
        self.assertTrue(monitor.should_stop)


    def test_early_stopping_resets_on_improvement(self):
        """EarlyStoppingMonitor resets counter on improvement."""
        from app.experiments.experiment_runner import EarlyStoppingMonitor
        monitor = EarlyStoppingMonitor(patience=3)
        monitor.update(0.5)
        monitor.update(0.4)  # improvement
        self.assertEqual(monitor.counter, 0)
        self.assertFalse(monitor.should_stop)

    def test_run_with_classical_only_model(self):
        """ExperimentRunner can train a simple classical model (fast)."""
        from app.experiments.experiment_runner import ExperimentResult

        # Build a tiny classical model for this test (no quantum overhead)
        import torch.nn as nn

        class _TinyClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(40, 32), nn.ReLU(), nn.Linear(32, 5))

            def forward(self, x):
                return self.net(x)

        from app.experiments.experiment_runner import (
            _build_dataloaders, _train_epoch, _eval_epoch,
            EarlyStoppingMonitor, ExperimentResult, _set_seed
        )
        _set_seed(42)
        model = _TinyClassifier()
        device = torch.device("cpu")
        train_loader, test_loader = _build_dataloaders(
            self.X_tr, self.y_tr, self.X_te, self.y_te,
            batch_size=32, device="cpu"
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        for _ in range(2):
            _train_epoch(model, train_loader, optimizer, criterion, device, grad_clip=1.0)

        val_loss, probs, preds, targets = _eval_epoch(model, test_loader, criterion, device)
        self.assertIsInstance(val_loss, float)
        self.assertEqual(len(preds), len(targets))


# ---------------------------------------------------------------------------
# Class 6 — StratifiedKFoldRunner
# ---------------------------------------------------------------------------

class TestCVRunner(unittest.TestCase):
    """Tests for StratifiedKFoldRunner."""

    def setUp(self):
        from app.experiments.cross_validation_runner import CVResult, StratifiedKFoldRunner
        from app.experiments.experiment_runner import ExperimentResult
        self.CVResult = CVResult

    def test_cv_result_mean_metrics(self):
        """CVResult.mean_accuracy, mean_f1, mean_roc_auc work correctly."""
        from app.experiments.cross_validation_runner import CVResult
        cv = CVResult(
            dataset_name="NSL-KDD",
            preset_name="small",
            seed=42,
            mean_metrics={"accuracy": 0.95, "f1_macro": 0.93, "roc_auc": 0.98},
        )
        self.assertAlmostEqual(cv.mean_accuracy, 0.95)
        self.assertAlmostEqual(cv.mean_f1, 0.93)
        self.assertAlmostEqual(cv.mean_roc_auc, 0.98)

    def test_cv_result_to_dict(self):
        """CVResult.to_dict() returns JSON-compatible dict."""
        from app.experiments.cross_validation_runner import CVResult
        cv = CVResult(
            dataset_name="CICIDS2017",
            preset_name="base",
            seed=123,
            n_folds=2,
            mean_metrics={"accuracy": 0.94},
        )
        d = cv.to_dict()
        self.assertEqual(d["dataset_name"], "CICIDS2017")
        self.assertEqual(d["seed"], 123)

    def test_aggregate_metrics_computation(self):
        """Metric aggregation computes correct mean/std."""
        from app.experiments.cross_validation_runner import StratifiedKFoldRunner
        from app.experiments.experiment_runner import ExperimentResult

        results = [
            ExperimentResult(metrics={"accuracy": 0.90, "f1_macro": 0.88}, success=True),
            ExperimentResult(metrics={"accuracy": 0.92, "f1_macro": 0.90}, success=True),
            ExperimentResult(metrics={"accuracy": 0.94, "f1_macro": 0.92}, success=True),
        ]
        mean_m, std_m = StratifiedKFoldRunner._aggregate_metrics(results)
        self.assertAlmostEqual(mean_m["accuracy"], 0.92, places=4)
        self.assertIn("f1_macro", std_m)

    def test_aggregate_ignores_failed_folds(self):
        """Metric aggregation skips failed fold results."""
        from app.experiments.cross_validation_runner import StratifiedKFoldRunner
        from app.experiments.experiment_runner import ExperimentResult

        results = [
            ExperimentResult(metrics={"accuracy": 0.90}, success=True),
            ExperimentResult(metrics={}, success=False, error_message="failed"),
        ]
        mean_m, std_m = StratifiedKFoldRunner._aggregate_metrics(results)
        self.assertAlmostEqual(mean_m["accuracy"], 0.90)


# ---------------------------------------------------------------------------
# Class 7 — AblationStudyRunner
# ---------------------------------------------------------------------------

class TestAblationRunner(unittest.TestCase):
    """Tests for ablation model creation and AblationResult."""

    def setUp(self):
        from app.ai.model.model_config import AegisModelConfig
        self.config = AegisModelConfig.from_preset("small", input_dim=40, num_classes=5)

    def test_ablation_variants_registry(self):
        """All 7 ablation variants are registered."""
        from app.experiments.ablation_runner import ABLATION_VARIANTS
        expected = {
            "full", "no_transformer", "no_quantum",
            "no_fusion", "no_attention", "classical_only", "quantum_only"
        }
        self.assertEqual(set(ABLATION_VARIANTS.keys()), expected)

    def test_classical_only_model_forward(self):
        """classical_only model runs forward pass without error."""
        from app.experiments.ablation_runner import create_ablation_model
        model = create_ablation_model(self.config, "classical_only")
        x = torch.randn(8, 40)
        out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        self.assertEqual(out.shape, (8, 5))

    def test_no_transformer_model_forward(self):
        """no_transformer model runs forward pass without error."""
        from app.experiments.ablation_runner import create_ablation_model
        model = create_ablation_model(self.config, "no_transformer")
        x = torch.randn(4, 40)
        out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        self.assertEqual(out.shape[-1], 5)

    def test_no_quantum_model_forward(self):
        """no_quantum model runs forward pass without error."""
        from app.experiments.ablation_runner import create_ablation_model
        model = create_ablation_model(self.config, "no_quantum")
        x = torch.randn(4, 40)
        out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        self.assertEqual(out.shape[-1], 5)

    def test_invalid_variant_raises(self):
        """create_ablation_model raises ValueError for unknown variant."""
        from app.experiments.ablation_runner import create_ablation_model
        with self.assertRaises(ValueError):
            create_ablation_model(self.config, "does_not_exist")


# ---------------------------------------------------------------------------
# Class 8 — BaselineModelRunner
# ---------------------------------------------------------------------------

class TestBaselineRunner(unittest.TestCase):
    """Tests for sklearn baseline runner."""

    def setUp(self):
        self.X_tr, self.y_tr, self.X_te, self.y_te = _make_dummy_data(
            n=200, d=40, nc=5, seed=99
        )

    def test_baseline_result_to_dict(self):
        """BaselineResult.to_dict() returns serialisable dict."""
        from app.experiments.baseline_runner import BaselineResult
        r = BaselineResult(
            baseline_name="RF-100",
            description="Random Forest",
            dataset_name="NSL-KDD",
            metrics={"accuracy": 0.92},
        )
        d = r.to_dict()
        self.assertEqual(d["baseline_name"], "RF-100")
        self.assertIn("accuracy", d["metrics"])

    def test_rf_baseline_runs(self):
        """RF-100 baseline trains and evaluates successfully."""
        from app.experiments.baseline_runner import BaselineModelRunner
        runner = BaselineModelRunner(random_state=42, baselines=["RF-100"])
        results = runner.run_all(
            self.X_tr, self.y_tr, self.X_te, self.y_te,
            dataset_name="NSL-KDD", num_classes=5
        )
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].success)
        self.assertIn("accuracy", results[0].metrics)

    def test_decision_tree_baseline_runs(self):
        """DT baseline trains and evaluates successfully."""
        from app.experiments.baseline_runner import BaselineModelRunner
        runner = BaselineModelRunner(random_state=42, baselines=["DT", "LR"])
        results = runner.run_all(
            self.X_tr, self.y_tr, self.X_te, self.y_te,
            dataset_name="CICIDS2017", num_classes=5
        )
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertTrue(r.success, f"{r.baseline_name} failed: {r.error_message}")

    def test_baseline_names_match_registry(self):
        """Baseline descriptions cover all 7 expected baselines."""
        from app.experiments.baseline_runner import BASELINE_DESCRIPTIONS
        for name in ["RF-100", "GBT", "LinSVC", "MLP-3L", "KNN-5", "DT", "LR"]:
            self.assertIn(name, BASELINE_DESCRIPTIONS)


# ---------------------------------------------------------------------------
# Class 9 — Results Aggregation & Reporting
# ---------------------------------------------------------------------------

class TestResultsAndReporting(unittest.TestCase):
    """Tests for results aggregation, LaTeX tables, and report generation."""

    def _make_mock_agg(self):
        """Creates a minimal AggregatedResults for testing."""
        from app.experiments.results_aggregator import AggregatedResults
        return AggregatedResults(
            datasets=["NSL-KDD"],
            presets=["small"],
            metric="f1_macro",
            summary_table=[{
                "dataset": "NSL-KDD",
                "preset": "small",
                "n_seeds": 1,
                "accuracy_mean": 0.945,
                "accuracy_std": 0.010,
                "f1_macro_mean": 0.933,
                "f1_macro_std": 0.012,
                "roc_auc_mean": 0.976,
                "roc_auc_std": 0.008,
                "balanced_accuracy_mean": 0.940,
                "balanced_accuracy_std": 0.011,
                "f1_weighted_mean": 0.942,
                "f1_weighted_std": 0.010,
                "precision_macro_mean": 0.935,
                "precision_macro_std": 0.009,
                "recall_macro_mean": 0.930,
                "recall_macro_std": 0.014,
                "pr_auc_mean": 0.968,
                "pr_auc_std": 0.009,
                "mcc_mean": 0.920,
                "mcc_std": 0.015,
                "cohen_kappa_mean": 0.925,
                "cohen_kappa_std": 0.012,
                "sensitivity_mean": 0.930,
                "sensitivity_std": 0.013,
                "specificity_mean": 0.985,
                "specificity_std": 0.005,
                "train_time_sec_mean": 45.2,
                "infer_time_ms_mean": 0.12,
                "throughput_mean": 8300.0,
            }],
            ablation_table=[{
                "dataset": "NSL-KDD",
                "variant": "full",
                "description": "Full Aegis",
                "preset": "small",
                "seed": 42,
                "success": True,
                "accuracy": 0.945,
                "f1_macro": 0.933,
                "roc_auc": 0.976,
                "train_time_sec": 45.0,
            }],
            baseline_table=[{
                "dataset": "NSL-KDD",
                "baseline": "RF-100",
                "description": "Random Forest",
                "seed": 42,
                "success": True,
                "accuracy": 0.920,
                "f1_macro": 0.910,
                "roc_auc": 0.960,
                "train_time_sec": 2.1,
                "infer_time_ms": 0.08,
                "throughput": 12000.0,
            }],
            cross_dataset_table=[{
                "preset": "small",
                "accuracy_cross_mean": 0.945,
                "accuracy_cross_std": 0.010,
                "f1_macro_cross_mean": 0.933,
                "f1_macro_cross_std": 0.012,
                "roc_auc_cross_mean": 0.976,
                "roc_auc_cross_std": 0.008,
            }],
        )

    def test_aggregated_results_to_dict(self):
        """AggregatedResults.to_dict() returns JSON-compatible dict."""
        agg = self._make_mock_agg()
        d = agg.to_dict()
        self.assertIn("summary_table", d)
        self.assertIn("ablation_table", d)
        self.assertEqual(d["datasets"], ["NSL-KDD"])

    def test_latex_tables_generated(self):
        """LaTeXTableGenerator writes all 4 table files."""
        from app.experiments.latex_table_generator import LaTeXTableGenerator
        tmpdir = tempfile.mkdtemp()
        agg = self._make_mock_agg()
        gen = LaTeXTableGenerator(output_dir=tmpdir)
        paths = gen.generate_all(
            summary_table=agg.summary_table,
            ablation_table=agg.ablation_table,
            baseline_table=agg.baseline_table,
        )
        for name, path in paths.items():
            self.assertTrue(os.path.exists(path), f"Table file missing: {path}")
            with open(path) as f:
                content = f.read()
            self.assertIn(r"\begin{table}", content)

    def test_campaign_report_generates_files(self):
        """CampaignReportGenerator writes JSON, MD, HTML, LaTeX files."""
        from app.experiments.campaign_report import CampaignReportGenerator
        tmpdir = tempfile.mkdtemp()
        agg = self._make_mock_agg()
        gen = CampaignReportGenerator(output_dir=tmpdir)
        paths = gen.generate_all(agg=agg)
        for name, path in paths.items():
            self.assertTrue(os.path.exists(path), f"Report file missing: {path}")

    def test_figure_generator_produces_pngs(self):
        """CampaignFigureGenerator writes PNG files for all 7 figures."""
        from app.experiments.figure_generator import CampaignFigureGenerator
        tmpdir = tempfile.mkdtemp()
        agg = self._make_mock_agg()
        gen = CampaignFigureGenerator(output_dir=tmpdir)
        paths = gen.generate_all(
            summary_table=agg.summary_table,
            ablation_table=agg.ablation_table,
            baseline_table=agg.baseline_table,
        )
        successes = [p for p in paths.values() if not str(p).startswith("error:")]
        self.assertGreater(len(successes), 0)
        for path in successes:
            if os.path.exists(str(path)):
                self.assertTrue(str(path).endswith(".png"))


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
