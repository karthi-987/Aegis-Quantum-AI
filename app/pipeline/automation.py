"""
Automation Module for Aegis Quantum AI (Task 5.8).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
Single-Command Research Execution:
``PipelineAutomation`` exposes a CLI-compatible interface that translates
argparse flags to the correct ``ResearchPipeline.run()`` call.

Supported flags mirror common ML research workflows:
  ``--train``     — dataset + training
  ``--evaluate``  — post-training evaluation
  ``--benchmark`` — latency, memory, quantum profiling
  ``--explain``   — XAI (SHAP / LIME / Saliency)
  ``--dashboard`` — visualization export
  ``--full``      — complete lifecycle
  ``--resume``    — resume a partial run
  ``--stages``    — explicit comma-separated stage list

The ``run_cli()`` classmethod parses ``sys.argv`` and executes the pipeline,
making ``run_pipeline.py`` a zero-configuration entry point.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Set

from app.pipeline.configuration_manager import ConfigurationManager, PipelineConfig
from app.pipeline.research_pipeline import ResearchPipeline, PipelineResult
from app.core.logging import logger


class PipelineAutomation:
    """
    Single-Command Aegis Research Pipeline Automation.

    Translates CLI arguments or direct API calls into
    ``ResearchPipeline`` executions with automatic artifact management,
    experiment registration, and report generation.

    Parameters
    ----------
    config : Optional[PipelineConfig], default=None
        Pipeline configuration.  Uses defaults if ``None``.

    Examples
    --------
    API usage::

        auto = PipelineAutomation.from_dict({
            "pipeline_name": "exp1",
            "output_dir": "results/exp1",
        })
        result = auto.run_full()

    CLI usage::

        python run_pipeline.py --full --output results/exp1
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self._pipeline: Optional[ResearchPipeline] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PipelineAutomation":
        """Build from a configuration dictionary."""
        mgr = ConfigurationManager()
        mgr.load_dict(d)
        return cls(config=mgr.get_config())

    @classmethod
    def from_json(cls, path: str) -> "PipelineAutomation":
        """Build from a JSON configuration file."""
        mgr = ConfigurationManager()
        mgr.load_json(path)
        return cls(config=mgr.get_config())

    def _get_pipeline(self) -> ResearchPipeline:
        """Lazy-initialise the ResearchPipeline."""
        if self._pipeline is None:
            self._pipeline = ResearchPipeline(config=self.config)
        return self._pipeline

    # ── Shortcut execution methods ────────────────────────────────────────────

    def run_training(self) -> PipelineResult:
        """Dataset loading + training."""
        return self._get_pipeline().run_training()

    def run_evaluation(self) -> PipelineResult:
        """Evaluation stage."""
        return self._get_pipeline().run(stages=["evaluation"])

    def run_benchmark(self) -> PipelineResult:
        """Benchmark + report stages."""
        return self._get_pipeline().run_benchmark()

    def run_explain(self) -> PipelineResult:
        """XAI stage."""
        return self._get_pipeline().run_explain()

    def run_dashboard(self) -> PipelineResult:
        """Visualization / dashboard export stage."""
        return self._get_pipeline().run(workflow="dashboard")

    def run_full(self) -> PipelineResult:
        """Complete lifecycle."""
        return self._get_pipeline().run_full()

    def run_resume(self, completed_stages: Set[str]) -> PipelineResult:
        """Resume pipeline skipping completed stages."""
        return self._get_pipeline().run_resume(completed_stages=completed_stages)

    def run_stages(self, stages: List[str]) -> PipelineResult:
        """Explicit stage list execution."""
        return self._get_pipeline().run(stages=stages)

    # ── CLI ───────────────────────────────────────────────────────────────────

    @classmethod
    def build_parser(cls) -> argparse.ArgumentParser:
        """
        Build the argparse CLI argument parser.

        Returns
        -------
        argparse.ArgumentParser
        """
        parser = argparse.ArgumentParser(
            prog="run_pipeline.py",
            description="Aegis Quantum AI — Research Pipeline CLI",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        # Mode flags
        mode_group = parser.add_mutually_exclusive_group()
        mode_group.add_argument("--train", action="store_true", help="Dataset + training.")
        mode_group.add_argument("--evaluate", action="store_true", help="Evaluation only.")
        mode_group.add_argument("--benchmark", action="store_true", help="Benchmark + report.")
        mode_group.add_argument("--explain", action="store_true", help="XAI generation.")
        mode_group.add_argument("--dashboard", action="store_true", help="Dashboard export.")
        mode_group.add_argument("--full", action="store_true", help="Full lifecycle.")
        mode_group.add_argument("--resume", type=str, default=None,
                                 help="Comma-separated list of completed stages to skip.")
        mode_group.add_argument("--stages", type=str, default=None,
                                 help="Comma-separated explicit stage list.")

        # Config
        parser.add_argument("--config", type=str, default=None,
                            help="Path to JSON pipeline config file.")
        parser.add_argument("--output", type=str, default="results/pipeline",
                            help="Output directory.")
        parser.add_argument("--name", type=str, default="aegis_pipeline",
                            help="Pipeline run name.")
        parser.add_argument("--epochs", type=int, default=None,
                            help="Override training epochs.")
        parser.add_argument("--batch-size", type=int, default=None,
                            help="Override training batch size.")
        parser.add_argument("--dataset", type=str, default=None,
                            help="Path to dataset CSV.")
        parser.add_argument("--seed", type=int, default=None,
                            help="Random seed override.")

        return parser

    @classmethod
    def run_cli(cls, argv: Optional[List[str]] = None) -> PipelineResult:
        """
        Parse CLI arguments and execute the requested pipeline mode.

        Parameters
        ----------
        argv : Optional[List[str]], default=None
            Argument list (defaults to ``sys.argv[1:]``).

        Returns
        -------
        PipelineResult
        """
        parser = cls.build_parser()
        args = parser.parse_args(argv)

        # ── Load base config ──────────────────────────────────────────────────
        mgr = ConfigurationManager()
        if args.config:
            mgr.load_json(args.config)

        # ── Apply CLI overrides ────────────────────────────────────────────────
        overrides: Dict[str, Any] = {
            "pipeline_name": args.name,
            "output_dir": args.output,
        }
        training_overrides: Dict[str, Any] = {}
        if args.epochs is not None:
            training_overrides["epochs"] = args.epochs
        if args.batch_size is not None:
            training_overrides["batch_size"] = args.batch_size
        if args.dataset is not None:
            training_overrides["dataset_path"] = args.dataset
        if args.seed is not None:
            training_overrides["seed"] = args.seed
        if training_overrides:
            overrides["training_config"] = training_overrides

        mgr.load_dict(overrides)
        automation = cls(config=mgr.get_config())

        logger.info(f"[PipelineAutomation] CLI mode selected.")

        # ── Dispatch ──────────────────────────────────────────────────────────
        if args.train:
            return automation.run_training()
        elif args.evaluate:
            return automation.run_evaluation()
        elif args.benchmark:
            return automation.run_benchmark()
        elif args.explain:
            return automation.run_explain()
        elif args.dashboard:
            return automation.run_dashboard()
        elif args.full:
            return automation.run_full()
        elif args.resume:
            completed = set(s.strip() for s in args.resume.split(",") if s.strip())
            return automation.run_resume(completed_stages=completed)
        elif args.stages:
            stages = [s.strip() for s in args.stages.split(",") if s.strip()]
            return automation.run_stages(stages=stages)
        else:
            # Default: sequential
            logger.info("[PipelineAutomation] No mode specified — running sequential workflow.")
            return automation._get_pipeline().run(workflow="sequential")
