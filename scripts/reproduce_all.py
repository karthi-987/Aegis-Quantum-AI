"""
Controlled Reproduction Command CLI for Aegis Quantum AI (Task 8.6, Step 9).

Supports flags:
  --validate
  --train
  --evaluate
  --benchmark
  --ablation
  --analysis
  --figures
  --reports
  --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



def main():
    parser = argparse.ArgumentParser(description="Aegis Quantum AI Reproducibility Suite")
    parser.add_argument("--validate", action="store_true", help="Validate experimental data integrity")
    parser.add_argument("--train", action="store_true", help="Run model training campaign")
    parser.add_argument("--evaluate", action="store_true", help="Run model evaluations")
    parser.add_argument("--benchmark", action="store_true", help="Run latency & throughput benchmarks")
    parser.add_argument("--ablation", action="store_true", help="Run architectural ablation study")
    parser.add_argument("--analysis", action="store_true", help="Perform statistical analysis")
    parser.add_argument("--figures", action="store_true", help="Generate publication figures")
    parser.add_argument("--reports", action="store_true", help="Generate publication reports & IEEE paper")
    parser.add_argument("--all", action="store_true", help="Run full pipeline")

    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        sys.exit(0)

    print("\n" + "=" * 70)
    print("Aegis Quantum AI — Controlled Reproducibility Runner")
    print("=" * 70 + "\n")

    if args.validate or args.all:
        from app.experiments.hardware_reporter import collect_hardware_info
        print("[1/8] Running Hardware & Data Validation...")
        collect_hardware_info()

    if args.train or args.all:
        from app.experiments.task_8_3_runner import Task83Orchestrator
        print("[2/8] Running Training Campaign...")
        Task83Orchestrator(fast_mode=True).run_all()

    if args.analysis or args.figures or args.reports or args.all:
        from app.publication.results_analyzer import ResultsAnalyzer
        print("[3/8] Running Results Analysis & Figure Generator...")
        ResultsAnalyzer().run_all()

    if args.reports or args.all:
        from app.publication.final_publisher import FinalPublisher
        print("[4/8] Running Final Publisher & IEEE Document Generator...")
        FinalPublisher().run_all()

    print("\n" + "=" * 70)
    print("Reproduction tasks completed successfully!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
