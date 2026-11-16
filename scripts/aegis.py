"""
Master Aegis Quantum AI CLI Entry Point (Task 8.6, Step 10).

Commands:
  aegis train
  aegis evaluate
  aegis benchmark
  aegis analyze
  aegis dashboard
  aegis health
  aegis reproduce
  aegis version
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.version import PROJECT_NAME, VERSION, RELEASE_DATE, MODEL_VERSION



def main():
    parser = argparse.ArgumentParser(description=f"{PROJECT_NAME} Master CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available Aegis commands")

    # Commands
    subparsers.add_parser("train", help="Run training campaign")
    subparsers.add_parser("evaluate", help="Run model evaluation")
    subparsers.add_parser("benchmark", help="Run latency & throughput benchmarks")
    subparsers.add_parser("analyze", help="Analyze results & generate figures/tables")
    subparsers.add_parser("dashboard", help="Launch offline MLOps dashboard")
    subparsers.add_parser("health", help="Execute system health check")
    subparsers.add_parser("reproduce", help="Run full reproducibility pipeline")
    subparsers.add_parser("version", help="Print Aegis version information")

    args = parser.parse_args()

    if args.command == "version":
        print(f"{PROJECT_NAME} v{VERSION} (Release: {RELEASE_DATE})")
        print(f"Model Architecture: {MODEL_VERSION}")
        sys.exit(0)

    elif args.command == "health":
        from scripts.health_check import run_health_check
        run_health_check()

    elif args.command == "train":
        from app.experiments.task_8_3_runner import main as run_train
        run_train()

    elif args.command == "analyze":
        from app.publication.results_analyzer import main as run_analyze
        run_analyze()

    elif args.command == "reproduce":
        from scripts.reproduce_all import main as run_reproduce
        run_reproduce()

    elif args.command == "dashboard":
        print("[*] Launching Aegis PySide6 MLOps Dashboard...")
        try:
            from app.dashboard.dashboard_app import main as run_dashboard
            run_dashboard()
        except Exception as e:
            print(f"[!] Dashboard launch notice: {e}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
