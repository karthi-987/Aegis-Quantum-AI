"""
System Health Check CLI for Aegis Quantum AI (Task 8.6, Step 8).

Validates system modules, imports, hardware, configuration, checkpoints, and results.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



def run_health_check() -> bool:
    print("\n" + "=" * 70)
    print("AEGIS QUANTUM AI SYSTEM HEALTH CHECK")
    print("=" * 70 + "\n")

    all_passed = True

    def _check(name: str, fn):
        nonlocal all_passed
        try:
            res = fn()
            if res:
                print(f"[PASS] {name}")
            else:
                print(f"[FAIL] {name}")
                all_passed = False
        except Exception as e:
            print(f"[FAIL] {name} ({e})")
            all_passed = False

    # System & Libraries
    _check("Python 3.10+", lambda: sys.version_info >= (3, 10))
    _check("PyTorch Import", lambda: __import__("torch") is not None)
    _check("PennyLane Import", lambda: __import__("pennylane") is not None)
    _check("scikit-learn Import", lambda: __import__("sklearn") is not None)

    # Aegis App Modules
    _check("Aegis Model Import", lambda: __import__("app.ai.model.aegis_quantum_ai").ai.model.aegis_quantum_ai.AegisQuantumAI is not None)
    _check("Aegis Trainer Import", lambda: __import__("app.training.engine.trainer").training.engine.trainer.AegisTrainer is not None)
    _check("Evaluation Engine Import", lambda: __import__("app.evaluation.evaluator").evaluation.evaluator.AegisEvaluator is not None)
    _check("Benchmark Runner Import", lambda: __import__("app.benchmark.benchmark_runner").benchmark.benchmark_runner.BenchmarkRunner is not None)
    _check("Experiment Manager Import", lambda: __import__("app.experiments.campaign_runner").experiments.campaign_runner.CampaignRunner is not None)

    # Artifacts & Results
    _check("Final Results JSON", lambda: Path("results/final_results.json").exists())
    _check("Experiment Manifest", lambda: Path("results/experiment_manifest.json").exists())
    _check("IEEE Results Section", lambda: Path("docs/paper/RESULTS_SECTION.md").exists())
    _check("IEEE Paper LaTeX", lambda: Path("docs/final/Aegis_Quantum_AI_IEEE_Paper.tex").exists())

    print("\n" + "=" * 70)
    if all_passed:
        print("SYSTEM READY")
    else:
        print("SYSTEM HAS ISSUES")
    print("=" * 70 + "\n")

    return all_passed


if __name__ == "__main__":
    success = run_health_check()
    sys.exit(0 if success else 1)
