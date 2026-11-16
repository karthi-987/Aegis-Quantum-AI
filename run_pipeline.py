"""
run_pipeline.py — Aegis Quantum AI Single-Command Research Pipeline CLI Entry Point.

Usage
-----
Run the full lifecycle::

    python run_pipeline.py --full

Run training only::

    python run_pipeline.py --train --dataset data/nsl_kdd.csv --epochs 5

Run benchmarking::

    python run_pipeline.py --benchmark --output results/benchmarks

Resume a partial run::

    python run_pipeline.py --resume dataset,training --output results/exp1

Run explicit stages::

    python run_pipeline.py --stages dataset,training,evaluation

Load config from JSON::

    python run_pipeline.py --full --config experiments/my_config.json
"""

import sys
from app.pipeline.automation import PipelineAutomation

if __name__ == "__main__":
    result = PipelineAutomation.run_cli(argv=sys.argv[1:])
    print(result.summary)
    sys.exit(0 if result.succeeded() else 1)
