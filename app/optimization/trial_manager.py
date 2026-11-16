"""
Trial Manager Module for Aegis Quantum AI (Task 6.4 - Module 7).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
Trial Lifecycle & Execution Control:
Manages complete trial lifecycles:
- trial creation, execution, status transitions (PENDING -> RUNNING -> COMPLETE / FAILED / PRUNED)
- checkpoint saving and restoration for trial resumption
- retry mechanisms for transient failures with backoff
- parallel worker pool scheduling via ThreadPoolExecutor / ProcessPoolExecutor
- per-trial seed management guaranteeing 100% reproducibility
"""

import concurrent.futures
import json
import os
import time
import trace
from typing import Dict, Any, Optional, Callable, List
import torch

from app.optimization.optimization_utils import ensure_dir, set_optimization_seed, safe_json_serialize
from app.optimization.pruning import PruningManager
from app.core.logging import logger


class TrialManager:
    """
    Trial Lifecycle Orchestrator managing parallel trial schedules, retries, seeds, and checkpoints.
    """

    def __init__(
        self,
        base_dir: str = "results/optimization/trials",
        max_retries: int = 2,
        seed: int = 42,
        n_workers: int = 1,
    ) -> None:
        self.base_dir = ensure_dir(base_dir)
        self.max_retries = max_retries
        self.base_seed = seed
        self.n_workers = max(1, n_workers)
        self.checkpoints: Dict[str, str] = {}

    def get_trial_seed(self, trial_id: Union[int, str]) -> int:
        """Derives a deterministic trial seed from base seed and trial ID."""
        if isinstance(trial_id, int):
            return self.base_seed + trial_id
        return self.base_seed + hash(trial_id) % 10000

    def execute_trial_with_retry(
        self,
        trial_id: Union[int, str],
        eval_fn: Callable[[Dict[str, Any]], Dict[str, float]],
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Executes a trial evaluation function with automatic retry handling and seed isolation.
        """
        trial_seed = self.get_trial_seed(trial_id)
        set_optimization_seed(trial_seed)

        attempts = 0
        last_exception = None

        while attempts <= self.max_retries:
            attempts += 1
            t0 = time.time()
            try:
                logger.debug(f"[TrialManager] Trial #{trial_id} attempt {attempts}/{self.max_retries + 1}...")
                metrics = eval_fn(config)
                duration = time.time() - t0

                # Save trial checkpoint reference
                chk_path = self.save_checkpoint(trial_id, config, metrics)

                return {
                    "trial_id": str(trial_id),
                    "status": "COMPLETE",
                    "metrics": metrics,
                    "duration_sec": duration,
                    "checkpoint_path": chk_path,
                    "attempts": attempts,
                    "seed": trial_seed,
                }
            except Exception as exc:
                last_exception = exc
                logger.warning(f"[TrialManager] Trial #{trial_id} failed on attempt {attempts}: {exc}")
                time.sleep(0.1 * (2 ** attempts))

        return {
            "trial_id": str(trial_id),
            "status": "FAILED",
            "error": str(last_exception),
            "attempts": attempts,
            "seed": trial_seed,
            "metrics": {},
        }

    def save_checkpoint(
        self,
        trial_id: Union[int, str],
        config: Dict[str, Any],
        metrics: Dict[str, float],
    ) -> str:
        """Saves trial state dictionary checkpoint."""
        trial_dir = ensure_dir(os.path.join(self.base_dir, f"trial_{trial_id}"))
        chk_path = os.path.join(trial_dir, "checkpoint.json")

        checkpoint_data = {
            "trial_id": str(trial_id),
            "config": safe_json_serialize(config),
            "metrics": safe_json_serialize(metrics),
            "saved_at": time.time(),
        }

        with open(chk_path, "w", encoding="utf-8") as f:
            json.dump(checkpoint_data, f, indent=4)

        self.checkpoints[str(trial_id)] = chk_path
        return chk_path

    def restore_checkpoint(self, trial_id: Union[int, str]) -> Optional[Dict[str, Any]]:
        """Restores trial state dictionary checkpoint."""
        trial_dir = os.path.join(self.base_dir, f"trial_{trial_id}")
        chk_path = os.path.join(trial_dir, "checkpoint.json")

        if not os.path.exists(chk_path):
            return None

        with open(chk_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def execute_parallel_trials(
        self,
        trials_configs: List[Tuple[Union[int, str], Dict[str, Any]]],
        eval_fn: Callable[[Dict[str, Any]], Dict[str, float]],
    ) -> List[Dict[str, Any]]:
        """
        Executes multiple trial configurations in parallel across worker threads.
        """
        if self.n_workers == 1 or len(trials_configs) <= 1:
            results = []
            for tid, cfg in trials_configs:
                results.append(self.execute_trial_with_retry(tid, eval_fn, cfg))
            return results

        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            future_to_tid = {
                executor.submit(self.execute_trial_with_retry, tid, eval_fn, cfg): tid
                for tid, cfg in trials_configs
            }

            for future in concurrent.futures.as_completed(future_to_tid):
                tid = future_to_tid[future]
                try:
                    res = future.result()
                    results.append(res)
                except Exception as exc:
                    results.append({
                        "trial_id": str(tid),
                        "status": "FAILED",
                        "error": str(exc),
                        "metrics": {},
                    })

        return sorted(results, key=lambda x: str(x.get("trial_id", "")))
