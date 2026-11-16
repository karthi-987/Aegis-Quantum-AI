"""
Final Experiment Configuration Validator for Aegis Quantum AI (Task 9.1).
Validates configs/final_experiment.yaml and reproducibility manifests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Tuple
import yaml


class FinalConfigValidator:
    """
    Validates final experiment configuration freeze package.
    """

    def __init__(self, root_dir: str = ".") -> None:
        self.root_dir = Path(root_dir).resolve()
        self.yaml_path = self.root_dir / "configs" / "final_experiment.yaml"
        self.profile_path = self.root_dir / "experiments" / "final" / "dataset_profile.json"
        self.manifest_path = self.root_dir / "experiments" / "final" / "reproducibility_manifest.json"

    def validate(self) -> Tuple[bool, Dict[str, str]]:
        results = {}
        all_passed = True

        # Check YAML existence and contents
        if not self.yaml_path.exists():
            results["yaml_config"] = "FAIL (File not found)"
            all_passed = False
        else:
            try:
                with open(self.yaml_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                
                # Check required fields
                model_cfg = cfg.get("model", {})
                train_cfg = cfg.get("training", {})
                if model_cfg.get("input_dim", 0) > 0 and train_cfg.get("batch_size", 0) > 0 and model_cfg.get("num_qubits", 0) > 0:
                    results["yaml_config"] = "PASS"
                else:
                    results["yaml_config"] = "FAIL (Invalid field values)"
                    all_passed = False
            except Exception as e:
                results["yaml_config"] = f"FAIL ({str(e)})"
                all_passed = False

        # Check profile
        if not self.profile_path.exists():
            results["dataset_profile"] = "FAIL (File not found)"
            all_passed = False
        else:
            results["dataset_profile"] = "PASS"

        # Check manifest
        if not self.manifest_path.exists():
            results["reproducibility_manifest"] = "FAIL (File not found)"
            all_passed = False
        else:
            results["reproducibility_manifest"] = "PASS"

        return all_passed, results


if __name__ == "__main__":
    val = FinalConfigValidator()
    passed, res = val.validate()
    print(f"Final Configuration Validation Result: {'PASS' if passed else 'FAIL'}")
    print(json.dumps(res, indent=2))
