"""
Validation Script for Final Experiment Freeze (Task 9.1).
"""

import sys
import json
import hashlib
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def validate_freeze() -> bool:
    print("=" * 60)
    print("AEGIS QUANTUM AI — FINAL EXPERIMENT FREEZE VALIDATION")
    print("=" * 60)

    yaml_path = PROJECT_ROOT / "configs" / "final_experiment.yaml"
    profile_path = PROJECT_ROOT / "artifacts" / "reproducibility" / "dataset_profile.json"
    env_path = PROJECT_ROOT / "artifacts" / "reproducibility" / "environment_info.json"
    manifest_path = PROJECT_ROOT / "artifacts" / "reproducibility" / "reproducibility_manifest.json"

    errors = []

    # 1. Check YAML
    if not yaml_path.exists():
        errors.append(f"Missing config file: {yaml_path}")
    else:
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            assert cfg["model"]["input_dim"] == 40
            assert cfg["model"]["num_classes"] == 5
            print("[PASS] YAML Config file valid and dimensions match (40 features -> 5 classes)")
        except Exception as e:
            errors.append(f"YAML validation error: {str(e)}")

    # 2. Check Profile
    if not profile_path.exists():
        errors.append(f"Missing profile file: {profile_path}")
    else:
        try:
            with open(profile_path, "r", encoding="utf-8") as f:
                prof = json.load(f)
            assert prof["total_features"] == 40
            assert prof["num_classes"] == 5
            print("[PASS] Dataset profile JSON valid")
        except Exception as e:
            errors.append(f"Profile validation error: {str(e)}")

    # 3. Check Environment
    if not env_path.exists():
        errors.append(f"Missing environment file: {env_path}")
    else:
        print("[PASS] Environment info JSON exists")

    # 4. Check Manifest
    if not manifest_path.exists():
        errors.append(f"Missing manifest file: {manifest_path}")
    else:
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                man = json.load(f)
            assert man["random_seed"] == 42
            assert "configuration_hash" in man
            print(f"[PASS] Reproducibility manifest valid (Hash: {man['configuration_hash'][:16]}...)")
        except Exception as e:
            errors.append(f"Manifest validation error: {str(e)}")

    print("-" * 60)
    if len(errors) == 0:
        print("RESULT: PASS")
        print("=" * 60)
        return True
    else:
        print("RESULT: FAIL")
        for err in errors:
            print(f"  - {err}")
        print("=" * 60)
        return False


if __name__ == "__main__":
    success = validate_freeze()
    sys.exit(0 if success else 1)
