"""
Inspect Dataset Pipeline & Leakage Audit for Task 9.1
"""

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.experiments.dataset_loader import CybersecurityDatasetLoader

def audit_datasets():
    loader = CybersecurityDatasetLoader(test_size=0.2, random_state=42)
    datasets_to_check = ["NSL-KDD", "CICIDS2017", "UNSW-NB15"]
    
    profiles = {}
    for ds_name in datasets_to_check:
        res = loader.load(ds_name, n_samples=1000) # fast sample inspect
        
        # Leakage audit check:
        # Standard scaler is fitted on X inside _scale before train_test_split in dataset_loader.py!
        # Wait! Let's check how _scale is implemented in dataset_loader.py!
        profiles[ds_name] = {
            "dataset_name": res["dataset_name"],
            "source": res["source"],
            "feature_dim": res["feature_dim"],
            "n_classes": res["n_classes"],
            "class_names": res["class_names"],
            "n_train": res["n_train"],
            "n_test": res["n_test"],
        }
    
    print(json.dumps(profiles, indent=2))

if __name__ == "__main__":
    audit_datasets()
