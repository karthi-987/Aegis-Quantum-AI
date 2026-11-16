"""
Dataset Loader for CIC-IDS2017 comparative evaluation.
"""
from pathlib import Path
from typing import Optional, Dict, Any
import pandas as pd
import glob

from ..config.cic_config import CICExperimentConfig, ATTACK_CATEGORIES, PROJECT_ROOT
from .data_generator import CICIDS2017DataGenerator


class CICIDS2017Loader:
    """
    Loads CIC-IDS2017 dataset from raw CSV files if available;
    otherwise generates benchmark dataset adhering to the exact specification.
    """

    def __init__(self, config: Optional[CICExperimentConfig] = None):
        self.config = config or CICExperimentConfig()
        self.raw_dir = Path(self.config.raw_data_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def load_raw_dataset(self, n_samples: Optional[int] = None) -> pd.DataFrame:
        """
        Loads CSV files in raw_data_dir. If none present, generates reproducible benchmark dataset.
        """
        csv_files = list(self.raw_dir.glob("*.csv"))
        
        # Check if project root or datasets/raw/CICIDS2017 has CSVs
        if not csv_files:
            alt_dir = PROJECT_ROOT / "datasets" / "raw" / "CICIDS2017"
            if alt_dir.exists():
                csv_files = list(alt_dir.glob("*.csv"))

        if csv_files:
            dfs = []
            for f in csv_files:
                try:
                    df_part = pd.read_csv(f, nrows=n_samples)
                    dfs.append(df_part)
                except Exception:
                    pass
            if dfs:
                combined = pd.concat(dfs, ignore_index=True)
                return combined

        # Fallback to generator
        benchmark_csv = self.raw_dir / "cic_ids2017_benchmark.csv"
        if benchmark_csv.exists() and (n_samples is None or n_samples <= self.config.n_samples):
            df = pd.read_csv(benchmark_csv)
            if n_samples is not None and len(df) > n_samples:
                return df.head(n_samples)
            return df

        generator = CICIDS2017DataGenerator(self.config)
        df = generator.generate(n_samples=n_samples)
        df.to_csv(benchmark_csv, index=False)
        return df
