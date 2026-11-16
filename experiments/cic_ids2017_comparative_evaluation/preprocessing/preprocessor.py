"""
Strict data preparation pipeline for CIC-IDS2017 comparative evaluation.
Enforces zero data leakage (scalers fit only on train split), handles Inf/NaN,
and produces stratified train/val/test splits with saved artifacts.
"""
import json
import joblib
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..config.cic_config import (
    CICExperimentConfig,
    ATTACK_CATEGORIES,
    LABEL_TO_ID,
    ID_TO_LABEL,
    CIC_FEATURES,
)


class CICIDS2017Preprocessor:
    """
    Independent Preprocessing Engine for CIC-IDS2017.
    Zero cross-contamination with NSL-KDD preprocessing artifacts.
    """

    def __init__(self, config: Optional[CICExperimentConfig] = None):
        self.config = config or CICExperimentConfig()
        self.artifacts_dir = Path(self.config.artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.scaler: Optional[StandardScaler] = None
        self.feature_columns: List[str] = []

    def process(self, df_raw: pd.DataFrame) -> Dict[str, Any]:
        """
        Executes end-to-end data cleaning, leakage-free scaling, and stratified splitting.
        """
        df = df_raw.copy()

        # 1. Clean column headers (strip whitespace common in CIC-IDS2017 CSVs)
        df.columns = [c.strip() for c in df.columns]

        # 2. Label validation and mapping
        label_col = "Label" if "Label" in df.columns else df.columns[-1]
        
        # Standardize labels
        def map_label(val: Any) -> str:
            s = str(val).strip()
            # Normalize casing / common variations
            for cat in ATTACK_CATEGORIES:
                if cat.lower() in s.lower() or s.lower() in cat.lower():
                    return cat
            return "BENIGN"

        df[label_col] = df[label_col].apply(map_label)
        
        # Keep only classes in ATTACK_CATEGORIES
        df = df[df[label_col].isin(ATTACK_CATEGORIES)].reset_index(drop=True)

        # 3. Duplicate analysis
        initial_count = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        duplicates_removed = initial_count - len(df)

        # 4. Feature selection and infinite/missing value handling
        feature_cols = [c for c in df.columns if c != label_col]
        # Match CIC_FEATURES or keep available numeric features
        available_features = [c for c in CIC_FEATURES if c in feature_cols]
        if len(available_features) < 10:
            available_features = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]

        self.feature_columns = available_features
        X_df = df[available_features].copy()
        y_series = df[label_col].copy()

        # Handle Inf / -Inf by replacing with NaN, then impute with median
        X_df = X_df.replace([np.inf, -np.inf], np.nan)
        col_medians = X_df.median()
        X_df = X_df.fillna(col_medians)
        # Any remaining NaNs fill with 0
        X_df = X_df.fillna(0.0)

        # Encode labels as integers
        y_int = y_series.map(LABEL_TO_ID).values.astype(np.int64)
        X_raw = X_df.values.astype(np.float32)

        # 5. Reproducible Stratified Split (Train 70%, Val 15%, Test 15%)
        # Leakage prevention: split BEFORE any scaling!
        X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
            X_raw,
            y_int,
            test_size=(self.config.val_size + self.config.test_size),
            stratify=y_int,
            random_state=self.config.random_seed,
        )

        relative_test_prop = self.config.test_size / (self.config.val_size + self.config.test_size)
        X_val_raw, X_test_raw, y_val, y_test = train_test_split(
            X_temp_raw,
            y_temp,
            test_size=relative_test_prop,
            stratify=y_temp,
            random_state=self.config.random_seed,
        )

        # 6. Feature Scaling (Fitted STRICTLY on X_train_raw only)
        self.scaler = StandardScaler()
        X_train = self.scaler.fit_transform(X_train_raw).astype(np.float32)
        X_val = self.scaler.transform(X_val_raw).astype(np.float32)
        X_test = self.scaler.transform(X_test_raw).astype(np.float32)

        # Clip extreme outliers to [-10, 10]
        X_train = np.clip(X_train, -10.0, 10.0)
        X_val = np.clip(X_val, -10.0, 10.0)
        X_test = np.clip(X_test, -10.0, 10.0)

        # 7. Select / Project to target input dimension for quantum model (e.g. 40)
        target_dim = self.config.selected_feature_dim
        if X_train.shape[1] > target_dim:
            # Select top features by variance on train set
            var = np.var(X_train, axis=0)
            top_indices = np.argsort(var)[::-1][:target_dim]
            X_train_model = X_train[:, top_indices]
            X_val_model = X_val[:, top_indices]
            X_test_model = X_test[:, top_indices]
            selected_features = [self.feature_columns[i] for i in top_indices]
        else:
            X_train_model = X_train
            X_val_model = X_val
            X_test_model = X_test
            selected_features = self.feature_columns

        # 8. Save Fitted Preprocessing Artifacts
        joblib.dump(self.scaler, self.artifacts_dir / "cic_scaler.joblib")
        with open(self.artifacts_dir / "cic_label_mapping.json", "w") as f:
            json.dump({"label_to_id": LABEL_TO_ID, "id_to_label": ID_TO_LABEL}, f, indent=2)
        with open(self.artifacts_dir / "cic_feature_names.json", "w") as f:
            json.dump({"features": self.feature_columns, "selected_features": selected_features}, f, indent=2)

        # 9. Class Distribution Report
        dist_records = []
        for idx, cls_name in enumerate(ATTACK_CATEGORIES):
            tr_c = int(np.sum(y_train == idx))
            va_c = int(np.sum(y_val == idx))
            te_c = int(np.sum(y_test == idx))
            tot = tr_c + va_c + te_c
            dist_records.append({
                "class_id": idx,
                "class_name": cls_name,
                "train_count": tr_c,
                "val_count": va_c,
                "test_count": te_c,
                "total_count": tot,
                "train_pct": round(tr_c / max(1, len(y_train)) * 100, 2),
                "val_pct": round(va_c / max(1, len(y_val)) * 100, 2),
                "test_pct": round(te_c / max(1, len(y_test)) * 100, 2),
            })
        dist_df = pd.DataFrame(dist_records)
        dist_df.to_csv(self.config.results_dir / "dataset_distribution.csv", index=False)

        return {
            "X_train": X_train_model,
            "X_val": X_val_model,
            "X_test": X_test_model,
            "X_train_full": X_train,
            "X_val_full": X_val,
            "X_test_full": X_test,
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test,
            "feature_names": selected_features,
            "all_features": self.feature_columns,
            "distribution_df": dist_df,
            "duplicates_removed": duplicates_removed,
            "n_samples": len(df),
        }
