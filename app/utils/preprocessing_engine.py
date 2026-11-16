"""
PreprocessingEngine — Stateless analytical utility for the Data Preprocessing Module.

All methods are @staticmethod so this class acts as a pure namespace of
reusable, single-responsibility transformations.  Heavy sklearn computation
lives here; the service layer only orchestrates and persists.

Supported pipeline steps
------------------------
1.  Missing value imputation      (numeric + categorical strategies)
2.  Duplicate row removal         (keep first | last | drop all)
3.  Data-type auto-correction     (int, float, bool, datetime, category)
4.  Categorical encoding          (label, one-hot, ordinal)
5.  Feature scaling               (standard, minmax, robust, normalizer)
6.  Outlier handling (optional)   (IQR | Z-Score → remove | clip | ignore)
7.  Feature selection (optional)  (variance threshold | correlation | manual)
8.  Train / validation / test split
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# sklearn — scalers
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    Normalizer,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

# sklearn — feature selection
from sklearn.feature_selection import VarianceThreshold

# sklearn — model selection (splits)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=FutureWarning)


# ─────────────────────────────────────────────────────────────────────────────
# Type aliases
# ─────────────────────────────────────────────────────────────────────────────

ArtifactMap = Dict[str, Any]          # {name: fitted sklearn object}
SplitResult = Tuple[                   # (train, val, test) DataFrames
    pd.DataFrame, pd.DataFrame, pd.DataFrame
]


class PreprocessingEngine:
    """
    Stateless preprocessing engine.

    Every method accepts a DataFrame and a config dict, and returns a
    transformed DataFrame (plus optional artifacts). None of the methods
    hold state — all encoder/scaler objects are returned to the caller
    for persistence.
    """

    # ──────────────────────────────────────────────────────────────────────────
    # 1. Missing Value Handling
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def handle_missing_values(
        df: pd.DataFrame,
        numeric_strategy: str = "mean",
        categorical_strategy: str = "most_frequent",
        numeric_fill_value: float = 0.0,
        categorical_fill_value: str = "missing",
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Imputes or drops missing values column-by-column.

        Parameters
        ----------
        numeric_strategy : str
            'mean' | 'median' | 'constant' | 'drop'
        categorical_strategy : str
            'most_frequent' | 'constant' | 'drop'
        numeric_fill_value : float
            Used when numeric_strategy='constant'.
        categorical_fill_value : str
            Used when categorical_strategy='constant'.

        Returns
        -------
        (df_cleaned, report_dict)
        """
        df = df.copy()
        rows_before = len(df)
        report: Dict[str, Any] = {
            "numeric_strategy": numeric_strategy,
            "categorical_strategy": categorical_strategy,
            "columns_imputed": [],
            "rows_dropped": 0,
        }

        # Separate column types
        numeric_cols = df.select_dtypes(
            include=["number"]
        ).columns.tolist()
        categorical_cols = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        # ── Handle numeric columns ────────────────────────────────────────────
        for col in numeric_cols:
            if df[col].isna().sum() == 0:
                continue
            if numeric_strategy == "mean":
                fill = df[col].mean()
                df[col] = df[col].fillna(fill)
                report["columns_imputed"].append(
                    {"column": col, "strategy": "mean", "fill_value": round(float(fill), 6)}
                )
            elif numeric_strategy == "median":
                fill = df[col].median()
                df[col] = df[col].fillna(fill)
                report["columns_imputed"].append(
                    {"column": col, "strategy": "median", "fill_value": round(float(fill), 6)}
                )
            elif numeric_strategy == "constant":
                df[col] = df[col].fillna(numeric_fill_value)
                report["columns_imputed"].append(
                    {"column": col, "strategy": "constant", "fill_value": numeric_fill_value}
                )
            elif numeric_strategy == "drop":
                df = df.dropna(subset=[col])
                report["columns_imputed"].append(
                    {"column": col, "strategy": "drop_rows"}
                )

        # ── Handle categorical columns ────────────────────────────────────────
        for col in categorical_cols:
            if df[col].isna().sum() == 0:
                continue
            if categorical_strategy == "most_frequent":
                mode_vals = df[col].mode()
                fill = mode_vals.iloc[0] if not mode_vals.empty else categorical_fill_value
                df[col] = df[col].fillna(fill)
                report["columns_imputed"].append(
                    {"column": col, "strategy": "most_frequent", "fill_value": str(fill)}
                )
            elif categorical_strategy == "constant":
                df[col] = df[col].fillna(categorical_fill_value)
                report["columns_imputed"].append(
                    {"column": col, "strategy": "constant", "fill_value": categorical_fill_value}
                )
            elif categorical_strategy == "drop":
                df = df.dropna(subset=[col])
                report["columns_imputed"].append(
                    {"column": col, "strategy": "drop_rows"}
                )

        report["rows_dropped"] = rows_before - len(df)
        report["total_missing_before"] = int(df.isna().sum().sum())
        return df.reset_index(drop=True), report

    # ──────────────────────────────────────────────────────────────────────────
    # 2. Duplicate Removal
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def remove_duplicates(
        df: pd.DataFrame,
        keep: str = "first",
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Removes duplicate rows.

        Parameters
        ----------
        keep : str
            'first' | 'last' | 'none' (drop all duplicates including originals)
        """
        rows_before = len(df)
        duplicates_found = int(df.duplicated().sum())

        keep_param: Any = keep if keep in ("first", "last") else False
        df = df.drop_duplicates(keep=keep_param).reset_index(drop=True)

        rows_removed = rows_before - len(df)
        report = {
            "duplicates_found": duplicates_found,
            "rows_removed": rows_removed,
            "rows_after": len(df),
            "keep_strategy": keep,
        }
        return df, report

    # ──────────────────────────────────────────────────────────────────────────
    # 3. Data Type Correction
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def correct_data_types(
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Auto-corrects column data types using heuristics:
        - Boolean columns stored as 0/1 integers → bool
        - Columns parseable as datetime → datetime64
        - Integer-valued float columns → Int64 (nullable)
        - Low-cardinality string columns (≤ 20 unique) → category
        - Remaining strings left as object

        Returns (df_corrected, conversion_summary)
        """
        df = df.copy()
        conversions: List[Dict[str, str]] = []

        for col in df.columns:
            original_dtype = str(df[col].dtype)

            # ── Boolean check: numeric column with only 0 and 1 ──────────────
            if df[col].dtype in (np.int64, np.int32, np.float64, np.float32):
                unique_vals = set(df[col].dropna().unique())
                if unique_vals <= {0, 1, 0.0, 1.0}:
                    df[col] = df[col].astype("bool")
                    conversions.append(
                        {"column": col, "from": original_dtype, "to": "bool"}
                    )
                    continue

            # ── Integer-valued float: e.g. 1.0, 2.0, 3.0 ───────────────────
            if df[col].dtype in (np.float64, np.float32):
                non_null = df[col].dropna()
                if len(non_null) > 0 and (non_null == non_null.round()).all():
                    try:
                        df[col] = df[col].astype("Int64")  # nullable int
                        conversions.append(
                            {"column": col, "from": original_dtype, "to": "Int64"}
                        )
                        continue
                    except Exception:
                        pass

            # ── Datetime detection for object columns ─────────────────────────
            if df[col].dtype == object:
                sample = df[col].dropna().head(30)
                # Quick pattern check before expensive pd.to_datetime
                date_patterns = [
                    r"\d{4}-\d{2}-\d{2}",
                    r"\d{2}/\d{2}/\d{4}",
                    r"\d{2}-\d{2}-\d{4}",
                ]
                looks_like_date = any(
                    sample.astype(str).str.match(p).any()
                    for p in date_patterns
                )
                if looks_like_date:
                    try:
                        converted = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                        if converted.notna().mean() >= 0.8:  # 80%+ parsed ok
                            df[col] = converted
                            conversions.append(
                                {"column": col, "from": original_dtype, "to": "datetime64[ns]"}
                            )
                            continue
                    except Exception:
                        pass

                # ── Low-cardinality string → category ─────────────────────────
                n_unique = df[col].nunique()
                n_rows = len(df)
                if n_unique <= 20 or (n_rows > 0 and n_unique / n_rows < 0.05):
                    df[col] = df[col].astype("category")
                    conversions.append(
                        {"column": col, "from": original_dtype, "to": "category"}
                    )

        summary = {
            "total_conversions": len(conversions),
            "conversions": conversions,
        }
        return df, summary

    # ──────────────────────────────────────────────────────────────────────────
    # 4. Categorical Encoding
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def encode_features(
        df: pd.DataFrame,
        method: str = "label",
        columns: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, ArtifactMap, Dict[str, Any]]:
        """
        Encodes categorical columns.

        Parameters
        ----------
        method : str
            'label'  — LabelEncoder per column (in-place integer mapping)
            'onehot' — OneHotEncoder (expands columns, drops originals)
            'ordinal'— OrdinalEncoder (integer per category, preserves shape)
        columns : list, optional
            Specific columns to encode.  If None, all object/category
            columns that remain after type correction are encoded.

        Returns
        -------
        (df_encoded, artifacts_dict, report)
            artifacts_dict maps column names to fitted sklearn encoder objects.
        """
        df = df.copy()
        artifacts: ArtifactMap = {}
        encoded_columns: List[str] = []
        report: Dict[str, Any] = {"method": method, "columns_encoded": []}

        # Identify target columns
        if columns:
            target_cols = [c for c in columns if c in df.columns]
        else:
            target_cols = df.select_dtypes(
                include=["object", "category"]
            ).columns.tolist()

        if not target_cols:
            report["note"] = "No categorical columns found to encode."
            return df, artifacts, report

        if method == "label":
            for col in target_cols:
                le = LabelEncoder()
                # Convert to str to handle mixed types and NaN
                df[col] = df[col].astype(str)
                df[col] = le.fit_transform(df[col])
                artifacts[f"label_encoder_{col}"] = le
                encoded_columns.append(col)
            report["columns_encoded"] = encoded_columns

        elif method == "onehot":
            # One-hot encode each column individually for explainability
            all_new_cols: List[str] = []
            for col in target_cols:
                df[col] = df[col].astype(str).fillna("missing")
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)
                df = pd.concat([df, dummies], axis=1)
                df = df.drop(columns=[col])
                all_new_cols.extend(dummies.columns.tolist())
                # Store mapping as a dict (no sklearn object needed for get_dummies)
                artifacts[f"onehot_categories_{col}"] = dummies.columns.tolist()
                encoded_columns.append(col)
            report["columns_encoded"] = encoded_columns
            report["new_columns_created"] = all_new_cols

        elif method == "ordinal":
            oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            df[target_cols] = df[target_cols].astype(str)
            df[target_cols] = oe.fit_transform(df[target_cols])
            artifacts["ordinal_encoder"] = oe
            report["columns_encoded"] = target_cols

        else:
            raise ValueError(
                f"Unknown encoding method '{method}'. "
                "Choose from: label, onehot, ordinal."
            )

        return df, artifacts, report

    # ──────────────────────────────────────────────────────────────────────────
    # 5. Feature Scaling
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def scale_features(
        df: pd.DataFrame,
        method: str = "standard",
        columns: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, ArtifactMap, Dict[str, Any]]:
        """
        Scales numeric feature columns.

        Parameters
        ----------
        method : str
            'standard'   — StandardScaler  (zero mean, unit variance)
            'minmax'     — MinMaxScaler     (range [0, 1])
            'robust'     — RobustScaler     (median/IQR, outlier-resistant)
            'normalizer' — Normalizer       (row-wise L2 norm)
        columns : list, optional
            Specific numeric columns to scale.  If None, all numeric
            columns are scaled.

        Returns
        -------
        (df_scaled, artifacts_dict, report)
        """
        df = df.copy()
        report: Dict[str, Any] = {"method": method, "columns_scaled": []}

        # Identify numeric columns to scale
        if columns:
            target_cols = [c for c in columns if c in df.columns]
        else:
            target_cols = df.select_dtypes(include=["number"]).columns.tolist()

        # Only scale columns that have numeric non-null values
        target_cols = [
            c for c in target_cols
            if df[c].notna().sum() > 0
        ]

        if not target_cols:
            report["note"] = "No numeric columns found to scale."
            return df, {}, report

        scaler_map = {
            "standard": StandardScaler(),
            "minmax": MinMaxScaler(),
            "robust": RobustScaler(),
            "normalizer": Normalizer(),
        }
        if method not in scaler_map:
            raise ValueError(
                f"Unknown scaling method '{method}'. "
                "Choose from: standard, minmax, robust, normalizer."
            )

        scaler = scaler_map[method]
        # Fill any remaining NaN before scaling
        df[target_cols] = df[target_cols].fillna(df[target_cols].mean())
        df[target_cols] = scaler.fit_transform(df[target_cols])
        artifacts: ArtifactMap = {"scaler": scaler, "scaler_columns": target_cols}
        report["columns_scaled"] = target_cols
        return df, artifacts, report

    # ──────────────────────────────────────────────────────────────────────────
    # 6. Outlier Handling (Optional)
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def handle_outliers(
        df: pd.DataFrame,
        method: str = "iqr",
        action: str = "clip",
        threshold: float = 1.5,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Detects and handles outliers in numeric columns.

        Parameters
        ----------
        method : str
            'iqr'     — Interquartile Range (threshold = IQR multiplier)
            'zscore'  — Z-Score            (threshold = number of std devs)
        action : str
            'remove' — drop outlier rows
            'clip'   — clip values to fence boundaries
            'ignore' — detect only, do not transform
        threshold : float
            IQR multiplier or Z-Score cutoff.
        """
        df = df.copy()
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        report: Dict[str, Any] = {
            "method": method,
            "action": action,
            "threshold": threshold,
            "outlier_counts": {},
            "total_outlier_rows": 0,
        }

        if not numeric_cols:
            report["note"] = "No numeric columns found."
            return df, report

        outlier_mask = pd.Series([False] * len(df), index=df.index)

        for col in numeric_cols:
            col_data = df[col].dropna()
            if len(col_data) < 4:
                continue

            if method == "iqr":
                q1 = col_data.quantile(0.25)
                q3 = col_data.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
            elif method == "zscore":
                mean = col_data.mean()
                std = col_data.std()
                if std == 0:
                    continue
                lower = mean - threshold * std
                upper = mean + threshold * std
            else:
                raise ValueError(
                    f"Unknown outlier method '{method}'. Choose: iqr, zscore."
                )

            col_outliers = (df[col] < lower) | (df[col] > upper)
            report["outlier_counts"][col] = int(col_outliers.sum())
            outlier_mask = outlier_mask | col_outliers

            if action == "clip":
                df[col] = df[col].clip(lower=lower, upper=upper)

        total_outlier_rows = int(outlier_mask.sum())
        report["total_outlier_rows"] = total_outlier_rows

        if action == "remove":
            df = df[~outlier_mask].reset_index(drop=True)
            report["rows_removed"] = total_outlier_rows

        return df, report

    # ──────────────────────────────────────────────────────────────────────────
    # 7. Feature Selection (Optional)
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def select_features(
        df: pd.DataFrame,
        method: str = "variance",
        variance_threshold: float = 0.0,
        correlation_threshold: float = 0.95,
        manual_columns: Optional[List[str]] = None,
        target_column: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Reduces feature dimensionality.

        Parameters
        ----------
        method : str
            'variance'    — VarianceThreshold (removes near-zero-variance cols)
            'correlation' — Removes highly correlated feature pairs (r >= threshold)
            'manual'      — Keeps only columns listed in manual_columns
        variance_threshold : float
            Minimum acceptable variance (for method='variance').
        correlation_threshold : float
            Correlation above which one feature of a pair is dropped.
        manual_columns : list, optional
            Columns to KEEP (required for method='manual').
        target_column : str, optional
            If given, the target column is always preserved regardless of selection.
        """
        df = df.copy()
        cols_before = df.columns.tolist()
        report: Dict[str, Any] = {
            "method": method,
            "columns_before": len(cols_before),
            "columns_removed": [],
        }

        numeric_df = df.select_dtypes(include=["number"])

        if method == "variance":
            if numeric_df.empty:
                report["note"] = "No numeric columns available for variance selection."
                return df, report

            # Fill NaN before VarianceThreshold
            filled = numeric_df.fillna(numeric_df.mean())
            selector = VarianceThreshold(threshold=variance_threshold)
            selector.fit(filled)
            low_var_mask = ~selector.get_support()
            low_var_cols = numeric_df.columns[low_var_mask].tolist()

            # Always keep target column
            if target_column and target_column in low_var_cols:
                low_var_cols.remove(target_column)

            df = df.drop(columns=low_var_cols)
            report["columns_removed"] = low_var_cols
            report["variance_threshold"] = variance_threshold

        elif method == "correlation":
            if numeric_df.empty:
                report["note"] = "No numeric columns for correlation selection."
                return df, report

            filled = numeric_df.fillna(numeric_df.mean())
            corr_matrix = filled.corr().abs()
            upper_tri = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )
            to_drop = [
                col for col in upper_tri.columns
                if any(upper_tri[col] >= correlation_threshold)
                and col != target_column
            ]
            df = df.drop(columns=to_drop, errors="ignore")
            report["columns_removed"] = to_drop
            report["correlation_threshold"] = correlation_threshold

        elif method == "manual":
            if not manual_columns:
                report["note"] = "manual_columns list is empty, no change made."
                return df, report

            keep_cols = [c for c in manual_columns if c in df.columns]
            if target_column and target_column not in keep_cols:
                if target_column in df.columns:
                    keep_cols.append(target_column)

            removed = [c for c in df.columns if c not in keep_cols]
            df = df[keep_cols]
            report["columns_removed"] = removed
            report["manual_columns_kept"] = keep_cols

        else:
            raise ValueError(
                f"Unknown feature selection method '{method}'. "
                "Choose from: variance, correlation, manual."
            )

        report["columns_after"] = len(df.columns)
        return df, report

    # ──────────────────────────────────────────────────────────────────────────
    # 8. Train / Validation / Test Split
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def split_dataset(
        df: pd.DataFrame,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
        stratify_column: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """
        Splits a DataFrame into train / validation / test sets.

        Parameters
        ----------
        stratify_column : str, optional
            Column to stratify on.  Only used if the column exists and
            has low enough cardinality to stratify.

        Returns
        -------
        (train_df, val_df, test_df, split_report)
        """
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.4f}. "
                "Adjust train_ratio / val_ratio / test_ratio."
            )

        n = len(df)
        stratify_col_data = None
        if stratify_column and stratify_column in df.columns:
            n_classes = df[stratify_column].nunique()
            # scikit-learn requires at least 2 samples per class for stratification
            min_class_count = df[stratify_column].value_counts().min()
            if n_classes >= 2 and min_class_count >= 2:
                stratify_col_data = df[stratify_column]

        # First split: (train+val) vs test
        test_frac = test_ratio
        train_val, test_df = train_test_split(
            df,
            test_size=test_frac,
            random_state=random_seed,
            stratify=stratify_col_data,
        )

        # Second split: train vs val (from train_val)
        val_frac_of_trainval = val_ratio / (train_ratio + val_ratio)
        stratify_trainval = None
        if stratify_col_data is not None:
            stratify_trainval = train_val[stratify_column]
            min_cls = stratify_trainval.value_counts().min()
            if min_cls < 2:
                stratify_trainval = None

        train_df, val_df = train_test_split(
            train_val,
            test_size=val_frac_of_trainval,
            random_state=random_seed,
            stratify=stratify_trainval,
        )

        report = {
            "total_rows": n,
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "train_ratio": round(len(train_df) / n, 4),
            "val_ratio": round(len(val_df) / n, 4),
            "test_ratio": round(len(test_df) / n, 4),
            "random_seed": random_seed,
            "stratified": stratify_col_data is not None,
            "stratify_column": stratify_column,
        }
        return (
            train_df.reset_index(drop=True),
            val_df.reset_index(drop=True),
            test_df.reset_index(drop=True),
            report,
        )
