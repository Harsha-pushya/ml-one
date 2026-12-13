"""
STAGE 2: PREPROCESS
Reads: data/processed/meeti_features.csv
Writes: data/processed/X_train.joblib, X_test.joblib, y_train.joblib, y_test.joblib, train_medians.joblib
What it does: splits by patient, imputes missing values with training medians, scales features.
Also saves the scaler, original rows, patient groups, and original missing counts.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"


if __name__ == "__main__":
    print("\n================ STAGE 2: PREPROCESS ================", flush=True)
    frame = pd.read_csv(DATA / "meeti_features.csv", dtype={"subject_id": str})
    if frame.label.nunique() != 2:
        raise ValueError("Both label classes are required. Audit the report-label rule.")
    X = frame.drop(columns=["subject_id", "label"]).select_dtypes(include="number")
    X = X.replace([np.inf, -np.inf], np.nan)
    y = frame.label.astype(int)
    groups = frame.subject_id
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_index, test_index = next(splitter.split(X, y, groups=groups))
    X_train_raw, X_test_raw = X.iloc[train_index].copy(), X.iloc[test_index].copy()
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("The fixed patient split does not contain both classes on each side.")
    assert set(groups.iloc[train_index]).isdisjoint(set(groups.iloc[test_index]))
    # Count missing values now, before any imputation or column removal.
    joblib.dump(X_train_raw.isna().sum(axis=1), DATA / "missing_train.joblib")
    joblib.dump(X_test_raw.isna().sum(axis=1), DATA / "missing_test.joblib")
    medians = X_train_raw.median()
    dropped = medians[medians.isna()].index.tolist()
    print("Columns unavailable in training, excluded from models:", dropped)
    medians = medians.dropna()
    if medians.empty:
        raise ValueError("No usable numeric features in the training patients.")
    scaler = StandardScaler().set_output(transform="pandas")
    X_train = scaler.fit_transform(X_train_raw[medians.index].fillna(medians))
    X_test = scaler.transform(X_test_raw[medians.index].fillna(medians))
    artifacts = {
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "train_medians": medians, "scaler": scaler,
        "X_train_raw": X_train_raw, "X_test_raw": X_test_raw,
        "groups_train": groups.iloc[train_index], "groups_test": groups.iloc[test_index],
    }
    for name, value in artifacts.items():
        joblib.dump(value, DATA / f"{name}.joblib")
    print(f"Train: {X_train.shape}; test: {X_test.shape}; patient overlap: 0")
    print("Train class balance:\n", y_train.value_counts().sort_index())
    print("Test class balance:\n", y_test.value_counts().sort_index())
