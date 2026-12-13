"""
STAGE 5: BUILD OOD TEST SETS
Reads: data/processed/test_set.joblib
Writes: data/processed/test_id.joblib, test_subgroup.joblib, test_missing.joblib, test_noise.joblib
What it does: creates one clean control set and three out-of-distribution sets.
Also reads training medians, scaler, and engineered medians to preserve feature units.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"


if __name__ == "__main__":
    print("\n================ STAGE 5: BUILD OOD TEST SETS ================", flush=True)
    test = joblib.load(DATA / "test_set.joblib")
    X, raw = test["X"], test["raw"]
    age_column = None
    for name in ["age", "patient_age", "Age"]:
        if name in raw and raw[name].notna().any():
            age_column = name
            break
    if age_column is not None:
        subgroup = raw[age_column] >= 75
        description = f"Observed {age_column} >= 75 (original years, no age imputation)"
        if not subgroup.any():
            subgroup = raw[age_column] >= raw[age_column].quantile(0.8)
            description = "No age >=75 observed; oldest observed 20% (including cutoff ties)"
    else:
        # This is a heart-rate proxy for subgroup shift, not evidence of an age shift.
        if "HR" not in raw or raw.HR.notna().sum() == 0:
            raise ValueError("Subgroup construction needs observed age or heart rate.")
        subgroup = raw.HR >= raw.HR.quantile(0.8)
        description = "Age unavailable: highest observed HR 20% proxy (including cutoff ties)"
    print("Subgroup rule:", description)
    (ROOT / "results/subgroup_definition.txt").write_text(description + "\n")
    if subgroup.all():
        raise ValueError("The subgroup equals the entire test set; no comparison is possible.")
    medians = joblib.load(DATA / "train_medians.joblib")
    scaler = joblib.load(DATA / "scaler.joblib")
    fill_values = scaler.transform(medians.to_frame().T).iloc[0]
    extra = joblib.load(DATA / "feature_engineering_stats.joblib")["medians"]
    fill_values = pd.concat([fill_values, extra]).reindex(X.columns)
    if fill_values.isna().any():
        raise ValueError("Missing a training imputation value in model feature units.")
    random = np.random.RandomState(42)
    mask = pd.DataFrame(random.choice([True, False], size=X.shape, p=[0.25, 0.75]),
                        index=X.index, columns=X.columns)
    missing = X.mask(mask).fillna(fill_values)
    noise = X.copy()
    for column in X.columns:
        # Test-set standard deviation defines the requested stress scenario only.
        noise[column] = X[column] + random.normal(0, 0.1 * X[column].std(), len(X))
    sets = {"test_id": X, "test_subgroup": X.loc[subgroup],
            "test_missing": missing, "test_noise": noise}
    for name, features in sets.items():
        payload = {"X": features, "y": test["y"].loc[features.index],
                   "subject_id": test["subject_id"].loc[features.index],
                   "is_subgroup": subgroup.loc[features.index]}
        joblib.dump(payload, DATA / f"{name}.joblib")
        print(f"{name}: {len(features):,} rows")
    print(f"Missingness mask: {mask.to_numpy().mean():.2%} of model feature cells.")
