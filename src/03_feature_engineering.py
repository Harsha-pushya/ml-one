"""
STAGE 3: FEATURE ENGINEERING
Reads: data/processed/X_train.joblib, X_test.joblib, y_train.joblib, y_test.joblib
Writes: data/processed/X_train_fe.joblib, X_test_fe.joblib, results/engineered_feature_report.csv
What it does: creates six interpretable clinical features and reports their correlation with the label.
Also reads original rows/missing counts and saves training-only engineering statistics.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"


def engineer_features(raw, missing_count):
    """Calculate row-local formulas in original units, with safe division by zero."""
    result = pd.DataFrame(index=raw.index)
    if {"HR", "QRS_amplitude"}.issubset(raw.columns):
        # Exploratory rate/amplitude interaction; not the clinical rate-pressure product.
        result["rate_pressure_product"] = raw.HR * raw.QRS_amplitude
    if {"QTc", "QT_interval"}.issubset(raw.columns):
        # Repolarization timing ratio; this is not a validated diagnostic cutoff.
        result["qtc_ratio"] = raw.QTc / raw.QT_interval.replace(0, np.nan)
    if {"PR_interval", "QRS_duration"}.issubset(raw.columns):
        # Compare AV conduction timing with ventricular conduction duration.
        result["pr_to_qrs_ratio"] = raw.PR_interval / raw.QRS_duration.replace(0, np.nan)
    if "ST_duration" in raw.columns:
        # ST duration magnitude; duration is not ST voltage deviation or an ischemia test.
        result["st_deviation_abs"] = raw.ST_duration.abs()
    if {"T_amplitude", "QRS_amplitude"}.issubset(raw.columns):
        # Compare repolarization amplitude with ventricular depolarization amplitude.
        result["amplitude_ratio"] = raw.T_amplitude / raw.QRS_amplitude.replace(0, np.nan)
    # Original missing measurements are a data quality flag.
    result["missing_count"] = missing_count
    return result.replace([np.inf, -np.inf], np.nan)


def apply_features(scaled, raw, missing_count, stats):
    """Reuse the saved training schema and medians for test rows or the local app."""
    extra = engineer_features(raw, missing_count)
    extra = extra.reindex(columns=stats["medians"].index).fillna(stats["medians"])
    if not isinstance(scaled, pd.DataFrame):
        base_columns = [name for name in stats["columns"] if name not in stats["medians"].index]
        scaled = pd.DataFrame(np.asarray(scaled), index=raw.index, columns=base_columns)
    result = pd.concat([scaled, extra], axis=1)
    missing = [name for name in stats["columns"] if name not in result.columns]
    if missing:
        raise ValueError("Engineered schema is missing columns: " + ", ".join(missing))
    return result[stats["columns"]]


if __name__ == "__main__":
    print("\n================ STAGE 3: FEATURE ENGINEERING ================", flush=True)
    X_train = joblib.load(DATA / "X_train.joblib")
    X_test = joblib.load(DATA / "X_test.joblib")
    raw_train = joblib.load(DATA / "X_train_raw.joblib")
    raw_test = joblib.load(DATA / "X_test_raw.joblib")
    y_train = joblib.load(DATA / "y_train.joblib")
    missing_train = joblib.load(DATA / "missing_train.joblib")
    missing_test = joblib.load(DATA / "missing_test.joblib")
    extra = engineer_features(raw_train, missing_train)
    medians = extra.median().dropna()
    print("Entirely missing engineered columns removed:", extra.columns.difference(medians.index).tolist())
    # New formulas need their own training medians; base-column medians have different units.
    stats = {"medians": medians, "columns": X_train.columns.tolist() + medians.index.tolist(),
             "raw_columns": raw_train.columns.tolist()}
    train = apply_features(X_train, raw_train, missing_train, stats)
    test = apply_features(X_test, raw_test, missing_test, stats)
    joblib.dump(stats, DATA / "feature_engineering_stats.joblib")
    joblib.dump(train, DATA / "X_train_fe.joblib")
    joblib.dump(test, DATA / "X_test_fe.joblib")
    joblib.dump(train.median(), DATA / "model_medians.joblib")
    # CV must fit imputation within each fold, so keep the row-local unfilled table too.
    cv_raw = pd.concat([raw_train[X_train.columns], extra[medians.index]], axis=1)
    joblib.dump(cv_raw, DATA / "X_train_cv.joblib")
    report = []
    for name in medians.index:
        correlation = float("nan")
        if train[name].nunique() > 1:
            correlation = train[name].corr(y_train)
        report.append({"feature": name, "correlation_with_label": correlation})
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    pd.DataFrame(report).to_csv(results / "engineered_feature_report.csv", index=False)
    print("Created features:", medians.index.tolist())
    print(pd.DataFrame(report).to_string(index=False))
