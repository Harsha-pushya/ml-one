"""
STAGE 6: TRAJECTORY FEATURES
Reads: models/rf.joblib, models/xgb.joblib, and the four test sets from Stage 5
Writes: results/trajectory_features.csv
What it does: records the prediction curve for each sample and extracts stopping depth and volatility.
Also saves trajectory_curves.csv and short-grid audit calibration features for the app.
"""

from pathlib import Path
import copy

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"


def prefix_probability(model, X, count):
    """P(class 1) from the first `count` trees without mutating the fitted model."""
    if isinstance(model, RandomForestClassifier):
        prefix = copy.copy(model)
        prefix.n_estimators = count
        prefix.estimators_ = model.estimators_[:count]
        return prefix.predict_proba(X)[:, 1]
    return model.predict_proba(X, iteration_range=(0, count))[:, 1]


def record_trajectory(model, X, tree_counts):
    """Measure P(class 1) for tree prefixes and keep the fitted ensemble unchanged."""
    if not tree_counts or sorted(set(tree_counts)) != list(tree_counts):
        raise ValueError("tree_counts must be nonempty, unique, and increasing.")
    if tree_counts[0] < 1 or tree_counts[-1] > model.n_estimators:
        raise ValueError("tree_counts must be within the fitted ensemble size.")
    curves = pd.DataFrame(index=X.index)
    for count in tree_counts:
        curves[count] = prefix_probability(model, X, count)
    rows = []
    for sample_index, curve in curves.iterrows():
        final = curve.iloc[-1]
        stopping_depth = tree_counts[-1]
        for count in tree_counts:
            if abs(curve[count] - final) < 0.01:
                stopping_depth = count
                break
        rows.append({"sample_index": sample_index, "stopping_depth": stopping_depth,
                     "volatility": np.var(curve.tolist()), "max_prob": final})
    result = pd.DataFrame(rows)
    result.attrs["curves"] = curves
    return result


if __name__ == "__main__":
    print("\n================ STAGE 6: TRAJECTORY FEATURES ================", flush=True)
    summaries, all_curves, short_features = [], [], []
    tree_counts = list(range(10, 501, 10))
    clean = joblib.load(DATA / "test_id.joblib")
    # This is the only sampling stage; loading, training, and test sets use every row.
    paired_index = clean["X"].sample(n=min(500, len(clean["X"])), random_state=42).index
    for name in ["rf", "xgb"]:
        model = joblib.load(ROOT / "models" / f"{name}.joblib")
        for scenario in ["test_id", "test_subgroup", "test_missing", "test_noise"]:
            payload = joblib.load(DATA / f"{scenario}.joblib")
            X = payload["X"]
            if scenario == "test_subgroup":
                X = X.sample(n=min(500, len(X)), random_state=42)
            else:
                X = X.loc[paired_index]
            if X.empty:
                raise ValueError(f"No rows available for {scenario}.")
            print(f"{name} / {scenario}: {len(X)} rows, {len(tree_counts)} prefixes", flush=True)
            features = record_trajectory(model, X, tree_counts)
            curves = features.attrs.pop("curves")
            features["test_set"], features["model"] = scenario, name
            features["label"] = features.sample_index.map(payload["y"])
            features["subject_id"] = features.sample_index.map(payload["subject_id"])
            features["is_subgroup"] = features.sample_index.map(payload["is_subgroup"])
            summaries.append(features)
            curves.index.name = "sample_index"
            curves = curves.reset_index().melt(id_vars="sample_index", var_name="tree_count",
                                                value_name="probability")
            curves["test_set"], curves["model"] = scenario, name
            all_curves.append(curves)
            if scenario == "test_id":
                short = record_trajectory(model, X, [10, 20, 30, 50, 100])
                short.attrs.clear()
                short["model"] = name
                short_features.append(short)
    table = pd.concat(summaries, ignore_index=True)
    table.to_csv(ROOT / "results/trajectory_features.csv", index=False)
    pd.concat(all_curves, ignore_index=True).to_csv(ROOT / "results/trajectory_curves.csv", index=False)
    pd.concat(short_features, ignore_index=True).to_csv(ROOT / "results/short_trajectory_features.csv", index=False)
    print(table.groupby(["model", "test_set"])[["stopping_depth", "volatility"]].mean())
    print("Differences are observations; distribution shift need not make curves less stable.")
