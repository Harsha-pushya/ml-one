"""
STAGE 7: TRAIN PROBE
Reads: results/trajectory_features.csv
Writes: models/probe_rf.joblib, models/probe_xgb.joblib, results/probe_results.csv
What it does: trains two logistic regression probes (baseline and full) and evaluates them per scenario and per model.
Also saves patient split assignments, app thresholds, and a conclusion derived from the results.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROBE_FEATURES = ["max_prob", "stopping_depth", "volatility"]


def make_probe():
    """Fit scaling inside each logistic probe using only its training patients."""
    return make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=1000))


def fpr_at_recall(y_true, scores, recall=0.95):
    """False positive rate at the requested OOD recall, or NaN if that recall is unreachable."""
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, scores)
    hits = true_positive_rate >= recall
    return float(false_positive_rate[hits][0]) if hits.any() else float("nan")


def evaluate_probes(held_out, baseline, full, name):
    """Compare each shifted scenario with clean records from held-out patients."""
    results = []
    for scenario in ["all_ood", "test_subgroup", "test_missing", "test_noise"]:
        data = held_out.copy()
        if scenario != "all_ood":
            data = data[data.test_set.isin(["test_id", scenario])]
        if scenario == "test_subgroup":
            # Do not count identical subgroup records as the clean comparator too.
            data = data[~((data.test_set == "test_id") & data.is_subgroup)]
        target = (data.test_set != "test_id").astype(int)
        baseline_auc = full_auc = baseline_fpr = full_fpr = float("nan")
        status = "Both classes required"
        if target.nunique() == 2:
            baseline_scores = baseline.predict_proba(data[["max_prob"]])[:, 1]
            full_scores = full.predict_proba(data[PROBE_FEATURES])[:, 1]
            baseline_auc = roc_auc_score(target, baseline_scores)
            full_auc = roc_auc_score(target, full_scores)
            baseline_fpr = fpr_at_recall(target, baseline_scores)
            full_fpr = fpr_at_recall(target, full_scores)
            status = "ok"
        results.append({"scenario": scenario, "model": name, "baseline_auroc": baseline_auc,
                        "full_auroc": full_auc, "delta": full_auc - baseline_auc,
                        "baseline_fpr95": baseline_fpr, "full_fpr95": full_fpr,
                        "n_id": int((target == 0).sum()), "n_ood": int((target == 1).sum()),
                        "status": status})
    return results


def write_conclusion(results):
    """Describe observed differences without inventing a universal reliability claim."""
    comparisons = results[(results.scenario != "all_ood") & (results.status == "ok")]
    if comparisons.empty:
        conclusion = "There were too few held-out classes to evaluate scenario-level shift detection."
    else:
        improved = int((comparisons.delta > 0).sum())
        conclusion = (f"Trajectory features improved held-out OOD AUROC in {improved} of "
                      f"{len(comparisons)} model/scenario comparisons; this measures shift "
                      "detection, not whether an individual prediction is correct.")
    (RESULTS / "conclusion.txt").write_text(conclusion + "\n")
    print(conclusion)


if __name__ == "__main__":
    print("\n================ STAGE 7: TRAIN PROBE ================", flush=True)
    table = pd.read_csv(RESULTS / "trajectory_features.csv", dtype={"subject_id": str})
    table["is_subgroup"] = table["is_subgroup"].astype(str).str.lower().isin(["true", "1"])
    patients = table.subject_id.drop_duplicates().reset_index(drop=True)
    split = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_rows, evaluation_rows = next(split.split(patients, groups=patients))
    train_patients, evaluation_patients = patients.iloc[train_rows], patients.iloc[evaluation_rows]
    assert set(train_patients).isdisjoint(set(evaluation_patients))
    table["partition"] = "evaluation"
    table.loc[table.subject_id.isin(train_patients), "partition"] = "train"
    table[["model", "test_set", "sample_index", "subject_id", "partition"]].to_csv(
        RESULTS / "probe_split.csv", index=False)
    short_table = pd.read_csv(RESULTS / "short_trajectory_features.csv")
    results, thresholds = [], {}
    for name in ["rf", "xgb"]:
        data = table[table.model == name]
        train = data[data.partition == "train"]
        held_out = data[data.partition == "evaluation"]
        target = (train.test_set != "test_id").astype(int)
        if target.nunique() != 2:
            raise ValueError(f"{name}: both clean and OOD samples are required to train the probe.")
        baseline, full = make_probe(), make_probe()
        baseline.fit(train[["max_prob"]], target)
        full.fit(train[PROBE_FEATURES], target)
        joblib.dump({"baseline": baseline, "full": full, "features": PROBE_FEATURES},
                    ROOT / "models" / f"probe_{name}.joblib")
        results.extend(evaluate_probes(held_out, baseline, full, name))
        calibration_ids = train.loc[train.test_set == "test_id", "sample_index"]
        calibration = short_table[(short_table.model == name) & short_table.sample_index.isin(calibration_ids)]
        if calibration.empty:
            raise ValueError("No clean probe-training patients available for app thresholds.")
        # Match the app's 100-tree grid; never use evaluation patients to set thresholds.
        thresholds[name] = {"volatility": float(calibration.volatility.quantile(0.95)),
                            "stopping_depth": float(calibration.stopping_depth.quantile(0.95)),
                            "calibration_rows": len(calibration), "tree_counts": [10, 20, 30, 50, 100]}
        print(f"{name}: probe train {len(train)}, held-out {len(held_out)}; patient overlap: 0")
    joblib.dump(thresholds, ROOT / "models/audit_thresholds.joblib")
    result_table = pd.DataFrame(results)
    result_table.to_csv(RESULTS / "probe_results.csv", index=False)
    print(result_table.to_string(index=False))
    write_conclusion(result_table)
