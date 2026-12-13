"""
STAGE 8: EVALUATE
Reads: results/trajectory_features.csv, results/probe_results.csv
Writes: results/trajectory_id.png, trajectory_ood.png, auroc_bar.png
What it does: produces the key figures that test trajectory instability under distribution shift.
Also reads the stored curves and reports base-model discrimination on the full four test sets.
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def plot_curves(curves, scenario, filename):
    """Plot the first 20 seeded sample IDs in each model without selecting their shape."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for axis, name in zip(axes, ["rf", "xgb"]):
        data = curves[(curves.test_set == scenario) & (curves.model == name)]
        sample_ids = data.sample_index.drop_duplicates().head(20)
        for sample_id in sample_ids:
            curve = data[data.sample_index == sample_id].sort_values("tree_count")
            axis.plot(curve.tree_count, curve.probability, alpha=0.5, linewidth=1)
        axis.set_title(f"{name.upper()}: {scenario} ({len(sample_ids)} curves)")
        axis.set_xlabel("Trees included in prediction")
        axis.set_ylabel("P(class 1)")
        axis.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print("\n================ STAGE 8: EVALUATE ================", flush=True)
    features = pd.read_csv(RESULTS / "trajectory_features.csv")
    probes = pd.read_csv(RESULTS / "probe_results.csv")
    curves = pd.read_csv(RESULTS / "trajectory_curves.csv")
    plot_curves(curves, "test_id", "trajectory_id.png")
    plot_curves(curves, "test_subgroup", "trajectory_ood.png")
    bars = probes[probes.scenario != "all_ood"].copy()
    labels = bars.model.str.upper() + " / " + bars.scenario.str.replace("test_", "", regex=False)
    bars = bars.set_index(labels)[["baseline_auroc", "full_auroc"]]
    axis = bars.plot.bar(figsize=(11, 5), ylim=(0, 1), rot=25)
    axis.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axis.set_ylabel("Held-out OOD AUROC")
    axis.set_xlabel("Scenario and base model")
    axis.set_title("Final probability alone vs probability + trajectory features")
    axis.figure.tight_layout()
    axis.figure.savefig(RESULTS / "auroc_bar.png", dpi=150)
    plt.close(axis.figure)
    scores = []
    for name in ["rf", "xgb"]:
        model = joblib.load(ROOT / "models" / f"{name}.joblib")
        for scenario in ["test_id", "test_subgroup", "test_missing", "test_noise"]:
            payload = joblib.load(ROOT / "data/processed" / f"{scenario}.joblib")
            probability = model.predict_proba(payload["X"])[:, 1]
            y = payload["y"]
            auroc, auprc = float("nan"), float("nan")
            if y.nunique() == 2:
                auroc = roc_auc_score(y, probability)
                auprc = average_precision_score(y, probability)
            scores.append({"model": name, "scenario": scenario, "rows": len(y),
                           "auroc": auroc, "auprc": auprc,
                           "error_rate": ((probability >= 0.5).astype(int) != y).mean()})
    pd.DataFrame(scores).to_csv(RESULTS / "base_model_results.csv", index=False)
    print(pd.DataFrame(scores).to_string(index=False))
    print("Trajectory summaries (sampled only for the audit):")
    print(features.groupby(["model", "test_set"])[["stopping_depth", "volatility"]].mean())
    if {"baseline_fpr95", "full_fpr95"}.issubset(probes.columns):
        print("Held-out probe FPR at 95% OOD recall:")
        print(probes[["model", "scenario", "baseline_fpr95", "full_fpr95", "delta"]].to_string(index=False))
    print((RESULTS / "conclusion.txt").read_text().strip())
