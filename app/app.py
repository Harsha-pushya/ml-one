"""
APP: TrustAudit interactive demo
Reads: fitted models, saved preprocessing artifacts, audit thresholds, and result tables.
Writes: predictions and trajectory figures to the local Streamlit page only.
What it does: accepts ECG features and shows the class prediction plus a reliability warning.
"""

from pathlib import Path
import importlib
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
engineering = importlib.import_module("src.03_feature_engineering")
trajectory = importlib.import_module("src.06_trajectory")
DATA = ROOT / "data/processed"
LOGO = ROOT / "app/assets/logo.png"
FAVICON = ROOT / "app/assets/favicon.png"
PROBE_FEATURES = ["max_prob", "stopping_depth", "volatility"]
FEATURE_LABELS = {
    "HR": "Heart rate",
    "RR1": "RR interval 1",
    "RR2": "RR interval 2",
    "P_amplitude": "P-wave amplitude",
    "P_duration": "P-wave duration",
    "PR_interval": "PR interval",
    "QRS_amplitude": "QRS amplitude",
    "QRS_duration": "QRS duration",
    "T_amplitude": "T-wave amplitude",
    "T_duration": "T-wave duration",
    "ST_duration": "ST duration",
    "ST_form": "ST form",
    "QT_interval": "QT interval",
    "QTc": "QTc",
    "rate_pressure_product": "HR × QRS amplitude",
    "qtc_ratio": "QTc / QT",
    "pr_to_qrs_ratio": "PR / QRS duration",
    "st_deviation_abs": "|ST duration|",
    "amplitude_ratio": "T / QRS amplitude",
    "missing_count": "Missing measurement count",
}
REQUIRED = [
    "models/rf.joblib", "models/xgb.joblib", "models/audit_thresholds.joblib",
    "models/probe_rf.joblib", "models/probe_xgb.joblib",
    "data/processed/train_medians.joblib", "data/processed/scaler.joblib",
    "data/processed/feature_engineering_stats.joblib", "data/processed/model_medians.joblib",
    "results/pipeline_complete.txt", "results/dataset_summary.json",
]

ICON = FAVICON if FAVICON.is_file() else (LOGO if LOGO.is_file() else None)
st.set_page_config(
    page_title="TrustAudit",
    page_icon=str(ICON) if ICON else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


def missing_artifacts():
    """Return required training files that are not present on disk."""
    return [name for name in REQUIRED if not (ROOT / name).is_file()]


@st.cache_resource
def load_artifacts():
    """Load models and preprocessing artifacts once per process."""
    print("\n================ APP: TRUSTAUDIT DEMO ================", flush=True)
    return {
        "dataset": json.loads((ROOT / "results/dataset_summary.json").read_text()),
        "rf": joblib.load(ROOT / "models/rf.joblib"),
        "xgb": joblib.load(ROOT / "models/xgb.joblib"),
        "probes": {"rf": joblib.load(ROOT / "models/probe_rf.joblib"),
                   "xgb": joblib.load(ROOT / "models/probe_xgb.joblib")},
        "thresholds": joblib.load(ROOT / "models/audit_thresholds.joblib"),
        "medians": joblib.load(DATA / "train_medians.joblib"),
        "scaler": joblib.load(DATA / "scaler.joblib"),
        "stats": joblib.load(DATA / "feature_engineering_stats.joblib"),
        "defaults": joblib.load(DATA / "model_medians.joblib"),
        "conclusion": (ROOT / "results/conclusion.txt").read_text().strip()
        if (ROOT / "results/conclusion.txt").is_file() else "",
    }


def prepare_input(values, medians, scaler, stats):
    """Impute unentered measurements and apply the same transformations as training."""
    raw = pd.DataFrame(np.nan, index=[0], columns=stats["raw_columns"])
    for name, value in values.items():
        if name in raw.columns and value is not None and np.isfinite(value):
            raw.loc[0, name] = float(value)
    missing_count = raw.isna().sum(axis=1)
    base = list(scaler.feature_names_in_)
    scaled = scaler.transform(raw[base].fillna(medians.reindex(base)))
    X = engineering.apply_features(scaled, raw, missing_count, stats)
    for name, value in values.items():
        if name in stats["medians"].index and value is not None and np.isfinite(value):
            X.loc[0, name] = float(value)
    return X


def plot_curve(curve):
    """Draw the short-grid P(class 1) trajectory on the dark app theme."""
    fig, axis = plt.subplots(figsize=(6.2, 2.7), facecolor="#161B22")
    axis.set_facecolor("#161B22")
    axis.plot(curve.index, curve.values, marker="o", color="#C9A227")
    axis.set(xlabel="Trees included", ylabel="P(class 1)", ylim=(0, 1))
    axis.tick_params(colors="#E6EDF3")
    axis.xaxis.label.set_color("#E6EDF3")
    axis.yaxis.label.set_color("#E6EDF3")
    for spine in axis.spines.values():
        spine.set_color("#30363D")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def display_audit(name, model, probe, X, thresholds):
    """Display the full prediction, probe score, and short-grid instability warning."""
    probability = float(model.predict_proba(X)[0, 1])
    confidence = max(probability, 1 - probability)
    predicted = int(probability >= 0.5)
    audit = trajectory.record_trajectory(model, X, [10, 20, 30, 50, 100])
    full_grid = list(range(10, min(500, model.n_estimators) + 1, 10))
    full = trajectory.record_trajectory(model, X, full_grid)
    depth, volatility = int(audit.iloc[0].stopping_depth), float(audit.iloc[0].volatility)
    limits = thresholds[name]
    reliable = volatility <= limits["volatility"] and depth <= limits["stopping_depth"]
    ood = float(probe["full"].predict_proba(full[PROBE_FEATURES])[0, 1])
    st.markdown(f"### {'Random Forest' if name == 'rf' else 'XGBoost'}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted class", f"Class {predicted}", help="0 = report contains 'normal'; 1 otherwise.")
    c2.metric("Confidence", f"{confidence:.1%}", help="max(p, 1-p) from 500 trees; not calibrated accuracy.")
    c3.metric("Probe P(OOD)", f"{ood:.1%}", help="Stage 7 logistic probe on the 10–500 tree trajectory.")
    st.caption(f"Full 500-tree P(class 1): {probability:.3f}")
    if reliable:
        st.success("RELIABLE — short-grid trajectory is within the clean calibration limits.")
    else:
        st.error("UNRELIABLE — recommend manual review. Trajectory is outside clean calibration limits.")
    st.write(f"Stopping depth: {depth}  ·  Volatility: {volatility:.6f}")
    st.caption(f"Heuristic limits: depth ≤ {limits['stopping_depth']:.1f}, "
               f"volatility ≤ {limits['volatility']:.6f}. Green does not guarantee correctness.")
    plot_curve(audit.attrs["curves"].iloc[0])


def render_results():
    """Show measured pipeline tables and figures when they were packaged with the app."""
    for filename, title in [
        ("results/cv_results.csv", "Patient-separated cross-validation"),
        ("results/base_model_results.csv", "Base-model scores by scenario"),
        ("results/probe_results.csv", "OOD probe AUROC and FPR at 95% recall"),
    ]:
        path = ROOT / filename
        if path.is_file():
            st.subheader(title)
            st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)
    cols = st.columns(3)
    for column, filename in zip(cols, ["trajectory_id.png", "trajectory_ood.png", "auroc_bar.png"]):
        path = ROOT / "results" / filename
        if path.is_file():
            column.image(str(path), caption=filename, use_container_width=True)


if LOGO.is_file():
    st.logo(str(LOGO), size="large")
left, right = st.columns([1, 5])
if LOGO.is_file():
    left.image(str(LOGO), width=120)
right.markdown("# TrustAudit")
right.markdown("**Reliability auditing of tree ensembles under distribution shift**")
right.caption("Course 22AIE304 · Classical machine learning · ECG tabular demo")
st.write("A model can stay confident when a new hospital or ECG machine changes its inputs. "
         "TrustAudit inspects how Random Forest and XGBoost probabilities change as trees are added, "
         "looking for a warning that the final confidence alone might hide.")
st.caption("Course demonstration using weak report-derived labels. The badge is an instability "
           "heuristic, not a clinical safety decision or a probability of being correct.")

missing = missing_artifacts()
if missing:
    st.error("Training artifacts are unavailable. Place MEETI studies in data/raw/meeti/ "
             "and run `make pipeline-subset` for a reduced dataset, or `make pipeline` "
             "for the complete release. Source: https://huggingface.co/datasets/PKUDigitalHealth/MEETI")
    st.write("Missing files:", missing)
    st.stop()

artifacts = load_artifacts()
dataset = artifacts["dataset"]
if LOGO.is_file():
    st.sidebar.image(str(LOGO), use_container_width=True)
st.sidebar.markdown("## TrustAudit")
st.sidebar.write(f"**Dataset:** {dataset['scope']}")
st.sidebar.write(f"{dataset['retained_records']:,} usable records from "
                 f"{dataset['retained_patients']:,} patients before the train/test split.")
if artifacts["conclusion"]:
    st.sidebar.info(artifacts["conclusion"])
st.sidebar.markdown("**Team**")
st.sidebar.write("Harsha B · AM.SC.U4AIE25106")
st.sidebar.write("Tulasi Krishna · AM.SC.U4AIE25137")
st.sidebar.write("Kishore Raju · AM.SC.U4AIE25114")
st.sidebar.caption("Not a medical device. Labels come from a substring rule on the original report.")

audit_tab, results_tab, about_tab = st.tabs(["Predict and audit", "Measured results", "About"])
rf, xgb = artifacts["rf"], artifacts["xgb"]
importance = pd.Series(rf.feature_importances_, index=rf.feature_names_in_)
selected = importance.sort_values(ascending=False).head(8).index
medians, defaults = artifacts["medians"], artifacts["defaults"]

with audit_tab:
    st.write("Enter the eight model features with the highest Random Forest importance. "
             "Measurements use original dataset units; ratios use their named formulas. "
             "Unentered measurements use training medians. An entered engineered value overrides its formula.")
    st.caption("Class 0: original report contains 'normal'; class 1: it does not. "
               "This literal substring rule also matches 'abnormal' and is not a clinical diagnosis.")
    values = {}
    columns = st.columns(2)
    for index, name in enumerate(selected):
        default = float(medians[name] if name in medians else defaults[name])
        values[name] = columns[index % 2].number_input(
            FEATURE_LABELS.get(name, name), value=default, format="%.5f", key=f"feat_{name}",
            help=name)
    if st.button("Predict and Audit", type="primary"):
        X = prepare_input(values, medians, artifacts["scaler"], artifacts["stats"])
        left_col, right_col = st.columns(2)
        with left_col:
            display_audit("rf", rf, artifacts["probes"]["rf"], X, artifacts["thresholds"])
        with right_col:
            display_audit("xgb", xgb, artifacts["probes"]["xgb"], X, artifacts["thresholds"])

with results_tab:
    render_results()

with about_tab:
    st.markdown(
        """
        TrustAudit is a classical ML reliability layer for Random Forest and XGBoost on MEETI
        beat-level ECG parameters. It does not replace the ECG classifier. It reports when the
        inference trajectory looks unlike clean in-distribution cases.

        **Method:** stopping depth and prediction volatility from tree prefixes, compared with
        a probability-only logistic probe. Evaluation uses AUROC and false positive rate at 95%
        OOD recall.

        **Limitation:** this demo is a course project, not a clinically validated monitor.
        """
    )
