"""
RUNNER: Executes all eight ML stages in order using the active virtual environment.
Reads: src/01_load_data.py through src/08_evaluate.py and raw MEETI data.
Writes: stage outputs in data/processed/, models/, results/, and a completion marker.
Use --allow-subset only for an intentional user-provided reduced dataset.
"""

from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = [
    ("DATA LOADING", "01_load_data.py"),
    ("PREPROCESSING", "02_preprocess.py"),
    ("FEATURE ENGINEERING", "03_feature_engineering.py"),
    ("MODEL TRAINING", "04_train_models.py"),
    ("OOD SET CONSTRUCTION", "05_make_ood_sets.py"),
    ("TRAJECTORY FEATURE EXTRACTION", "06_trajectory.py"),
    ("PROBE TRAINING", "07_train_probe.py"),
    ("EVALUATION", "08_evaluate.py"),
]
EXPECTED_OUTPUTS = [
    "data/processed/meeti_features.csv", "data/processed/X_train_fe.joblib",
    "data/processed/X_test_fe.joblib", "data/processed/y_train.joblib",
    "data/processed/y_test.joblib", "data/processed/test_id.joblib",
    "data/processed/test_subgroup.joblib", "data/processed/test_missing.joblib",
    "data/processed/test_noise.joblib", "models/rf.joblib", "models/xgb.joblib",
    "models/probe_rf.joblib", "models/probe_xgb.joblib", "models/audit_thresholds.joblib",
    "results/trajectory_features.csv", "results/trajectory_curves.csv",
    "results/probe_results.csv", "results/trajectory_id.png", "results/trajectory_ood.png",
    "results/auroc_bar.png", "results/cv_results.csv", "results/base_model_results.csv",
    "results/engineered_feature_report.csv",
    "results/dataset_summary.json",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all eight TrustAudit stages.")
    parser.add_argument("--allow-subset", action="store_true", help="Train on all supplied subset records.")
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        sys.exit("Activate the project environment first: source venv/bin/activate")
    # Sequential subprocesses keep each stage easy to run alone; no parallel workers.
    for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[variable] = "1"
    for directory in ["data/processed", "models", "results"]:
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    completion = ROOT / "results/pipeline_complete.txt"
    completion.unlink(missing_ok=True)
    for number, (title, script) in enumerate(STAGES, start=1):
        print("\n" + "#" * 60, flush=True)
        print(f"# RUNNING STAGE {number}: {title}", flush=True)
        print("#" * 60, flush=True)
        command = [sys.executable, "-u", str(ROOT / "src" / script)]
        if number == 1 and args.allow_subset:
            command.append("--allow-subset")
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"PIPELINE BLOCKED at Stage {number}: {title}. Fix the error above and rerun.")
    missing = []
    for filename in EXPECTED_OUTPUTS:
        if not (ROOT / filename).is_file():
            missing.append(filename)
    if missing:
        sys.exit("Pipeline outputs missing: " + ", ".join(missing))
    completion.write_text("All eight stages completed and required outputs exist.\n")
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print("Outputs:")
    for filename in EXPECTED_OUTPUTS:
        print(f"  - {filename}")
    print("\nNext step: run the Streamlit app with: make app")
    print("- Pipeline status: COMPLETE")
    print("- Virtual environment: created and working")
    print("- Files produced: listed above")
    print("- Key finding:", (ROOT / "results/conclusion.txt").read_text().strip())
    print("- Next step: verify make app locally, then the student deploys manually using README.md.")
