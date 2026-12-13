"""
STAGE 4: TRAIN MODELS
Reads: data/processed/X_train_fe.joblib, y_train.joblib
Writes: models/rf.joblib, models/xgb.joblib, results/cv_results.csv
What it does: trains Random Forest and XGBoost, reports cross-validation and test scores.
Also reads test features, raw CV features, and patient groups; writes test_set.joblib.
"""

from pathlib import Path
import os

# Limit native library threads as well as estimator jobs; this is a CPU-only project.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"


if __name__ == "__main__":
    print("\n================ STAGE 4: TRAIN MODELS ================", flush=True)
    X_train = joblib.load(DATA / "X_train_fe.joblib")
    X_test = joblib.load(DATA / "X_test_fe.joblib")
    y_train = joblib.load(DATA / "y_train.joblib")
    y_test = joblib.load(DATA / "y_test.joblib")
    groups = joblib.load(DATA / "groups_train.joblib")
    cv_raw = joblib.load(DATA / "X_train_cv.joblib")
    base_columns = joblib.load(DATA / "train_medians.joblib").index.tolist()
    extra_columns = joblib.load(DATA / "feature_engineering_stats.joblib")["medians"].index.tolist()
    # Fit fold medians and scales inside CV; preprocessing the whole train set would leak.
    preprocess = ColumnTransformer([
        ("base", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                               StandardScaler()), base_columns),
        ("extra", SimpleImputer(strategy="median", keep_empty_features=True), extra_columns),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(cv.split(cv_raw, y_train, groups))
    for train_rows, validation_rows in folds:
        assert set(groups.iloc[train_rows]).isdisjoint(set(groups.iloc[validation_rows]))
        if y_train.iloc[train_rows].nunique() < 2 or y_train.iloc[validation_rows].nunique() < 2:
            raise ValueError("Both classes are required in every patient-separated CV fold.")
    (ROOT / "models").mkdir(exist_ok=True)
    results = []
    for name in ["rf", "xgb"]:
        if name == "rf":
            model = RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                           random_state=42, n_jobs=1)
        else:
            model = XGBClassifier(n_estimators=500, learning_rate=0.1, max_depth=6,
                                  random_state=42, eval_metric="logloss", n_jobs=1, device="cpu")
        print(f"{name}: running five patient-separated CV folds on all training rows.", flush=True)
        pipeline = make_pipeline(preprocess, model)
        scores = cross_val_score(pipeline, cv_raw, y_train, groups=groups, cv=folds,
                                 scoring="roc_auc", n_jobs=1, error_score="raise")
        print(f"{name}: CV AUROC {scores.mean():.4f} ± {scores.std():.4f}", flush=True)
        print(f"{name}: fitting all training rows with 500 trees.", flush=True)
        model.fit(X_train, y_train)
        probability = model.predict_proba(X_test)[:, 1]
        auroc = roc_auc_score(y_test, probability)
        auprc = average_precision_score(y_test, probability)
        print(f"{name}: test AUROC {auroc:.4f}; AUPRC (average precision) {auprc:.4f}")
        joblib.dump(model, ROOT / "models" / f"{name}.joblib", compress=3)
        result = {"model": name, "cv_auroc_mean": scores.mean(), "cv_auroc_std": scores.std(),
                  "test_auroc": auroc, "test_auprc": auprc}
        for number, score in enumerate(scores, start=1):
            result[f"fold_{number}_auroc"] = score
        results.append(result)
        # Release the fitted forest before training the next model on the complete data.
        del pipeline, model
    pd.DataFrame(results).to_csv(ROOT / "results/cv_results.csv", index=False)
    test_set = {"X": X_test, "y": y_test,
                "subject_id": joblib.load(DATA / "groups_test.joblib"),
                "raw": joblib.load(DATA / "X_test_raw.joblib")}
    joblib.dump(test_set, DATA / "test_set.joblib")
