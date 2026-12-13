# TrustAudit: Reliability Auditing of Tree Ensembles for Detecting Unreliable Predictions Under Distribution Shift

TrustAudit is a classical ML course project that compares Random Forest and XGBoost predictions with features extracted from their prediction trajectories. It loads the complete MEETI release or an explicitly selected user-provided subset, separates patients, creates clinical features, trains both ensembles, constructs three shift scenarios, and compares probability-only and trajectory-based logistic probes using AUROC and false positive rate at 95% OOD recall. A Streamlit demo, branded with the black peacock logo in `app/assets/logo.png`, shows the class prediction, a logistic OOD probe score, and a heuristic instability warning. Start with [START_HERE.md](START_HERE.md). Resume claims should use the measured files in `results/`; subset runs are not complete-MEETI evaluations.

Imagine a model trained at a Boston hospital being deployed at a rural hospital with a new ECG machine. Differences in patient populations, missing measurements, or measurement noise could make predictions worse while confidence remains high. This is the silent-failure problem: a confident output may conceal an unfamiliar input. This story motivates the experiment; this project does not contain a measured Boston-to-rural deployment or a site-shift dataset.

## ML Pipeline Overview

```text
┌───────────────────────────────────────────────┐
│ 1. DATA LOADING: all supplied MAT + manifest  │
└──────────────────────┬────────────────────────┘
                       ↓
┌───────────────────────────────────────────────┐
│ 2. PREPROCESSING: patient split, impute, scale │
└──────────────────────┬────────────────────────┘
                       ↓
┌───────────────────────────────────────────────┐
│ 3. FEATURE ENGINEERING: six row-local formulas│
└──────────────────────┬────────────────────────┘
                       ↓
┌───────────────────────────────────────────────┐
│ 4. MODEL TRAINING: RF + XGBoost, grouped CV    │
└──────────────────────┬────────────────────────┘
                       ↓
┌───────────────────────────────────────────────┐
│ 5. OOD CONSTRUCTION: clean, subgroup, missing,│
│    noise; preserve every test-set row         │
└──────────────────────┬────────────────────────┘
                       ↓
┌───────────────────────────────────────────────┐
│ 6. TRAJECTORY FEATURES: tree prefixes, depth, │
│    volatility; up to 500 rows per scenario   │
└──────────────────────┬────────────────────────┘
                       ↓
┌───────────────────────────────────────────────┐
│ 7. PROBE TRAINING: probability-only vs full   │
│    logistic probes; hold out patient groups  │
└──────────────────────┬────────────────────────┘
                       ↓
┌───────────────────────────────────────────────┐
│ 8. EVALUATION: measured scores and plots      │
└──────────────────────┬────────────────────────┘
                       ↓
┌───────────────────────────────────────────────┐
│ LOCAL STREAMLIT APP: prediction + audit      │
└───────────────────────────────────────────────┘
```

## Feature Engineering

Formulas use original measurements before imputation, not standardized values. Missing denominators and zero denominators produce missing ratios. Each engineered column is then filled using its training-only median. Source columns unavailable throughout training are excluded; original rows remain available for engineering and subgroup selection.

| Feature | Formula | Clinical motivation and interpretation |
|---|---|---|
| `rate_pressure_product` | `HR * QRS_amplitude` | Exploratory rate/amplitude interaction. The course name is retained, but this is **not** the clinical rate-pressure product, which uses systolic blood pressure. |
| `qtc_ratio` | `QTc / QT_interval` | Compares corrected and uncorrected repolarization timing. Not a diagnosis. |
| `pr_to_qrs_ratio` | `PR_interval / QRS_duration` | Compares AV conduction timing with ventricular conduction duration. |
| `st_deviation_abs` | `abs(ST_duration)` | ST duration magnitude. The course name is retained, but duration does **not** measure ST voltage deviation or establish ischemia. |
| `amplitude_ratio` | `T_amplitude / QRS_amplitude` | Compares repolarization and depolarization amplitudes; exploratory morphology feature. |
| `missing_count` | Number of missing values in the original row | Data quality flag, measured before imputation, including unavailable age. |

The distinction between heart rate × systolic pressure and the requested amplitude interaction follows the [rate-pressure product definition](https://pubmed.ncbi.nlm.nih.gov/11475417/). MEETI's [parameter descriptions](https://arxiv.org/html/2507.15255v1#S4) distinguish ST duration from amplitude.

There are two kinds of feature engineering: clinical feature engineering in Stage 3 and trajectory feature engineering in Stage 6. The second engineers features from the model's own inference behaviour: how its probability changes as more trees contribute. That comparison is the project's research contribution to investigate; its usefulness must be established by the measured experiment, and it is not a claim of a new method or a guaranteed improvement.

## Setup

Use **Python 3.11** (3.10–3.12 are supported by these course pins), a CPU machine, and sufficient RAM/disk for the full dataset and 500-tree forests. Python 3.13 is unsuitable for the pinned NumPy version. Training six forests and six XGBoost models, including five CV folds, is substantial CPU work and may take much longer than data extraction.

```bash
bash setup.sh
source venv/bin/activate
```

If your default Python is newer, select an installed compatible interpreter:

```bash
PYTHON=python3.11 bash setup.sh
source venv/bin/activate
```

All Python dependencies are installed inside `venv/`. The eight requested dependency versions are pinned in `requirements.txt`, along with a compatible PyArrow version needed internally by Streamlit. The latest PyArrow failed at runtime with the required NumPy 1.26.4; the project does not use Arrow data files or parquet. `requirements-lock.txt` records the resolved environment used for verification. `n_jobs=1`, CPU XGBoost, and native thread limits avoid parallel workers. XGBoost's Linux distribution may install an NVIDIA runtime dependency, but this project never selects or uses a GPU.

For a full-release run, download the **complete** [MEETI release](https://huggingface.co/datasets/PKUDigitalHealth/MEETI/tree/main). The repository contains `MEETI.z01` through `MEETI.z20` and `MEETI.zip`, about 225 GB compressed in total. Keep all 21 parts together and extract them with a tool supporting split ZIP archives, such as 7-Zip. Budget additional space for the extracted files. For your reduced-dataset run, place every selected real MAT record in the same structure and use `--allow-subset`. Place extracted contents, not ZIP parts, here:

```text
trustaudit/data/raw/meeti/
├── record_list.csv
├── p1000/
│   └── p10000032/
│       └── s40689238/
│           └── 40689238.mat
└── ... every other study ...
```

The documented `files/pNNNN/...` variant is also supported. If you have a manifest, place it directly in `data/raw/meeti/`; its `path` column can include an outer dataset folder. The inspected release has a `20260226_MEETI/` wrapper and no manifest. When no CSV is supplied, Stage 1 creates `record_list.csv` from every real MAT path under this directory, including wrapped folders. It reads patient/study identifiers from the folder names rather than inventing them. Flat files require a supplied CSV mapping. Follow the dataset provider's access and use terms.

In full-release mode, Stage 1 checks the published **784,680 records and 160,597 patients**. With `--allow-subset`, it records the actual counts and labels the run as a user-provided subset instead. Both modes reject duplicate or missing study identifiers, verify every referenced MAT file, and check the MAT count against the manifest. The loader reads `featuredb_lead_X` dictionaries or their safely parsed literal/JSON strings and pools beats across leads for a median per study. The [MEETI paper](https://arxiv.org/html/2507.15255v1) documents those fields. All 14 feature medians were checked against an independent calculation on one genuine record; this is a parser check, not a trained evaluation. Unfamiliar representations stop with the study path.

Missing files stop the pipeline. There is no synthetic-data fallback, alternate dataset, automatic download, or additional training subsampling. Reduced data is allowed only with the explicit subset option. Only Stage 6 uses the requested up-to-500-row audit sample; all retained supplied records participate in the train/test split and full-set evaluations. Dataset scope and counts are saved in `results/dataset_summary.json` and displayed in the app.

## How to run

```bash
make pipeline
make app
```

For your intentionally reduced dataset, replace `make pipeline` with:

```bash
make pipeline-subset
# Equivalent after activating the environment:
python run_all.py --allow-subset
```

Windows instructions that do not require Make or Bash are in [START_HERE.md](START_HERE.md).

Open `http://127.0.0.1:8501` on the computer running the app. Stop the app with Ctrl+C. For a single stage after its prerequisites exist:

```bash
venv/bin/python src/03_feature_engineering.py
```

`run_all.py` runs each stage sequentially using the same virtual environment, prints its banner, stops on the first error, and verifies required outputs before writing `results/pipeline_complete.txt`. `make clean` deletes the environment and generated outputs; it preserves raw data.

See [results/verification.md](results/verification.md) for the checks actually performed and the checks blocked by absent data.

| Stage | Main outputs |
|---|---|
| 1 | `data/processed/meeti_features.csv`, `results/dataset_summary.json`, and `record_list.csv` if originally absent |
| 2 | `X_train.joblib`, `X_test.joblib`, `y_train.joblib`, `y_test.joblib`, `train_medians.joblib`, `scaler.joblib`, raw rows, missing counts, and patient groups |
| 3 | `X_train_fe.joblib`, `X_test_fe.joblib`, `X_train_cv.joblib`, `feature_engineering_stats.joblib`, `model_medians.joblib`, `results/engineered_feature_report.csv` |
| 4 | `models/rf.joblib`, `models/xgb.joblib`, `results/cv_results.csv`, `data/processed/test_set.joblib` |
| 5 | `test_id.joblib`, `test_subgroup.joblib`, `test_missing.joblib`, `test_noise.joblib`, `results/subgroup_definition.txt` |
| 6 | `results/trajectory_features.csv`, `trajectory_curves.csv`, `short_trajectory_features.csv` |
| 7 | `models/probe_rf.joblib`, `models/probe_xgb.joblib`, `models/audit_thresholds.joblib`, `results/probe_results.csv`, `probe_split.csv`, `conclusion.txt` |
| 8 | `results/trajectory_id.png`, `trajectory_ood.png`, `auroc_bar.png`, `base_model_results.csv` |

Unqualified `.joblib` data files in the table live in `data/processed/`. Each probe model file contains a dictionary with both fitted pipelines: `baseline` and `full`.

### Method choices and limitations

1. **Base models and probes:** RF and XGBoost are the only ECG predictors. Logistic regression is used only for the probes explicitly requested in Stage 7. There are no neural models, custom classes, or multiprocessing. Each Python function is fewer than 40 physical lines, including comments and its docstring.
2. **Labels:** The exact requested rule is preserved: a case-insensitive `"normal" in report` yields 0, otherwise 1. This also matches `abnormal`, `not normal`, and mixed reports mentioning normal findings. These are weak text-derived labels, not validated clinical diagnoses. Empty reports stop the run. Original `report` is used; `LLM_Interpretation` is never an input or target. Before a scientific claim, a clinician-reviewed label definition would be necessary.
3. **Patient separation:** Stage 2 holds out patients with `GroupShuffleSplit(random_state=42)`. Stage 4 uses five `StratifiedGroupKFold` folds with `cross_val_score`; a standard scikit-learn preprocessing pipeline refits medians and base-feature scaling inside each fold. Patient identifiers are never predictors. Both classes must be present for AUROC.
4. **Units and missingness:** Original rows are preserved because standardized age cannot be compared with 75 years and standardized ratios lose their physical meaning. Stage 3 needs new training medians for engineered columns, saved separately from base medians. Stage 5 transforms base medians into model units before filling corrupted features. No test values set training statistics.
5. **Stress scenarios:** The subgroup is observed age ≥75, falling back to the oldest observed 20% if there are no such rows. If age is absent or entirely missing, the highest observed HR 20% is explicitly marked as a proxy. The missingness mask selects each model-feature cell independently with probability 25%; its realized fraction is printed. Noise has standard deviation 0.1 times each test feature's standard deviation, as specified. These perturbations operate in model-feature space, so they are stress tests rather than physically consistent simulated ECGs. No site shift is claimed.
6. **Correct tree prefixes:** Changing RF `n_estimators` alone does not change fitted prediction. The trajectory function temporarily slices `estimators_` and restores both attributes in `finally`; see the [pinned scikit-learn implementation](https://github.com/scikit-learn/scikit-learn/blob/1.5.2/sklearn/ensemble/_forest.py). XGBoost uses `iteration_range=(0, n)`.
7. **Trajectory definitions:** `max_prob` retains the requested name but is **P(class 1)** at the final prefix, not `max(p, 1-p)`. `stopping_depth` is the first prefix within 0.01 of the final value. It is a number of trees, not a tree's structural depth, and does not require all later prefixes to stay close. Volatility is population variance of the curve. Stored curves let Stage 8 plot actual measurements; it never selects curves for a desired appearance.
8. **Probe evaluation:** One baseline and one full probe are fitted per base model on pooled scenarios. Patient groups, including every corrupted copy, stay on one side of the 70/30 probe split. Probes learn OOD membership, not prediction error. For the subgroup-specific evaluation, clean rows already in the subgroup are excluded from the comparator. The pooled training/overall evaluation still includes the requested clean mixture, which overlaps the subgroup distribution; this limits separability and must not be hidden. Probes use part of the base-model test cohort for training, so this is an additional audit split, not independent external validation.
9. **App:** Exactly the eight highest RF importances select editable model features. Raw measurements use original units; selected engineered features are direct model-feature overrides. Hidden measurements are imputed, and missingness is counted before filling. Predictions and confidence use all 500 trees; the displayed audit uses `[10, 20, 30, 50, 100]` and its own 100-tree endpoint. Badge limits are the 95th percentiles of short-grid clean probe-training trajectories; equality passes. These are heuristic limits, not calibrated clinical guarantees. Short and full probabilities can disagree, and an audit can look stable while being wrong. The logistic probes are evaluated offline and do not control this threshold badge.
10. **Honest reporting:** The figures do not promise flat ID lines or wobbly OOD lines. Stage 7 writes a conclusion from measured AUROC differences, and Stage 8 repeats it. Positive differences in small samples are not automatically statistically significant. Base-model discrimination and error rates for all test rows are also saved. Resume claims should use actual results and state the dataset size; a subset run is not a complete-MEETI evaluation. Very small or one-class subsets may not support the required patient splits and five CV folds.

## Deployment (Manual)

**The student performs these steps only after training and local prediction verification. Subset results must be identified as such. Nothing has been deployed.**

1. Make sure the Streamlit app runs locally: `make app`. Exercise **Predict and Audit** for both models.
2. Install and authenticate Google Cloud CLI. Select a project with billing and the Cloud Run/Cloud Build prerequisites described in the [official Streamlit deployment guide](https://docs.cloud.google.com/run/docs/quickstarts/build-and-deploy/deploy-python-streamlit-service).
3. From the project root, deploy with:

   ```bash
   gcloud run deploy trustaudit --source . --region us-central1 --allow-unauthenticated
   ```

4. Wait for the build to finish and copy the public URL. Use at least 2 GiB of memory (`--memory 2Gi`) so the 500-tree Random Forest can load.
5. Add the public URL to the top of README.md.
6. Verify the URL opens in an incognito browser window.

The supplied Dockerfile fixes Python 3.11, installs into a virtual environment, and serves `app/app.py` on Cloud Run's `PORT`. The explicit `.gcloudignore` and `.dockerignore` include trained model files and four small preprocessing artifacts while excluding raw data, row-level processed data, and result tables. They deliberately do not inherit `.gitignore`, which excludes models. Train locally before deployment; the image does not run the pipeline. Full forests can require substantial serving memory, so determine memory needs from the trained artifacts before configuring Cloud Run. Deployment configuration has not been built, run, or verified.

## Key finding

**Subset run complete (`user-provided subset`: 22,977 usable records from 4,787 patients across `p1000`–`p1029`; 0 all-missing rows dropped).** Trajectory features improved held-out OOD AUROC in 4 of 6 model/scenario comparisons; this measures shift detection, not whether an individual prediction is correct. (See `results/conclusion.txt`, `results/dataset_summary.json`, `results/cv_results.csv`, `results/base_model_results.csv`, and `results/probe_results.csv`.)
