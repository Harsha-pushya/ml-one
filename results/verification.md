# Pipeline & App Verification

Updated: 2026-12-10T00:38:00+05:30.

**Status: all eight pipeline stages completed (`--allow-subset`) and local Streamlit app verified. No cloud deployment was executed.**

## Verified

- Python 3.12 virtual environment (`venv/`) created and all 52 pinned dependencies from `requirements.txt` installed cleanly.
- Extracted 22,977 real MEETI `.mat` records (`p1000`–`p1029`, 4,787 patients) from `/home/harsha/Downloads/MEETI.rar` into `data/raw/meeti/`.
- Executed `python -u run_all.py --allow-subset` end-to-end (exit code 0); `results/pipeline_complete.txt` and all 24 expected outputs in `data/processed/`, `models/`, and `results/` were produced.
- Base models (patient-separated 5-fold CV and held-out test ID):
  - Random Forest: CV AUROC `0.6292 ± 0.0230`; Test ID AUROC `0.6136`, AUPRC `0.3480`.
  - XGBoost: CV AUROC `0.6361 ± 0.0127`; Test ID AUROC `0.6176`, AUPRC `0.3531`.
- Probe OOD detection: Trajectory features improved held-out OOD AUROC in 4 of 6 model/scenario comparisons (XGBoost improved on `test_subgroup` +0.0039, `test_missing` +0.0330, and `test_noise` +0.0617; RF improved on `test_noise` +0.0048).
- `app/app.py` verified via `streamlit.testing.v1.AppTest` for both class 0 (default medians) and class 1 (held-out patient row) predictions with zero exceptions, and rendered in the live Streamlit server.
- No cloud deployment (`gcloud run deploy`) was performed.

## Notes on scope

- This run used a 22,977-record user-provided subset (`p1000`–`p1029`, `age` unavailable in MAT metadata so Stage 5 used the documented high-HR 20% proxy for `test_subgroup`).
- Full 784,680-record extraction (16.382 GB uncompressed) and 627k-row unpruned RF training exceed the current root partition free space and available RAM; run `--allow-subset` locally or train the full cohort on a machine with sufficient disk/RAM.

**Key finding: Trajectory features improved held-out OOD AUROC in 4 of 6 model/scenario comparisons; this measures shift detection, not whether an individual prediction is correct.**
