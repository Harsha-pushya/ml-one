# Start here

This folder contains the TrustAudit source, a local Streamlit demo, and (when present) trained artifacts.
Use Python 3.11. Raw MEETI files are not bundled; retrain if `models/` is empty.

1. Put your extracted MEETI `.mat` files in `data/raw/meeti/`.
2. Preserve the folders `pXXXXXXXX/sZZZZZZZZ/ZZZZZZZZ.mat`. An outer dataset folder is fine.
3. If you have `record_list.csv`, put it directly in `data/raw/meeti/`. It needs `subject_id`, `file_name`, and optionally a relative `path` to each MAT file. For flat files, supply this mapping; the code never invents patient IDs.
4. Without a CSV, Stage 1 builds the index from the real patient/study folders. It processes every provided MAT file.
5. Run the commands below from this `trustaudit/` folder.

## Linux or macOS

```bash
bash setup.sh
source venv/bin/activate
python run_all.py --allow-subset
streamlit run app/app.py
```

If your default Python is newer than 3.12, use `PYTHON=python3.11 bash setup.sh` for the first command.
The Makefile equivalents are `make setup`, `make pipeline-subset`, and `make app`.

## Windows PowerShell

```powershell
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe run_all.py --allow-subset
.\venv\Scripts\python.exe -m streamlit run app\app.py
```

Open the localhost URL printed by Streamlit, usually `http://localhost:8501`.

## Dataset scope

`--allow-subset` explicitly permits your reduced dataset. It does not sample or discard records for training; the pipeline uses all provided records, apart from dropping rows whose ECG features are all missing. The app and `results/dataset_summary.json` identify the run as a subset experiment. For the complete release, omit `--allow-subset` and the published record/patient counts are checked.

Keep original patient identifiers and reports. Five-fold grouped cross-validation needs enough distinct patients and both label classes in every fold; a very small or one-class subset can fail these checks. The label is the original requested substring rule, including its documented limitations. See README.md for details.

If `results/pipeline_complete.txt` exists, inspect those measured scores and test both models in the app. A user-provided subset must stay labeled as a subset. Deployment is entirely manual and is not run by these scripts.
