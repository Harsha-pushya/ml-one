"""
STAGE 1: LOAD DATA
Reads: data/raw/meeti/ (MEETI .mat files and record_list.csv when available)
Writes: data/processed/meeti_features.csv
What it does: loops over every .mat file, extracts beat-level parameters, creates labels.
Also creates a missing manifest from real paths and records the dataset scope in results/.
"""

from pathlib import Path
import argparse
import ast
import json
import re

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/meeti"
DOWNLOAD_MESSAGE = (
    "MEETI dataset not found. Download from "
    "https://huggingface.co/datasets/PKUDigitalHealth/MEETI "
    "and place it in data/raw/meeti/"
)

import numpy as np
import pandas as pd
from scipy.io import loadmat

FEATURES = [
    "HR", "RR1", "RR2", "P_amplitude", "P_duration", "PR_interval",
    "QRS_amplitude", "QRS_duration", "T_amplitude", "T_duration",
    "ST_duration", "ST_form", "QT_interval", "QTc",
]
# The published complete release contains this many records and patients.
EXPECTED_RECORDS = 784680
EXPECTED_PATIENTS = 160597


def decode_lead(value):
    """Read stored dictionaries safely; real MEETI files contain Python literal strings."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        # Non-finite measurements remain missing rather than becoming numeric features.
        cleaned = re.sub(r"[-+]?\b(?:nan|inf|infinity)\b", "None", value, flags=re.IGNORECASE)
        return ast.literal_eval(cleaned)


def load_manifest():
    """Read the supplied index, or index every actual MAT path without inventing IDs."""
    if not RAW.is_dir():
        raise FileNotFoundError(DOWNLOAD_MESSAGE)
    manifest = RAW / "record_list.csv"
    if manifest.is_file():
        return pd.read_csv(manifest, dtype={"subject_id": str, "file_name": str})
    rows = []
    for path in sorted(RAW.rglob("*.mat")):
        patient = path.parent.parent.name
        study = path.stem
        if not patient.startswith("p") or not patient[1:].isdigit():
            raise ValueError("Cannot read patient ID from folders. Supply record_list.csv "
                             "with subject_id, file_name, and a relative path for every MAT file.")
        if path.parent.name != f"s{study}" or not study.isdigit():
            raise ValueError(f"Unexpected study folder for {path}; supply record_list.csv.")
        rows.append({"subject_id": patient[1:], "file_name": study,
                     "path": path.relative_to(RAW).as_posix()})
    if not rows:
        raise FileNotFoundError(DOWNLOAD_MESSAGE)
    records = pd.DataFrame(rows)
    records.to_csv(manifest, index=False)
    print(f"Indexed all {len(records):,} actual MAT files into record_list.csv.", flush=True)
    return records


def numeric_values(value):
    """Read numeric scalars from MATLAB cells without guessing category codes."""
    values = []
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, np.ndarray):
            pending.append(item.tolist())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif not isinstance(item, dict):
            number = pd.to_numeric(item, errors="coerce")
            if pd.notna(number) and np.isfinite(number):
                values.append(float(number))
    return values


def extract_features(mat):
    """Pool each named parameter across beats and leads, then take its median."""
    values = {name: [] for name in FEATURES}
    pending = []
    for name, value in mat.items():
        if name.startswith("featuredb_lead_"):
            pending.append(decode_lead(value))
    if not pending:
        raise ValueError("Expected MEETI featuredb_lead_X fields; check MAT schema.")
    found = False
    while pending:
        item = pending.pop()
        if isinstance(item, np.ndarray):
            pending.append(item.tolist())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif isinstance(item, dict):
            for name, value in item.items():
                if name in FEATURES:
                    values[name].extend(numeric_values(value))
                    found = True
                elif isinstance(value, (dict, list, tuple, np.ndarray)):
                    pending.append(value)
    if not found:
        raise ValueError("No named beat parameters found; inspect the MAT schema.")
    result = {}
    for name in FEATURES:
        result[name] = pd.Series(values[name], dtype=float).median()
    return result


def find_mat(row):
    """Resolve the manifest path and the documented subject/study folder layout."""
    subject = str(row["subject_id"]).removeprefix("p")
    study = Path(str(row["file_name"])).stem.removeprefix("s")
    relative = Path(f"p{subject[:4]}/p{subject}/s{study}/{study}.mat")
    candidates = [RAW / relative, RAW / "files" / relative]
    if "path" in row and pd.notna(row["path"]):
        path = Path(str(row["path"]))
        candidates.extend([RAW / path.with_suffix(".mat"), RAW / path / f"{study}.mat"])
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_relative_to(RAW.resolve()) and resolved.is_file():
            return resolved
    matches = [path for path in RAW.rglob(f"{study}.mat") if path.stem == study]
    if len(matches) == 1:
        resolved = matches[0].resolve()
        if resolved.is_relative_to(RAW.resolve()) and resolved.is_file():
            return resolved
    raise FileNotFoundError(f"Missing study {study}. {DOWNLOAD_MESSAGE}")


def read_report(mat):
    """Use only the original report, never the generated LLM interpretation."""
    pending = [mat.get("report", "")]
    parts = []
    while pending:
        item = pending.pop(0)
        if isinstance(item, np.ndarray):
            pending.append(item.tolist())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif isinstance(item, str):
            parts.append(item)
    report = " ".join(parts).strip()
    if not report:
        raise ValueError("Empty original report: cannot create a report-derived label.")
    return report.lower()


def patient_age(row, mat):
    """Keep recorded age when available; never infer age from patient identifiers."""
    for name in ["age", "patient_age", "Age"]:
        for source in (row, mat):
            values = numeric_values(source.get(name, np.nan))
            if values:
                return values[0]
    return np.nan


if __name__ == "__main__":
    print("\n================ STAGE 1: LOAD DATA ================", flush=True)
    parser = argparse.ArgumentParser(description="Load every supplied MEETI record.")
    parser.add_argument("--allow-subset", action="store_true",
                        help="Allow a user-provided subset and label the results as subset results.")
    args = parser.parse_args()
    records = load_manifest()
    if not {"subject_id", "file_name"}.issubset(records.columns):
        raise ValueError("record_list.csv must contain subject_id and file_name.")
    if records[["subject_id", "file_name"]].isna().any().any():
        raise ValueError("The manifest contains missing patient or study identifiers.")
    if records["file_name"].duplicated().any():
        raise ValueError("Duplicate studies in record_list.csv; use the original manifest.")
    complete = len(records) == EXPECTED_RECORDS and records.subject_id.nunique() == EXPECTED_PATIENTS
    if not args.allow_subset and not complete:
        raise ValueError(f"Incomplete or changed release: expected {EXPECTED_RECORDS} studies "
                         f"and {EXPECTED_PATIENTS} patients. For an intentional reduced dataset, "
                         f"run python run_all.py --allow-subset. {DOWNLOAD_MESSAGE}")
    scope = "user-provided subset" if args.allow_subset else "complete MEETI release"
    print(f"Dataset scope: {scope}; every supplied record will be loaded.", flush=True)
    print(f"Checking all {len(records):,} manifest entries before extraction.", flush=True)
    for _, record in records.iterrows():
        find_mat(record)
    file_count = sum(1 for path in RAW.rglob("*.mat"))
    if file_count != len(records):
        raise ValueError("MAT count differs from the manifest; check the complete extraction.")
    rows = []
    for number, (_, record) in enumerate(records.iterrows(), start=1):
        path = find_mat(record)
        try:
            mat = loadmat(path, simplify_cells=True)
            features = extract_features(mat)
            report = read_report(mat)
        except (ValueError, TypeError, OSError, NotImplementedError) as error:
            raise ValueError(f"Cannot read {path}: {error}") from error
        # Literal course rule: even 'abnormal' contains 'normal'; see README limitations.
        features["label"] = 0 if "normal" in report else 1
        features["subject_id"] = record["subject_id"]
        features["age"] = patient_age(record, mat)
        rows.append(features)
        if number % 5000 == 0:
            print(f"Read {number:,}/{len(records):,} studies", flush=True)
    frame = pd.DataFrame(rows).dropna(subset=FEATURES, how="all")
    output = ROOT / "data/processed"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "meeti_features.csv", index=False)
    summary = {"scope": scope, "manifest_records": len(records),
               "manifest_patients": int(records.subject_id.nunique()),
               "retained_records": len(frame), "retained_patients": int(frame.subject_id.nunique()),
               "all_missing_rows_dropped": len(records) - len(frame), "label_rule": "normal substring"}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Records read: {len(records):,}; retained: {len(frame):,}; "
          f"all-missing records dropped: {len(records) - len(frame):,}")
    print(f"Patients retained: {frame.subject_id.nunique():,}; features: {len(FEATURES) + 1}")
    print("Class balance:\n", frame.label.value_counts().sort_index())
