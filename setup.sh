#!/usr/bin/env bash
# SETUP: Reads requirements.txt; creates venv/ and installs dependencies there.
set -euo pipefail
cd "$(dirname "$0")"
echo "================ SETUP: PYTHON VIRTUAL ENVIRONMENT ================"
# These course package versions need Python 3.10, 3.11, or 3.12.
python_command="${PYTHON:-python3}"
"$python_command" -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), "Use Python 3.10–3.12; for example: PYTHON=python3.11 bash setup.sh"'
"$python_command" -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo "Setup complete. Activate with: source venv/bin/activate"
