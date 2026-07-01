#!/usr/bin/env bash
#
# setup_env.sh — create a virtual environment and install all dependencies
# for the ACS Lipidomics Stratification pipeline.
#
# Usage:
#   bash setup_env.sh
#
# Optional overrides (environment variables):
#   PYTHON=python3.13   bash setup_env.sh    # choose the interpreter
#   VENV_DIR=.venv      bash setup_env.sh    # choose the venv location
#   WITH_KMEDOIDS=1     bash setup_env.sh    # also try optional scikit-learn-extra
#
set -euo pipefail

# --- Configuration ----------------------------------------------------------
PYTHON="${PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
KERNEL_NAME="acs-lipidomics"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

echo "==> Repository:   $REPO_DIR"
echo "==> Interpreter:  $($PYTHON --version 2>&1)"
echo "==> Virtual env:  $VENV_DIR"

# --- Sanity check: Python >= 3.10 -------------------------------------------
"$PYTHON" - <<'PY'
import sys
if sys.version_info < (3, 10):
    sys.exit("ERROR: Python 3.10+ is required (3.13 recommended). Found %s"
             % ".".join(map(str, sys.version_info[:3])))
PY

# --- Create & activate the virtual environment ------------------------------
if [ ! -d "$VENV_DIR" ]; then
    echo "==> Creating virtual environment..."
    "$PYTHON" -m venv "$VENV_DIR"
else
    echo "==> Reusing existing virtual environment."
fi

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

# --- Install dependencies ---------------------------------------------------
echo "==> Upgrading pip..."
python -m pip install --upgrade pip wheel setuptools

echo "==> Installing pinned requirements..."
python -m pip install -r requirements.txt

# --- Optional: scikit-learn-extra (KMedoids) --------------------------------
if [ "${WITH_KMEDOIDS:-0}" = "1" ]; then
    echo "==> Attempting optional scikit-learn-extra (KMedoids)..."
    python -m pip install "scikit-learn-extra==0.3.0" \
        || echo "    WARNING: scikit-learn-extra install failed; pipeline falls back to KMeans."
fi

# --- Register a Jupyter kernel so the notebooks find this env ----------------
echo "==> Registering Jupyter kernel '$KERNEL_NAME'..."
python -m ipykernel install --user --name "$KERNEL_NAME" \
    --display-name "Python (ACS Lipidomics)"

# --- Done -------------------------------------------------------------------
cat <<EOF

============================================================================
 Setup complete.

 To use the environment:
   source $VENV_DIR/bin/activate

 To run the statistics step from the command line:
   python 01_statistical_analysis.py            # reads input/ACS_dataset.csv

 To run the notebooks:
   jupyter lab
   (select the "Python (ACS Lipidomics)" kernel)

 See README.md for the full run order.
============================================================================
EOF
