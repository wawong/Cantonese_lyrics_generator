#!/usr/bin/env bash
# Create .venv, install CUDA PyTorch + requirements.txt, then run the GPU check.
#
# Usage:
#   ./setup.sh                 download packages from the internet
#   ./setup.sh /media/usb/wheels   install offline from a folder of downloaded wheels
#
# Pick a different PyTorch CUDA build (default cu128):
#   TORCH_CUDA=cu129 ./setup.sh
# Only register songs into the database (no PyTorch, a few MB):
#   TORCH_CUDA=none ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"

TORCH_CUDA="${TORCH_CUDA:-cu128}"
PYTHON="${PYTHON:-python3}"
WHEELS="${1:-}"
PY=.venv/bin/python

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "[ERROR] $PYTHON not found. Install Python 3.11+." >&2
  exit 1
fi

if ! { [ -x "$PY" ] && "$PY" -m pip --version >/dev/null 2>&1; }; then
  rm -rf .venv   # missing or broken (e.g. a previous failed attempt left no pip)
  echo "Creating virtual environment in .venv ..."
  "$PYTHON" -m venv .venv || {
    rm -rf .venv
    echo "[ERROR] Could not create the venv. On Debian/Ubuntu: sudo apt install python3-venv" >&2
    exit 1
  }
fi

if [ "$TORCH_CUDA" = "none" ]; then
  echo "Installing requirements-lite.txt (register-only, no PyTorch) ..."
  "$PY" -m pip install -r requirements-lite.txt
  echo
  echo "Setup complete (lite). You can run: prepare_data.py --stage register, songdb.py"
  echo "  source .venv/bin/activate"
  exit 0
fi

if [ -n "$WHEELS" ]; then
  echo "Installing offline from $WHEELS ..."
  "$PY" -m pip install --no-index --find-links "$WHEELS" torch torchaudio -r requirements.txt
else
  echo "Installing PyTorch [$TORCH_CUDA] ..."
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install torch torchaudio --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
  echo "Installing requirements-lite.txt (database essentials) ..."
  "$PY" -m pip install -r requirements-lite.txt
  echo "Installing requirements.txt ..."
  "$PY" -m pip install -r requirements.txt
fi

echo
if [ "$TORCH_CUDA" = "cpu" ]; then
  echo "CPU-only install (TORCH_CUDA=cpu): skipping the GPU check. Data prep works, slowly; training needs a GPU."
else
  "$PY" check_gpu.py --quick
fi
echo
echo "Setup complete. To use the environment in this shell, run:"
echo "  source .venv/bin/activate"
