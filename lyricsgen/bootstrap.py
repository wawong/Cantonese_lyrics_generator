"""Make every script run on the project's .venv Python, however it was started.

`python prepare_data.py` with the wrong Python (system Python, venv not
activated) is re-run with .venv's Python instead, so packages installed by
setup.bat / install_check.py are always found. Standard library only.
Set LYRICS_NO_VENV=1 to disable.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
VENV_PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def use_venv():
    if os.environ.get("LYRICS_NO_VENV") or not VENV_PY.exists():
        return
    if Path(sys.prefix).resolve() == VENV.resolve():
        return  # already running in the venv
    print(f"[using {VENV_PY}]", file=sys.stderr)
    sys.stderr.flush()
    # subprocess (not os.execv) so the console, Ctrl+C and password prompts work on Windows.
    sys.exit(subprocess.call([str(VENV_PY), *sys.argv]))
