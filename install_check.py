#!/usr/bin/env python3
"""Install each package separately and print a short summary.

Run it with the venv's Python:
    .venv\\Scripts\\python install_check.py        (Windows)
    .venv/bin/python install_check.py           (Linux)

Full pip output goes to install.log; the screen shows only OK / FAILED per
package, so a single failing package can't hide or block the others.
"""
from lyricsgen.bootstrap import use_venv

use_venv()  # always install into .venv, however this was started

import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "install.log"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"

# (pip package, module to import)
PACKAGES = [
    ("numpy", "numpy"), ("soundfile", "soundfile"), ("librosa", "librosa"),
    ("pycantonese", "pycantonese"), ("imageio-ffmpeg", "imageio_ffmpeg"),
    ("cryptography", "cryptography"), ("keyring", "keyring"),
    ("transformers", "transformers"), ("peft", "peft"),
    ("torchcrepe", "torchcrepe"), ("openai-whisper", "whisper"), ("demucs", "demucs"),
]


def pip(args, log):
    log.write(f"\n===== pip {' '.join(args)} =====\n")
    log.flush()
    r = subprocess.run([sys.executable, "-m", "pip", *args, "--progress-bar", "off"],
                       stdout=log, stderr=subprocess.STDOUT)
    return r.returncode == 0


def last_error_line():
    lines = [ln.strip() for ln in LOG.read_text(encoding="utf-8", errors="replace").splitlines()]
    errs = [ln for ln in lines if ln.lower().startswith(("error", "×", "x "))]
    return (errs[-1] if errs else lines[-1] if lines else "")[:110]


def main():
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    if sys.version_info < (3, 11):
        print("  WARNING: Python 3.11+ is required for the encrypted database.")
    results = []
    with open(LOG, "w", encoding="utf-8", errors="replace") as log:
        try:
            import torch  # noqa: F401
            have_cuda_torch = torch.version.cuda is not None
        except ImportError:
            have_cuda_torch = False
        if not have_cuda_torch:
            print("Installing PyTorch (CUDA 12.8 build, ~3 GB) ...", flush=True)
            ok = pip(["install", "torch", "torchaudio", "--index-url", TORCH_INDEX], log)
            results.append(("torch (cu128)", ok, "" if ok else last_error_line()))
        for pkg, _ in PACKAGES:
            print(f"Installing {pkg} ...", flush=True)
            ok = pip(["install", pkg], log)
            results.append((pkg, ok, "" if ok else last_error_line()))

    print("\n=== Install ===")
    for name, ok, err in results:
        print(f"  {'OK    ' if ok else 'FAILED'} {name}" + (f"\n         {err}" if err else ""))

    print("\n=== Import ===")
    importlib.invalidate_caches()
    all_ok = True
    for pkg, mod in [("torch", "torch"), *PACKAGES]:
        try:
            importlib.import_module(mod)
            print(f"  OK     {mod}")
        except Exception as e:  # noqa: BLE001
            all_ok = False
            print(f"  FAILED {mod}: {type(e).__name__}: {str(e)[:90]}")

    print("\n=== GPU ===")
    try:
        import torch

        if torch.cuda.is_available():
            print(f"  OK     {torch.cuda.get_device_name(0)}  (torch {torch.__version__})")
        else:
            all_ok = False
            print(f"  FAILED torch {torch.__version__} cannot see a GPU "
                  f"({'CPU-only build' if torch.version.cuda is None else 'driver too old?'})")
    except ImportError:
        all_ok = False
        print("  FAILED torch not installed")

    print(f"\nFull log: {LOG}")
    print("All good: run prepare_data.py" if all_ok else
          "Something failed: send a screenshot of this summary.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
