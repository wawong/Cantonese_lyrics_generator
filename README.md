# Cantonese Lyrics Generator

## Checking a GPU machine

`check_gpu.py` checks that the NVIDIA driver, PyTorch (CUDA build) and cuDNN work on a machine. It ends with exit code 0 when every check passes and 1 otherwise.

These steps install everything into a virtual environment (`.venv`) inside the project folder. They leave the PC's own Python, any installed packages and the NVIDIA driver alone, so they are safe to run on a shared PC such as a game room.

### 1. Check the driver

```bash
nvidia-smi
```

The header shows `CUDA Version: X.Y`. This is the newest CUDA version the driver supports, and it must be **12.8 or higher** for the `cu128` build below. RTX 50-series (Blackwell) GPUs require cu128 or newer, which needs driver 570+.
On a shared PC, ask the staff rather than updating the driver yourself.

### 2. Set up and run

**Windows**
```bat
git clone https://github.com/wawong/Cantonese_lyrics_generator.git
cd Cantonese_lyrics_generator
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
python check_gpu.py --quick
```

**Linux**
```bash
git clone https://github.com/wawong/Cantonese_lyrics_generator.git
cd Cantonese_lyrics_generator
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
python check_gpu.py --quick
```

To also test a large VRAM allocation and measure throughput, run `python check_gpu.py` without `--quick`.

To confirm the install by hand:
```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# expect e.g.: 2.x.x+cu128 12.8 True
```

### 3. Clean up

The CUDA build of PyTorch takes about 3–4 GB, plus a similar amount of pip download cache.

**Windows**
```bat
deactivate
pip cache purge
cd ..
rmdir /s /q Cantonese_lyrics_generator
```

**Linux**
```bash
deactivate
pip cache purge
cd ..
rm -rf Cantonese_lyrics_generator
```

### Notes for shared PCs

- Do not `pip uninstall` anything outside the venv. Another user may depend on it.
- Do not save your GitHub credentials on the machine.
- Many game-room PCs restore themselves on reboot (e.g. Deep Freeze), so you may need to repeat the setup on each visit.

### Troubleshooting

| Failure | Likely cause / fix |
|---|---|
| `CUDA-enabled torch build` | You got a CPU-only build. Make sure the venv is active, then reinstall with `--index-url .../whl/cu128`. |
| `torch.cuda.is_available()` | The driver is too old for the torch CUDA version, or `CUDA_VISIBLE_DEVICES` hides the GPU. |
| `GPU arch supported by torch build` | The torch build is too old for the GPU. Use cu128 or newer for RTX 50-series. |
| `nvidia-smi found` | The NVIDIA driver is not installed or not on PATH. |
