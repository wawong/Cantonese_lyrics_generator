#!/usr/bin/env python3
"""GPU / CUDA sanity check.

Run on the target machine:
    python check_gpu.py            # full check
    python check_gpu.py --quick    # skip the benchmark and the large allocation test

Exits 0 if every check passes, 1 otherwise.
"""
from lyricsgen.bootstrap import use_venv

use_venv()  # re-run with .venv's Python if started with another one

import argparse
import platform
import shutil
import subprocess
import sys
import time

RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, ok))
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}" + (f" -- {detail}" if detail else ""))


def section(title):
    print(f"\n=== {title} ===")


def check_driver():
    section("NVIDIA driver (nvidia-smi)")
    exe = shutil.which("nvidia-smi")
    if not exe:
        report("nvidia-smi found", False, "not on PATH; is the NVIDIA driver installed?")
        return
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        )
    except Exception as e:  # noqa: BLE001
        report("nvidia-smi runs", False, str(e))
        return
    if out.returncode != 0:
        report("nvidia-smi runs", False, out.stderr.strip() or out.stdout.strip())
        return
    for i, line in enumerate(out.stdout.strip().splitlines()):
        print(f"  GPU {i}: {line}")
    report("nvidia-smi runs", True)
    # Driver's max supported CUDA version is in the header of plain nvidia-smi
    plain = subprocess.run([exe], capture_output=True, text=True, timeout=20).stdout
    for line in plain.splitlines():
        if "CUDA Version" in line:
            print("  Driver supports up to: CUDA " + line.split("CUDA Version:")[1].strip(" |"))
            break


def check_torch(quick):
    section("PyTorch")
    try:
        import torch
    except ImportError:
        report("import torch", False,
               "PyTorch not installed. See https://pytorch.org/get-started/locally/ "
               "(pick the CUDA build, not CPU-only)")
        return
    report("import torch", True, f"torch {torch.__version__}")
    print(f"  Built with CUDA: {torch.version.cuda}")
    if torch.version.cuda is None:
        report("CUDA-enabled torch build", False,
               f"this is a CPU-only build ({torch.__version__}). Reinstall with:\n"
               "    pip uninstall -y torch torchvision torchaudio\n"
               "    pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
               "  (cu128 or newer is required for RTX 50-series / Blackwell GPUs; "
               "needs NVIDIA driver >= 570)")
        return

    if not torch.cuda.is_available():
        report("torch.cuda.is_available()", False,
               "driver missing/too old for this torch CUDA version, or no GPU visible "
               "(check CUDA_VISIBLE_DEVICES)")
        return
    report("torch.cuda.is_available()", True)

    n = torch.cuda.device_count()
    print(f"  Device count: {n}")
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"  [{i}] {p.name} | {p.total_memory / 1024**3:.1f} GiB | "
              f"compute capability {p.major}.{p.minor} | {p.multi_processor_count} SMs")

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    total_gib = props.total_memory / 1024**3

    # Is this GPU's architecture compiled into this torch build?
    arch = f"sm_{props.major}{props.minor}"
    arch_list = torch.cuda.get_arch_list()
    supported = arch in arch_list or any(
        a.startswith("compute_") and int(a.split("_")[1]) <= props.major * 10 + props.minor
        for a in arch_list
    )
    report("GPU arch supported by torch build", supported,
           f"{arch}; build has {' '.join(arch_list)}"
           + ("" if supported else
              " -- install a newer torch build (e.g. whl/cu128 or later for sm_120)"))

    # cuDNN
    cudnn_ok = torch.backends.cudnn.is_available()
    report("cuDNN available", cudnn_ok,
           f"version {torch.backends.cudnn.version()}" if cudnn_ok else "")

    # Basic tensor op + correctness vs CPU
    try:
        torch.manual_seed(0)
        a = torch.randn(1024, 1024)
        b = torch.randn(1024, 1024)
        ref = a @ b
        got = (a.to(dev) @ b.to(dev)).cpu()
        err = (ref - got).abs().max().item()
        report("FP32 matmul matches CPU", err < 1e-2, f"max abs err {err:.2e}")
    except Exception as e:  # noqa: BLE001
        report("FP32 matmul matches CPU", False, repr(e))

    # Half precision (what you'll use for LLM inference/training)
    for dtype in (torch.float16, torch.bfloat16):
        name = str(dtype).replace("torch.", "")
        if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
            print(f"  [INFO] {name} not supported on this GPU (needs compute capability >= 8.0)")
            continue
        try:
            x = torch.randn(2048, 2048, device=dev, dtype=dtype)
            y = (x @ x).float()
            torch.cuda.synchronize()
            report(f"{name} matmul", bool(torch.isfinite(y).all()))
        except Exception as e:  # noqa: BLE001
            report(f"{name} matmul", False, repr(e))

    # cuDNN convolution
    try:
        conv = torch.nn.Conv2d(3, 16, 3).to(dev)
        out = conv(torch.randn(8, 3, 64, 64, device=dev))
        torch.cuda.synchronize()
        report("cuDNN conv2d forward", out.shape == (8, 16, 62, 62))
    except Exception as e:  # noqa: BLE001
        report("cuDNN conv2d forward", False, repr(e))

    # Autograd / backward pass
    try:
        model = torch.nn.Sequential(
            torch.nn.Linear(512, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 10)
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(64, 512, device=dev)
        y = torch.randint(0, 10, (64,), device=dev)
        losses = []
        for _ in range(20):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        report("Training loop (backward + AdamW)", losses[-1] < losses[0],
               f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    except Exception as e:  # noqa: BLE001
        report("Training loop (backward + AdamW)", False, repr(e))

    if quick:
        return

    # Large allocation: try to grab ~75% of total VRAM
    try:
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()
        target = int(min(free, props.total_memory) * 0.75)
        blob = torch.empty(target, dtype=torch.uint8, device=dev)
        blob.fill_(1)
        torch.cuda.synchronize()
        del blob
        torch.cuda.empty_cache()
        report("Large VRAM allocation", True,
               f"{target / 1024**3:.1f} GiB of {total_gib:.1f} GiB total "
               f"({free / 1024**3:.1f} GiB was free)")
    except Exception as e:  # noqa: BLE001
        report("Large VRAM allocation", False, repr(e))

    # Throughput benchmark
    try:
        n_ = 4096
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        x = torch.randn(n_, n_, device=dev, dtype=dtype)
        for _ in range(3):
            x @ x
        torch.cuda.synchronize()
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            x @ x
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tflops = 2 * n_**3 * iters / dt / 1e12
        print(f"  [INFO] {str(dtype).replace('torch.', '')} matmul throughput: {tflops:.1f} TFLOPS")

        # Host <-> device bandwidth
        h = torch.empty(256 * 1024**2, dtype=torch.uint8).pin_memory()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        d = h.to(dev, non_blocking=True)
        torch.cuda.synchronize()
        bw = h.numel() / (time.perf_counter() - t0) / 1024**3
        print(f"  [INFO] Host->device bandwidth (pinned): {bw:.1f} GiB/s")
        del d, h
    except Exception as e:  # noqa: BLE001
        report("Benchmark", False, repr(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="skip large allocation and benchmark")
    args = ap.parse_args()

    section("System")
    print(f"  OS: {platform.platform()}")
    print(f"  Python: {sys.version.split()[0]} ({sys.executable})")

    check_driver()
    check_torch(args.quick)

    section("Summary")
    failed = [n for n, ok in RESULTS if not ok]
    print(f"  {len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        print("  Failed: " + ", ".join(failed))
        sys.exit(1)
    print("  GPU is ready to use.")


if __name__ == "__main__":
    main()
