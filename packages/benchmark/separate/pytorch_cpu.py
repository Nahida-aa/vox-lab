"""PyTorch CPU 后端 benchmark（调用 packages/cli/scripts/separate/run.py）。"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

from bench_shared import (
    AUDIO_KEYS,
    BenchmarkResult,
    REF_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    audio_duration,
    round_to,
)

SCRIPT = REPO_ROOT / "packages" / "cli" / "scripts" / "separate" / "run.py"
IS_WIN = sys.platform == "win32"
PYTHON_BIN = REPO_ROOT / ".venv" / ("Scripts" if IS_WIN else "bin") / ("python.exe" if IS_WIN else "python")


def measure_load_time(device: str, shifts: int = 3) -> float:
    print(f"[PyTorch] Measuring model load time (shifts={shifts})...")
    t0 = time.perf_counter()
    result = subprocess.run(
        [str(PYTHON_BIN), str(SCRIPT), "--benchmark-load", "--device", device, "--shifts", str(shifts)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        raise RuntimeError(f"--benchmark-load failed: {(result.stderr or '')[-300:]}")
    return time.perf_counter() - t0


def benchmark_pytorch(shifts: int = 3) -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []
    device = "cpu"

    load_time_s = round_to(measure_load_time(device, shifts), 3)
    print(f"[PyTorch] Model loaded in {load_time_s}s (shifts={shifts})")

    for key in AUDIO_KEYS:
        audio_path = REF_DIR / f"{key}.wav"
        if not audio_path.exists():
            print(f"[PyTorch] {audio_path} not found, skipping")
            continue
        duration_s = audio_duration(audio_path)
        print(f"[PyTorch] Processing {key} ({duration_s:.1f}s)...")

        out_dir = RESULTS_DIR / f"pytorch-{key}-{int(time.time() * 1000)}"
        out_dir.mkdir(parents=True, exist_ok=True)

        t1 = time.perf_counter()
        args = [str(PYTHON_BIN), str(SCRIPT), str(audio_path), str(out_dir), "--device", device, "--shifts", str(shifts)]
        timeout = 3600 if key == "long" else 600
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)

        if result.returncode != 0:
            print(f"[PyTorch] {key} failed:", (result.stderr or "")[-300:])
            shutil.rmtree(out_dir, ignore_errors=True)
            continue

        total_time_s = time.perf_counter() - t1
        process_time_s = total_time_s - load_time_s
        results.append(
            BenchmarkResult(
                engine="pytorch",
                device=device,
                audio_key=key,
                audio_duration_s=round_to(duration_s, 3),
                load_time_s=round_to(load_time_s, 3),
                process_time_s=round_to(process_time_s, 3),
                total_time_s=round_to(total_time_s, 3),
                rtf=round_to(process_time_s / duration_s, 3),
            )
        )
        print(f"  RTF: {results[-1].rtf}")
        shutil.rmtree(out_dir, ignore_errors=True)

    return results
