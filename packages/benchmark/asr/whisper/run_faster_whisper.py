"""faster-whisper 后端 benchmark。"""
from __future__ import annotations

import re
import shutil
import subprocess
import time
from pathlib import Path

from bench_shared import (
    PYTHON_BIN,
    REPO_ROOT,
    RESULTS_DIR,
    VIDEO_PATH,
    BenchmarkResult,
    round_to,
)

SCRIPT = REPO_ROOT / "packages" / "cli" / "scripts" / "asr" / "run.py"

CONFIGS = [
    ("GPU (float16)", "cuda", []),
    ("CPU (float32)", "cpu", ["--cpu", "--compute-type", "float32"]),
    ("CPU (int8)", "cpu", ["--cpu"]),
]


def measure_load_time(extra_args: list[str]) -> float:
    t0 = time.perf_counter()
    result = subprocess.run(
        [str(PYTHON_BIN), str(SCRIPT), "--benchmark-load", *extra_args],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise RuntimeError(f"--benchmark-load failed: {(result.stderr or '')[-300:]}")
    return time.perf_counter() - t0


def benchmark_faster_whisper() -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []

    for label, device, extra_args in CONFIGS:
        print(f"[faster-whisper] {label} — measuring load time...")
        try:
            load_time_s = round_to(measure_load_time(extra_args), 3)
            print(f"  Load: {load_time_s}s")
        except Exception as err:
            print(f"  Load failed: {err}")
            continue

        print(f"[faster-whisper] {label} — transcribing...")
        out_dir = RESULTS_DIR / f"fw-{device}-{int(time.time() * 1000)}"
        out_dir.mkdir(parents=True, exist_ok=True)

        t1 = time.perf_counter()
        result = subprocess.run(
            [str(PYTHON_BIN), str(SCRIPT), str(VIDEO_PATH), str(out_dir), "en", *extra_args],
            capture_output=True,
            text=True,
            timeout=600,
        )

        if result.returncode != 0:
            print(f"  Transcribe failed: {(result.stderr or '')[-300:]}")
            shutil.rmtree(out_dir, ignore_errors=True)
            continue

        process_time_s = round_to(time.perf_counter() - t1, 3)
        m = re.search(r"\((\w+)\)", label)
        compute_type = m.group(1) if m else "int8"

        results.append(
            BenchmarkResult(
                engine="faster-whisper",
                device=device,
                audio_duration_s=170,
                load_time_s=load_time_s,
                process_time_s=process_time_s,
                total_time_s=round_to(load_time_s + process_time_s, 3),
                rtf=round_to(process_time_s / 170, 3),
                compute_type=compute_type,
            )
        )
        print(f"  RTF: {results[-1].rtf}")
        shutil.rmtree(out_dir, ignore_errors=True)

    return results
