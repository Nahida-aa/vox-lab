"""whisper.cpp / GGUF (pywhispercpp) 后端 benchmark。"""
from __future__ import annotations

import os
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

SCRIPT = REPO_ROOT / "packages" / "cli" / "scripts" / "asr" / "pywhispercpp_bench.py"
GGUF_MODEL = REPO_ROOT / "data" / "models" / "whisper" / "ggml-large-v3-turbo.bin"
N_THREADS = os.cpu_count() or 1


def measure_load_time() -> float:
    t0 = time.perf_counter()
    result = subprocess.run(
        [str(PYTHON_BIN), str(SCRIPT), "--benchmark-load", "--model", str(GGUF_MODEL),
         "--n-threads", str(N_THREADS)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise RuntimeError(f"--benchmark-load failed: {(result.stderr or '')[-300:]}")
    return time.perf_counter() - t0


def benchmark_whisper_gguf() -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []

    print("[whisper.cpp/GGUF] Measuring load time...")
    try:
        load_time_s = round_to(measure_load_time(), 3)
        print(f"  Load: {load_time_s}s")
    except Exception as err:
        print(f"  Load failed: {err}")
        return results

    print("[whisper.cpp/GGUF] Transcribing...")
    out_dir = RESULTS_DIR / f"gguf-{int(time.time() * 1000)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t1 = time.perf_counter()
    result = subprocess.run(
        [str(PYTHON_BIN), str(SCRIPT), str(VIDEO_PATH), str(out_dir), "en",
         "--model", str(GGUF_MODEL), "--n-threads", str(N_THREADS)],
        capture_output=True,
        text=True,
        timeout=600,
    )

    if result.returncode != 0:
        print(f"  Transcribe failed: {(result.stderr or '')[-300:]}")
        shutil.rmtree(out_dir, ignore_errors=True)
        return results

    process_time_s = round_to(time.perf_counter() - t1, 3)
    results.append(
        BenchmarkResult(
            engine="whisper.cpp",
            device="cpu",
            audio_duration_s=170,
            load_time_s=load_time_s,
            process_time_s=process_time_s,
            total_time_s=round_to(load_time_s + process_time_s, 3),
            rtf=round_to(process_time_s / 170, 3),
            compute_type="gguf-float16",
        )
    )
    print(f"  RTF: {results[0].rtf}")
    shutil.rmtree(out_dir, ignore_errors=True)
    return results
