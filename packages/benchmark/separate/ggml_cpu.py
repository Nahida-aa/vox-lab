"""GGML (demucs.cpp / Eigen + OpenBLAS) CPU 后端 benchmark。"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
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

BIN = REPO_ROOT / "submodule" / "demucs.cpp" / "build" / "demucs_mt.cpp.main"
BIN_ST = REPO_ROOT / "submodule" / "demucs.cpp" / "build" / "demucs.cpp.main"
GGML_MODEL = REPO_ROOT / "packages" / "tmp" / "demucs-ggml" / "ggml-model-htdemucs-4s-f16.bin"

# 物理核数：遵循 Eigen 建议（OMP_NUM_THREADS = 物理核数）
# MT 策略：4 个 std::thread × 2 个 OMP 线程 = 8（对应 8 核 Ryzen 7 H 255）
NUM_PHYSICAL_CORES = 8
NUM_MT_THREADS = 4
OMP_THREADS = NUM_PHYSICAL_CORES // NUM_MT_THREADS


def _env_omp() -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": str(OMP_THREADS)}


def _parse_load_time(stdout: str) -> float:
    m = re.search(r"Loaded model .+ in ([\d.]+) s", stdout)
    return float(m.group(1)) if m else 0.0


def benchmark_ggml_gpu() -> list[BenchmarkResult]:
    """GGML-GPU 标签：demucs.cpp 只有 Eigen/CPU，没有 GPU 后端。"""
    return _benchmark_ggml(engine="ggml-gpu", label="GGML-GPU", loadtest="/tmp/demucs-ggml-gpu-loadtest/")


def benchmark_ggml() -> list[BenchmarkResult]:
    return _benchmark_ggml(engine="ggml", label="GGML", loadtest="/tmp/demucs-ggml-loadtest/")


def _benchmark_ggml(*, engine: str, label: str, loadtest: str) -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []

    # 优先使用支持 OpenBLAS 的 MT 二进制
    use_mt = BIN.exists()
    bin_path = BIN if use_mt else BIN_ST

    print(f"[{label}] Loading model...")
    if use_mt:
        load_args = [str(GGML_MODEL), str(REF_DIR / "short.wav"), loadtest, str(NUM_MT_THREADS)]
    else:
        load_args = [str(GGML_MODEL), str(REF_DIR / "short.wav"), loadtest]
    t0 = time.perf_counter()
    load_result = subprocess.run(load_args, executable=str(bin_path), capture_output=True, text=True, timeout=120, env=_env_omp())
    stdout = load_result.stdout or ""
    load_time_s = (
        _parse_load_time(stdout)
        if load_result.returncode == 0
        else time.perf_counter() - t0
    )
    shutil.rmtree(loadtest, ignore_errors=True)
    print(f"[{label}] Model loaded in {load_time_s:.3f}s")

    for key in AUDIO_KEYS:
        audio_path = REF_DIR / f"{key}.wav"
        if not audio_path.exists():
            print(f"[{label}] {audio_path} not found, skipping")
            continue
        duration_s = audio_duration(audio_path)
        print(f"[{label}] Processing {key} ({duration_s:.1f}s)...")

        out_dir = RESULTS_DIR / f"{engine}-{key}-{int(time.time() * 1000)}"
        out_dir.mkdir(parents=True, exist_ok=True)

        if use_mt:
            run_args = [str(GGML_MODEL), str(audio_path), str(out_dir), str(NUM_MT_THREADS)]
        else:
            run_args = [str(GGML_MODEL), str(audio_path), str(out_dir)]

        t1 = time.perf_counter()
        result = subprocess.run(run_args, executable=str(bin_path), capture_output=True, text=True, timeout=600, env=_env_omp())

        if result.returncode != 0:
            print(f"[{label}] {key} failed:", (result.stderr or "")[-300:])
            shutil.rmtree(out_dir, ignore_errors=True)
            continue

        total_time_s = time.perf_counter() - t1
        process_time_s = round_to(total_time_s - load_time_s, 3)
        results.append(
            BenchmarkResult(
                engine=engine,
                device="cpu",
                audio_key=key,
                audio_duration_s=round_to(duration_s, 3),
                load_time_s=round_to(load_time_s, 3),
                process_time_s=process_time_s,
                total_time_s=round_to(total_time_s, 3),
                rtf=round_to(process_time_s / duration_s, 3),
            )
        )
        print(f"  RTF: {results[-1].rtf}")
        shutil.rmtree(out_dir, ignore_errors=True)

    return results
