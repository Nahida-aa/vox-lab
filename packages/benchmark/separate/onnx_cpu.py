"""ONNX 后端 benchmark（调用 packages/demucs/onnx_py 中的 Demucs）。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from bench_shared import (
    AUDIO_KEYS,
    BenchmarkResult,
    REF_DIR,
    REPO_ROOT,
    audio_duration,
    round_to,
)

# 让 onnx_py 包可被 import
sys.path.insert(0, str(REPO_ROOT / "packages" / "demucs"))
from onnx_py import Demucs  # noqa: E402


def benchmark_onnx() -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []
    device = "cpu"

    print("[ONNX] Loading model...")
    t0 = time.perf_counter()
    model = Demucs(execution_provider="cpu", stems=("drums", "bass", "other", "vocals"))
    model.load()
    load_time_s = time.perf_counter() - t0
    print(f"[ONNX] Model loaded in {load_time_s:.1f}s")

    for key in AUDIO_KEYS:
        audio_path = REF_DIR / f"{key}.wav"
        if not audio_path.exists():
            print(f"[ONNX] {audio_path} not found, skipping")
            continue
        duration_s = audio_duration(audio_path)
        print(f"[ONNX] Processing {key} ({duration_s:.1f}s)...")

        t1 = time.perf_counter()
        model.separate(audio_path)
        process_time_s = time.perf_counter() - t1

        results.append(
            BenchmarkResult(
                engine="ort",
                device=device,
                audio_key=key,
                audio_duration_s=round_to(duration_s, 3),
                load_time_s=round_to(load_time_s, 3),
                process_time_s=round_to(process_time_s, 3),
                total_time_s=round_to(load_time_s + process_time_s, 3),
                rtf=round_to(process_time_s / duration_s, 3),
            )
        )
        print(f"  RTF: {results[-1].rtf}")

    return results
