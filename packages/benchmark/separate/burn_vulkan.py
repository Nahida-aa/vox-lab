"""Burn (Vulkan) 后端 benchmark。"""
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
    RESULTS_DIR,
    audio_duration,
    round_to,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
# demucs-burn 从 vox-lab GitHub Release 下载，平铺在 data/bin
BURN_BIN = REPO_ROOT / "data" / "bin" / "demucs-burn-wgpu"


def parse_stdout(stdout: str, key: str) -> float:
    m = re.search(rf"{key}:\s*([\d.]+)", stdout)
    return float(m.group(1)) if m else 0.0


def benchmark_burn_vulkan() -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []

    if not BURN_BIN.exists():
        print(
            f"[Burn] Binary not found at {BURN_BIN}. Download with: "
            "cargo run -p cli -- env ensure demucs_burn_wgpu_bin",
            file=__import__("sys").stderr,
        )
        return results

    print("[Burn] Loading model...")
    load_result = subprocess.run(
        [str(BURN_BIN), "--benchmark-load"], capture_output=True, text=True, timeout=120
    )
    stdout = load_result.stdout or ""
    load_time_s = parse_stdout(stdout, "Benchmark-Load-Time") if load_result.returncode == 0 else 0.0
    print(f"[Burn] Model loaded in {load_time_s:.3f}s")

    for key in AUDIO_KEYS:
        audio_path = REF_DIR / f"{key}.wav"
        if not audio_path.exists():
            print(f"[Burn] {audio_path} not found, skipping")
            continue
        duration_s = audio_duration(audio_path)
        print(f"[Burn] Processing {key} ({duration_s:.1f}s)...")

        out_dir = RESULTS_DIR / f"burn-{key}-{int(time.time() * 1000)}"
        out_dir.mkdir(parents=True, exist_ok=True)

        result = subprocess.run(
            [str(BURN_BIN), "--warmup", str(audio_path), str(out_dir)],
            capture_output=True,
            text=True,
            timeout=600,
        )

        if result.returncode != 0:
            print(f"[Burn] {key} failed:", (result.stderr or "")[-300:])
            shutil.rmtree(out_dir, ignore_errors=True)
            continue

        gen_time_s = parse_stdout(result.stdout or "", "Benchmark-Gen-Time")
        results.append(
            BenchmarkResult(
                engine="burn",
                device="vulkan",
                audio_key=key,
                audio_duration_s=round_to(duration_s, 3),
                load_time_s=round_to(load_time_s, 3),
                process_time_s=round_to(gen_time_s, 3),
                total_time_s=round_to(load_time_s + gen_time_s, 3),
                rtf=round_to(gen_time_s / duration_s, 3),
            )
        )
        print(f"  RTF: {results[-1].rtf}")
        shutil.rmtree(out_dir, ignore_errors=True)

    return results


def main() -> None:
    print("=== Demucs Burn (Vulkan) Benchmark ===\n")
    results = benchmark_burn_vulkan()
    if not results:
        print("No results. Build the binary first.", file=__import__("sys").stderr)
        raise SystemExit(1)
    print("\n--- Results ---")
    print(f"{'Engine':<6}\t{'Device':<8}\t{'Audio':<8}\tDur(s)\tLoad(s)\tGen(s)\tRTF")
    for r in results:
        print(
            f"{r.engine:<6}\t{r.device:<8}\t{r.audio_key:<8}\t"
            f"{r.audio_duration_s:.1f}\t{r.load_time_s:.1f}\t{r.process_time_s:.1f}\t{r.rtf:.3f}"
        )


if __name__ == "__main__":
    main()
