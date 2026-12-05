"""whisper-cli 后端 benchmark（Vulkan / CPU）。"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from bench_shared import REPO_ROOT, RESULTS_DIR, VIDEO_PATH, BenchmarkResult, round_to

WHISPER_CLI = REPO_ROOT / "submodule" / "whisper.cpp" / "build" / "bin" / "whisper-cli"
MODEL = REPO_ROOT / "data" / "models" / "whisper" / "ggml-large-v3-turbo.bin"


def parse_timing(output: str, key: str) -> float:
    m = re.search(rf"whisper_print_timings:\s+{key}\s+=\s+([\d.]+)\s+ms", output)
    return float(m.group(1)) / 1000 if m else 0.0


def measure_load_time(no_gpu: bool) -> float:
    silent_wav = REPO_ROOT / "packages" / "tmp" / "_whisper_cli_silent.wav"
    r = subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
         "-t", "1", "-c:a", "pcm_s16le", str(silent_wav)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if r.returncode != 0:
        return 0.0

    args = ["-m", str(MODEL), str(silent_wav), "-l", "en", "-t", "4"]
    if no_gpu:
        args.append("-ng")
    result = subprocess.run(
        [str(WHISPER_CLI), *args],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "GGML_VK_DISABLE_DOT2": "1"},
    )
    return parse_timing(result.stderr or "", "load time")


def benchmark_whisper_cli() -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []

    configs = [
        ("GPU (Vulkan)", "gpu", False),
        ("CPU", "cpu", True),
    ]

    for label, device, no_gpu in configs:
        print(f"[whisper-cli] {label} — measuring load time...")
        load_time_s = round_to(measure_load_time(no_gpu), 3)
        print(f"  Load: {load_time_s}s")

        print(f"[whisper-cli] {label} — transcribing...")
        out_dir = RESULTS_DIR / f"wcli-{device}-{int(time.time() * 1000)}"
        out_dir.mkdir(parents=True, exist_ok=True)

        wav_path = out_dir / "audio.wav"
        ffmpeg_r = subprocess.run(
            ["ffmpeg", "-y", "-i", str(VIDEO_PATH), "-ar", "16000", "-ac", "1",
             "-c:a", "pcm_s16le", str(wav_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if ffmpeg_r.returncode != 0:
            print(f"  ffmpeg failed: {(ffmpeg_r.stderr or '')[-200:]}")
            shutil.rmtree(out_dir, ignore_errors=True)
            continue

        whisper_args = ["-m", str(MODEL), str(wav_path), "-l", "en", "-t", "4"]
        if no_gpu:
            whisper_args.append("-ng")

        t1 = time.perf_counter()
        result = subprocess.run(
            [str(WHISPER_CLI), *whisper_args],
            capture_output=True,
            text=True,
            timeout=600,
            env={**os.environ, "GGML_VK_DISABLE_DOT2": "1"},
        )
        elapsed = time.perf_counter() - t1

        if result.returncode != 0:
            print(f"  whisper-cli failed: {(result.stderr or '')[-200:]}")
            shutil.rmtree(out_dir, ignore_errors=True)
            continue

        output = result.stderr or result.stdout or ""
        total_time_s = parse_timing(output, "total time")
        process_time_s = round_to(total_time_s - load_time_s if total_time_s > 0 else elapsed, 3)

        results.append(
            BenchmarkResult(
                engine="whisper-cli",
                device=device,
                audio_duration_s=170,
                load_time_s=load_time_s,
                process_time_s=process_time_s,
                total_time_s=round_to(load_time_s + process_time_s, 3),
                rtf=round_to(process_time_s / 170, 3),
                compute_type="gguf-float16",
            )
        )
        print(f"  RTF: {results[-1].rtf}")
        shutil.rmtree(out_dir, ignore_errors=True)

    return results
