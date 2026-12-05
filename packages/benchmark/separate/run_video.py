"""视频实测：对比 GGML (shift=1) vs PyTorch (shifts=1/3)，对应原 run-video.ts。"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from bench_shared import RESULTS_DIR, REPO_ROOT, audio_duration, round_to

VIDEO_PATH = REPO_ROOT / "packages" / "benchmark" / "video_source.mp4"
TMP_AUDIO = REPO_ROOT / "packages" / "tmp" / "demucs-video-bench.wav"
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
PYTORCH_SCRIPT = REPO_ROOT / "packages" / "cli" / "scripts" / "separate" / "run.py"
GGML_BIN = REPO_ROOT / "submodule" / "demucs.cpp" / "build" / "demucs_mt.cpp.main"
GGML_MODEL = REPO_ROOT / "packages" / "tmp" / "demucs-ggml" / "ggml-model-htdemucs-4s-f16.bin"


def extract_audio() -> float:
    print("[video] Extracting audio...")
    t0 = time.perf_counter()
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(VIDEO_PATH), "-vn", "-ac", "2", "-ar", "44100", str(TMP_AUDIO)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {(r.stderr or '')[-200:]}")
    dur = audio_duration(TMP_AUDIO)
    print(f"  Duration: {dur:.1f}s ({time.perf_counter() - t0:.1f}s)")
    return dur


def run_pytorch(dur_s: float, shifts: int, label: str) -> None:
    print(f"\n[PyTorch shifts={shifts}] {label}...")
    t0 = time.perf_counter()
    out_dir = RESULTS_DIR / f"video-pytorch-s{shifts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    r = subprocess.run(
        [str(PYTHON_BIN), str(PYTORCH_SCRIPT), str(TMP_AUDIO), str(out_dir),
         "--device", "cpu", "--shifts", str(shifts)],
        capture_output=True,
        text=True,
        timeout=3600,
    )

    if r.returncode != 0:
        print(f"  FAILED: {(r.stderr or '')[-300]}", file=sys.stderr)
        return

    wall_s = time.perf_counter() - t0
    src = out_dir / "media" / "target_3_vocals.wav"
    if src.exists():
        dst = RESULTS_DIR / f"video-pytorch-shifts{shifts}-vocals.wav"
        shutil.copy2(src, dst)
        print(f"  WAV saved: {dst}")
    print(f"  wall={wall_s:.1f}s RTF={round_to(wall_s / dur_s, 3)}")


def run_ggml(dur_s: float, label: str) -> None:
    print(f"\n[GGML shift=1] {label}...")
    t0 = time.perf_counter()
    out_dir = RESULTS_DIR / "video-ggml-s1"
    out_dir.mkdir(parents=True, exist_ok=True)

    r = subprocess.run(
        [str(GGML_BIN), str(GGML_MODEL), str(TMP_AUDIO), str(out_dir), "4"],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
    )

    if r.returncode != 0:
        print(f"  FAILED: {(r.stderr or '')[-300]}", file=sys.stderr)
        return

    wall_s = time.perf_counter() - t0
    src = out_dir / "target_3_vocals.wav"
    if src.exists():
        dst = RESULTS_DIR / "video-ggml-shifts1-vocals.wav"
        shutil.copy2(src, dst)
        print(f"  WAV saved: {dst}")
    print(f"  wall={wall_s:.1f}s RTF={round_to(wall_s / dur_s, 3)}")


def run_ort(dur_s: float, label: str) -> None:
    print(f"\n[ORT no-shift] {label}...")
    print("  (ORT 侧为 Python 实现；调用 onnx_cpu.benchmark_onnx 或 run_onnx.py)")


def main() -> None:
    if not VIDEO_PATH.exists():
        print(f"Video not found: {VIDEO_PATH}", file=sys.stderr)
        raise SystemExit(1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dur_s = extract_audio()

    print("\n=== shifts=1 (公平对比) ===")
    run_pytorch(dur_s, 1, "shifts=1")
    run_ggml(dur_s, "shift=1")
    run_ort(dur_s, "no shift")

    print("\n=== shifts=3 (高质量) ===")
    run_pytorch(dur_s, 3, "shifts=3")

    print("\n=== 结果文件 ===")
    for f in RESULTS_DIR.iterdir():
        if "video-" in f.name and f.name.endswith(".wav"):
            print(f"  {f.name} ({f.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Failed: {err}", file=sys.stderr)
        raise SystemExit(1)
