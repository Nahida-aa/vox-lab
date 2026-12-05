"""SMT 线程数对比，对应原 run-smt-compare.ts。"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from bench_shared import RESULTS_DIR, REPO_ROOT, audio_duration, round_to

VIDEO_PATH = REPO_ROOT / "packages" / "benchmark" / "video_source.mp4"
TMP_AUDIO = REPO_ROOT / "packages" / "tmp" / "demucs-smt-compare.wav"
GGML_BIN = REPO_ROOT / "submodule" / "demucs.cpp" / "build" / "demucs_mt.cpp.main"
GGML_MODEL = REPO_ROOT / "packages" / "tmp" / "demucs-ggml" / "ggml-model-htdemucs-4s-f16.bin"

CONFIGS = [
    ("8t-phys", "4", "2", "8 (物理核)"),
    ("16t-smt", "4", "4", "16 (含 SMT)"),
]


def extract_audio() -> float:
    print("[SMT] Extracting audio...")
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(VIDEO_PATH), "-vn", "-ac", "2", "-ar", "44100", str(TMP_AUDIO)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {(r.stderr or '')[-200:]}")
    dur = audio_duration(TMP_AUDIO)
    print(f"  Duration: {dur:.1f}s")
    return dur


def run_ggml(label: str, num_threads: str, omp_threads: str, total_threads: str, dur_s: float) -> dict:
    print(f"\n[SMT] {label} (mt={num_threads}, OMP={omp_threads}, 总={total_threads})...")

    out_dir = RESULTS_DIR / f"smt-{label}"
    shutil.rmtree(out_dir, ignore_errors=True)
    t0 = time.perf_counter()

    r = subprocess.run(
        [str(GGML_BIN), str(GGML_MODEL), str(TMP_AUDIO), str(out_dir), num_threads],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "OMP_NUM_THREADS": omp_threads},
    )

    if r.returncode != 0:
        raise RuntimeError(f"{label} failed: {(r.stderr or '')[-300:]}")
    wall_s = time.perf_counter() - t0

    # 复制 stems 到 results，带标签
    for f in out_dir.glob("*.wav"):
        dst = RESULTS_DIR / f.name.replace("target_", f"smt-{label}-stem")
        shutil.copy2(f, dst)
        print(f"  Saved: {dst}")

    # 从 stderr 解析 loadTime（GGML 打印 "Loaded model in X.XXs"）
    m = re.search(r"Loaded model in ([\d.]+)s", r.stderr or "")
    load_s = float(m.group(1)) if m else 0.0

    proc_s = wall_s - load_s
    rtf = round_to(proc_s / dur_s, 3)
    print(f"  wall={wall_s:.1f}s load={load_s:.1f}s proc={proc_s:.1f}s RTF={rtf}")
    return {"wall_s": wall_s, "load_s": load_s, "rtf": rtf}


def main() -> None:
    if not VIDEO_PATH.exists():
        print(f"Video not found: {VIDEO_PATH}", file=sys.stderr)
        raise SystemExit(1)

    dur_s = extract_audio()
    results = []
    for label, num_threads, omp_threads, total_threads in CONFIGS:
        try:
            r = run_ggml(label, num_threads, omp_threads, total_threads, dur_s)
            results.append(
                {
                    "label": label,
                    "config": f"mt={num_threads}, OMP={omp_threads}",
                    "total_threads": total_threads,
                    "wall_s": r["wall_s"],
                    "load_s": r["load_s"],
                    "proc_s": r["wall_s"] - r["load_s"],
                    "rtf": r["rtf"],
                }
            )
        except Exception as err:
            print(f"  FAILED: {err}", file=sys.stderr)

    print("\n=== SMT 对比结果（video_source.mp4, GGML）===")
    print("配置\t\t总线程\tWall(s)\tLoad(s)\tProc(s)\tRTF\tSpeedup")
    ref = results[0]["wall_s"] if results else 0.0
    for r in results:
        speedup = f"{ref / r['wall_s']:.3f}" if ref > 0 else "-"
        print(
            f"{r['config']:<16}\t{r['total_threads']:<10}\t{r['wall_s']:.1f}\t"
            f"{r['load_s']:.1f}\t{r['proc_s']:.1f}\t{r['rtf']:.3f}\t{speedup}"
        )

    if TMP_AUDIO.exists():
        TMP_AUDIO.unlink()


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Failed: {err}", file=sys.stderr)
        raise SystemExit(1)
