"""Whisper benchmark 的共享常量与工具。"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
REPO_ROOT = HERE.parents[3]
VIDEO_PATH = REPO_ROOT / "packages" / "benchmark" / "ref" / "media" / "video_source.mp4"

IS_WIN = sys.platform == "win32"
PYTHON_BIN = REPO_ROOT / ".venv" / ("Scripts" if IS_WIN else "bin") / ("python.exe" if IS_WIN else "python")


@dataclass
class BenchmarkResult:
    engine: str
    device: str
    audio_duration_s: float
    load_time_s: float
    process_time_s: float
    total_time_s: float
    rtf: float
    compute_type: str | None = None
    text: str | None = None


def round_to(v: float, d: int) -> float:
    return round(v, d)


def save_results(results: list[BenchmarkResult], filename: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    path.write_text(json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to {path}")


def merge_results(results: list[BenchmarkResult], filename: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    all_results: list[dict] = []
    try:
        all_results = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    all_results.extend(asdict(r) for r in results)
    path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults merged into {path}")


def print_summary(results: list[BenchmarkResult]) -> None:
    print("\n=== ASR Benchmark Summary ===")
    print(f"{'Engine':<20}\t{'Device':<8}\tDur(s)\tLoad(s)\tProc(s)\tRTF")
    for r in results:
        engine = f"{r.engine} ({r.compute_type})" if r.compute_type else r.engine
        print(
            f"{engine:<20}\t{r.device:<8}\t{r.audio_duration_s:.1f}\t"
            f"{r.load_time_s:.1f}\t{r.process_time_s:.1f}\t{r.rtf:.3f}"
        )
