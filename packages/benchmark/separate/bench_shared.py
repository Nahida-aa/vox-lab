"""Separate benchmark 的共享常量与工具。"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
REF_DIR = HERE / "ref"
REPO_ROOT = HERE.parent.parent.parent

AUDIO_KEYS = ("short", "medium", "long")


@dataclass
class BenchmarkResult:
    engine: str
    device: str
    audio_key: str
    audio_duration_s: float
    load_time_s: float
    process_time_s: float
    total_time_s: float
    rtf: float


def read_wav_header(path: str | Path) -> dict:
    """读取 WAV 头，返回 sample_rate / num_channels / bits_per_sample / data_size。"""
    data = Path(path).read_bytes()
    if len(data) < 12 or data[0:4] != b"RIFF":
        raise ValueError("Not a valid WAV file")

    offset = 12
    sample_rate = 0
    num_channels = 0
    bits_per_sample = 0
    data_size = 0
    while offset + 8 <= len(data):
        chunk_id = data[offset:offset + 4]
        chunk_size = struct.unpack_from("<I", data, offset + 4)[0]
        if chunk_id == b"fmt ":
            num_channels = struct.unpack_from("<H", data, offset + 10)[0]
            sample_rate = struct.unpack_from("<I", data, offset + 12)[0]
            bits_per_sample = struct.unpack_from("<H", data, offset + 22)[0]
        elif chunk_id == b"data":
            data_size = chunk_size
            break
        offset += 8 + chunk_size + (chunk_size % 2)
    return {
        "sample_rate": sample_rate,
        "num_channels": num_channels,
        "bits_per_sample": bits_per_sample,
        "data_size": data_size,
    }


def audio_duration(path: str | Path) -> float:
    h = read_wav_header(path)
    if not h["sample_rate"] or not h["data_size"]:
        return 0.0
    bytes_per_sample = h["bits_per_sample"] / 8
    return h["data_size"] / (h["sample_rate"] * h["num_channels"] * bytes_per_sample)


def round_to(v: float, d: int) -> float:
    return round(v, d)


def save_results(results: list[BenchmarkResult]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "separate-bench.json"
    path.write_text(json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to {path}")


def print_summary(results: list[BenchmarkResult]) -> None:
    print("\n=== Separate Benchmark Summary ===")
    print(f"{'Engine':<12}\t{'Device':<8}\t{'Audio':<8}\tDur(s)\tLoad(s)\tProc(s)\tRTF")
    for r in results:
        print(
            f"{r.engine:<12}\t{r.device:<8}\t{r.audio_key:<8}\t"
            f"{r.audio_duration_s:.1f}\t{r.load_time_s:.1f}\t{r.process_time_s:.1f}\t{r.rtf:.3f}"
        )
