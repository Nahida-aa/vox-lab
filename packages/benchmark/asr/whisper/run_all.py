"""跑全部 Whisper 后端，对应原 run-all.ts。"""
from __future__ import annotations

import sys

from bench_shared import print_summary, merge_results, BenchmarkResult
from run_faster_whisper import benchmark_faster_whisper
from run_whisper_pytorch import benchmark_whisper_pytorch
from run_whisper_gguf import benchmark_whisper_gguf
from run_whisper_cli import benchmark_whisper_cli

RESULTS_FILE = "whisper-bench.json"


def main() -> None:
    all_results: list[BenchmarkResult] = []
    print("=== ASR Whisper Benchmark ===\n")

    print("--- faster-whisper ---")
    all_results.extend(benchmark_faster_whisper())

    print("\n--- whisper-pytorch ---")
    all_results.extend(benchmark_whisper_pytorch())

    print("\n--- whisper.cpp / GGUF ---")
    all_results.extend(benchmark_whisper_gguf())

    print("\n--- whisper-cli (GPU HIPBLAS) ---")
    all_results.extend(benchmark_whisper_cli())

    print_summary(all_results)
    merge_results(all_results, RESULTS_FILE)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Benchmark failed: {err}", file=sys.stderr)
        raise SystemExit(1)
