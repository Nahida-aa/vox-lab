"""仅 whisper-pytorch benchmark，对应原 run-wp.ts。"""
from __future__ import annotations

import sys

from bench_shared import print_summary, save_results
from run_whisper_pytorch import benchmark_whisper_pytorch

RESULTS_FILE = "whisper-pytorch.json"


def main() -> None:
    print("=== ASR whisper-pytorch Benchmark ===\n")
    results = benchmark_whisper_pytorch()
    print_summary(results)
    save_results(results, RESULTS_FILE)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Benchmark failed: {err}", file=sys.stderr)
        raise SystemExit(1)
