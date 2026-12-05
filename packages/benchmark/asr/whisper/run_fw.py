"""仅 faster-whisper benchmark，对应原 run-fw.ts。"""
from __future__ import annotations

import sys

from bench_shared import print_summary, save_results
from run_faster_whisper import benchmark_faster_whisper

RESULTS_FILE = "faster-whisper.json"


def main() -> None:
    print("=== ASR faster-whisper Benchmark ===\n")
    results = benchmark_faster_whisper()
    print_summary(results)
    save_results(results, RESULTS_FILE)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Benchmark failed: {err}", file=sys.stderr)
        raise SystemExit(1)
