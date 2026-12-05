"""仅 whisper.cpp GGUF benchmark，对应原 run-gguf.ts。"""
from __future__ import annotations

import sys

from bench_shared import print_summary, save_results
from run_whisper_gguf import benchmark_whisper_gguf

RESULTS_FILE = "whisper-gguf.json"


def main() -> None:
    print("=== whisper.cpp GGUF Benchmark ===\n")
    results = benchmark_whisper_gguf()
    print_summary(results)
    save_results(results, RESULTS_FILE)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Benchmark failed: {err}", file=sys.stderr)
        raise SystemExit(1)
