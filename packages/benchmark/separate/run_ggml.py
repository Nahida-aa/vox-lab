"""仅 GGML benchmark，对应原 run-ggml.ts。"""
from __future__ import annotations

import sys

from bench_shared import print_summary, save_results
from ggml_cpu import benchmark_ggml


def main() -> None:
    print("=== Demucs ggml Benchmark ===\n")
    results = benchmark_ggml()
    print_summary(results)
    save_results(results)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Benchmark failed: {err}", file=sys.stderr)
        raise SystemExit(1)
