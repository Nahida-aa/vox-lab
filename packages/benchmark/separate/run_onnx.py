"""仅 ONNX benchmark，对应原 run-onnx.ts。"""
from __future__ import annotations

import sys

from bench_shared import print_summary, save_results
from onnx_cpu import benchmark_onnx


def main() -> None:
    print("=== Demucs ONNX CPU Benchmark ===\n")
    results = benchmark_onnx()
    print_summary(results)
    save_results(results)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Benchmark failed: {err}", file=sys.stderr)
        raise SystemExit(1)
