"""仅 GGML-GPU benchmark，对应原 run-ggml-gpu.ts。"""
from __future__ import annotations

import sys

from bench_shared import print_summary, save_results
from ggml_gpu import benchmark_ggml_gpu


def main() -> None:
    print("=== Demucs ggml (GPU) Benchmark ===\n")
    print("Note: ggml path uses Eigen/CPU — no GPU backend exists.")
    print("This benchmark verifies CPU-only performance under the GGML label.\n")
    results = benchmark_ggml_gpu()
    print_summary(results)
    save_results(results)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Benchmark failed: {err}", file=sys.stderr)
        raise SystemExit(1)
