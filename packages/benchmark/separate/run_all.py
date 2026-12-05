"""跑全部后端，对应原 run-all.ts。"""
from __future__ import annotations

import json
import sys

from bench_shared import RESULTS_DIR, print_summary
from onnx_cpu import benchmark_onnx
from pytorch_cpu import benchmark_pytorch
from ggml_cpu import benchmark_ggml
from ggml_gpu import benchmark_ggml_gpu


def main() -> None:
    all_results = []
    print("=== Demucs Separation Benchmark ===\n")

    print("--- PyTorch CPU (shifts=3) ---")
    all_results.extend(benchmark_pytorch(3))

    print("\n--- PyTorch CPU (shifts=1, fair comparison) ---")
    all_results.extend(benchmark_pytorch(1))

    print("\n--- ONNX CPU ---")
    all_results.extend(benchmark_onnx())

    print("\n--- GGML CPU ---")
    all_results.extend(benchmark_ggml())

    print("\n--- GGML GPU (Eigen/CPU, no GPU backend) ---")
    all_results.extend(benchmark_ggml_gpu())

    from dataclasses import asdict
    print_summary(all_results)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "separate-bench.json"
    path.write_text(json.dumps([asdict(r) for r in all_results], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to {path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Benchmark failed: {err}", file=sys.stderr)
        raise SystemExit(1)
