"""仅 PyTorch benchmark，对应原 run-pytorch.ts。"""
from __future__ import annotations

import json
import sys

from bench_shared import RESULTS_DIR, print_summary
from pytorch_cpu import benchmark_pytorch


def main() -> None:
    if "--shifts" in sys.argv:
        shifts = int(sys.argv[sys.argv.index("--shifts") + 1])
    else:
        shifts = 3
    print(f"=== Demucs PyTorch CPU Benchmark (shifts={shifts}) ===\n")
    results = benchmark_pytorch(shifts)
    from dataclasses import asdict
    print_summary(results)

    existing_path = RESULTS_DIR / "separate-bench.json"
    all_results: list[dict] = []
    if existing_path.exists():
        all_results = json.loads(existing_path.read_text(encoding="utf-8"))
    all_results.extend(asdict(r) for r in results)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    existing_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to {existing_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Benchmark failed: {err}", file=sys.stderr)
        raise SystemExit(1)
