"""GGML-GPU benchmark（demucs.cpp 实际只有 Eigen/CPU，无 GPU 后端）。"""
from ggml_cpu import benchmark_ggml_gpu

__all__ = ["benchmark_ggml_gpu"]
