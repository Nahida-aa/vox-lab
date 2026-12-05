"""Demucs ONNX 推理的 Python 实现，供 benchmark 调用。

原 TS 的 packages/cli/src/ml/demucs/demucs.ts 已从工作树删除。本实现复用
packages/benchmark/separate/ort-ep-ab.py 中经复刻验证的前后处理：
  - 7.8s 分段、50% overlap、Hann OLA
  - 文件级 mono mean/std 归一化
  - STFT/iSTFT 在 ONNX 图内（/real_stft、/real_istft）
  - 4 个 per-stem fp16weights ONNX 模型

STFT/iSTFT 在 ONNX 图内，不在 host 侧做 FFT。
"""
from __future__ import annotations

import os
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STEMS = ("drums", "bass", "other", "vocals")
STEM_FILES = {s: f"htdemucs_ft_{s}_fp16weights.onnx" for s in STEMS}

SAMPLE_RATE = 44100
SEGMENT_LEN = 343980  # 7.8s @ 44.1kHz，导出图的固定输入
HOP_LEN = SEGMENT_LEN // 2  # 50% overlap
HANN = (0.5 * (1 - np.cos(2 * np.pi * np.arange(SEGMENT_LEN) / (SEGMENT_LEN - 1)))).astype(np.float32)

DEFAULT_MODEL_DIR = Path(os.environ.get(
    "DEMUCS_ONNX_DIR", "/home/aa/repos/env_ls/LocalDub/data/models/demucs"
))


@dataclass
class Stems:
    """分离结果。每项为 float32，shape [samples, 2]。"""

    sample_rate: int
    drums: np.ndarray
    bass: np.ndarray
    other: np.ndarray
    vocals: np.ndarray

    def __getitem__(self, name: str) -> np.ndarray:
        return getattr(self, name)


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """读取 WAV 为 float32 [samples, channels]，单声道复制为双声道。"""
    with wave.open(str(path), "rb") as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = np.frombuffer(w.readframes(n), dtype=np.int16 if width == 2 else np.int32)
    audio = raw.reshape(n, ch).astype(np.float32)
    if width == 2:
        audio /= 32768.0
    elif width == 4:
        audio /= 2147483648.0
    else:
        raise ValueError(f"unsupported sample width {width}")
    if ch == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif ch != 2:
        raise ValueError(f"unsupported channel count {ch}")
    if sr != SAMPLE_RATE:  # 线性重采样，与历史 TS 路径一致
        t = np.arange(int(n * SAMPLE_RATE / sr)) * sr / SAMPLE_RATE
        audio = np.stack([np.interp(t, np.arange(n), audio[:, c]) for c in range(2)], axis=1).astype(np.float32)
        sr = SAMPLE_RATE
    return audio, sr


class Demucs:
    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        execution_provider: str = "cpu",
        stems: tuple[str, ...] = STEMS,
        threads: int = 8,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.execution_provider = execution_provider
        self.stems = tuple(stems)
        self.threads = threads
        self._sessions: dict[str, object] = {}

    def load(self) -> None:
        """为每个目标 stem 创建 InferenceSession。"""
        import onnxruntime as ort

        providers: list[str] | None
        if self.execution_provider == "cpu":
            providers = ["CPUExecutionProvider"]
        elif self.execution_provider == "webgpu":
            import onnxruntime_ep_webgpu as webgpu

            ort.register_execution_provider_library("webgpu_ep_registration", webgpu.get_library_path())
            devices = [d for d in ort.get_ep_devices() if d.ep_name == webgpu.get_ep_name()]
            if not devices:
                raise RuntimeError("WebGPU EP device not found (check AMD_VULKAN_ICD / driver)")
        else:
            raise ValueError(f"unsupported execution provider: {self.execution_provider}")

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        for stem in self.stems:
            path = self.model_dir / STEM_FILES[stem]
            if not path.exists():
                raise FileNotFoundError(path)
            kwargs = {"sess_options": so}
            if providers is not None:
                kwargs["providers"] = providers
            self._sessions[stem] = ort.InferenceSession(str(path), **kwargs)

    def separate(self, wav_path: str | Path) -> Stems:
        """分离 4-stem，返回归一化还原后的采样（与输入同尺度）。"""
        audio, sr = read_wav(wav_path)
        total = len(audio)
        stems = self.stems
        weights = {s: np.zeros(total, dtype=np.float32) for s in stems}
        outs = {s: np.zeros((total, 2), dtype=np.float32) for s in stems}

        mono = audio.mean(axis=1)
        mean, std = float(mono.mean()), float(mono.std())
        eps = 1e-8
        norm = ((audio - mean) / (std + eps)).astype(np.float32)

        offset = 0
        while True:
            seg_len = min(SEGMENT_LEN, total - offset)
            seg = np.zeros((1, 2, SEGMENT_LEN), dtype=np.float32)
            seg[0, :, :seg_len] = norm[offset:offset + seg_len].T
            for stem in stems:
                out = self._sessions[stem].run(None, {"mix": seg})[0][0]
                idx = STEMS.index(stem)
                win = HANN[:seg_len]
                for ch in range(2):
                    outs[stem][offset:offset + seg_len, ch] += out[idx, ch, :seg_len].astype(np.float32) * win
                weights[stem][offset:offset + seg_len] += win
            if seg_len < SEGMENT_LEN:
                break
            offset += HOP_LEN

        for stem in stems:
            w = weights[stem]
            np.divide(outs[stem], w[:, None], out=outs[stem], where=w[:, None] > 1e-6)
            outs[stem] = outs[stem] * (std + eps) + mean

        return Stems(
            sample_rate=sr,
            **{s: outs[s] if s in outs else np.zeros((total, 2), dtype=np.float32) for s in STEMS},
        )

    def write_wav(self, samples: np.ndarray, sample_rate: int, out_path: str | Path) -> None:
        """写出 16-bit PCM WAV（对应 TS 的 writeWav）。"""
        with wave.open(str(out_path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
