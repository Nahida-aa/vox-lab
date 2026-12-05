"""ORT 视频实测：分离 + whisper 转写 + WER/CER，对应原 run-video-onnx.ts。"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from bench_shared import RESULTS_DIR, REPO_ROOT, audio_duration, round_to

VIDEO_PATH = REPO_ROOT / "packages" / "benchmark" / "video_source.mp4"
TMP_WAV = REPO_ROOT / "packages" / "tmp" / "demucs-ort-video.wav"
GROUND_TRUTH = REPO_ROOT / "packages" / "benchmark" / "ref" / "metadata" / "srt_manual.json"
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
WER_PY = Path(__file__).resolve().parent / "compute" / "wer.py"
WHISPER_CLI = REPO_ROOT / "submodule" / "whisper.cpp" / "build" / "bin" / "whisper-vulkan"
MODEL = Path(os.environ.get("WHISPER_MODEL", str(REPO_ROOT / "data" / "models" / "whisper" / "ggml-large-v3-turbo.bin")))

# 让 onnx_py 包可被 import
sys.path.insert(0, str(REPO_ROOT / "packages" / "demucs"))
from onnx_py import Demucs  # noqa: E402

SEG_RE = re.compile(
    r"^\[(\d+):(\d+):(\d+)\.(\d+)\s*-->\s*(\d+):(\d+):(\d+)\.(\d+)\]\s+(.*)"
)


def extract_audio() -> float:
    print("[ORT] Extracting audio...")
    t0 = time.perf_counter()
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(VIDEO_PATH), "-vn", "-ac", "2", "-ar", "44100", str(TMP_WAV)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {(r.stderr or '')[-200:]}")
    dur = audio_duration(TMP_WAV)
    print(f"  Duration: {dur:.1f}s (extract: {time.perf_counter() - t0:.1f}s)")
    return dur


def transcribe_with_whisper(wav_path: Path) -> str:
    ld_library_path = ":".join(
        p for p in [
            str(REPO_ROOT / "submodule" / "whisper.cpp" / "build" / "src"),
            str(REPO_ROOT / "submodule" / "whisper.cpp" / "build" / "ggml" / "src"),
            str(REPO_ROOT / "submodule" / "whisper.cpp" / "build" / "ggml" / "src" / "ggml-hip"),
            os.environ.get("LD_LIBRARY_PATH", ""),
        ] if p
    )
    result = subprocess.run(
        [str(WHISPER_CLI), "-m", str(MODEL), str(wav_path), "-l", "zh", "-t", "4", "-ng"],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "LD_LIBRARY_PATH": ld_library_path},
    )
    if result.returncode != 0:
        raise RuntimeError(f"whisper-cli failed: {(result.stderr or '')[-300:]}")

    segments = []
    for line in (result.stdout or "").split("\n"):
        m = SEG_RE.match(line)
        if m:
            segments.append(
                {
                    "text": m[9].strip(),
                    "start": int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 100,
                    "end": int(m[5]) * 3600 + int(m[6]) * 60 + int(m[7]) + int(m[8]) / 100,
                }
            )

    text = " ".join(s["text"] for s in segments)
    (RESULTS_DIR / "wer-ort-video.json").write_text(
        json.dumps(
            {
                "audio_info": {"duration": 0},
                "result": {"text": text, "segments": segments},
                "_device": "cpu",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return text


def compute_wer(hyp_file: Path) -> dict:
    r = subprocess.run(
        [str(PYTHON_BIN), str(WER_PY), str(GROUND_TRUTH), str(hyp_file)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wer.py failed: {(r.stderr or '')[-200:]}")
    return json.loads(r.stdout)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not VIDEO_PATH.exists():
        print(f"Video not found: {VIDEO_PATH}", file=sys.stderr)
        raise SystemExit(1)

    dur_s = extract_audio()

    print("[ORT] Loading model...")
    t0 = time.perf_counter()
    demucs = Demucs(stems=("drums", "bass", "other", "vocals"))
    demucs.load()
    load_time_s = time.perf_counter() - t0
    print(f"  Load: {load_time_s:.1f}s")

    print("[ORT] Separating...")
    t1 = time.perf_counter()
    stems = demucs.separate(TMP_WAV)
    total_time_s = time.perf_counter() - t1
    process_time_s = total_time_s
    rtf = round_to(process_time_s / dur_s, 3)
    print(f"  Process: {process_time_s:.1f}s, RTF: {rtf}")

    # 保存全部 4 个 stem 到 ort-cpu/media/
    out_dir = RESULTS_DIR / "ort-cpu" / "media"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem_names = ("drums", "bass", "other", "vocals")
    for i, name in enumerate(stem_names):
        stem_path = out_dir / f"target_{i}_{name}.wav"
        demucs.write_wav(stems[name], stems.sample_rate, stem_path)
        print(f"  Stem saved: {stem_path}")

    # 保存 vocals 供 ASR 流水线使用
    vocals_path = RESULTS_DIR / "video-ort-vocals.wav"
    demucs.write_wav(stems.vocals, stems.sample_rate, vocals_path)
    print(f"  Vocals (root): {vocals_path}")

    print("[ORT] Transcribing with whisper...")
    transcribe_with_whisper(vocals_path)

    hyp_file = RESULTS_DIR / "wer-ort-video.json"
    result = compute_wer(hyp_file)
    wer, cer = result["wer"], result["cer"]
    print(f"  WER: {wer * 100:.2f}%, CER: {cer * 100:.2f}%")

    print("\n=== ORT Video Result ===")
    print(f"RTF: {rtf}")
    print(f"WER: {wer * 100:.2f}%")
    print(f"CER: {cer * 100:.2f}%")

    (RESULTS_DIR / "ort-video-summary.json").write_text(
        json.dumps(
            {
                "engine": "ort",
                "device": "cpu",
                "durationS": round_to(dur_s, 3),
                "loadTimeS": round_to(load_time_s, 3),
                "processTimeS": round_to(process_time_s, 3),
                "totalTimeS": round_to(total_time_s + load_time_s, 3),
                "rtf": rtf,
                "wer": round_to(wer, 4),
                "cer": round_to(cer, 4),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if TMP_WAV.exists():
        TMP_WAV.unlink()


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"Failed: {err}", file=sys.stderr)
        raise SystemExit(1)
