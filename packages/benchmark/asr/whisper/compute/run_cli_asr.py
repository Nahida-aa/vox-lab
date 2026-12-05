"""在 benchmark 音频上运行 CLI 等价 ASR，对应原 run-cli-asr.ts。

Usage: python run_cli_asr.py <source-label> <param-label> [extra whisper args...]
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]
WHISPER_CLI = REPO_ROOT / "submodule" / "whisper.cpp" / "build" / "bin" / "whisper-vulkan"
MODEL = Path(os.environ.get("WHISPER_MODEL", str(REPO_ROOT / "data" / "models" / "whisper" / "ggml-large-v3-turbo.bin")))
VAD_MODEL = REPO_ROOT / "data" / "models" / "whisper" / "ggml-silero-v5.1.2.bin"
VAD_MODEL_V6 = REPO_ROOT / "data" / "models" / "whisper" / "ggml-silero-v6.2.0.bin"
RESULTS_BASE = HERE.parent / "results"

AUDIO_SOURCES = {
    "ggml-s1-raw": REPO_ROOT / "packages" / "benchmark" / "separate" / "ref" / "media" / "video_source.mp4",
    "ggml-s1-sidechain": REPO_ROOT / "packages" / "benchmark" / "separate" / "results" / "ggml-s1-sidechain"
    / "sc_t0.1_r20_a1_rel200_bgm-12" / "media" / "target_3_vocals_mixed.wav",
    "ggml-s1-vocals": REPO_ROOT / "packages" / "benchmark" / "separate" / "results" / "ggml-s1"
    / "media" / "target_3_vocals.wav",
}


def srt_time(ms: int) -> str:
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def whisper_to_segments(raw: dict) -> list[dict]:
    segments = []
    for s in raw.get("transcription") or []:
        tokens = [
            t for t in (s.get("tokens") or [])
            if (t.get("text") or "").strip()
            and not (t.get("text") or "").strip().startswith("[")
            and t.get("p") is not None
        ]
        probs = [t["p"] for t in tokens]
        confidence = None
        if probs:
            confidence = {"avg": round(sum(probs) / len(probs), 4), "min": round(min(probs), 4)}
        segments.append(
            {
                "text": (s.get("text") or "").strip(),
                "start": (s.get("offsets") or {}).get("from", 0),
                "end": (s.get("offsets") or {}).get("to", 0),
                "confidence": confidence,
            }
        )
    return segments


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python run_cli_asr.py <source-label> <param-label> [extra whisper args...]", file=sys.stderr)
        print("Sources:", ", ".join(AUDIO_SOURCES), file=sys.stderr)
        raise SystemExit(1)

    source_label, param_label = sys.argv[1], sys.argv[2]
    source_path = AUDIO_SOURCES.get(source_label)
    if source_path is None:
        raise ValueError(f"Unknown source: {source_label}")

    extra_args = sys.argv[3:]
    lang = "zh"

    # 1. 音频预处理：.wav 直接复制，其他格式转 mono
    tmp_audio = REPO_ROOT / "packages" / "tmp" / f"cli-asr-{source_label}-{param_label}.wav"
    tmp_audio.parent.mkdir(parents=True, exist_ok=True)
    if str(source_path).endswith(".wav"):
        shutil.copy2(source_path, tmp_audio)
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(source_path), "-ac", "1", str(tmp_audio)],
            capture_output=True,
            text=True,
            timeout=30,
        )

    # 2. 构造 whisper 参数
    whisper_args = ["-m", str(MODEL), str(tmp_audio), "-l", lang, "-t", "4", "-ojf"]
    if "--vad" in extra_args:
        if "-vm" in extra_args:
            vad_model = extra_args[extra_args.index("-vm") + 1]
        else:
            vad_model = str(VAD_MODEL_V6)
        whisper_args.extend(["--vad", "-vm", vad_model])
    i = 0
    while i < len(extra_args):
        if extra_args[i] == "--vad":
            i += 1
            continue
        if extra_args[i] == "-vm":
            i += 2
            continue
        whisper_args.append(extra_args[i])
        i += 1

    size_mb = tmp_audio.stat().st_size / 1024 / 1024 if tmp_audio.exists() else 0
    print(f"[CLI-ASR] source={source_label} param={param_label}")
    print(f"  audio: {tmp_audio} ({size_mb:.1f} MB)")
    print(f"  whisper: {WHISPER_CLI}")
    print(f"  args: {' '.join(whisper_args)}")

    # 3. 运行 whisper
    json_path = Path(f"{tmp_audio}.json")
    if json_path.exists():
        json_path.unlink()
    t0 = time.perf_counter()
    r = subprocess.run([str(WHISPER_CLI), *whisper_args], capture_output=True, text=True, timeout=600)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    if r.returncode not in (0, None):
        raise RuntimeError(f"whisper exit {r.returncode}: {(r.stderr or '')[-300:]}")
    if not json_path.exists():
        raise RuntimeError(f"whisper did not produce {json_path}")

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    json_path.unlink()
    tmp_audio.unlink()

    # 4. 解析分段
    segments = whisper_to_segments(raw)
    text = " ".join(s["text"] for s in segments)
    last_end_ms = segments[-1]["end"] if segments else 0

    params_dict = {
        v.lstrip("-"): True
        for i, v in enumerate(extra_args)
        if v != "-vm" and (i == 0 or extra_args[i - 1] != "-vm")
    }
    asr_output = {
        "audio_info": {"duration": last_end_ms},
        "result": {"text": text, "segments": segments},
        "_engine": "whisper.cpp",
        "_model": str(MODEL),
        "_params": params_dict,
        "_input_audio": str(source_path),
        "_device": "vulkan",
        "_rtf": f"{elapsed_ms / last_end_ms:.3f}" if elapsed_ms > 0 and last_end_ms > 0 else "0",
    }

    # 5. 保存到 benchmark results
    result_dir = RESULTS_BASE / source_label / param_label
    metadata_dir = result_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "asr.json").write_text(
        json.dumps(asr_output, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (metadata_dir / "whisper_raw.json").write_text(
        json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    stderr = r.stderr or ""
    tm = re.search(r"whisper_print_timings:\s+total time\s+=\s+([\d.]+)\s+ms", stderr)
    lm = re.search(r"whisper_print_timings:\s+load time\s+=\s+([\d.]+)\s+ms", stderr)
    summary = {
        "label": f"{source_label}_{param_label}",
        "source": source_label,
        "params": {"label": param_label, "args": extra_args},
        "segments": len(segments),
        "audio_duration_s": last_end_ms / 1000,
        "whisper_total_ms": float(tm.group(1)) if tm else 0,
        "whisper_load_ms": float(lm.group(1)) if lm else 0,
        "elapsed_ms": elapsed_ms,
        "rtf": round(elapsed_ms / (last_end_ms or 1), 3),
        "hyp_chars": len(text),
    }
    (metadata_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[CLI-ASR] Done → {result_dir}")
    print(f"  segments={len(segments)} chars={len(text)} elapsed={elapsed_ms / 1000:.1f}s")


if __name__ == "__main__":
    main()
