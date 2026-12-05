"""whisper.cpp 参数网格扫描，对应原 benchmark-asr-params.ts。"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]
WHISPER_CLI = REPO_ROOT / "submodule" / "whisper.cpp" / "build" / "bin" / "whisper-vulkan"
MODEL = Path(os.environ.get("WHISPER_MODEL", str(REPO_ROOT / "data" / "models" / "whisper" / "ggml-large-v3-turbo.bin")))
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
VAD_MODEL = REPO_ROOT / "data" / "models" / "whisper" / "ggml-silero-v5.1.2.bin"
VAD_MODEL_V6 = REPO_ROOT / "data" / "models" / "whisper" / "ggml-silero-v6.2.0.bin"
WER_PY = REPO_ROOT / "packages" / "benchmark" / "separate" / "compute" / "wer.py"
GROUND_TRUTH = REPO_ROOT / "packages" / "benchmark" / "ref" / "metadata" / "asr_manual.json"
RESULTS_BASE = HERE.parent / "results"
TMP = REPO_ROOT / "packages" / "tmp" / "benchmark-asr-params"

AUDIO_SOURCES = [
    (
        "ggml-s1-raw",
        REPO_ROOT / "packages" / "benchmark" / "separate" / "ref" / "media" / "video_source.mp4",
    ),
    (
        "ggml-s1-sidechain",
        REPO_ROOT / "packages" / "benchmark" / "separate" / "results" / "ggml-s1-sidechain"
        / "sc_t0.1_r20_a1_rel200_bgm-12" / "media" / "target_3_vocals_mixed.wav",
    ),
    (
        "ggml-s1-vocals",
        REPO_ROOT / "packages" / "benchmark" / "separate" / "results" / "ggml-s1"
        / "media" / "target_3_vocals.wav",
    ),
]

PARAM_SETS = [
    ("baseline", []),
    ("vad-default", ["--vad"]),
    ("vad-low", ["--vad", "--vad-threshold", "0.3"]),
    ("vad-high", ["--vad", "--vad-threshold", "0.7"]),
    ("nst-050", ["--no-speech-thold", "0.50"]),
    ("nst-040", ["--no-speech-thold", "0.40"]),
    ("vad+nst-050", ["--vad", "--no-speech-thold", "0.50"]),
    ("temp-02", ["--temperature", "0.2"]),
    ("temp-04", ["--temperature", "0.4"]),
    # Round 2: short/quiet speech detection
    ("nst-020", ["--no-speech-thold", "0.20"]),
    ("nst-010", ["--no-speech-thold", "0.10"]),
    ("max-len-20", ["--max-len", "20", "--split-on-word"]),
    ("suppress-nst", ["--suppress-nst"]),
    ("nst-020+max20", ["--no-speech-thold", "0.20", "--max-len", "20", "--split-on-word"]),
    ("vad+nst-030", ["--vad", "--no-speech-thold", "0.30"]),
    ("vad-v6", ["--vad", "-vm", str(VAD_MODEL_V6)]),
    ("vad-v6+nst-020", ["--vad", "-vm", str(VAD_MODEL_V6), "--no-speech-thold", "0.20"]),
    ("vad-v6-th02", ["--vad", "-vm", str(VAD_MODEL_V6), "--vad-threshold", "0.2"]),
    # Round 3: prompt engineering
    ("prompt", ["--prompt", "转录所有声音，包括语气词如嗯啊唉哈哈"]),
    ("prompt+carry", ["--prompt", "转录所有声音，包括语气词如嗯啊唉哈哈", "--carry-initial-prompt"]),
]


def ensure_wav(source_path: Path, label: str) -> Path:
    if source_path.suffix.lower() == ".wav":
        return source_path
    TMP.mkdir(parents=True, exist_ok=True)
    out = TMP / f"{label}.wav"
    if out.exists():
        return out
    print(f"  converting {source_path.suffix} to wav...")
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(source_path), "-ac", "1", "-ar", "16000", "-f", "wav", str(out)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {(r.stderr or '')[-200:]}")
    return out


def whisper_transcribe(audio_path: Path, extra_args: list[str]) -> dict:
    json_path = Path(f"{audio_path}.json")
    if json_path.exists():
        json_path.unlink()

    args = ["-m", str(MODEL), str(audio_path), "-l", "zh", "-t", "4", "-ojf"]
    if "--vad" in extra_args:
        args.extend(["-vm", str(VAD_MODEL)])
    args.extend(extra_args)

    t0 = time.perf_counter()
    r = subprocess.run([str(WHISPER_CLI), *args], capture_output=True, text=True, timeout=600)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    stderr = r.stderr or ""
    tm = re.search(r"whisper_print_timings:\s+total time\s+=\s+([\d.]+)\s+ms", stderr)
    lm = re.search(r"whisper_print_timings:\s+load time\s+=\s+([\d.]+)\s+ms", stderr)
    timing = {"totalMs": float(tm.group(1)) if tm else 0.0, "loadMs": float(lm.group(1)) if lm else 0.0}

    if r.returncode not in (0, None):
        raise RuntimeError(f"whisper-vulkan exit {r.returncode}: {stderr[-300:]}")
    if not json_path.exists():
        raise RuntimeError(f"whisper did not produce {json_path}: {stderr[-300:]}")

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    json_path.unlink()
    return {"raw": raw, "elapsed_ms": elapsed_ms, "timing": timing}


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


def compute_cer(asr_path: Path) -> dict:
    r = subprocess.run(
        [str(PYTHON_BIN), str(WER_PY), str(GROUND_TRUTH), str(asr_path)],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    if r.returncode != 0:
        raise RuntimeError(f"wer.py failed: {(r.stderr or '')[-300:]}")
    return json.loads(r.stdout)


def run_one(source_label: str, source_path: Path, param_label: str, param_args: list[str]) -> dict:
    label = f"{source_label}_{param_label}"
    out_dir = RESULTS_BASE / source_label / param_label
    metadata_dir = out_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {label} ===")
    print(f"  audio: {source_path}")
    print(f"  args: {' '.join(param_args) or '(none)'}")

    audio_wav = ensure_wav(source_path, source_label)
    transcribed = whisper_transcribe(audio_wav, param_args)
    segments = whisper_to_segments(transcribed["raw"])
    text = " ".join(s["text"] for s in segments)
    audio_dur_ms = segments[-1]["end"] if segments else 0
    rtf = transcribed["timing"]["totalMs"] / audio_dur_ms if audio_dur_ms > 0 else 0

    (metadata_dir / "whisper_raw.json").write_text(
        json.dumps(transcribed["raw"], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    asr_output = {
        "audio_info": {"duration": audio_dur_ms},
        "result": {"text": text, "segments": segments},
        "_engine": "whisper.cpp",
        "_device": "vulkan",
        "_rtf": f"{rtf:.3f}",
        "_params": {"source": source_label, "label": param_label, "args": param_args},
    }
    asr_path = metadata_dir / "asr.json"
    asr_path.write_text(json.dumps(asr_output, indent=2, ensure_ascii=False), encoding="utf-8")

    wer_result = compute_cer(asr_path)
    summary = {
        "label": label,
        "source": source_label,
        "params": {"label": param_label, "args": param_args},
        "segments": len(segments),
        "audio_duration_s": round(audio_dur_ms / 1000, 1),
        "whisper_total_ms": transcribed["timing"]["totalMs"],
        "whisper_load_ms": transcribed["timing"]["loadMs"],
        "elapsed_ms": transcribed["elapsed_ms"],
        "rtf": round(rtf, 3),
        "wer": wer_result["wer"],
        "cer": wer_result["cer"],
        "hyp_chars": wer_result["hyp_chars"],
        "ref_chars": wer_result["ref_chars"],
        "hyp_words": wer_result["hyp_words"],
        "ref_words": wer_result["ref_words"],
    }
    (metadata_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"  segs={len(segments)} dur={audio_dur_ms / 1000:.1f}s RTF={rtf:.3f}")
    print(f"  WER={wer_result['wer'] * 100:.2f}% CER={wer_result['cer'] * 100:.2f}%")
    return summary


def main() -> None:
    results: list[dict] = []
    for source_label, source_path in AUDIO_SOURCES:
        for param_label, param_args in PARAM_SETS:
            summary_path = RESULTS_BASE / source_label / param_label / "metadata" / "summary.json"
            if summary_path.exists():
                print(f"[skip] {source_label}_{param_label} already done")
                results.append(json.loads(summary_path.read_text(encoding="utf-8")))
                continue
            results.append(run_one(source_label, source_path, param_label, param_args))

    print("\n======= SUMMARY =======")
    print("source          | param          | segs | dur(s)  | RTF    | WER%   | CER%   | hyp_ch | ref_ch")
    print("----------------|----------------|------|---------|--------|--------|--------|-------|-------")
    for r in results:
        print(
            f"{r['source']:<16} | {r['params']['label']:<16} | {r['segments']:>4} | "
            f"{r['audio_duration_s']:>7} | {r['rtf']:>6} | "
            f"{r['wer'] * 100:6.2f}% | {r['cer'] * 100:6.2f}% | "
            f"{r['hyp_chars']:>7} | {r['ref_chars']:>7}"
        )


if __name__ == "__main__":
    main()
