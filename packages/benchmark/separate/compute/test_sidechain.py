"""Sidechain compression 参数扫描，对应原 test-sidechain.ts。"""
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
WER_PY = HERE / "wer.py"
GROUND_TRUTH = REPO_ROOT / "packages" / "benchmark" / "ref" / "metadata" / "srt_manual.json"
WHISPER_CLI = REPO_ROOT / "submodule" / "whisper.cpp" / "build" / "bin" / "whisper-vulkan"
MODEL = Path(os.environ.get("WHISPER_MODEL", str(REPO_ROOT / "data" / "models" / "whisper" / "ggml-large-v3-turbo.bin")))

RESULTS_DIR = REPO_ROOT / "packages" / "benchmark" / "separate" / "results" / "ggml-s1-sidechain"
MEDIA_DIR = REPO_ROOT / "packages" / "benchmark" / "separate" / "results" / "ggml-s1" / "media"


@dataclass
class SidechainParams:
    threshold: float
    ratio: int
    attack: int
    release: int
    reduce_bgm: int  # dB


def param_label(p: SidechainParams) -> str:
    return f"sc_t{p.threshold}_r{p.ratio}_a{p.attack}_rel{p.release}_bgm{p.reduce_bgm}"


def ffmpeg_mix(p: SidechainParams, vocals_path: Path, bgm_path: Path, out_path: Path) -> None:
    sc = f"threshold={p.threshold}:ratio={p.ratio}:attack={p.attack}:release={p.release}"
    if p.reduce_bgm != 0:
        filt = (
            f"[0:a]asplit[v][v_key];[1:a][v_key]sidechaincompress={sc}[bgm_sc];"
            f"[bgm_sc]volume={p.reduce_bgm}dB[bgm_final];"
            f"[v][bgm_final]amix=inputs=2:duration=first:weights=1 1[out]"
        )
    else:
        filt = (
            f"[0:a]asplit[v][v_key];[1:a][v_key]sidechaincompress={sc}[bgm_sc];"
            f"[v][bgm_sc]amix=inputs=2:duration=first:weights=1 1[out]"
        )
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(vocals_path), "-i", str(bgm_path),
         "-filter_complex", filt, "-map", "[out]", str(out_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {(r.stderr or '')[-200:]}")


def whisper_transcribe(audio_path: Path) -> dict:
    r = subprocess.run(
        [str(WHISPER_CLI), "-m", str(MODEL), str(audio_path), "-l", "zh", "-t", "4", "-ojf"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    json_path = Path(f"{audio_path}.json")
    if not json_path.exists():
        raise RuntimeError(f"whisper did not produce {json_path}")
    return json.loads(json_path.read_text(encoding="utf-8"))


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


def run_one(p: SidechainParams) -> dict:
    label = param_label(p)
    out_dir = RESULTS_DIR / label
    media_out = out_dir / "media"
    metadata_out = out_dir / "metadata"
    media_out.mkdir(parents=True, exist_ok=True)
    metadata_out.mkdir(parents=True, exist_ok=True)

    vocals = MEDIA_DIR / "target_3_vocals.wav"
    bgm = MEDIA_DIR / "target_bgm.wav"
    mixed_path = media_out / "target_3_vocals_mixed.wav"

    print(f"\n=== {label} ===")

    t0 = time.perf_counter()
    ffmpeg_mix(p, vocals, bgm, mixed_path)
    print(f"  mix: {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    raw = whisper_transcribe(mixed_path)
    whisper_elapsed = time.perf_counter() - t1
    print(f"  whisper: {whisper_elapsed:.2f}s")

    (metadata_out / "whisper_raw.json").write_text(
        json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    raw_transcription = raw.get("transcription")
    if isinstance(raw_transcription, list):
        raw_segments = raw_transcription
    elif isinstance(raw_transcription, dict):
        raw_segments = raw_transcription.get("segments") or []
    else:
        raw_segments = []

    segments = []
    for s in raw_segments:
        words = []
        for t in s.get("tokens") or []:
            txt = (t.get("text") or "").strip()
            if txt and not txt.startswith("[") and (t.get("offsets") or {}).get("from") is not None:
                words.append(
                    {
                        "word": txt,
                        "start": (t.get("offsets") or {}).get("from", 0),
                        "end": (t.get("offsets") or {}).get("to", 0),
                        "probability": t.get("p"),
                    }
                )
        segments.append(
            {
                "text": (s.get("text") or "").strip(),
                "start": (s.get("offsets") or {}).get("from", 0),
                "end": (s.get("offsets") or {}).get("to", 0),
                "words": words,
            }
        )

    text = " ".join(s["text"] for s in segments)
    audio_dur_ms = segments[-1]["end"] if segments else 0
    rtf = whisper_elapsed / max(audio_dur_ms / 1000, 1)

    asr_output = {
        "audio_info": {"duration": audio_dur_ms},
        "result": {"text": text, "segments": segments},
        "_engine": "whisper.cpp",
        "_device": "vulkan",
        "_rtf": f"{rtf:.3f}",
        "_params": asdict(p),
    }
    asr_path = metadata_out / "asr.json"
    asr_path.write_text(json.dumps(asr_output, indent=2, ensure_ascii=False), encoding="utf-8")

    t2 = time.perf_counter()
    result = compute_cer(asr_path)
    print(f"  cer: {time.perf_counter() - t2:.2f}s")

    print(f"  RTF: {rtf:.3f} ({whisper_elapsed:.1f}s / {audio_dur_ms / 1000:.1f}s)")
    print(f"  WER: {result['wer'] * 100:.2f}% | CER: {result['cer'] * 100:.2f}%")
    print(f"  Hyp chars: {result['hyp_chars']}, Ref chars: {result['ref_chars']}")

    summary = {"label": label, "params": asdict(p), "rtf": round(rtf, 3), **result}
    (metadata_out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    param_sets = [
        # Baseline（当前默认值）
        SidechainParams(0.1, 20, 1, 500, -12),
        # 更高的 BGM 混入量
        SidechainParams(0.1, 20, 1, 500, -6),
        SidechainParams(0.1, 20, 1, 500, -3),
        SidechainParams(0.1, 20, 1, 500, 0),
        # 更低的 threshold（压缩器更早介入 → 更多 BGM ducking → 混音中 BGM 更少）
        SidechainParams(0.05, 20, 1, 500, -12),
        SidechainParams(0.01, 20, 1, 500, -12),
        # 更低的 ratio（压缩更温和 → 更多 BGM 透出）
        SidechainParams(0.1, 10, 1, 500, -12),
        SidechainParams(0.1, 4, 1, 500, -12),
        # 更快的 release（语音间隙 BGM 恢复更快）
        SidechainParams(0.1, 20, 1, 200, -12),
        SidechainParams(0.1, 20, 1, 100, -12),
    ]

    results = []
    for p in param_sets:
        label = param_label(p)
        summary_path = RESULTS_DIR / label / "metadata" / "summary.json"
        if summary_path.exists():
            print(f"[skip] {label} already done")
            results.append(json.loads(summary_path.read_text(encoding="utf-8")))
            continue
        results.append(run_one(p))

    print("\n======= SUMMARY =======")
    print("config                                       | RTF    | WER%   | CER%   | hyp_char | ref_char")
    print("---------------------------------------------|--------|--------|--------|----------|---------")
    for r in results:
        print(
            f"{param_label(SidechainParams(**r['params'])):<44} | "
            f"{r['rtf']:>6.3f} | {r['wer'] * 100:>6.2f}% | {r['cer'] * 100:>6.2f}% | "
            f"{r['hyp_chars']:>8} | {r['ref_chars']:>8}"
        )


if __name__ == "__main__":
    main()
