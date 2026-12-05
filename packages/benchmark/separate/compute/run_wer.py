"""对分离后的 vocals 做 whisper 转写并计算 WER，对应原 run-wer.ts。"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
RESULTS_DIR = HERE / "results"
WHISPER_BUILD = REPO_ROOT / "submodule" / "whisper.cpp" / "build"
WHISPER_CLI = WHISPER_BUILD / "bin" / "whisper-vulkan"
MODEL = Path(os.environ.get("WHISPER_MODEL", str(REPO_ROOT / "data" / "models" / "whisper" / "ggml-large-v3-turbo.bin")))
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
WER_PY = HERE / "wer.py"
GROUND_TRUTH = REPO_ROOT / "packages" / "benchmark" / "ref" / "metadata" / "srt_manual.json"

VOCALS = [
    ("ggml-shifts1", RESULTS_DIR / "video-ggml-shifts1-vocals.wav"),
    ("pytorch-shifts1", RESULTS_DIR / "video-pytorch-shifts1-vocals.wav"),
    ("pytorch-shifts3", RESULTS_DIR / "video-pytorch-shifts3-vocals.wav"),
]

SEG_RE = re.compile(
    r"^\[(\d+):(\d+):(\d+)\.(\d+)\s*-->\s*(\d+):(\d+):(\d+)\.(\d+)\]\s+(.*)"
)


def parse_whisper_segments(stdout: str) -> dict:
    segments = []
    for line in stdout.split("\n"):
        m = SEG_RE.match(line)
        if m:
            start_s = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 100
            end_s = int(m[5]) * 3600 + int(m[6]) * 60 + int(m[7]) + int(m[8]) / 100
            segments.append(
                {
                    "text": m[9].strip(),
                    "start": round(start_s * 1000),
                    "end": round(end_s * 1000),
                }
            )
    return {"text": " ".join(s["text"] for s in segments), "segments": segments}


def transcribe(label: str, wav_path: Path) -> dict:
    print(f"[WER] Transcribing {label}...")
    t0 = time.perf_counter()
    ld_library_path = ":".join(
        p for p in [
            str(WHISPER_BUILD / "src"),
            str(WHISPER_BUILD / "ggml" / "src"),
            str(WHISPER_BUILD / "ggml" / "src" / "ggml-hip"),
            os.environ.get("LD_LIBRARY_PATH", ""),
        ] if p
    )
    result = subprocess.run(
        [
            str(WHISPER_CLI), "-m", str(MODEL), str(wav_path),
            "-l", "zh", "-t", "4", "--print-progress", "-ng",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "LD_LIBRARY_PATH": ld_library_path},
    )
    wall_s = time.perf_counter() - t0
    if result.returncode != 0:
        raise RuntimeError(f"whisper-cli failed for {label}: {(result.stderr or '')[-300:]}")
    parsed = parse_whisper_segments(result.stdout or "")
    return {**parsed, "wall_s": wall_s}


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
    results = []

    for label, path in VOCALS:
        if not path.exists():
            print(f"  SKIP: {path} not found")
            continue

        transcribed = transcribe(label, path)
        hyp_file = RESULTS_DIR / f"wer-{label}.json"
        hyp_file.write_text(
            json.dumps(
                {
                    "audio_info": {"duration": 0},
                    "result": {
                        "text": transcribed["text"],
                        "segments": transcribed["segments"],
                    },
                    "_device": "gpu",
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        result = compute_wer(hyp_file)
        results.append(
            {
                "label": label,
                "wall_s": transcribed["wall_s"],
                "refWords": result["ref_words"],
                "hypWords": result["hyp_words"],
                "wer": result["wer"],
                "cer": result["cer"],
            }
        )

    print("\n=== WER 对比 ===")
    print(f"{'Backend':<16}\tWall(s)\t\tRefWords\tHypWords\tWER\t\tCER")
    for r in results:
        print(
            f"{r['label']:<16}\t{r['wall_s']:.1f}s\t\t{r['refWords']}\t\t"
            f"{r['hypWords']}\t\t{r['wer'] * 100:.2f}%\t\t{r['cer'] * 100:.2f}%"
        )

    summary_path = RESULTS_DIR / "wer-summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
