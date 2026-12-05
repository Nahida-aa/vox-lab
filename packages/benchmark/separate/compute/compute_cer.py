"""计算 ASR JSON 的 WER/CER，对应原 compute-cer.ts。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
WER_PY = HERE / "wer.py"
GROUND_TRUTH = REPO_ROOT / "packages" / "benchmark" / "ref" / "metadata" / "srt_manual.json"


def usage() -> None:
    print(
        """
Usage: python compute_cer.py <path> [--label name]

<path> 可以是:
  - 包含 metadata/asr.json 的结果目录
  - 直接的 asr.json 文件路径

Options:
  --label name   输出文件的标签（默认从目录/文件名推导）
""",
        file=sys.stderr,
    )
    raise SystemExit(1)


def parse_args() -> tuple[str, str]:
    args = sys.argv[1:]
    if not args:
        usage()
    input_path = ""
    label = ""
    i = 0
    while i < len(args):
        if args[i] == "--label":
            label = args[i + 1] if i + 1 < len(args) else ""
            i += 2
        else:
            input_path = args[i]
            i += 1
    if not input_path:
        usage()
    return str(Path(input_path).resolve()), label


def resolve_asr_path(input_path: str) -> Path:
    p = Path(input_path)
    if p.exists() and p.suffix != ".json":
        candidate = p / "metadata" / "asr.json"
        if candidate.exists():
            return candidate
        candidate2 = p / "asr.json"
        if candidate2.exists():
            return candidate2
        raise ValueError(f"Directory {input_path} contains neither metadata/asr.json nor asr.json")
    if not p.exists():
        raise ValueError(f"File not found: {input_path}")
    return p


def normalize_transcription(data: dict) -> dict:
    result = data.get("result") or {}
    if result.get("text") is not None and result.get("segments"):
        return {"text": result["text"], "segments": result["segments"]}
    if isinstance(data.get("transcription"), list):
        segments = [
            {
                "text": (s.get("text") or "").strip(),
                "start": (s.get("offsets") or {}).get("from", 0),
                "end": (s.get("offsets") or {}).get("to", 0),
            }
            for s in data["transcription"]
        ]
        return {"text": " ".join(s["text"] for s in segments), "segments": segments}
    raise ValueError("Unrecognized ASR JSON format: missing result.text or transcription array")


def compute_wer(hyp_file: Path) -> dict:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run(
        [str(PYTHON_BIN), str(WER_PY), str(GROUND_TRUTH), str(hyp_file)],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    if r.returncode != 0:
        raise RuntimeError(f"wer.py failed: {(r.stderr or '')[-300:]}")
    return json.loads(r.stdout)


def main() -> None:
    input_path, label_arg = parse_args()
    asr_path = resolve_asr_path(input_path)
    metadata_dir = asr_path.parent
    results_dir = metadata_dir.parent
    default_label = results_dir.name.replace("results-", "", 1).replace("ggml-", "", 1)
    label = label_arg or default_label

    print(f"[compute-cer] Reading: {asr_path}")
    raw = json.loads(asr_path.read_text(encoding="utf-8"))
    normalized = normalize_transcription(raw)
    text, segments = normalized["text"], normalized["segments"]
    print(f"[compute-cer] Segments: {len(segments)}, chars: {len(text)}")

    hyp_file = metadata_dir / f"wer-{label}.json"
    hyp_file.write_text(
        json.dumps(
            {
                "audio_info": {"duration": segments[-1]["end"] if segments else 0},
                "result": {"text": text, "segments": segments},
                "_source": str(asr_path),
                "_label": label,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = compute_wer(hyp_file)
    summary_file = metadata_dir / f"wer-{label}-summary.json"
    summary = {"label": label, **result, "_source": str(asr_path)}
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== WER/CER: {label} ===")
    print(f"  Ref words: {result['ref_words']}, Hyp words: {result['hyp_words']}")
    print(f"  Ref chars: {result['ref_chars']}, Hyp chars: {result['hyp_chars']}")
    print(
        f"  WER:  {result['wer'] * 100:.2f}% (subs={result['word_subs']}, "
        f"ins={result['word_ins']}, del={result['word_dels']})"
    )
    print(
        f"  CER:  {result['cer'] * 100:.2f}% (subs={result['char_subs']}, "
        f"ins={result['char_ins']}, del={result['char_dels']})"
    )
    print(f"\nSaved: {hyp_file}")
    print(f"Saved: {summary_file}")


if __name__ == "__main__":
    main()
