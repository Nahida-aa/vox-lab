"""用 LLM 修正 ASR 分段文本，对应原 asr_llm_fix.ts。

原 TS 从 ../../../cli/src/feat/steps/asr/llm.ts 导入 segmentsToPrompt /
parseLines / fixWithLLM / DEFAULT_API_BASE / DEFAULT_MODEL。
该 llm.ts 在当前仓库中已不存在，LLM 调用部分按约定保留 TODO 占位。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
WER_PY = HERE / "wer.py"
GROUND_TRUTH = REPO_ROOT / "packages" / "benchmark" / "ref" / "metadata" / "srt_manual.json"

DEFAULT_API_BASE = "http://localhost:11434/v1"
DEFAULT_MODEL = "gemma4:31b"


def usage() -> None:
    print(
        f"""
Usage: python asr_llm_fix.py <path> [options]

<path> 可以是结果目录或 asr.json 的直接路径

Options:
  --label name        输出标签
  --model name        LLM 模型（默认: {DEFAULT_MODEL}）
  --api-base url      LLM API 地址（默认: {DEFAULT_API_BASE}）
  --domain-hint text  领域提示词（例如: "仙侠题材, 角色:叶白,慧天"）
""",
        file=sys.stderr,
    )
    raise SystemExit(1)


def parse_args() -> dict:
    args = sys.argv[1:]
    if not args:
        usage()
    parsed = {
        "input_path": "",
        "label": "",
        "model": DEFAULT_MODEL,
        "api_base": DEFAULT_API_BASE,
        "domain_hint": "",
    }
    i = 0
    while i < len(args):
        if args[i] == "--label":
            parsed["label"] = args[i + 1] if i + 1 < len(args) else ""
            i += 2
        elif args[i] == "--model":
            parsed["model"] = args[i + 1] if i + 1 < len(args) else DEFAULT_MODEL
            i += 2
        elif args[i] == "--api-base":
            parsed["api_base"] = args[i + 1] if i + 1 < len(args) else DEFAULT_API_BASE
            i += 2
        elif args[i] == "--domain-hint":
            parsed["domain_hint"] = args[i + 1] if i + 1 < len(args) else ""
            i += 2
        else:
            parsed["input_path"] = args[i]
            i += 1
    if not parsed["input_path"]:
        usage()
    parsed["input_path"] = str(Path(parsed["input_path"]).resolve())
    return parsed


def resolve_asr_path(input_path: str) -> Path:
    p = Path(input_path)
    if p.exists() and not p.name.endswith(".json"):
        c = p / "metadata" / "asr.json"
        if c.exists():
            return c
        c2 = p / "asr.json"
        if c2.exists():
            return c2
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
    raise ValueError("Unrecognized ASR JSON format")


def compute_wer(ref_file: Path, hyp_file: Path) -> dict:
    r = subprocess.run(
        [str(PYTHON_BIN), str(WER_PY), str(ref_file), str(hyp_file)],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    if r.returncode != 0:
        raise RuntimeError(f"wer.py failed: {(r.stderr or '')[-300:]}")
    return json.loads(r.stdout)


# --- 以下三个函数对应原 llm.ts 的导出（该文件已不存在）---

def segments_to_prompt(segments: list[dict]) -> str:
    """把分段编号成行文本供 LLM 逐行修正。"""
    # TODO: 对照原 llm.ts 的 segmentsToPrompt 确认行格式（行号模式 + 全文上下文）
    return "\n".join(f"{i + 1}. {s['text']}" for i, s in enumerate(segments))


def parse_lines(text: str, expected: int) -> list[str] | None:
    """从 LLM 回复中解析逐行修正结果；失败返回 None。"""
    # TODO: 对照原 llm.ts 的 parseLines 确认解析规则
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if len(lines) != expected:
        return None
    return [line.split(". ", 1)[-1] if ". " in line else line for line in lines]


def fix_with_llm(prompt: str, *, model: str, api_base: str, domain_hint: str) -> str:
    """调用 LLM 修正文本。"""
    # TODO: 原 llm.ts 已删除，API 调用细节（chat/completions 路径、system prompt、
    # temperature 等）无法确证，此处不臆造请求，直接占位返回原文本。
    raise NotImplementedError(
        "LLM 调用尚未实现：原 packages/cli/src/feat/steps/asr/llm.ts 已不存在，"
        "需先确定 API 协议与提示词模板"
    )


def main() -> None:
    args = parse_args()
    asr_path = resolve_asr_path(args["input_path"])
    metadata_dir = asr_path.parent
    results_dir = metadata_dir.parent
    label = args["label"] or results_dir.name.replace("results-", "", 1).replace("ggml-", "", 1)

    if not GROUND_TRUTH.exists():
        print(f"Ground truth not found: {GROUND_TRUTH}", file=sys.stderr)
        raise SystemExit(1)

    print(f"[llm-fix] Reading: {asr_path}")
    raw = json.loads(asr_path.read_text(encoding="utf-8"))
    normalized = normalize_transcription(raw)
    segments = normalized["segments"]
    prompt_input = segments_to_prompt(segments)

    print(f"[llm-fix] {len(segments)} segs, sending {len(prompt_input)} chars to {args['model']}...")
    t0 = time.perf_counter()
    fixed = fix_with_llm(
        prompt_input,
        model=args["model"],
        api_base=args["api_base"],
        domain_hint=args["domain_hint"],
    )
    elapsed = time.perf_counter() - t0

    fixed_texts = parse_lines(fixed, len(segments))
    fallback = False
    if fixed_texts:
        result_segments = [{**s, "text": fixed_texts[i]} for i, s in enumerate(segments)]
        result_text = " ".join(fixed_texts)
        print(f"  Done in {elapsed:.1f}s, parsed {len(fixed_texts)} segs OK")
    else:
        result_segments = segments
        result_text = " ".join(s["text"] for s in segments)
        fallback = True
        print(f"  Done in {elapsed:.1f}s, PARSE FAILED, using original")

    fixed_file = metadata_dir / f"wer-{label}-llm-fixed.json"
    fixed_file.write_text(
        json.dumps(
            {
                "audio_info": {"duration": segments[-1]["end"] if segments else 0},
                "result": {"text": result_text, "segments": result_segments},
                "_llm_fixed": True,
                "_source": str(asr_path),
                "_label": label,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    orig_file = metadata_dir / f"wer-{label}.json"
    orig_result = compute_wer(GROUND_TRUTH, orig_file)
    fixed_result = compute_wer(GROUND_TRUTH, fixed_file)

    cer_impr = (orig_result["cer"] - fixed_result["cer"]) / max(orig_result["cer"], 0.0001) * 100
    wer_impr = (orig_result["wer"] - fixed_result["wer"]) / max(orig_result["wer"], 0.0001) * 100

    print(f"\n=== LLM ASR 纠错: {label} ===")
    print(f"{'':<12}CER       WER")
    print(f"  原始:      {orig_result['cer'] * 100:.2f}%    {orig_result['wer'] * 100:.2f}%")
    print(f"  LLM 修正:  {fixed_result['cer'] * 100:.2f}%    {fixed_result['wer'] * 100:.2f}%")
    print(f"  改善:      {cer_impr:.1f}%          {wer_impr:.1f}%")
    print(f"  Fallback:  {fallback}")
    print(f"\nSaved: {fixed_file}")

    summary_file = metadata_dir / f"wer-{label}-llm-summary.json"
    summary_file.write_text(
        json.dumps(
            {
                "label": label,
                "fallback": fallback,
                "cerBefore": orig_result["cer"],
                "cerAfter": fixed_result["cer"],
                "werBefore": orig_result["wer"],
                "werAfter": fixed_result["wer"],
                "cerImprovement": round(cer_impr, 1),
                "werImprovement": round(wer_impr, 1),
                "segmentsBefore": len(segments),
                "segmentsAfter": len(result_segments),
                "_source": str(asr_path),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved: {summary_file}")


if __name__ == "__main__":
    main()
