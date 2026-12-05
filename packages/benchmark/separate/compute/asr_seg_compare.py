"""对比各版本 ASR 分段与人工标注，对应原 asr_seg_compare.ts。"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
RESULTS_DIR = HERE / "results"
GROUND_TRUTH = REPO_ROOT / "packages" / "benchmark" / "ref" / "metadata" / "srt_manual.json"

VERSIONS = [
    ("raw", "wer-raw-video.json", "wer-raw-llm-fixed.json"),
    ("ggml", "wer-ggml-shifts1-16bit.json", "wer-ggml-llm-fixed.json"),
    ("ort", "wer-ort-video.json", "wer-ort-llm-fixed.json"),
    ("ps1", "wer-pytorch-shifts1.json", "wer-pytorch-s1-llm-fixed.json"),
    ("ps3", "wer-pytorch-shifts3.json", "wer-pytorch-s3-llm-fixed.json"),
]


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def find_best(seg: dict, others: list[dict], tolerance: int = 4000) -> dict | None:
    best = None
    for i, other in enumerate(others):
        dist = abs(seg["start"] - other["start"])
        if dist <= tolerance and (best is None or dist < best["dist"]):
            best = {"match": other, "idx": i, "dist": dist}
    return best


def analyze(orig_segs: list[dict], fixed_segs: list[dict], gt_segs: list[dict], label: str) -> dict:
    gt_matched: set[int] = set()
    asr_matched_orig: set[int] = set()
    matches = []

    for gi, g in enumerate(gt_segs):
        best = find_best(g, orig_segs) or find_best(g, fixed_segs)
        # 选 orig/fixed 中距离更近的那个
        orig_match, fixed_match = find_best(g, orig_segs), find_best(g, fixed_segs)
        best = (
            (orig_match if orig_match["dist"] <= fixed_match["dist"] else fixed_match)
            if orig_match and fixed_match
            else (orig_match or fixed_match)
        )
        if not best:
            continue

        gt_text = g["text"]
        orig_text = (orig_segs[best["idx"]].get("text") if best["idx"] < len(orig_segs) else "") or ""
        fixed_text = (fixed_segs[best["idx"]].get("text") if best["idx"] < len(fixed_segs) else "") or ""
        exact_orig = orig_text == gt_text
        exact_fixed = fixed_text == gt_text
        fixed_correct = not exact_orig and exact_fixed
        fixed_wrong = exact_orig and not exact_fixed and fixed_text != orig_text

        gt_matched.add(gi)
        asr_matched_orig.add(best["idx"])
        matches.append(
            {
                "gtIdx": gi,
                "dist": best["dist"],
                "origText": orig_text,
                "fixedText": fixed_text,
                "gtText": gt_text,
                "fixedCorrect": fixed_correct,
                "fixedWrong": fixed_wrong,
            }
        )

    gt_unmatched = len(gt_segs) - len(gt_matched)
    extra_orig = len(orig_segs) - len(asr_matched_orig)
    exact_orig_n = sum(m["origText"] == m["gtText"] for m in matches)
    exact_fixed_n = sum(m["fixedText"] == m["gtText"] for m in matches)
    fixed_correct_n = sum(m["fixedCorrect"] for m in matches)
    fixed_wrong_n = sum(m["fixedWrong"] for m in matches)
    same_wrong_n = sum(
        not m["fixedCorrect"]
        and not m["fixedWrong"]
        and m["origText"] != m["fixedText"]
        and m["fixedText"] != m["gtText"]
        for m in matches
    )
    avg_dist = sum(m["dist"] for m in matches) / len(matches) if matches else 0.0

    return {
        "gtSegs": len(gt_segs),
        "origSegs": len(orig_segs),
        "fixedSegs": len(fixed_segs),
        "matched": len(matches),
        "gtUnmatched": gt_unmatched,
        "extraOrig": extra_orig,
        "exactOrig": exact_orig_n,
        "exactFixed": exact_fixed_n,
        "fixedCorrectCount": fixed_correct_n,
        "fixedWrongCount": fixed_wrong_n,
        "sameWrongCount": same_wrong_n,
        "avgDist": round(avg_dist, 3),
        "matches": matches,
    }


def levenshtein(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i - 1][j - 1] if a[i - 1] == b[j - 1] else min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]) + 1
    return dp[m][n]


def cer(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    return levenshtein(a, b) / max(len(a), len(b))


def main() -> None:
    gt = load_json(GROUND_TRUTH)
    gt_segs = gt["result"]["segments"]

    print("=== ASR 分段人工标注对比 ===\n")
    print(f"GT: {len(gt_segs)} 段, 全文 {len(re.split(r'\s+', gt['result']['text']))} 词\n")

    summary = []
    for label, orig_file, fixed_file in VERSIONS:
        orig_path = RESULTS_DIR / orig_file
        fixed_path = RESULTS_DIR / fixed_file
        if not orig_path.exists() or not fixed_path.exists():
            print(f"  SKIP {label}: {orig_file} or {fixed_file} not found")
            continue

        orig_data = load_json(orig_path)
        fixed_data = load_json(fixed_path)
        orig_segs = (orig_data.get("result") or {}).get("segments") or []
        fixed_segs = (fixed_data.get("result") or {}).get("segments") or []
        orig_text = (orig_data.get("result") or {}).get("text") or ""
        fixed_text = (fixed_data.get("result") or {}).get("text") or ""
        gt_full_text = gt["result"]["text"] or ""

        r = analyze(orig_segs, fixed_segs, gt_segs, label)
        cer_orig = cer(re.sub(r"\s+", "", orig_text), re.sub(r"\s+", "", gt_full_text))
        cer_fixed = cer(re.sub(r"\s+", "", fixed_text), re.sub(r"\s+", "", gt_full_text))
        summary.append(
            {
                "label": label,
                **r,
                "cerOrig": round(cer_orig * 100, 2),
                "cerFixed": round(cer_fixed * 100, 2),
            }
        )

    print("=== 全版本对比 ===")
    print("版本\tGT段\t原始段\t修正段\t匹配\tGT未匹配\t多余段\t精确(原)\t精确(修)\tLLM修正\tLLM加错\t同错\t时间偏差\tCER原\tCER修\t改善")
    for s in summary:
        cer_impr = (s["cerOrig"] - s["cerFixed"]) / s["cerOrig"] * 100 if s["cerOrig"] > 0 else 0.0
        print(
            f"{s['label']:<6}\t{s['gtSegs']}\t{s['origSegs']}\t{s['fixedSegs']}\t{s['matched']}\t"
            f"{s['gtUnmatched']}\t{s['extraOrig']}\t{s['exactOrig']}\t{s['exactFixed']}\t"
            f"{s['fixedCorrectCount']}\t{s['fixedWrongCount']}\t{s['sameWrongCount']}\t"
            f"{s['avgDist'] / 1000:.3f}s\t{s['cerOrig']}%\t{s['cerFixed']}%\t{cer_impr:.1f}%"
        )

    print("\n=== LLM 修正 + 加错 + 同错 明细 (每版本 top 10) ===")
    for s in summary:
        print(f"\n--- {s['label']} ---")
        fixed_correct = [m for m in s["matches"] if m["fixedCorrect"]]
        fixed_wrong = [m for m in s["matches"] if m["fixedWrong"]]
        same_wrong = [
            m for m in s["matches"]
            if not m["fixedCorrect"]
            and not m["fixedWrong"]
            and m["origText"] != m["fixedText"]
            and m["fixedText"] != m["gtText"]
        ]

        for title, items in [
            ("LLM 修正正确", fixed_correct),
            ("LLM 改错", fixed_wrong),
            ("LLM 改后仍错", same_wrong),
        ]:
            if items:
                print(f"  {title} ({len(items)}):")
                for m in items[:5]:
                    print(f"    [{m['gtIdx']}] '{m['origText']}' → '{m['fixedText']}' (GT: '{m['gtText']}')")
                if len(items) > 5:
                    print(f"    ... and {len(items) - 5} more")

    print("\n=== GT 未匹配段（各版本 ASR 完全漏掉的） ===")
    for s in summary:
        if s["gtUnmatched"] == 0:
            continue
        matched_idx = {m["gtIdx"] for m in s["matches"]}
        for gi in range(s["gtSegs"]):
            if gi not in matched_idx:
                print(f"  {s['label']}: GT[{gi}] '{gt_segs[gi]['text']}' @{gt_segs[gi]['start'] / 1000:.2f}s")


if __name__ == "__main__":
    main()
