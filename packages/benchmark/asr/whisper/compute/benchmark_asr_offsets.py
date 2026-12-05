"""各参数组的 ASR 时间戳偏移分析，对应原 benchmark-asr-offsets.ts。"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]
GROUND_TRUTH = REPO_ROOT / "packages" / "benchmark" / "ref" / "metadata" / "srt_manual.json"
RESULTS_BASE = HERE.parent / "results"


def load_segments(path: Path) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return [
        {"text": s["text"].strip(), "start": s["start"] / 1000, "end": s["end"] / 1000}
        for s in d["result"]["segments"]
    ]


def iou(a: dict, b: dict) -> float:
    inter_start = max(a["start"], b["start"])
    inter_end = min(a["end"], b["end"])
    intersection = max(0.0, inter_end - inter_start)
    union = max(a["end"], b["end"]) - min(a["start"], b["start"])
    return intersection / union if union > 0 else 0.0


def analyze_offsets(gt: list[dict], hyp: list[dict], label: str, source: str, param: str) -> dict:
    offsets_start: list[float] = []
    offsets_end: list[float] = []
    matched_hyp: set[int] = set()
    missed: list[dict] = []

    for g in gt:
        best_iou, best_idx = 0.0, -1
        for i, h in enumerate(hyp):
            o = iou(g, h)
            if o > best_iou:
                best_iou, best_idx = o, i
        if best_iou > 0:
            matched_hyp.add(best_idx)
            offsets_start.append(hyp[best_idx]["start"] - g["start"])
            offsets_end.append(hyp[best_idx]["end"] - g["end"])
        else:
            missed.append(g)

    fp_count = 0
    for i, h in enumerate(hyp):
        if i not in matched_hyp and not any(iou(h, g) > 0 for g in gt):
            fp_count += 1

    return {
        "label": label,
        "source": source,
        "params": param,
        "n_gt": len(gt),
        "n_hyp": len(hyp),
        "start_offset_mean": round(statistics.mean(offsets_start), 3) if offsets_start else 0.0,
        "start_offset_median": round(statistics.median(sorted(offsets_start)), 3) if offsets_start else 0.0,
        "end_offset_mean": round(statistics.mean(offsets_end), 3) if offsets_end else 0.0,
        "end_offset_median": round(statistics.median(sorted(offsets_end)), 3) if offsets_end else 0.0,
        "detection_rate": round(1 - len(missed) / len(gt), 3),
        "missed": missed,
        "false_positive_count": fp_count,
        "hyp_char_count": len("".join(s["text"] for s in hyp)),
        "ref_char_count": len("".join(s["text"] for s in gt)),
    }


def load_cer(source: str, param: str) -> dict | None:
    try:
        d = json.loads((RESULTS_BASE / source / param / "metadata" / "summary.json").read_text(encoding="utf-8"))
        return {"cer": d["cer"], "wer": d["wer"]}
    except (OSError, ValueError, KeyError):
        return None


def main() -> None:
    gt = load_segments(GROUND_TRUTH)
    results: list[dict] = []
    asr_paths = sorted(p.relative_to(RESULTS_BASE).as_posix() for p in RESULTS_BASE.rglob("asr.json"))

    for asr_path in asr_paths:
        parts = asr_path.split("/")
        source, param = parts[0], parts[1]
        label = f"{source}_{param}"
        hyp = load_segments(RESULTS_BASE / asr_path)
        results.append(analyze_offsets(gt, hyp, label, source, param))

    cer_map = {}
    for r in results:
        c = load_cer(r["source"], r["params"])
        if c:
            cer_map[r["label"]] = c

    print("\n=========== TIMESTAMP OFFSET + CER ===========")
    print("source          | param           | segs | det%  | FP | s_off_mn | s_off_md | e_off_mn | e_off_md | CER%   | hyp_ch")
    print("----------------|-----------------|------|-------|----|----------|----------|----------|----------|--------|-------")
    for r in results:
        cer = cer_map.get(r["label"])
        cer_str = f"{cer['cer'] * 100:6.2f}" if cer else "  N/A "
        print(
            f"{r['source']:<16} | {r['params']:<17} | {r['n_hyp']:>4} | "
            f"{r['detection_rate'] * 100:5.1f}% | {r['false_positive_count']:>3} | "
            f"{r['start_offset_mean']:8.3f} | {r['start_offset_median']:8.3f} | "
            f"{r['end_offset_mean']:8.3f} | {r['end_offset_median']:8.3f} | "
            f"{cer_str}% | {r['hyp_char_count']:>7}"
        )

    print("\n=========== MISSED SEGMENTS ===========")
    print("(GT segments with zero IOU against all hyp segments)")
    shown: set[str] = set()
    for r in results:
        if not any(abs(s["start"] - 71.2) < 5 or abs(s["start"] - 115.4) < 5 for s in r["missed"]):
            continue
        if r["params"] in shown:
            continue
        shown.add(r["params"])
        print(f"\n--- {r['source']}/{r['params']} ---")
        for m in r["missed"]:
            if abs(m["start"] - 71.2) > 5 and abs(m["start"] - 115.4) > 5:
                continue
            print(f"  [{m['start']:.2f}-{m['end']:.2f}] \"{m['text']}\"")

    print("\n=========== OFFSET DIRECTION (raw baseline for reference) ===========")
    interest_params = ["baseline", "temp-02", "vad-v6", "vad-v6-th02"]
    interest_sources = ["ggml-s1-raw", "ggml-s1-sidechain"]
    for src in interest_sources:
        for p in interest_params:
            r = next((x for x in results if x["source"] == src and x["params"] == p), None)
            if not r:
                continue
            cer = cer_map.get(r["label"])
            pct = (cer["cer"] if cer else 0) * 100
            print(f"\n{src}/{p} (CER={pct:.2f}%)")
            print(f"  GT segments: {r['n_gt']}, Hyp segments: {r['n_hyp']}")
            print(f"  Detection rate: {r['detection_rate'] * 100:.1f}%")
            som_sign = "+" if r["start_offset_mean"] >= 0 else ""
            somd_sign = "+" if r["start_offset_median"] >= 0 else ""
            eom_sign = "+" if r["end_offset_mean"] >= 0 else ""
            eomd_sign = "+" if r["end_offset_median"] >= 0 else ""
            print(
                f"  Start offset mean={som_sign}{r['start_offset_mean']:.3f}s "
                f"median={somd_sign}{r['start_offset_median']:.3f}s"
            )
            print(
                f"  End offset   mean={eom_sign}{r['end_offset_mean']:.3f}s "
                f"median={eomd_sign}{r['end_offset_median']:.3f}s"
            )
            print(f"  False positives: {r['false_positive_count']}")

            hyp = load_segments(RESULTS_BASE / src / p / "metadata" / "asr.json")
            for g in gt:
                if abs(g["start"] - 71.2) > 5 and abs(g["start"] - 115.4) > 5:
                    continue
                best_iou, best_idx = 0.0, -1
                for i, h in enumerate(hyp):
                    o = iou(g, h)
                    if o > best_iou:
                        best_iou, best_idx = o, i
                if best_idx >= 0:
                    h = hyp[best_idx]
                    soff, eoff = h["start"] - g["start"], h["end"] - g["end"]
                    soff_sign = "+" if soff >= 0 else ""
                    eoff_sign = "+" if eoff >= 0 else ""
                    print(f"  GT [{g['start']:.2f}-{g['end']:.2f}] \"{g['text']}\"")
                    print(
                        f"    → hyp [{h['start']:.2f}-{h['end']:.2f}] \"{h['text']}\" "
                        f"(s={soff_sign}{soff:.3f}s e={eoff_sign}{eoff:.3f}s iou={best_iou:.2f})"
                    )
                else:
                    print(f"  GT [{g['start']:.2f}-{g['end']:.2f}] \"{g['text']}\" → MISSED")


if __name__ == "__main__":
    main()
