#!/usr/bin/env python3
"""Demucs ORT Execution-Provider A/B benchmark.

Runs the *same* ONNX graphs and the *same* preprocessing through different
ONNX Runtime execution providers, so results are directly comparable. This is
a lab tool: it does not choose or replace any production inference path.

The preprocessing mirrors the historical ORT Demucs implementation
(LocalDub `packages/cli/src/ml/demucs/demucs.ts` @ 13e14b38): 7.8 s segments,
50 % overlap, Hann-window OLA, file-level mono mean/std normalisation.
STFT/iSTFT live inside the ONNX graph (`/real_stft`, `/real_istft`) -- see
`docs/research/demucs` for why that matters for EP coverage.

Requirements:
    uv pip install --python <python> onnxruntime numpy
    uv pip install --python <python> onnxruntime-ep-webgpu   # for webgpu EP

Usage (run one EP at a time, or use --suite to run all sequentially):
    python ort-ep-ab.py --ep cpu --audio ref/medium.wav
    python ort-ep-ab.py --ep webgpu --audio ref/medium.wav
    python ort-ep-ab.py --ep webgpu-capture --audio ref/medium.wav
    python ort-ep-ab.py --suite --audio ref/medium.wav --json-out results/ort-ep-ab.json

Environment:
    DEMUCS_ONNX_DIR   default /home/aa/repos/env_ls/LocalDub/data/models/demucs
    AMD_VULKAN_ICD=RADV   recommended for webgpu on Radeon
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100
SEGMENT_LEN = 343980  # 7.8 s @ 44.1 kHz, fixed input of the exported graphs
HOP_LEN = SEGMENT_LEN // 2  # 50 % overlap (matches the historical ORT path)
STEMS = ("drums", "bass", "other", "vocals")
STEM_FILES = {s: f"htdemucs_ft_{s}_fp16weights.onnx" for s in STEMS}
HANN = (0.5 * (1 - np.cos(2 * np.pi * np.arange(SEGMENT_LEN) / (SEGMENT_LEN - 1)))).astype(np.float32)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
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
    if sr != SAMPLE_RATE:  # simple linear resample, as in the historical TS path
        t = np.arange(int(n * SAMPLE_RATE / sr)) * sr / SAMPLE_RATE
        audio = np.stack([np.interp(t, np.arange(n), audio[:, c]) for c in range(2)], axis=1).astype(np.float32)
        sr = SAMPLE_RATE
    return audio, sr


def make_sessions(model_dir: Path, stems: list[str], ep: str, threads: int, capture: bool, no_opt: bool = False):
    import onnxruntime as ort

    so = ort.SessionOptions()
    if no_opt:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = threads
    so.enable_profiling = True
    so.profile_file_prefix = str(Path(tempfile.gettempdir()) / "ort-ep-ab-profile")
    capture_status = "n/a"
    if ep == "cpu":
        providers = ["CPUExecutionProvider"]  # pass to InferenceSession
    elif ep in ("webgpu", "webgpu-capture"):
        import onnxruntime_ep_webgpu as webgpu

        ort.register_execution_provider_library("webgpu_ep_registration", webgpu.get_library_path())
        devices = [d for d in ort.get_ep_devices() if d.ep_name == webgpu.get_ep_name()]
        if not devices:
            raise RuntimeError("WebGPU EP device not found (check AMD_VULKAN_ICD / driver)")
        opts = {"preferredLayout": "NHWC"}
        if capture:
            opts["enableGraphCapture"] = "1"
            capture_status = "requested"
        so.add_provider_for_devices(devices, opts)
        provider_names = [d.ep_name for d in devices]
        providers = None  # devices are configured on SessionOptions; passing
        # providers= to InferenceSession would override them (ORT warns about it)
    else:
        raise ValueError(ep)
    if ep == "cpu":
        provider_names = providers

    t0 = time.perf_counter()
    sessions = {}
    for stem in stems:
        path = model_dir / STEM_FILES[stem]
        if not path.exists():
            raise FileNotFoundError(path)
        kwargs = {"sess_options": so}
        if providers is not None:
            kwargs["providers"] = providers
        sessions[stem] = ort.InferenceSession(str(path), **kwargs)
    load_s = time.perf_counter() - t0
    return sessions, capture_status, provider_names


def separate(sessions, stems: list[str], audio: np.ndarray) -> dict[str, np.ndarray]:
    total = len(audio)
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
        seg[0, :, :seg_len] = norm[offset : offset + seg_len].T
        for stem in stems:
            out = sessions[stem].run(None, {"mix": seg})[0][0]
            idx = STEMS.index(stem)
            win = HANN[:seg_len]
            for ch in range(2):
                outs[stem][offset : offset + seg_len, ch] += out[idx, ch, :seg_len].astype(np.float32) * win
            weights[stem][offset : offset + seg_len] += win
        if seg_len < SEGMENT_LEN:
            break
        offset += HOP_LEN

    for stem in stems:
        w = weights[stem]
        np.divide(outs[stem], w[:, None], out=outs[stem], where=w[:, None] > 1e-6)
        outs[stem] = outs[stem] * (std + eps) + mean
    return outs


def write_wav(path: Path, audio: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def profile_summary(sessions) -> dict:
    counts: dict[str, int] = {}
    for s in sessions.values():
        p = s.end_profiling()
        if not p:
            continue
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        for ev in data:
            if ev.get("cat") == "Node" and "provider" in ev.get("args", {}):
                provider = ev["args"]["provider"]
                counts[provider] = counts.get(provider, 0) + 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ep", choices=["cpu", "webgpu", "webgpu-capture"], default="cpu")
    ap.add_argument("--no-graph-opt", action="store_true",
                    help="ORT_DISABLE_ALL; the only WebGPU config that completed once on 780M")
    ap.add_argument("--suite", action="store_true",
                    help="run cpu, webgpu, webgpu-capture in separate processes")
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get(
        "DEMUCS_ONNX_DIR", "/home/aa/repos/env_ls/LocalDub/data/models/demucs")))
    ap.add_argument("--stems", nargs="+", choices=STEMS, default=["vocals"])
    ap.add_argument("--threads", type=int, default=8, help="intra_op threads for CPU EP")
    ap.add_argument("--rounds", type=int, default=1,
                    help="inference passes per session; report median RTF (1 writes WAV)")
    ap.add_argument("--write-wav", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=Path("results/ort-ep-ab"))
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args()
    if not args.audio.exists():
        ap.error(f"audio not found: {args.audio}")

    if args.suite:
        results = []
        for ep in ("cpu", "webgpu", "webgpu-capture"):
            cmd = [sys.executable, str(Path(__file__).resolve())]
            cmd += [a for a in sys.argv[1:] if a not in ("--suite", "--ep", "--no-graph-opt")
                    and a != args.ep]
            cmd += ["--ep", ep]
            if args.no_graph_opt:
                cmd += ["--no-graph-opt"]
            label = f"{ep}/no-opt" if args.no_graph_opt else ep
            print(f"\n=== {label} ===", file=sys.stderr, flush=True)
            r = subprocess.run(cmd, text=True, capture_output=True)
            got_result = False
            for line in r.stdout.splitlines():
                try:
                    results.append(json.loads(line))
                    got_result = True
                    print(line, flush=True)
                except ValueError:
                    print(line, file=sys.stderr)
            if r.returncode and not got_result:
                print(f"[{ep}] failed (exit {r.returncode}):\n{r.stderr[-1500:]}", file=sys.stderr)
                results.append({"ep": ep, "error": r.stderr.strip()[-500:]})
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n")
        return 0

    import onnxruntime as ort  # noqa: F401  (fail fast with a clear message)

    read_wav(args.audio)  # warm the page cache before timing session creation

    t0 = time.perf_counter()
    capture = args.ep == "webgpu-capture"
    sessions, capture_status, providers = make_sessions(
        args.model_dir, args.stems, args.ep, args.threads, capture, args.no_graph_opt
    )
    args._load_s = time.perf_counter() - t0

    audio, sr = read_wav(args.audio)
    gen_rounds: list[float] = []
    try:
        for round_no in range(1, args.rounds + 1):
            t0 = time.perf_counter()
            outs = separate(sessions, args.stems, audio)
            gen_rounds.append(time.perf_counter() - t0)
    except Exception as exc:  # device-lost is a result, not a crash: record it
        nodes_by_provider = profile_summary(sessions)
        sessions.clear()
        import gc

        gc.collect()
        print(json.dumps({
            "ep": args.ep,
            "audio": args.audio.name,
            "duration_s": round(len(audio) / sr, 3),
            "stems": args.stems,
            "load_s": round(args._load_s, 3),
            "gen_s_rounds": [round(x, 3) for x in gen_rounds],
            "error": f"{type(exc).__name__}: {str(exc)[-300:]}",
            "providers": providers,
            "nodes_by_provider": nodes_by_provider,
            "graph_capture": capture_status,
        }, ensure_ascii=False), flush=True)
        return 2
    gen_s = float(np.median(gen_rounds))
    if args.write_wav:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for stem, data in outs.items():
            write_wav(args.output_dir / f"target_{stem}.wav", data)
    nodes_by_provider = profile_summary(sessions)
    sessions.clear()  # InferenceSession has no explicit release() in Python
    import gc

    gc.collect()

    result = {
        "ep": args.ep,
        "audio": args.audio.name,
        "duration_s": round(len(audio) / sr, 3),
        "stems": args.stems,
        "load_s": round(args._load_s, 3),
        "gen_s": round(gen_s, 3),
        "gen_s_rounds": [round(x, 3) for x in gen_rounds],
        "rtf": round(gen_s / (len(audio) / sr), 4),
        "providers": providers,
        "nodes_by_provider": nodes_by_provider,
        "graph_capture": capture_status,
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
