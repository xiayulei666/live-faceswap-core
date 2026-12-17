#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证 DSP 链的输出电平与削波（2026-12-15）。

要回答的问题（都用**最终产物**上的指标判定，不是中间量）：
  1. 整备器 AGC 之后，峰值会不会超过 0 dBFS（→ 硬削波 → 刺耳/不清晰）？
  2. 加了软限幅之后，峰值是否被收在 ceiling 以内？
  3. 限幅有没有把"正常音量"也压下去（→ 直播听不清）？
  4. 输出里有没有 NaN / 硬削波样本（|y| >= 1.0）？

做法：**跑真实的 DspLive._worker 线程**（不是另写一份 DSP 逻辑），
把 sample_ori.wav 按 2048 分块喂进去，收集 out_q 里的成品块量指标。
这样测到的就是直播时真正送进 Voicemeeter 的那串数。

用法：
  python verify_dsp_level.py            # 跑全部用例
  python verify_dsp_level.py --no-limit # 只看"不限幅"的原始表现（对照）
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_live import DspLive  # noqa: E402

SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"


def db(v: float) -> float:
    return 20.0 * np.log10(float(v) + 1e-12)


def run_case(semitones: float, formant_mode: str, tone: str, ceiling_db: float | None):
    x, src_sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    sr = 44100          # 链路实际采样率（dsp_live.SR = 44100）
    if src_sr != sr:    # 素材是 48 kHz → 按链路方式重采样
        n_out = int(round(len(x) * sr / src_sr))
        x = np.interp(np.linspace(0, len(x) - 1, n_out),
                      np.arange(len(x)), x).astype(np.float32)
    live = DspLive(semitones=semitones, formant_mode=formant_mode, tone=tone,
                   sr=sr)
    if ceiling_db is None:
        # 对照组：把限幅上限抬到 +60 dBFS ≈ 不限幅
        live.ceiling_db = 60.0
    else:
        live.ceiling_db = ceiling_db
    live.knee_db = -6.0

    # 离线灌数据：把输入队列换成大队列，否则一次灌完 30 s 会把
    # maxsize=64 的队列塞爆、worker 只吃到前 2 s（测出来的时长会偏短）。
    import queue as _q
    live.in_q = _q.Queue(maxsize=1 << 20)

    out_chunks: list[np.ndarray] = []
    stop = threading.Event()

    def drain():
        while not stop.is_set() or not live.out_q.empty():
            try:
                c = live.out_q.get(timeout=0.2)
            except Exception:  # noqa: BLE001
                continue
            out_chunks.append(np.asarray(c, dtype=np.float32))

    d = threading.Thread(target=drain, daemon=True)
    d.start()
    w = threading.Thread(target=live._worker, daemon=True)
    w.start()

    blk = live.IN_BLOCK
    peak_in = 0.0
    for i in range(0, len(x), blk):
        seg = np.ascontiguousarray(x[i:i + blk], dtype=np.float32)
        if seg.size == 0:
            break
        peak_in = max(peak_in, float(np.max(np.abs(seg))))
        live._in_cb(seg[:, None], len(seg), None, None)
    time.sleep(2.0)
    live.in_q.put(None)
    w.join(timeout=10)
    stop.set()
    d.join(timeout=3)

    if not out_chunks:
        return None
    y = np.concatenate(out_chunks)
    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    hard = int(np.sum(np.abs(y) >= 1.0))
    nan = int(np.sum(~np.isfinite(y)))
    return dict(
        semitones=semitones, mode=formant_mode, tone=tone,
        limit=(ceiling_db is not None),
        peak_in=db(peak_in), peak=db(peak), rms=db(rms),
        hard=hard, nan=nan, n=len(y), sr=sr,
    )


def fmt(r):
    if r is None:
        return "  <无输出>"
    return (f"  半音{r['semitones']:+3.0f} {r['mode']:<6s} tone={r['tone']:<9s} "
            f"{'限幅' if r['limit'] else '不限幅'} | "
            f"in {r['peak_in']:6.1f}dB → out peak {r['peak']:6.2f}dB "
            f"rms {r['rms']:6.1f}dB | 硬削波 {r['hard']:6d} 样本 "
            f"NaN {r['nan']} | {r['n'] / r['sr']:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-limit", action="store_true", help="只跑对照（不限幅）")
    a = ap.parse_args()

    cases = [
        (6.0, "keep", "none"),
        (-6.0, "follow", "none"),
        (0.0, "follow", "none"),
        (6.0, "keep", "telephone"),
    ]
    print("=== 对照：不限幅 ===")
    for st, mode, tone in cases:
        r = run_case(st, mode, tone, None)
        print(fmt(r))

    if a.no_limit:
        return

    print("\n=== 加软限幅（ceiling −1 dBFS / knee −6 dBFS）===")
    bad = 0
    for st, mode, tone in cases:
        r = run_case(st, mode, tone, -1.0)
        print(fmt(r))
        if r is None:
            bad += 1
            continue
        if r["peak"] > -0.5:
            print("    [FAIL] 峰值仍然超标")
            bad += 1
        if r["hard"] > 0:
            print("    [FAIL] 出现硬削波样本")
            bad += 1
        if r["nan"] > 0:
            print("    [FAIL] 出现 NaN")
            bad += 1
    print("\n[PASS]" if bad == 0 else f"\n[FAIL] {bad} 项不合格")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
