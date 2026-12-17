#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用**真实链路**（DspLive 的工作线程）跑一遍，生成试听 wav + 量音高对不对。

为什么要用真实链路（2026-12-15）：
  试听文件必须是"实时链听到的那个声音"，不能用另一套离线实现 ——
  两套实现哪怕差一点点，paul 耳朵判卷的对象就和实际直播时听到的不一样。
  这里直接把音频按块喂进 dsp_live 里的 DspLive（整备器 + 流式变调器 +
  软限幅全都跑），出来的就是实时效果。

语义（2026-12-15 改成 Hz）：
  滑块给的是**目标基频**（Hz，绝对值）。链路内部是「按比例变调」，
  所以比例 = 目标Hz ÷ 参考Hz（参考 = 你的基频）。
  这里参考基频取**素材自身的基频**（=「按我的声音重新校准」之后的样子），
  于是产物的基频就等于设定的目标基频。

用法：python make_dsp_audition.py [--out 目录]
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_live import DspLive  # noqa: E402

SR = 44100
SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"

FORMANT_NOTES = {
    "follow": "共振峰跟着变",
    "keep": "共振峰保持原样",
    "lower": "共振峰压低（更粗）",
}


def f0_median(x: np.ndarray, sr: int) -> float:
    """**能量门限**后的基频中位数（只统计说得响的那些帧）。

    ⚠ 为什么不能直接对整段求 yin 的中位（2026-12-15 踩过）：
      输出里有大段「原样直通」的清音/静音区，yin 在那些帧上给出乱七八糟的值，
      混进中位数就把倍率算歪了（实测 +3 半音被算成 ×1.24，真值 ×1.189）。
      办法：先按帧能量挑出说得响的帧（上四分位），再取 yin 中位。
    """
    import librosa
    x = np.asarray(x, dtype=np.float32)
    frame = 2048
    hop = 512
    if x.size < frame * 2:
        return 0.0
    n = 1 + (x.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    thr = np.percentile(rms, 75)
    loud = rms >= thr
    f0 = librosa.yin(x, fmin=50, fmax=400, sr=sr,
                     frame_length=frame, hop_length=hop)
    f0 = f0[:n]
    sel = f0[loud] if loud.any() else f0
    sel = sel[sel > 0]
    return float(np.median(sel)) if sel.size else 0.0


def run_chain(x: np.ndarray, target_f0: float, ref_f0: float,
              formant: str = "keep", tone: str = "none") -> np.ndarray:
    """把 x 按块喂进真实的 DspLive 链路（只把声卡换成内存队列），收回输出。"""
    live = DspLive(semitones=0.0, formant_mode=formant, tone=tone, sr=SR,
                   target_f0=target_f0, ref_f0=ref_f0)
    live.in_q = queue.Queue(maxsize=1 << 20)
    out_chunks: list[np.ndarray] = []

    def collector():
        while True:
            c = live.out_q.get()
            if c is None:
                break
            out_chunks.append(c)

    t = threading.Thread(target=collector, daemon=True)
    t.start()
    w = threading.Thread(target=live._worker, daemon=True)
    w.start()
    blk = live.IN_BLOCK
    for i in range(0, len(x), blk):
        seg = np.ascontiguousarray(x[i:i + blk], dtype=np.float32)
        if seg.size == 0:
            break
        live.in_q.put((seg, time.perf_counter()))
    live.in_q.put(None)
    w.join(timeout=180)
    live.out_q.put(None)
    t.join(timeout=10)
    return np.concatenate(out_chunks) if out_chunks else np.zeros(0, dtype=np.float32)


def trim_lead(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """去掉流式链固有的起始延时（用包络互相关对齐）。"""
    n = min(len(y), len(x) // 2)
    if n < 4096:
        return y
    step = 256
    m = (len(y[:n]) // step) * step
    a = np.abs(y[:m]).reshape(-1, step).mean(axis=1)
    b = np.abs(x[:m]).reshape(-1, step).mean(axis=1)
    best, bestv = 0, -1e18
    for lag in range(0, min(len(a), len(b) - 1)):
        m = min(len(a) - lag, len(b))
        v = float(np.dot(a[lag:lag + m], b[:m]))
        if v > bestv:
            bestv, best = v, lag
    return y[best * step:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\AI\live-faceswap\outputs\diag\audio")
    a = ap.parse_args()
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)

    import soundfile as sf
    x, sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(len(x) * SR / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    f0_in = f0_median(x, SR)
    ref = round(f0_in)          # 参考基频 = 你的基频（校准之后的样子）
    print(f"原声： F0={f0_in:.1f} Hz（参考基频取 {ref} Hz）  {len(x)/SR:.2f}s")

    sf.write(str(outdir / "原声_参照.wav"), np.clip(x, -0.99, 0.99), SR)

    jobs = []
    for mode, label in (("follow", "A_共振峰跟着变"), ("keep", "B_共振峰保持原样"),
                        ("lower", "C_共振峰压低")):
        for tgt in (140, 180, 220):
            jobs.append((mode, label, tgt))
    print(f"\n{'文件':<34}{'实测 Hz':>9}{'目标 Hz':>9}{'偏差':>8}{'时长×':>8}  判定")
    for mode, label, tgt in jobs:
        y = trim_lead(run_chain(x, float(tgt), float(ref), formant=mode), x)
        f0_out = f0_median(y, SR)
        dev = (f0_out - tgt) / tgt * 100.0
        dur = len(y) / max(1, len(x))
        ok = abs(dev) <= 8.0 and abs(dur - 1.0) <= 0.03
        name = f"{label}_{tgt}Hz.wav"
        sf.write(str(outdir / name), np.clip(y, -0.99, 0.99), SR)
        print(f"{name:<34}{f0_out:>9.1f}{tgt:>9d}{dev:>7.1f}%{dur:>8.3f}  "
              f"{'OK' if ok else '偏差大'}")
    print(f"\n产物在 {outdir}")


if __name__ == "__main__":
    main()
