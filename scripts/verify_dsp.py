#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验 DSP 变声：音高真的变了吗？语速变了吗？代价（伪影）有多大？

用法：python verify_dsp.py <原声.wav> <变声.wav> ...
"""
from __future__ import annotations

import glob
import sys
import time

import numpy as np
import soundfile as sf


def f0_track(x: np.ndarray, sr: int, hop: int = 1024) -> list[float]:
    """估基频，返回有声音段的基频（Hz）。

    ⚠ 不要用"自相关取最大峰"：语音的谐波结构会让它锁到**谐波**上
    （2026-12-14 实测：+3 半音被量成 ×1.72，而纯音校验是准的）。
    这里用**谐波乘积谱**（HPS）：把频谱在 f、2f、3f 处的值相乘再取峰，
    峰位才是基频。
    """
    win = 2048
    out = []
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    lo_hz, hi_hz = 60.0, 400.0
    band = (freqs >= lo_hz) & (freqs <= hi_hz)
    band_idx = np.where(band)[0]
    for i in range(0, len(x) - win, hop):
        seg = x[i:i + win]
        if len(seg) < win:
            break
        if np.sqrt(np.mean(seg ** 2)) < 0.01:      # 太安静，跳过
            continue
        seg = seg - seg.mean()
        mag = np.abs(np.fft.rfft(seg * np.hanning(win)))
        hps = np.zeros_like(mag)
        for k in band_idx:
            v = 1.0
            for h in (1, 2, 3):
                j = int(round(k * h))
                if j < len(mag):
                    v *= mag[j]
            hps[k] = v
        k = int(np.argmax(hps))
        if hps[k] <= 0:
            continue
        out.append(float(freqs[k]))
    return out


def analyze(path: str) -> dict:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    f0 = f0_track(x, sr)
    # 帧级电平抖动（伪影的粗略指标：抖得越厉害越"毛"）
    fl = int(0.02 * sr)
    n = len(x) // fl
    if n:
        lev = np.array([np.sqrt(np.mean(x[i * fl:(i + 1) * fl] ** 2) + 1e-20)
                        for i in range(n)])
        db = 20 * np.log10(lev)
        act = db[db > -55]
        jitter = float(np.std(np.diff(act))) if len(act) > 2 else 0.0
    else:
        jitter = 0.0
    # 频谱平坦度（噪声/伪影越多越高；语音本身很低）
    win = 2048
    mags = []
    for i in range(0, len(x) - win, win * 2):
        seg = x[i:i + win] * np.hanning(win)
        m = np.abs(np.fft.rfft(seg)) + 1e-12
        mags.append(np.exp(np.mean(np.log(m))) / np.mean(m))
    flat = float(np.mean(mags)) if mags else 0.0
    return {
        "dur": len(x) / sr,
        "f0_med": float(np.median(f0)) if f0 else 0.0,
        "f0_n": len(f0),
        "jitter": jitter,
        "flat": flat,
        "peak": float(20 * np.log10(np.max(np.abs(x)) + 1e-12)),
    }


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = sorted(glob.glob(r"C:\AI\live-faceswap\outputs\diag\audio\dsp_*.wav"))
    base = None
    print(f"{'文件':<34}{'时长':>7}{'基频中位':>9}{'帧抖动dB':>10}{'频谱平坦':>9}{'峰值dB':>8}")
    for p in args:
        a = analyze(p)
        name = p.split("\\")[-1]
        if base is None:
            base = a
        ratio = (a["f0_med"] / base["f0_med"]) if base["f0_med"] > 0 else 0
        extra = f"  ×{ratio:.3f}" if base and p != args[0] else ""
        print(f"{name:<34}{a['dur']:>7.2f}{a['f0_med']:>9.1f}{a['jitter']:>10.2f}"
              f"{a['flat']:>9.4f}{a['peak']:>8.1f}{extra}")
        if base is None or p == args[0]:
            base = a
