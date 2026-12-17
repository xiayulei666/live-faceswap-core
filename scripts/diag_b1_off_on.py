#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对照分析：链停 vs 链开，B1 上分别有什么、电平多少。

问题：录到的 B1 里，链自己的输出只占很小一块（相关系数 0.023），
      还混着一堆别的东西（疑似原声 139.6 Hz）。
"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from make_dsp_audition import f0_median  # noqa: E402

D = r"C:\AI\live-faceswap\outputs\diag\audio"
SR = 44100


def load(name):
    x, sr = sf.read(f"{D}\\{name}", dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def stat(tag, x):
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    print(f"  {tag:<22s} 峰值 {20*np.log10(peak+1e-12):6.1f} dB  "
          f"rms {20*np.log10(rms+1e-12):6.1f} dB  "
          f"非零 {np.mean(np.abs(x) > 1e-4):5.1%}  基频 {f0_median(x, SR):6.1f} Hz")
    return rms


def main() -> None:
    off_b1 = load("off_b1_b1.wav")
    off_mic = load("off_b1_mic.wav")
    on_b1 = load("on_b1_b1.wav")
    on_mic = load("on_b1_mic.wav")
    print("链停：")
    stat("B1", off_b1)
    stat("麦", off_mic)
    print("链开：")
    stat("B1", on_b1)
    stat("麦", on_mic)

    # 链开时 B1 上多出来的能量 = 链的贡献
    n = min(len(on_b1), len(off_b1))
    diff = on_b1[:n] - off_b1[:n]
    rms_diff = float(np.sqrt(np.mean(diff.astype(np.float64) ** 2)))
    print(f"\n  链开/链停 的 B1 差分 rms = {20*np.log10(rms_diff+1e-12):.1f} dB "
          f"（这就是链真正送进 B1 的东西）")
    print(f"  差分的基频 = {f0_median(diff, SR):.1f} Hz（期望 ≈279 Hz = 原声 139.6 × 2）")

    # B1 与麦的相似度（是不是 B1 上就是麦的声音）
    n = min(len(on_b1), len(on_mic))
    c = float(np.corrcoef(on_b1[:n].astype(np.float64), on_mic[:n].astype(np.float64))[0, 1])
    print(f"  链开时 B1 与麦录音的相关系数 = {c:.3f}")


if __name__ == "__main__":
    main()
