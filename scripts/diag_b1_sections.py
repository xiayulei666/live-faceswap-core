#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分段量 B1 录音的基频（查整段测量为什么偏）。"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from make_dsp_audition import f0_median  # noqa: E402

D = r"C:\AI\live-faceswap\outputs\diag\audio"
SR = 44100


def main() -> None:
    x, sr = sf.read(D + r"\final_dsp12_b1_b1.wav", dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = int(round(len(x) * SR / sr))
    x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    print(f"整段 {len(x)/SR:.1f}s  基频 {f0_median(x, SR):.1f} Hz")
    for a, b in ((0, 5), (3, 28), (5, 25), (8, 20), (10, 26)):
        seg = x[int(a * SR):int(b * SR)]
        pk = 20 * np.log10(float(np.max(np.abs(seg))) + 1e-12)
        print(f"  {a:>2d}-{b:<2d}s: 基频 {f0_median(seg, SR):6.1f} Hz   峰值 {pk:6.1f} dB")


if __name__ == "__main__":
    main()
