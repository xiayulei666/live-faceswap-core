#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""沉默段的频谱长什么样 —— 环境声到底是宽带噪声还是有调性的东西？

如果底噪是**有调性的**（风扇、电源嗡鸣、显示器），那它的谱很尖，
和语音（也有谐波结构）在"谱平坦度"上分不开 —— 这就解释了为什么
flat 阈值一点用都没有。而有调性的底噪用**窄带陷波**就能干净地去掉。

用法： .venv-rpc\\Scripts\\python.exe scripts\\diag_spectrum.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
SUB = int(SR * 0.02)
D = Path(r"C:\AI\live-faceswap\outputs\diag\audio")


def main() -> int:
    x, sr = sf.read(str(D / "live1_mic.wav"), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    x = x.astype(np.float64)[:SR * 180]

    n = len(x) // SUB
    fr = x[:n * SUB].reshape(n, SUB)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)
    floor = float(np.percentile(db, 10))
    quiet = np.where(db < floor + 4)[0]
    speech = np.where(db > floor + 12)[0]
    print("噪底 %.1f dB；安静帧 %d，说话帧 %d" % (floor, quiet.size, speech.size))

    win = np.hanning(SUB)[None, :]
    freqs = np.fft.rfftfreq(SUB, 1.0 / SR)
    spec_q = np.abs(np.fft.rfft(fr[quiet] * win, axis=1)) ** 2
    spec_s = np.abs(np.fft.rfft(fr[speech] * win, axis=1)) ** 2

    # 安静段的平均谱，按频点打印"最高的 12 个峰"
    avg = spec_q.mean(axis=0)
    print()
    print("安静段平均谱里最高的 12 个频点（Hz → 相对 dB）：")
    for i in np.argsort(avg)[::-1][:12]:
        rel = 10 * np.log10(avg[i] / (avg.max() + 1e-20))
        print("   %7.0f Hz  %6.1f dB" % (freqs[i], rel))
    print()
    # 分频段能量占比
    edges = [0, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 16000, 22050]
    print("%-16s %12s %12s" % ("频段", "安静段dB", "说话段dB"))
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (freqs >= lo) & (freqs < hi)
        q = 10 * np.log10(spec_q[:, m].sum(axis=1).mean() + 1e-20)
        s = 10 * np.log10(spec_s[:, m].sum(axis=1).mean() + 1e-20)
        print("%-16s %12.1f %12.1f" % ("%d-%d Hz" % (lo, hi), q, s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
