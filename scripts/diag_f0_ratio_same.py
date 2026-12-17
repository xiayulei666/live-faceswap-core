#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用**同一个** F0 估计器（流式那套）量输入和输出的音高，算倍率。

之前拿「流式估计器」量输入、拿「整段 librosa.yin」量输出，两把尺子不一样，
倍率就说不清。这里输入输出都用同一把尺子（StreamPsola._f0 逐窗）。
"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_live import StreamPsola  # noqa: E402

SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"
SR = 44100
WIN = 1024
HOP = 512


def mean_f0(x: np.ndarray, probe: StreamPsola) -> float:
    """用流式那套估计器量整段信号的平均 F0（按周期平均，不是 F0 中位）。"""
    pers = []
    for i in range(0, len(x) - WIN, HOP):
        f = probe._f0(x[i:i + WIN])
        if f > 0:
            pers.append(SR / f)
    if not pers:
        return 0.0
    return SR / float(np.mean(pers))


def main() -> None:
    x, sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)

    probe = StreamPsola(SR, 1.0)
    fin = mean_f0(x, probe)
    print(f"输入 F0（流式估计器，按周期平均）= {fin:.1f} Hz")
    for st in (3.0, -3.0, 6.0, 12.0):
        alpha = 2.0 ** (st / 12.0)
        s = StreamPsola(SR, alpha)
        out = []
        for i in range(0, len(x), 2048):
            out.append(s.process(x[i:i + 2048]))
        y = np.concatenate(out)
        fout = mean_f0(y, probe)
        print(f"  {st:+5.0f} 半音：输出 {fout:6.1f} Hz  倍率 {fout / fin:.3f}"
              f"（应 {alpha:.3f}，误差 {(fout / fin / alpha - 1) * 100:+.1f}%）"
              f"  时长 {len(y) / SR:.2f}/{len(x) / SR:.2f}s")


if __name__ == "__main__":
    main()
