#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用**逐帧 yin**（比 f0_of 稳）量流式 PSOLA 在真人语音上的音高倍率。

判定：输出 F0 / 输入 F0 应该 ≈ alpha（2^(半音/12)）。
"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_live import StreamPsola  # noqa: E402

SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"
SR = 44100


def median_f0(x: np.ndarray) -> float:
    import librosa
    v = librosa.yin(x.astype(np.float32), fmin=60, fmax=400, sr=SR,
                    frame_length=2048, hop_length=512)
    v = v[v > 0]
    return float(np.median(v)) if len(v) else 0.0


def main() -> None:
    x, sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    fin = median_f0(x)
    print(f"输入 F0（逐帧 yin 中位）= {fin:.1f} Hz")
    for st in (3.0, -3.0, 6.0, 12.0):
        alpha = 2.0 ** (st / 12.0)
        s = StreamPsola(SR, alpha)
        out = []
        for i in range(0, len(x), 2048):
            out.append(s.process(x[i:i + 2048]))
        y = np.concatenate(out)
        fout = median_f0(y)
        print(f"  {st:+5.0f} 半音：输出 F0 {fout:6.1f} Hz  倍率 {fout / fin:.3f} "
              f"（应 {alpha:.3f}）  时长 {len(y) / SR:.2f}s/{len(x) / SR:.2f}s")


if __name__ == "__main__":
    main()
