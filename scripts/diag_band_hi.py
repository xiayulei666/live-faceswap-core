#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""语音带上限该放 4 kHz 还是 8 kHz。

下限定 100 Hz 已经解决了浊音基频被排除的问题。但**上限 4 kHz 会把齿音
（s / sh / f）切掉** —— 摩擦音的能量大多在 4 kHz 以上 → 占比很低 → 被判非人声。

要权衡：上限放宽到 8 kHz 能留住齿音，但也会放进更多环境噪声。
这里量三档上限在真实录音上的分离度。

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_band_hi.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from seedvc_live import SpectralDenoiser  # noqa: E402

SR = 44100
SUB = int(SR * 0.02)
BLOCK = 7938
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")


def main() -> int:
    p = OUT / "now2_mic.wav"
    x, sr = sf.read(str(p), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    x = x.astype(np.float64)

    # 先过一遍降噪（跟链路一致）
    den = SpectralDenoiser(SR, alpha=3.5, gmin=0.01)
    chunks = []
    for i in range(0, len(x), BLOCK):
        chunks.append(den.process(x[i:i + BLOCK].astype(np.float32)))
    x = np.concatenate(chunks).astype(np.float64)

    n = len(x) // SUB
    fr = x[:n * SUB].reshape(n, SUB)
    win = np.hanning(SUB)[None, :]
    spec = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(SUB, 1.0 / SR)
    total = spec.sum(axis=1) + 1e-20
    db = 10.0 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)

    floor = float(np.percentile(db, 10))
    loud = db > floor + 12.0
    prev = np.concatenate(([db[0]], db[:-1]))
    nxt = np.concatenate((db[1:], [db[-1]]))
    click = loud & ((db - prev) > 8.0) & (nxt < db - 4.0)
    runlen = np.zeros(loud.size, dtype=int)
    c = 0
    for i in range(loud.size):
        c = c + 1 if loud[i] else 0
        runlen[i] = c
    voice = loud & (runlen >= 4)

    # 衰减
    dec = np.zeros(n)
    dec[:-2] = 0.5 * (db[1:-1] + db[2:]) - db[:-2]

    print("语音代理 %d 帧 / 冲击代理 %d 帧 / 噪底 %.1f dB"
          % (voice.sum(), click.sum(), floor))
    print()
    print("%-14s %10s %10s %10s %10s %10s"
          % ("带", "语音中位", "冲击中位", "语音保留", "冲击排除", "冲击误留"))
    for lo, hi in ((100, 4000), (100, 6000), (100, 8000), (150, 8000), (80, 8000)):
        band = spec[:, (freqs >= lo) & (freqs <= hi)].sum(axis=1) / total
        m = (band > 0.5) & (dec >= -6.0)
        vr = (m & voice).sum() / max(1, voice.sum())
        ce = (~m & click).sum() / max(1, click.sum())
        cf = (m & click).sum() / max(1, click.sum())
        print("%-14s %10.3f %10.3f %9.0f%% %9.0f%% %9.0f%%"
              % ("%d-%d Hz" % (lo, hi),
                 np.median(band[voice]) if voice.any() else float("nan"),
                 np.median(band[click]) if click.any() else float("nan"),
                 vr * 100, ce * 100, cf * 100))
    print()
    print("（未加 flat 条件，只看 带 + decay）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
