#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把「空洞」定位到具体哪一级：原始 → 降噪 → 整备（掩码+AGC）→ 模型输出。

输出里那些 -105 dB 的空洞，到底是
  (a) 麦克风本来就没声        → 不是我们的锅
  (b) 降噪把话削掉了          → denoise_alpha 太狠
  (c) 掩码把非人声帧压掉      → mask_depth_db 太狠
  (d) 模型自己吐了静音        → Seed-VC 块级行为

做法：同一条输入，分别过每一级，逐 20 ms 帧比电平。

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_where.py <输入.wav>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from seedvc_live import SpectralDenoiser, InputConditioner  # noqa: E402

SR = 44100
BLOCK = 7938
SUB = int(SR * 0.02)


def frame_db(x: np.ndarray) -> np.ndarray:
    n = len(x) // SUB
    fr = x[:n * SUB].reshape(n, SUB)
    return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        r"C:\AI\ai-avatar-live\assets\paul_voice_raw.wav")
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    x = x.astype(np.float32)

    # 1) 原始
    raw_db = frame_db(x)

    # 2) 降噪
    den = SpectralDenoiser(SR, alpha=3.5, gmin=0.01)
    chunks = [den.process(x[i:i + BLOCK]) for i in range(0, len(x), BLOCK)]
    xd = np.concatenate(chunks)
    den_db = frame_db(xd)

    # 3) 整备（降噪 + 掩码 + AGC）
    cond = InputConditioner(SR, denoise=True, denoise_alpha=3.5,
                             voice_band_lo=100.0, flat_max=0.02,
                             decay_min=-6.0, mask_depth_db=-18.0)
    co_db = []
    for i in range(0, len(x), BLOCK):
        out, _ = cond.process(x[i:i + BLOCK])
        co_db.append(frame_db(out))
    co_db = np.concatenate(co_db)

    n = min(len(raw_db), len(den_db), len(co_db))
    raw_db, den_db, co_db = raw_db[:n], den_db[:n], co_db[:n]

    floor = float(np.percentile(raw_db, 10))
    speech = raw_db > floor + 12.0
    print("输入：%s  时长 %.1f s" % (path.name, n * 0.02))
    print("噪底 %.1f dB；说话帧 %d（%.1f s）" % (floor, speech.sum(), speech.sum() * 0.02))
    print()
    print("%-16s %10s %10s %10s" % ("级别", "说话帧中位", "说话帧最低", "低于噪底+6的帧数"))
    for name, sig in (("原始", raw_db), ("降噪后", den_db), ("整备后", co_db)):
        m = speech
        print("%-16s %10.1f %10.1f %10d"
              % (name, np.median(sig[m]), sig[m].min(),
                 int((sig[~m] < floor + 6).sum())))
    print()

    # 找出整备后出现"洞"的位置：原始有声、整备后掉到很低
    holes = np.where(speech & (co_db < raw_db - 30.0))[0]
    print("说话帧里被整备削掉 30 dB 以上的：%d 帧" % holes.size)
    if holes.size:
        # 连续段
        segs, i = [], 0
        h = holes
        while i < h.size:
            j = i
            while j < h.size and h[j] == h[j - 1] + 1:
                j += 1
            segs.append((h[i], h[j - 1]))
            i = j
        print("  %d 段，前 8 段：" % len(segs))
        for a, b in segs[:8]:
            print("   t=%6.2f s  %2d 帧(%.0f ms)  原始 %.1f dB → 降噪 %.1f dB → 整备 %.1f dB"
                  % (a * 0.02, b - a + 1, (b - a + 1) * 20,
                     np.median(raw_db[a:b + 1]), np.median(den_db[a:b + 1]),
                     np.median(co_db[a:b + 1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
