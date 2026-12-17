#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""判据特征该在**原始信号**上算，还是在**降噪后**信号上算？

怀疑（2026-12-14）：谱减降噪会把安静段的频谱**打稀**（大部分频点被压到
gmin 以下，只剩几个峰留着）→ "语音带能量占比"（带内能量 / 总能量）
在稀疏谱上天然偏高 → **安静段反而更像语音**。

实测证据：真实录音里沉默帧的占比中位数
  原始信号 0.11~0.18   降噪后 0.39（p90 高达 0.918）

这个脚本用真实直播录音量化对比：
  · 在原始信号上判 vs 在降噪信号上判，沉默段误判率差多少
  · 配合电平门限后，整体误判率差多少

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_feat_domain.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from seedvc_live import SpectralDenoiser  # noqa: E402

SR = 44100
BLOCK = 7938
SUB = int(SR * 0.02)
D = Path(r"C:\AI\live-faceswap\outputs\diag\audio")


def features(x: np.ndarray, lo: float = 100.0, hi: float = 4000.0):
    n = len(x) // SUB
    fr = x[:n * SUB].reshape(n, SUB)
    win = np.hanning(SUB)[None, :]
    spec = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(SUB, 1.0 / SR)
    total = spec.sum(axis=1) + 1e-20
    ratio = spec[:, (freqs >= lo) & (freqs <= hi)].sum(axis=1) / total
    p = spec + 1e-20
    flat = np.exp(np.mean(np.log(p), axis=1)) / np.mean(p, axis=1)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)
    dec = np.zeros(n)
    dec[:-2] = 0.5 * (db[1:-1] + db[2:]) - db[:-2]
    return ratio, flat, db, dec


def main() -> int:
    x, sr = sf.read(str(D / "live1_mic.wav"), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    x = x.astype(np.float64)[:SR * 180]

    den = SpectralDenoiser(SR, alpha=3.5, gmin=0.01)
    xd = np.concatenate([den.process(x[i:i + BLOCK].astype(np.float32))
                         for i in range(0, len(x), BLOCK)]).astype(np.float64)

    r_raw, f_raw, db_raw, dc_raw = features(x)
    r_den, f_den, db_den, dc_den = features(xd)
    n = min(len(db_raw), len(db_den))

    # 标签：以**原始电平**为准
    floor = float(np.percentile(db_raw[:n], 10))
    speech = db_raw[:n] > floor + 12.0
    quiet = db_raw[:n] < floor + 4.0
    print("原始噪底 %.1f dB；说话帧 %d，安静帧 %d" % (floor, speech.sum(), quiet.sum()))
    print()
    print("%-22s %12s %12s %12s" % ("特征域", "说话占比中位", "安静占比中位", "分离度"))
    for tag, r in (("原始信号", r_raw[:n]), ("降噪后信号", r_den[:n])):
        s = np.median(r[speech])
        q = np.median(r[quiet])
        print("%-22s %12.3f %12.3f %12.3f" % (tag, s, q, s - q))
    print()

    print("带电平门限后的「安静段误判成有人声」比例：")
    print("%-14s %10s %12s %12s %12s" % ("域/门限", "门限dB", "说话保留", "安静误判", "误判时间"))
    for tag, r, dbv, dcv, fl in (("原始", r_raw[:n], db_raw[:n], dc_raw[:n], f_raw[:n]),
                                 ("降噪", r_den[:n], db_den[:n], dc_den[:n], f_den[:n])):
        for g in (-50, -45, -40, -35):
            m = (dbv > g) & (r > 0.5) & (dcv >= -6.0)
            tp = (m & speech).sum() / max(1, speech.sum())
            fp = (m & quiet).sum() / max(1, quiet.sum())
            print("%-14s %10.0f %11.0f%% %11.0f%% %11.1f s"
                  % (tag, g, tp * 100, fp * 100, fp * quiet.sum() * 0.02))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
