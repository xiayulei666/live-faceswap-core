#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真实直播录音里，**沉默期间**的底噪在降噪前后到底是什么样。

要回答三个问题：
  1) 降噪把底噪压下去了吗？（电平分位数）
  2) 降噪后的底噪**稳不稳**？（分位数之间差多少 → 决定门限能不能卡住）
  3) 底噪的"语音带占比"是多少？（决定谱形状判据能不能把它挡住）

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_live_floor.py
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
D = Path(r"C:\AI\live-faceswap\outputs\diag\audio")


def main() -> int:
    x, sr = sf.read(str(D / "live1_mic.wav"), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    x = x.astype(np.float32)[:SR * 180]

    def db_series(y):
        n = len(y) // 882
        fr = y[:n * 882].reshape(n, 882)
        return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)

    raw_db = db_series(x)
    floor = float(np.percentile(raw_db, 10))
    silence = raw_db < floor + 8.0
    print("原始：噪底分位 p10=%.1f p25=%.1f p50=%.1f p75=%.1f p90=%.1f dB"
          % tuple(np.percentile(raw_db, [10, 25, 50, 75, 90])))
    print("沉默帧 %d（%.1f s）" % (silence.sum(), silence.sum() * 0.02))
    print()

    # 降噪
    den = SpectralDenoiser(SR, alpha=3.5, gmin=0.01)
    chunks = [den.process(x[i:i + BLOCK]) for i in range(0, len(x), BLOCK)]
    xd = np.concatenate(chunks)
    den_db = db_series(xd)
    print("降噪后：噪底分位 p10=%.1f p25=%.1f p50=%.1f p75=%.1f p90=%.1f dB"
          % tuple(np.percentile(den_db, [10, 25, 50, 75, 90])))
    print("  沉默帧里：p10=%.1f p25=%.1f p50=%.1f p75=%.1f p90=%.1f dB"
          % tuple(np.percentile(den_db[silence], [10, 25, 50, 75, 90])))
    print()

    # 谱形状 + 整备器实际用的特征
    cond = InputConditioner(SR, denoise=True, denoise_alpha=3.5,
                             gate_margin_db=10.0, voice_band_lo=100.0,
                             flat_max=0.02, decay_min=-6.0)
    R, DC, DB = [], [], []
    for i in range(0, len(x), BLOCK):
        cond.process(x[i:i + BLOCK])
        R.append(cond.last_sub_ratio)
        DC.append(cond.last_sub_decay)
        DB.append(cond.last_sub_db)
    ratio = np.concatenate(R)
    dec = np.concatenate(DC)
    db = np.concatenate(DB)
    n = min(len(db), len(silence))
    db, ratio, dec, silence = db[:n], ratio[:n], dec[:n], silence[:n]
    print("整备器看到的沉默帧：")
    print("  电平 p10=%.1f p50=%.1f p90=%.1f dB"
          % tuple(np.percentile(db[silence], [10, 50, 90])))
    print("  占比 p10=%.3f p50=%.3f p90=%.3f"
          % tuple(np.percentile(ratio[silence], [10, 50, 90])))
    print("  衰减 p10=%.1f p50=%.1f p90=%.1f dB"
          % tuple(np.percentile(dec[silence], [10, 50, 90])))
    thr = cond.thr_db
    print()
    print("整备器当前门限 thr=%.1f dB   噪底估计 floor=%.1f dB" % (thr, cond.floor_db))
    print("沉默帧里电平 > thr 的占比：%.1f%%"
          % (100.0 * (db[silence] > thr).mean()))
    for t in (-75, -70, -65, -60, -55):
        m = (db > t) & (ratio > 0.5) & (dec >= -6.0)
        print("  若门限=%.0f dB → 沉默帧误判 %.1f%%" % (t, 100.0 * m[silence].mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
