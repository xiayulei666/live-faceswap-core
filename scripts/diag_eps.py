#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""降噪之后，噪声和人声的"语音带占比"还分得开吗？

块级误判高（纯冲击块 68% 仍被判有人声）说明：块里**不是 click 的那些
安静帧**也过了门限。要确认是降噪把底噪的谱形状改了（占比抬高了），
还是绝对电平这一关（db > -65 dB）失效了。

所以按电平分档，看每一档的语音带占比中位数。

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_eps.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from seedvc_live import InputConditioner  # noqa: E402

SR = 44100
BLOCK = 7938
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")


def collect(path: Path, denoise: bool):
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    cond = InputConditioner(SR, denoise=denoise, denoise_alpha=3.5,
                             voice_band_lo=100.0, flat_max=0.02, decay_min=-6.0)
    R, F, D, DC = [], [], [], []
    for i in range(0, len(x), BLOCK):
        cond.process(x[i:i + BLOCK])
        R.append(cond.last_sub_ratio)
        F.append(cond.last_sub_flat)
        D.append(cond.last_sub_db)
        DC.append(cond.last_sub_decay)
    return (np.concatenate(R), np.concatenate(F),
            np.concatenate(D), np.concatenate(DC))


def main() -> int:
    path = OUT / "now2_mic.wav"
    for denoise in (False, True):
        ratio, flat, db, dec = collect(path, denoise)
        print("=== 降噪%s ===" % ("开" if denoise else "关"))
        buckets = [(-90, -55), (-55, -50), (-50, -45), (-45, -40),
                   (-40, -35), (-35, -25), (-25, 0)]
        print("%-14s %8s %10s %10s %10s"
              % ("电平区间", "帧数", "占比中位", "flat中位", "decay中位"))
        for lo, hi in buckets:
            m = (db >= lo) & (db < hi)
            if m.sum() < 3:
                continue
            print("%-14s %8d %10.3f %10.4f %10.1f"
                  % ("%d..%d dB" % (lo, hi), m.sum(),
                     np.median(ratio[m]), np.median(flat[m]), np.median(dec[m])))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
