#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""为什么说话段 0% 被判有人声？逐条件数一遍。

对真实录音里"含说话"的块，逐个子帧数：
  · 原始电平 / 降噪后电平 / 门限
  · 占比过门限的帧数
  · 平坦度过门限的帧数
  · 衰减过门限的帧数
  · 最终判为有人声的帧数
这样能看出到底是哪一关把话挡掉了。

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_why0.py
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
SUB = int(SR * 0.02)
NB = 9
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

    cond = InputConditioner(SR, denoise=True, denoise_alpha=3.5,
                             gate_margin_db=14.0, voice_band_lo=100.0,
                             flat_max=0.02, decay_min=-6.0, min_voiced_frames=2)
    R, F, DB, DC = [], [], [], []
    thr_log = []
    for i in range(0, len(x), BLOCK):
        _, voiced = cond.process(x[i:i + BLOCK])
        R.append(cond.last_sub_ratio)
        F.append(cond.last_sub_flat)
        DB.append(cond.last_sub_db)
        DC.append(cond.last_sub_decay)
        thr_log.append(cond.thr_db)
    ratio = np.concatenate(R)
    flat = np.concatenate(F)
    db = np.concatenate(DB)
    dec = np.concatenate(DC)
    thr = np.array(thr_log)

    n = len(db)
    print("门限：p10=%.1f 中位=%.1f p90=%.1f dB" % tuple(np.percentile(thr, [10, 50, 90])))
    print("降噪后电平：p10=%.1f p50=%.1f p90=%.1f dB" % tuple(np.percentile(db, [10, 50, 90])))
    print()

    # 找出电平最高的 30 个块（最可能是说话）
    nblk = n // NB
    blk_db = np.array([db[i * NB:(i + 1) * NB].max() for i in range(nblk)])
    order = np.argsort(blk_db)[::-1][:30]
    print("%-6s %8s %8s %6s %6s %6s %6s" % ("块", "块峰dB", "门限", "占比过", "平坦过", "衰减过", "最终"))
    for b in sorted(order):
        s = slice(b * NB, (b + 1) * NB)
        c_ratio = int((ratio[s] > 0.5).sum())
        c_flat = int((flat[s] <= 0.02).sum())
        c_dec = int((dec[s] >= -6.0).sum())
        c_lvl = int((db[s] > thr[b]).sum())
        print("%-6d %8.1f %8.1f %6d %6d %6d %6d"
              % (b, blk_db[b], thr[b], c_ratio, c_flat, c_dec, c_lvl))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
