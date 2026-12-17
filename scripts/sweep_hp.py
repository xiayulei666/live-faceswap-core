#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""扫高通频率 × 门限余量 —— 用真实录音 + 真实整备器。

背景：真实录音的沉默段是 **50 Hz 电源嗡鸣 + 直流偏置**（50 Hz 最强、
100 Hz 次之），底噪能量几乎全在语音带（100~4000 Hz）**下面**。
所以：
  · 高通把嗡鸣去掉 → 底噪整体掉 15~20 dB → 门限（噪底+余量）跟着降
    → 环境声彻底进不来
  · 代价：他嗓音的基频（男声 85~180 Hz）也会被削一点
这个脚本把两者的平衡量出来（块级指标）。

用法： .venv-rvc\\Scripts\\python.exe scripts\\sweep_hp.py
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

    def db_series(y):
        n = len(y) // 882
        fr = y[:n * 882].reshape(n, 882)
        return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)

    raw_db = db_series(x)
    floor = float(np.percentile(raw_db, 10))
    speech_f = raw_db > floor + 12.0
    quiet_f = raw_db < floor + 4.0
    nb = len(x) // BLOCK

    def blk(mask):
        return np.array([bool(mask[i * NB:(i + 1) * NB].any()) for i in range(nb)])
    sp_blk = blk(speech_f)
    qu_blk = blk(quiet_f)
    print("真实录音 180 s：说话块 %d / %d，安静块 %d" % (sp_blk.sum(), nb, qu_blk.sum()))
    print()
    print("%-8s %-6s %-5s %-10s %-12s %-12s"
          % ("高通Hz", "余量", "K", "门限dB", "安静块误判", "说话块保留"))
    best = []
    for hp in (0.0, 80.0, 100.0, 120.0, 150.0, 200.0):
        for margin in (10.0, 14.0, 20.0, 26.0):
            for K in (2, 3):
                cond = InputConditioner(SR, denoise=True, denoise_alpha=3.5,
                                         gate_margin_db=margin, hp_hz=hp,
                                         voice_band_lo=100.0, flat_max=0.02,
                                         decay_min=-6.0, min_voiced_frames=K)
                flags, thrs = [], []
                for i in range(0, len(x), BLOCK):
                    _, voiced = cond.process(x[i:i + BLOCK])
                    flags.append(1 if voiced else 0)
                    thrs.append(cond.thr_db)
                vb = np.array(flags)
                fp = (vb & qu_blk).sum() / max(1, qu_blk.sum())
                tp = (vb & sp_blk).sum() / max(1, sp_blk.sum())
                print("%-8.0f %-6.0f %-5d %-10.1f %-11.1f%% %-11.1f%%"
                      % (hp, margin, K, np.median(thrs), fp * 100, tp * 100))
                best.append((fp, -tp, hp, margin, K, np.median(thrs)))
    print()
    print("—— 说话保留 >= 75% 且误判最小 ——")
    ok = sorted([b for b in best if b[1] <= -0.75])
    for fp, ntp, hp, margin, K, thr in ok[:8]:
        print("高通 %.0f Hz  余量 %.0f  K=%d  门限 %.1f dB  误判 %.1f%%  保留 %.1f%%"
              % (hp, margin, K, thr, fp * 100, -ntp * 100))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
