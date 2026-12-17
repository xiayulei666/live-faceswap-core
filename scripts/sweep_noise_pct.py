#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""扫：噪底分位数 × 门限余量（块级，真实录音）。

真实录音里底噪会**突发**（50 Hz 嗡鸣幅度起伏、键盘声），
噪底用中位数(50)估会偏低 → 门限偏低 → 突发帧漏进来。
用更高的分位（60/70/75）能抬高噪底估计 → 突发也挡在门外，
代价是安静时段的门限抬高、轻声被削。

用法： .venv-rvc\\Scripts\\python.exe scripts\\sweep_noise_pct.py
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

    print("%-8s %-6s %-5s %-10s %-12s %-12s"
          % ("分位", "余量", "K", "门限dB", "安静块误判", "说话块保留"))
    rows = []
    for pct in (50.0, 60.0, 70.0, 75.0, 80.0):
        for margin in (10.0, 14.0, 18.0, 20.0, 24.0):
            for K in (2, 3):
                cond = InputConditioner(SR, denoise=True, denoise_alpha=3.5,
                                         gate_margin_db=margin,
                                         noise_percentile=pct,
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
                      % (pct, margin, K, np.median(thrs), fp * 100, tp * 100))
                rows.append((fp, tp, pct, margin, K, np.median(thrs)))
    print()
    print("—— 说话保留 >= 75% 且误判最小 ——")
    for fp, tp, pct, margin, K, thr in sorted([r for r in rows if r[1] >= 0.75],
                                              key=lambda r: r[0])[:8]:
        print("分位 %.0f  余量 %.0f  K=%d  门限 %.1f dB  误判 %.1f%%  保留 %.1f%%"
              % (pct, margin, K, thr, fp * 100, tp * 100))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
