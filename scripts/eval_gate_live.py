#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用真实直播录音评估新门限：沉默时不能再冒出人声，说话时不能被削掉。

输入：live1_mic.wav（真实麦克风，180 秒：他说话 5.6 秒，其余是房间底噪）
输出：两组百分比
  沉默段误判成"有人声" —— 越低越好（凭空冒声的来源）
  说话段判成"有人声"   —— 越高越好（吞字的来源）

用法： .venv-rvc\\Scripts\\python.exe scripts\\eval_gate_live.py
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
    speech = raw_db > floor + 12.0
    quiet = raw_db < floor + 4.0
    print("原始噪底 %.1f dB；说话帧 %d（%.1f s），安静帧 %d（%.1f s）"
          % (floor, speech.sum(), speech.sum() * 0.02,
             quiet.sum(), quiet.sum() * 0.02))
    print()

    for margin in (16.0, 18.0, 20.0, 22.0, 24.0):
        cond = InputConditioner(SR, denoise=True, denoise_alpha=3.5,
                                 gate_margin_db=margin, voice_band_lo=100.0,
                                 flat_max=0.02, decay_min=-6.0)
        flags, thrs = [], []
        for i in range(0, len(x), BLOCK):
            _, voiced = cond.process(x[i:i + BLOCK])
            flags.append(1 if voiced else 0)
            thrs.append(cond.thr_db)
        vb = np.array(flags)
        # ⚠ 块级标签也要按块算，不能拿帧级标签去和块级数组比
        nb = len(vb)
        def blk(mask):
            return np.array([bool(mask[i * 9:(i + 1) * 9].any()) for i in range(nb)])
        sp_blk = blk(speech)
        qu_blk = blk(quiet)
        fp = (vb & qu_blk).sum() / max(1, qu_blk.sum())
        tp = (vb & sp_blk).sum() / max(1, sp_blk.sum())
        print("余量 %4.1f dB  门限中位 %6.1f dB  →  沉默块判有人声 %5.1f%%"
              "（折合 %5.1f 秒 / 147 s）   说话块判有人声 %5.1f%%"
              % (margin, np.median(thrs), fp * 100, fp * qu_blk.sum() * 0.18, tp * 100))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
