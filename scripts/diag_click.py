#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""键盘 click vs 人声：怎么把敲键盘声挡在门外。

思路：先在录音里把「冲击型帧」（能量突然抬起、然后快速掉下去）
和「持续型帧」（连续多帧都在响）分出来，对比两组的特征：

  r100_4000  语音带能量占比（主判据）
  hf_ratio   >4 kHz 的能量占比 —— 键盘 click 的高频成分明显更多
  flat       谱平坦度 —— click 更接近宽带噪声，语音有谐波结构
  zcr        零交叉率
  dur        后面跟着多少个连续的高能帧（语音成串，click 孤立）

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_click.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
SUB = int(SR * 0.02)
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")


def frame_feats(x: np.ndarray):
    n = len(x) // SUB
    fr = x[:n * SUB].reshape(n, SUB)
    win = np.hanning(SUB)[None, :]
    spec = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(SUB, 1.0 / SR)
    total = spec.sum(axis=1) + 1e-20
    p = spec + 1e-20

    def band(lo, hi):
        return spec[:, (freqs >= lo) & (freqs <= hi)].sum(axis=1) / total

    flat = np.exp(np.mean(np.log(p), axis=1)) / np.mean(p, axis=1)
    zcr = np.mean(np.abs(np.diff(np.sign(fr), axis=1)) > 0, axis=1)
    db = 10.0 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)
    return {
        "r100_4000": band(100, 4000),
        "r200_4000": band(200, 4000),
        "hf": band(4000, 16000),
        "flat": flat,
        "zcr": zcr,
        "db": db,
    }


def main() -> int:
    path = OUT / "now2_mic.wav"
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    x = x.astype(np.float64)
    f = frame_feats(x)
    db = f["db"]

    floor = float(np.percentile(db, 10))
    loud = db > floor + 12.0
    print("噪底 %.1f dB，响帧 %d/%d" % (floor, loud.sum(), loud.size))

    # 冲击型：这一帧比前一帧高 10 dB 以上，且下一帧掉回接近噪底
    prev = np.concatenate(([db[0]], db[:-1]))
    nxt = np.concatenate((db[1:], [db[-1]]))
    attack = db - prev
    click = loud & (attack > 8.0) & (nxt < db - 4.0)

    # 持续型：连续 4 帧（80 ms）都在响
    run = np.zeros(loud.size, dtype=int)
    c = 0
    for i in range(loud.size):
        c = c + 1 if loud[i] else 0
        run[i] = c
    sustained = loud & (run >= 4)

    # 孤立型：响、但前后都不响
    lone = loud & ~sustained
    print("冲击型 %d 帧 / 持续型 %d 帧 / 孤立型 %d 帧"
          % (click.sum(), sustained.sum(), lone.sum()))
    print()

    for name, m in (("冲击型(疑似键盘)", click), ("持续型(疑似人声)", sustained),
                    ("孤立型(短促)", lone)):
        if m.sum() == 0:
            print("%-16s 无样本" % name)
            continue
        print("%-16s n=%-4d  r100_4000 %.3f | r200_4000 %.3f | hf>4k %.3f | flat %.4f | zcr %.3f"
              % (name, m.sum(),
                 np.median(f["r100_4000"][m]), np.median(f["r200_4000"][m]),
                 np.median(f["hf"][m]), np.median(f["flat"][m]), np.median(f["zcr"][m])))
    print()

    # 看看最响的 12 帧长什么样（人说话的最响帧 vs 键盘的敲击帧）
    idx = np.argsort(db)[::-1][:12]
    print("最响的 12 帧：")
    for i in sorted(idx):
        print("  t=%5.2fs  db=%6.1f  r100_4000=%.3f  hf=%.3f  flat=%.4f  攻击=%+.1f dB"
              % (i * 0.02, db[i], f["r100_4000"][i], f["hf"][i], f["flat"][i], db[i] - prev[i]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
