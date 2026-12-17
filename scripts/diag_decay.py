#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在**降噪后的信号**（链路上真正看到的）上，找能把键盘 click 和人声分开的特征。

已有的特征在降噪后区分度被削弱了：
  键盘 flat 0.0026 vs 人声 0.0008（原始信号上是 0.036 vs 0.0018）
所以补一个"时间形状"特征 —— **能量衰减**：
  decay[i] = 后面 2 帧（40 ms）的中位电平 − 本帧电平
  · 键盘 click：敲完就没了 → 后面立刻安静 → decay 很负
  · 人声：能量持续 → decay ≈ 0 或更大（词头还会上升）

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_decay.py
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
VOICES = Path(r"C:\AI\ai-avatar-live\voices\references")


def collect(path: Path):
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    x = x.astype(np.float32)
    cond = InputConditioner(SR, denoise=True, denoise_alpha=3.5,
                             voice_band_lo=100.0, flat_max=0.02)
    R, F, D = [], [], []
    for i in range(0, len(x), BLOCK):
        cond.process(x[i:i + BLOCK])
        R.append(cond.last_sub_ratio)
        F.append(cond.last_sub_flat)
        D.append(cond.last_sub_db)
    return (np.concatenate(R), np.concatenate(F), np.concatenate(D))


def decay_feature(db: np.ndarray) -> np.ndarray:
    """后面 2 帧的中位电平 − 本帧电平（dB）。"""
    n = db.size
    out = np.zeros(n)
    for i in range(n - 2):
        out[i] = float(np.median(db[i + 1:i + 3]) - db[i])
    out[max(0, n - 2):] = 0.0
    return out


def analyse(label: str, ratio, flat, db) -> None:
    dec = decay_feature(db)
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

    print("=== %s ===" % label)
    print("语音代理 %d 帧 / 冲击代理 %d 帧" % (voice.sum(), click.sum()))
    for name, f in (("ratio", ratio), ("flat", flat), ("decay", dec)):
        if voice.any():
            print("  %-6s 语音 p10=%.4f p50=%.4f p90=%.4f"
                  % (name, *np.percentile(f[voice], [10, 50, 90])))
        if click.any():
            print("  %-6s 冲击 p10=%.4f p50=%.4f p90=%.4f"
                  % (name, *np.percentile(f[click], [10, 50, 90])))
    print()

    cands = [
        ("A ratio>0.5（现状）", (ratio > 0.5)),
        ("B ratio>0.5 & flat<=0.02", (ratio > 0.5) & (flat <= 0.02)),
        ("C ratio>0.5 & decay>=-6", (ratio > 0.5) & (dec >= -6.0)),
        ("D ratio>0.5 & flat<=0.02 & decay>=-6",
         (ratio > 0.5) & (flat <= 0.02) & (dec >= -6.0)),
        ("E ratio>0.5 & flat<=0.005 & decay>=-6",
         (ratio > 0.5) & (flat <= 0.005) & (dec >= -6.0)),
        ("F ratio>0.5 & flat<=0.005",
         (ratio > 0.5) & (flat <= 0.005)),
    ]
    print("%-42s %10s %10s %10s" % ("判据", "语音保留", "冲击排除", "冲击误留"))
    for name, m in cands:
        if voice.sum() == 0 or click.sum() == 0:
            continue
        vr = (m & voice).sum() / voice.sum()
        ce = (~m & click).sum() / click.sum()
        cf = (m & click).sum() / click.sum()
        print("%-42s %9.0f%% %9.0f%% %9.0f%%" % (name, vr * 100, ce * 100, cf * 100))
    print()


def main() -> int:
    for label, path in (("now2_mic（真实麦克风）", OUT / "now2_mic.wav"),
                        ("paul_own（本人原声参考）", VOICES / "paul_own.wav")):
        if not path.exists():
            continue
        r, f, d = collect(path)
        analyse(label, r, f, d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
