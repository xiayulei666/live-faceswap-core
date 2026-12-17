#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐帧检查：连续浊音（"啊~~~~"）在新判据下会不会被切断。

找录音里最长的"连续高能段"，把它的每一帧的 ratio / decay / 判定
全打出来 —— 直接看中间有没有被判成非人声的帧。

用法： .venv-rvc\\Scripts\\python.exe scripts\\check_vowel.py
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
    cond = InputConditioner(SR, denoise=True, denoise_alpha=3.5,
                             voice_band_lo=100.0, flat_max=0.02)
    R, F, D = [], [], []
    for i in range(0, len(x), BLOCK):
        cond.process(x[i:i + BLOCK])
        R.append(cond.last_sub_ratio)
        F.append(cond.last_sub_flat)
        D.append(cond.last_sub_db)
    return np.concatenate(R), np.concatenate(F), np.concatenate(D)


def decay_feature(db: np.ndarray) -> np.ndarray:
    n = db.size
    out = np.zeros(n)
    for i in range(n - 2):
        out[i] = float(np.median(db[i + 1:i + 3]) - db[i])
    out[max(0, n - 2):] = 0.0
    return out


def main() -> int:
    for label, path in (("now2_mic（真实麦克风）", OUT / "now2_mic.wav"),
                        ("paul_own（本人原声参考）", VOICES / "paul_own.wav")):
        if not path.exists():
            continue
        ratio, flat, db = collect(path)
        dec = decay_feature(db)
        floor = float(np.percentile(db, 10))
        loud = db > floor + 10.0

        # 最长的连续高能段
        best_len = 0
        best_start = 0
        c = 0
        start = 0
        for i in range(loud.size):
            if loud[i]:
                if c == 0:
                    start = i
                c += 1
                if c > best_len:
                    best_len, best_start = c, start
            else:
                c = 0
        print("=== %s ===" % label)
        print("最长连续高能段：%.2f s（%d 帧），起点 %.2f s"
              % (best_len * 0.02, best_len, best_start * 0.02))
        print("%-8s %8s %9s %9s %7s %7s %7s"
              % ("t(s)", "db", "ratio", "decay", "新判据", "旧判据", "flat"))
        for i in range(best_start, min(best_start + best_len, ratio.size)):
            new = (ratio[i] > 0.5) & (dec[i] >= -6.0)
            old = (ratio[i] > 0.5) & (flat[i] <= 0.02)
            print("%-8.2f %8.1f %9.3f %9.1f %7s %7s %7.4f"
                  % (i * 0.02, db[i], ratio[i], dec[i],
                     "人声" if new else "—",
                     "人声" if old else "—", flat[i]))
        # 整段里被切断的位置
        seg = slice(best_start, best_start + best_len)
        newv = ((ratio[seg] > 0.5) & (dec[seg] >= -6.0))
        oldv = ((ratio[seg] > 0.5) & (flat[seg] <= 0.02))
        gaps_new = int((~newv).sum())
        gaps_old = int((~oldv).sum())
        print()
        print("这段里被判非人声的帧：新判据 %d/%d   旧判据 %d/%d"
              % (gaps_new, best_len, gaps_old, best_len))
        print()


if __name__ == "__main__":
    raise SystemExit(main())
