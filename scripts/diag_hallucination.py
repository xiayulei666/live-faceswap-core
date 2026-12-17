#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B1（变声输出）在「他没说话」的时候到底在输出什么。

判据：麦克风安静（低于自身噪底 +8 dB）的时候，变声输出应该也基本是安静的。
如果 B1 在这些时段明显有内容 → 模型在凭空编声（"冒出其他声音"）。

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_hallucination.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

D = Path(r"C:\AI\live-faceswap\outputs\diag\audio")


def load(name: str):
    x, sr = sf.read(str(D / (name + ".wav")), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def main() -> int:
    mic, sr = load("live1_mic")
    b1, _ = load("live1_b1")
    n = min(len(mic), len(b1))
    mic, b1 = mic[:n], b1[:n]

    W = sr  # 1 秒窗
    nb = n // W
    mdb, bdb = [], []
    for i in range(nb):
        mdb.append(10 * np.log10(np.mean(mic[i * W:(i + 1) * W] ** 2) + 1e-20))
        bdb.append(10 * np.log10(np.mean(b1[i * W:(i + 1) * W] ** 2) + 1e-20))
    mdb = np.array(mdb)
    bdb = np.array(bdb)
    mfloor = float(np.percentile(mdb, 10))

    quiet = mdb < mfloor + 8.0
    speech = mdb > mfloor + 12.0
    print("mic 噪底 %.1f dB；安静秒 %d，说话秒 %d" % (mfloor, quiet.sum(), speech.sum()))
    print()
    print("%-22s %10s %10s %10s" % ("时段", "mic 电平", "B1 电平", "差"))
    for name, m in (("他没说话", quiet), ("他在说话", speech)):
        if m.sum() == 0:
            continue
        print("%-22s %10.1f %10.1f %10.1f"
              % (name, np.median(mdb[m]), np.median(bdb[m]),
                 np.median(bdb[m]) - np.median(mdb[m])))
    print()
    # 安静时段里 B1 最响的几秒
    if quiet.sum():
        qi = np.where(quiet)[0]
        order = qi[np.argsort(bdb[qi])[::-1]][:8]
        print("安静时段里 B1 最响的 8 秒：")
        for i in sorted(order):
            print("   t=%4.0f s   mic %6.1f dB   B1 %6.1f dB"
                  % (i, mdb[i], bdb[i]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
