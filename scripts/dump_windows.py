#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐秒电平对照：输入 / 修复前 / 新·不降噪 / 新·降噪。

目的：看清三段输出的**时间对齐**和**每处电平**，别靠猜。
用法： .venv-rvc\\Scripts\\python.exe scripts\\dump_windows.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
SR = 44100
FILES = [
    ("输入", OUT / "now2_mic.wav"),
    ("old", OUT / "now2_offline_seedvc.wav"),
    ("off", OUT / "fix_off.wav"),
    ("on", OUT / "fix_on.wav"),
]


def read(p: Path):
    x, sr = sf.read(str(p), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x.astype(np.float32), sr


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -99.0
    return 20.0 * np.log10(float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2))) + 1e-20)


def main() -> int:
    data = {}
    for name, p in FILES:
        if not p.exists():
            continue
        x, sr = read(p)
        data[name] = (x, sr)

    for name, (x, sr) in data.items():
        print("%-5s 长度 %6.2f s  采样率 %d" % (name, len(x) / sr, sr))
    print()

    # 用 0.5 秒窗，粒度细一点
    win = SR // 2
    print("%-6s %s" % ("秒", "".join("%12s" % n for n in data)))
    for i in range(0, 40):
        row = []
        any_data = False
        for name, (x, sr) in data.items():
            seg = x[i * win:(i + 1) * win]
            if seg.size < win // 2:
                row.append("%12s" % "-")
                continue
            any_data = True
            row.append("%12.1f" % rms_db(seg))
        if not any_data:
            break
        print("%-6.1f %s" % (i * 0.5, "".join(row)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
