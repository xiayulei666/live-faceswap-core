#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""三组变声输出的产物级对比（不替代耳朵，只负责把差异量化出来）。

三组：
  old   = now2_offline_seedvc.wav   （2026-12-14 18:00，修复前的老代码跑出来的）
  off   = fix_off.wav               （新代码，关降噪）
  on    = fix_on.wav                （新代码，开降噪）
参照：now2_mic.wav（paul 真实麦克风采集：他的说话 + 环境底噪）

看四个数：
  1) 安静段输出电平 —— 输入里最安静的 1 秒，在输出里还剩多少
     （**越低越好**：这是「环境声有没有被编成别的声音」的直接体现）
  2) 人声段输出电平 —— 输入里最响的 1 秒（他说话），输出里还剩多少
     （不能太低，否则就是把人声也削了）
  3) 保持度（输入人声段 vs 输出人声段的相关系数）—— 越接近 1 越像原话
  4) 峰值因子 —— 输出里的突兀尖峰（"冒出其他声音"多半就是这种）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
SR = 44100
CANDIDATES = [
    ("输入原声", OUT / "now2_mic.wav"),
    ("old 修复前", OUT / "now2_offline_seedvc.wav"),
    ("off 新·不降噪", OUT / "fix_off.wav"),
    ("on  新·降噪", OUT / "fix_on.wav"),
]


def read(p: Path):
    x, sr = sf.read(str(p), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return x.astype(np.float32)


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -99.0
    v = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))
    return 20.0 * np.log10(v + 1e-20)


def win_db(x: np.ndarray, win: int):
    n = max(1, len(x) // win)
    return np.array([rms_db(x[i * win:(i + 1) * win]) for i in range(n)])


def crest(x: np.ndarray) -> float:
    p = float(np.max(np.abs(x))) if x.size else 0.0
    return 20.0 * np.log10(p / (rms_db(x) and 10 ** (rms_db(x) / 20.0) + 1e-20))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.size, b.size)
    a = a[:n].astype(np.float64)
    b = b[:n].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def main() -> int:
    src = read(OUT / "now2_mic.wav")
    w = SR
    lv = win_db(src, w)
    qi = int(np.argmin(lv))      # 最安静 1 秒 = 纯环境声
    li = int(np.argmax(lv))      # 最响 1 秒 = 人声
    print("输入 now2_mic.wav：安静窗 #%d (%.1f dB) / 人声窗 #%d (%.1f dB)"
          % (qi, lv[qi], li, lv[li]))
    print()

    print("%-16s %10s %10s %10s %10s %8s"
          % ("文件", "安静段dB", "人声段dB", "安静残留", "保持度", "峰值dB"))
    for name, p in CANDIDATES:
        if not p.exists():
            print("%-16s （缺）" % name)
            continue
        x = read(p)
        q = x[qi * w:(qi + 1) * w]
        s = x[li * w:(li + 1) * w]
        # 安静残留：安静窗输出电平相对输入安静窗电平抬高了多少
        resid = rms_db(q) - lv[qi]
        keep = corr(src[li * w:(li + 1) * w], s)
        print("%-16s %10.1f %10.1f %10.1f %10.3f %8.1f"
              % (name, rms_db(q), rms_db(s), resid, keep, crest(x)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
