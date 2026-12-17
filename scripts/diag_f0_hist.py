#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断（v4）：F0Tracker 的历史窗口长度怎么定，才能和"整段中位"口径对上。

发现：验收口径 f0_median 是**整段**中位（139.6 Hz），
      而跟踪器是**滚动窗口**（最近 N 秒）的中位。
      N=6 s 时读数 119.7 Hz（差 −14%）→ 因为文件最后 6 秒的音高比全段低。
      → 滑块标定要准，参考基频的统计口径必须和验收口径可比。

做法：模拟 F0Tracker（严格配对 + 门限 75 总体=有效帧），扫 hist_sec。
"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_live import F0Tracker  # noqa: E402
from make_dsp_audition import f0_median  # noqa: E402

SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"
SR = 44100


def main() -> None:
    x, sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    dur = len(x) / SR
    acc = f0_median(x, SR)
    print(f"素材 {dur:.1f} s，验收口径（整段中位）= {acc:.1f} Hz\n")

    print(f"{'hist_sec':>10}{'读数 Hz':>10}{'相对差':>10}")
    for hs in (4, 6, 10, 15, 20, 30, 60, 1e9):
        tr = F0Tracker(SR, hist_sec=hs)
        for i in range(0, len(x), 2048):
            tr.process(np.ascontiguousarray(x[i:i + 2048], dtype=np.float32))
        v = tr.f0
        rel = (v - acc) / acc * 100.0
        print(f"{hs:>10.0f}{v:>10.1f}{rel:>9.2f}%")

    # 参考：文件最后 N 秒单独量的中位（看看"读数≈尾段"这个假设）
    print("\n[对照] 只取文件最后 N 秒量的中位（= 滚动窗口无门限的近似）")
    for hs in (4, 6, 10, 15, 20, 30):
        seg = x[-int(hs * SR):]
        v = f0_median(seg, SR)
        rel = (v - acc) / acc * 100.0
        print(f"  尾段 {hs:>3.0f}s → {v:>6.1f} Hz（{rel:+.2f}%）")


if __name__ == "__main__":
    main()
