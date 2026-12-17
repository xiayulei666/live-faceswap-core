#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""比较：流式估计器认为的周期 p  vs  标记**实际**间隔。

如果两者不等（实际间隔 < p），就说明输出音高会比设定的 alpha 高。
"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_live import StreamPsola  # noqa: E402

SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"
SR = 44100


def main() -> None:
    x, sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    s = StreamPsola(SR, 2.0 ** (6.0 / 12.0))
    for i in range(0, len(x), 2048):
        s.process(x[i:i + 2048])
    p_est = s.mper_sum / max(1, s.marks_made)
    p_real = s.mgap_sum / max(1, s.mgap_n)
    print(f"标记数 {s.marks_made}")
    print(f"  估计周期 p（yin+自相关，中位平滑） = {p_est:.2f} 样本"
          f"  → F0 {SR / p_est:.1f} Hz")
    print(f"  标记实际平均间隔                    = {p_real:.2f} 样本"
          f"  → F0 {SR / p_real:.1f} Hz")
    print(f"  实际/估计 = {p_real / p_est:.4f}  → 输出音高会偏高 "
          f"{(p_est / p_real - 1) * 100:.1f}%")


if __name__ == "__main__":
    main()
