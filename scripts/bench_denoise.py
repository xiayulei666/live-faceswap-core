#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量 SpectralDenoiser 每块的 CPU 成本（实时链路能不能扛得住）。

实时链每 180 ms 走一块。降噪是**跑在实时线程里**的（不是后台），
所以它的耗时必须远小于 180 ms，否则就会 overrun → 丢输入 → 格格腾腾。

用法： .venv-rvc\\Scripts\\python.exe scripts\\bench_denoise.py
"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from seedvc_live import SpectralDenoiser  # noqa: E402

SR = 44100
BLOCK = 7938      # 0.18 s
N = 300


def main() -> int:
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(BLOCK) * 0.01).astype(np.float32)

    den = SpectralDenoiser(SR, alpha=3.5, gmin=0.01)
    den.process(x)                      # 预热

    t0 = time.perf_counter()
    for _ in range(N):
        den.process(x)
    dt = (time.perf_counter() - t0) / N

    print("降噪每块 %d 样本（%.0f ms 音频）耗时 %.3f ms" % (BLOCK, BLOCK / SR * 1000, dt * 1000))
    print("占实时预算（180 ms/块）的 %.2f%%" % (dt / 0.18 * 100))
    print("折算实时倍率：%.1f x" % (0.18 / dt))

    # 对比：整备器里另外几步（高通 + 判据 + AGC）有多贵
    from seedvc_live import InputConditioner
    cond = InputConditioner(SR)
    cond.process(x)
    t0 = time.perf_counter()
    for _ in range(N):
        cond.process(x)
    dt2 = (time.perf_counter() - t0) / N
    print()
    print("整备器整体（含降噪）每块 %.3f ms，占预算 %.2f%%"
          % (dt2 * 1000, dt2 / 0.18 * 100))

    cond2 = InputConditioner(SR, denoise=False)
    cond2.process(x)
    t0 = time.perf_counter()
    for _ in range(N):
        cond2.process(x)
    dt3 = (time.perf_counter() - t0) / N
    print("整备器（关降噪）每块 %.3f ms，占预算 %.2f%%" % (dt3 * 1000, dt3 / 0.18 * 100))
    print("→ 降噪本身占 %.3f ms" % ((dt2 - dt3) * 1000))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
