#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用**合成元音**给 PSOLA 判卷：共振峰到底搬没搬？

为什么要合成信号（2026-12-15）：
  在真人语音上量共振峰，坑特别多 —— LPC 系数会爆、倒谱包络找不到峰、
  LTAS 被整体斜率主导导致"所有缩放系数看起来都一样"。绕了一圈才发现
  **判卷对象选错了**。
  合成元音有标准答案：激励是脉冲串，滤波器是已知 F1/F2/F3 的共振器，
  频谱上就是三个干干净净的峰。两种方法各跑一遍，看峰跑到了哪：
      重采样 + WSOLA → 峰应搬到 ×alpha（共振峰跟着变）
      PSOLA           → 峰应留在原地（共振峰保持原样）
  这是**对算法本身**的判卷，不受真人语音的干扰。

用法：python verify_psola_synth.py
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from dsp_voice import (pitch_shift, pitch_shift_generic,  # noqa: E402
                       psola_pitch_shift)

SR = 48000
F0 = 120.0
FORMANTS = [(520.0, 90.0), (1500.0, 110.0), (2500.0, 140.0)]


def make_vowel(seconds: float = 2.0, f0: float = F0) -> np.ndarray:
    """合成一个稳定元音（脉冲串激励 + 三个共振器）。"""
    n = int(SR * seconds)
    t = np.arange(n) / SR
    # 声门激励：脉冲串（稍微低通一点，像真实声门波）
    exc = np.zeros(n)
    period = int(SR / f0)
    for k in range(0, n, period):
        exc[k] = 1.0
    # 低通化激励
    from scipy.signal import butter, lfilter
    sos = butter(2, 1500 / (SR / 2), btype="low", output="sos")
    from scipy.signal import sosfilt
    exc = sosfilt(sos, exc)
    out = np.zeros(n)
    for fc, bw in FORMANTS:
        r = np.exp(-np.pi * bw / SR)
        theta = 2 * np.pi * fc / SR
        a = [1.0, -2 * r * np.cos(theta), r * r]
        b = [1.0 - r]
        from scipy.signal import lfilter as lf2
        y = lf2(b, a, exc)
        out += y
    m = np.max(np.abs(out))
    return (out / m * 0.8).astype(np.float32)


def spectrum(x: np.ndarray) -> np.ndarray:
    """整段信号的平均幅度谱（dB）+ 频率轴。"""
    n_fft = 8192
    win = np.hanning(n_fft)
    acc = np.zeros(n_fft // 2 + 1)
    cnt = 0
    for i in range(0, len(x) - n_fft, n_fft // 2):
        acc += np.abs(np.fft.rfft(x[i:i + n_fft] * win))
        cnt += 1
    acc /= max(1, cnt)
    fr = np.fft.rfftfreq(n_fft, 1 / SR)
    return fr, 20 * np.log10(acc + 1e-12)


def peak_near(fr: np.ndarray, db: np.ndarray, f0: float,
              tol: float = 0.25) -> float:
    """在 f0 附近找局部峰（允许 ±25%），返回峰位。"""
    m = (fr >= f0 * (1 - tol)) & (fr <= f0 * (1 + tol))
    ff, dd = fr[m], db[m]
    if len(dd) < 3:
        return 0.0
    # 局部峰里取最高的
    cand = [(float(ff[i]), float(dd[i])) for i in range(1, len(dd) - 1)
            if dd[i] >= dd[i - 1] and dd[i] >= dd[i + 1]]
    if not cand:
        return 0.0
    return max(cand, key=lambda p: p[1])[0]


def f0_of(x: np.ndarray) -> float:
    """自相关基频（对合成信号很准）。"""
    seg = x[:4096] * np.hanning(4096)
    ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
    lo = int(SR / 400)
    hi = int(SR / 70)
    k = int(np.argmax(ac[lo:hi])) + lo
    return SR / k


def main() -> None:
    x = make_vowel()
    fr, db = spectrum(x)
    print(f"原始： F0≈{f0_of(x):.1f} Hz")
    for fc, _ in FORMANTS:
        p = peak_near(fr, db, fc)
        print(f"   共振峰 {fc:>6.0f} Hz → 实测 {p:>7.1f} Hz")

    for st in (3.0, -3.0, 6.0):
        alpha = 2.0 ** (st / 12.0)
        print(f"\n=== 变调 {st:+} 半音（alpha={alpha:.4f}）===")
        for name, fn in (("重采样+WSOLA", pitch_shift),
                         ("PSOLA", psola_pitch_shift)):
            y = fn(x, SR, st)
            fr2, db2 = spectrum(y)
            f0 = f0_of(y)
            line = [f"F0={f0:>6.1f}(×{f0/f0_of(x):.3f})"]
            for fc, _ in FORMANTS:
                p = peak_near(fr2, db2, fc)
                line.append(f"F{fc:.0f}→{p:.0f}(×{p/fc:.3f})")
            print(f"  {name:<14}" + "  ".join(line))
    print("\n=== 通用版：音高 α 与共振峰 β 互相独立 ===")
    for st in (3.0, -3.0):
        alpha = 2.0 ** (st / 12.0)
        for ratio, tag in ((1.0, "共振峰不动"), (alpha, "共振峰跟着走"),
                           (alpha * 1.25, "共振峰更夸张")):
            y = pitch_shift_generic(x, SR, st, ratio)
            fr2, db2 = spectrum(y)
            peaks = [peak_near(fr2, db2, fc) for fc, _ in FORMANTS]
            print(f"  {st:+.0f} 半音 / β={ratio:.3f} ({tag})：F0 {f0_of(y):.0f} Hz"
                  f"（应 {120*alpha:.0f}）  共振峰 {peaks}"
                  f"（应 {[round(fc*ratio) for fc, _ in FORMANTS]}）")
    print("\n期望：F0× ≈ alpha；共振峰× ≈ beta")


if __name__ == "__main__":
    main()
