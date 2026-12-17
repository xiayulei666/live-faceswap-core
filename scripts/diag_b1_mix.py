#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""查：录到的 B1 里为什么音高倍率只有 1.789（期望 2.000）？

怀疑 B1 上**混进了原始麦克风**（物理麦那条推子也路由到 B1），
于是"没变调的原声"和"变调后的声音"叠在一起，测基频被拉低。

查法：
  ① 把录到的 B1 和「链自己的输出」（离线生成的 B_共振峰保持原样_加12半音.wav）
     做互相关 → 相关高就说明 B1 基本就是链的输出
  ② 看 B1 的频谱里，**原音高**（139.6 Hz）和**变调后**（279.2 Hz）两个位置
     哪个有能量 → 两个都有 = 混了原声
"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from make_dsp_audition import f0_median  # noqa: E402

B1 = r"C:\AI\live-faceswap\outputs\diag\audio\final_dsp12_b1_b1.wav"
MIC = r"C:\AI\live-faceswap\outputs\diag\audio\final_dsp12_b1_mic.wav"
REF = r"C:\AI\live-faceswap\outputs\diag\audio\B_共振峰保持原样_加12半音.wav"
SR = 44100


def load(p):
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def band_energy(x, f0, sr=SR, bw=6.0):
    """取 f0 附近 ±bw Hz 的能量（用 FFT 找最强谐波簇）。"""
    n = 1 << 16
    seg = x[:n] if len(x) > n else x
    w = np.hanning(len(seg))
    sp = np.abs(np.fft.rfft(seg * w, n * 4))
    freqs = np.fft.rfftfreq(n * 4, 1 / sr)
    k = np.argmin(np.abs(freqs - f0))
    lo = np.argmin(np.abs(freqs - (f0 - bw)))
    hi = np.argmin(np.abs(freqs - (f0 + bw)))
    return float(np.max(sp[lo:hi + 1]))


def main() -> None:
    b1 = load(B1)
    mic = load(MIC)
    ref = load(REF)
    print(f"B1 {len(b1)/SR:.2f}s   麦 {len(mic)/SR:.2f}s   参考 {len(ref)/SR:.2f}s")

    maxlag = int(SR)
    n = min(len(b1), len(ref)) - maxlag
    n = (n // 441) * 441
    a = b1[:n + maxlag].astype(np.float64)
    b = ref[:n].astype(np.float64)
    # 允许最大 1 秒的偏移
    best, bestv = 0, -1e18
    for lag in range(0, maxlag, 441):
        v = float(np.dot(a[lag:lag + n], b[:n]))
        if v > bestv:
            bestv, best = v, lag
    c = float(np.corrcoef(a[best:best + n], b[:n])[0, 1])
    print(f"  B1 vs 链自己的输出：最佳偏移 {best/SR*1000:.0f} ms  相关系数 {c:.3f}")

    print(f"  麦录音峰值 {20*np.log10(float(np.max(np.abs(mic)))+1e-12):.1f} dBFS  "
          f"rms {20*np.log10(float(np.sqrt(np.mean(mic.astype(np.float64)**2)))+1e-12):.1f} dBFS")

    f0_src = f0_median(load(r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"), SR)
    print(f"  素材基频 {f0_src:.1f} Hz（变调后应为 {f0_src*2:.1f} Hz）")
    for tag, x in (("B1 录音", b1), ("链自己的输出", ref)):
        e_lo = band_energy(x, f0_src)
        e_hi = band_energy(x, f0_src * 2.0)
        print(f"  {tag}: 原音高位置 {20*np.log10(e_lo+1e-12):.1f} dB   "
              f"变调位置 {20*np.log10(e_hi+1e-12):.1f} dB   "
              f"（差 {20*np.log10(e_lo/e_hi+1e-12):+.1f} dB）")


if __name__ == "__main__":
    main()
