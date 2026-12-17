#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比「B1 上的变声后」和「麦克风原声」：音高是不是变过、有没有咔哒。

用法：python diag_b1_vs_mic.py [--b1 a.wav] [--mic b.wav]
"""
from __future__ import annotations

import argparse
import wave

import numpy as np


def load(p: str) -> tuple[np.ndarray, int]:
    with wave.open(p, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return x, sr


def f0_med(x: np.ndarray, sr: int) -> float:
    """逐窗 yin 的中位数（中心化必须关）。"""
    try:
        import librosa
    except Exception:  # noqa: BLE001
        return 0.0
    win = 2048
    vals = []
    for i in range(0, max(0, len(x) - win), win):
        seg = x[i:i + win]
        if len(seg) < win or float(np.sqrt(np.mean(seg ** 2))) < 0.01:
            continue
        f = librosa.yin(seg, fmin=60, fmax=500, sr=sr, center=False)
        if np.isfinite(f) and 50 < f < 500:
            vals.append(float(f))
    if not vals:
        return 0.0
    return float(np.median(vals))


def clicks(x: np.ndarray, sr: int, thresh: float = 0.3) -> list[tuple[float, float]]:
    """相邻样本跳变超阈值的"咔哒"（按连续段归并成事件）。"""
    d = np.abs(np.diff(x))
    idx = np.where(d > thresh)[0]
    events = []
    if len(idx) == 0:
        return events
    start = prev = idx[0]
    for i in idx[1:]:
        if i - prev <= 3:
            prev = i
            continue
        events.append((start / sr, float(np.max(d[start:prev + 1]))))
        start = prev = i
    events.append((start / sr, float(np.max(d[start:prev + 1]))))
    return events


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1", default=r"C:\AI\live-faceswap\outputs\diag\audio\B1_直接处理_实时.wav")
    ap.add_argument("--mic", default=r"C:\AI\live-faceswap\outputs\diag\audio\麦克风_原声_实时.wav")
    a = ap.parse_args()

    for name, path in (("B1（变声后）", a.b1), ("麦克风（原声）", a.mic)):
        try:
            x, sr = load(path)
        except FileNotFoundError:
            print(f"{name}: 文件不存在 {path}")
            continue
        print(f"\n=== {name} ===  {len(x)/sr:.2f} 秒 @ {sr} Hz")
        print(f"  峰值 {float(np.max(np.abs(x))):.4f}   "
              f"RMS {20*np.log10(np.sqrt(np.mean(x**2))+1e-12):.1f} dBFS")
        print(f"  基频中位 ≈ {f0_med(x, sr):.1f} Hz")
        ev = clicks(x, sr, thresh=0.25)
        print(f"  咔哒事件 {len(ev)} 处")
        for t, amp in ev[:12]:
            print(f"     {t:.3f}s  跳变 {amp:.3f}")


if __name__ == "__main__":
    main()
