#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断（v3，严格配对）：能量门限的「总体」选择才是关键变量。

v2 的残留 bug：f0 列表跳过了静音帧，rms 列表没有跳 → 下标错位。
v3：f0 与 rms **总是成对 append**（静音帧也 append，f0 记 0），
    彻底消除错位。

要回答：验收口径 f0_median=139.6 Hz，流式跟踪器怎么算才能对上？
变量：
  · 门限总体 A：所有帧的 RMS 取 75 百分位（= 验收口径的做法）
  · 门限总体 B：只统计"有有效 f0 的帧"的 RMS 取 75 百分位
  · 无门限
"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from make_dsp_audition import f0_median  # noqa: E402

SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"
SR = 44100


def frames(x: np.ndarray, frame: int, hop: int):
    n = 1 + (len(x) - frame) // hop
    for i in range(n):
        yield x[i * hop:i * hop + frame]


def f0_and_rms(x: np.ndarray, frame: int, hop: int):
    import librosa
    f0s, rmss = [], []
    for seg in frames(x, frame, hop):
        r = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        rmss.append(r)
        f = 0.0
        if r >= 1e-4:
            v = librosa.yin(seg.astype(np.float32), fmin=50, fmax=400, sr=SR,
                            frame_length=frame, center=False)
            f = float(v[0]) if len(v) else 0.0
        f0s.append(f)
    return np.array(f0s), np.array(rmss)


def stat(f0s: np.ndarray, rmss: np.ndarray, mode: str) -> float:
    valid = f0s > 0
    if mode == "nogate":
        sel = f0s[valid]
    elif mode == "gate_all":
        thr = np.percentile(rmss, 75)
        sel = f0s[(rmss >= thr) & valid]
    elif mode == "gate_valid":
        thr = np.percentile(rmss[valid], 75)
        sel = f0s[(rmss >= thr) & valid]
    else:
        raise ValueError(mode)
    return float(np.median(sel)) if sel.size else 0.0


def main() -> None:
    x, sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)

    acc = f0_median(x, SR)
    print(f"【验收口径】f0_median = {acc:.1f} Hz\n")
    print(f"{'配置':<46}{'结果 Hz':>10}{'相对差':>10}")

    for frame, hop in ((2048, 2048), (2048, 512)):
        f0s, rmss = f0_and_rms(x, frame, hop)
        for mode in ("nogate", "gate_all", "gate_valid"):
            v = stat(f0s, rmss, mode)
            rel = (v - acc) / acc * 100.0
            print(f"{f'frame{frame}/hop{hop}/{mode}':<46}{v:>10.1f}{rel:>9.2f}%")

    # 模拟真实链路：只把「有声」的块喂给跟踪器（voiced 门限近似 = 帧 RMS 高于全段中位）
    print("\n【模拟链路：只喂 voiced 块】")
    f0s, rmss = f0_and_rms(x, 2048, 2048)
    voiced = rmss >= np.percentile(rmss, 50)
    for mode in ("nogate", "gate_all", "gate_valid"):
        v = stat(f0s[voiced], rmss[voiced], mode)
        rel = (v - acc) / acc * 100.0
        print(f"{f'voiced/{mode}':<46}{v:>10.1f}{rel:>9.2f}%")

    # 分位数扫描：看哪个门限分位最贴近验收口径
    print("\n【门限分位扫描（frame2048/hop2048, 全帧总体）】")
    f0s, rmss = f0_and_rms(x, 2048, 2048)
    for p in (40, 50, 60, 70, 75, 80, 85, 90):
        thr = np.percentile(rmss, p)
        sel = f0s[(rmss >= thr) & (f0s > 0)]
        v = float(np.median(sel)) if sel.size else 0.0
        rel = (v - acc) / acc * 100.0
        print(f"  百分位 {p:>3} → {v:>6.1f} Hz（{rel:+.2f}%），选中 {sel.size} 帧")


if __name__ == "__main__":
    main()
