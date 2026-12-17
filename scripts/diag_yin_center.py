#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""查 librosa.yin 在流式用法里的坑：center=True 会把第一帧算在补零区上。

流式那版是：
    librosa.yin(seg, fmin, fmax, sr=sr, frame_length=len(seg)) → 取 v[0]
yin 默认 center=True（信号前后各补 frame_length//2 个零），
于是 v[0] 对应的是「一半是补零」的帧 → 估计值离谱。
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from verify_psola_synth import make_vowel  # noqa: E402

SR = 48000
x = make_vowel()


def show(tag, v):
    arr = np.array([float(t) for t in v])
    print(f"  {tag:<42s} 首值 {arr[0]:7.1f}  中位 {np.median(arr):7.1f}  "
          f"超 130 的占比 {np.mean(arr > 130):6.1%}")


def main() -> None:
    import librosa
    seg = x[:1024]
    print("对同一段 1024 样本窗口的几种写法（真值 120 Hz）：")
    show("yin 默认(center=True) frame_length=1024",
         librosa.yin(seg, fmin=50, fmax=400, sr=SR, frame_length=1024))
    show("yin center=False frame_length=1024",
         librosa.yin(seg, fmin=50, fmax=400, sr=SR, frame_length=1024, center=False))
    show("yin center=False frame_length=2048（窗口 2048）",
         librosa.yin(x[:2048], fmin=50, fmax=400, sr=SR, frame_length=2048, center=False))
    show("yin center=True frame_length=2048（窗口 2048）",
         librosa.yin(x[:2048], fmin=50, fmax=400, sr=SR, frame_length=2048))

    print("\n逐窗口（步长 512）统计 —— 流式实际用法：")
    a = []
    b = []
    for i in range(0, len(x) - 1024, 512):
        s = x[i:i + 1024]
        a.append(float(librosa.yin(s, fmin=50, fmax=400, sr=SR,
                                  frame_length=1024)[0]))
        b.append(float(librosa.yin(s, fmin=50, fmax=400, sr=SR,
                                  frame_length=1024, center=False)[0]))
    show("流式现在用的（center=True，取 v[0]）", a)
    show("改成 center=False", b)


if __name__ == "__main__":
    main()
