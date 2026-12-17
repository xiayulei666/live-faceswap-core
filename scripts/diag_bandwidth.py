#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""看一段录音的"带宽"和"有没有断"。

为什么看带宽：蓝牙耳机一旦被占用麦克风，Windows 会把整副耳机切到
**免提模式（HFP）**——16 kHz 单声道、有丢包。这时候连耳机"放出来"的声音
都会又糊又卡。系统里的表现是：录音端点只有 1 个通道。

怎么判：
  ① 有效带宽：能量集中在 0~7 kHz（宽带）还是 0~3.5 kHz（窄带/免提）
  ② 断点：连续静音（低于 -60 dB 且 >40 ms）的段数
  ③ 电平跳变：相邻 20 ms 帧之间电平突降 > 25 dB 的次数（爆音/丢包接缝）
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import soundfile as sf


def analyze(path: str) -> None:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = len(x)
    if n == 0:
        print(f"{os.path.basename(path)}: 空文件")
        return

    # ---- ① 带宽 ----
    nfft = 4096
    w = np.hanning(nfft)
    step = nfft
    acc = None
    cnt = 0
    for i in range(0, max(1, n - nfft), step):
        seg = x[i:i + nfft]
        if len(seg) < nfft:
            break
        sp = np.abs(np.fft.rfft(seg * w)) ** 2
        acc = sp if acc is None else acc + sp
        cnt += 1
    if acc is None or cnt == 0:
        print(f"{os.path.basename(path)}: 太短")
        return
    psd = acc / cnt
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    total = psd.sum() + 1e-20

    def band(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return 10 * np.log10(psd[m].sum() / total + 1e-20)

    b_0_4k = band(0, 4000)
    b_4_8k = band(4000, 8000)
    b_8_16k = band(8000, 16000)
    b_16k = band(16000, sr / 2)

    # 高频占比（>7kHz 相对于 0~7kHz）—— 免提模式这个数会非常小
    m7 = freqs >= 7000
    mlow = (freqs >= 100) & (freqs < 7000)
    hi_ratio = psd[m7].sum() / (psd[mlow].sum() + 1e-20)
    hi_db = 10 * np.log10(hi_ratio + 1e-20)

    # ---- ② 静音断点 ----
    fl = int(0.02 * sr)
    frames = n // fl
    if frames:
        lev = np.array([np.sqrt(np.mean(x[i * fl:(i + 1) * fl] ** 2) + 1e-20)
                        for i in range(frames)])
        db = 20 * np.log10(lev)
        sil = db < -60
        # 连续静音段
        runs = 0
        cur = 0
        gaps = []
        for i, s in enumerate(sil):
            if s:
                cur += 1
            else:
                if cur:
                    runs += 1
                    gaps.append(cur * 20)
                cur = 0
        if cur:
            runs += 1
            gaps.append(cur * 20)
        big_gaps = [g for g in gaps if g >= 40]

        # ---- ③ 电平突降 ----
        drops = 0
        for i in range(1, len(db)):
            if db[i - 1] - db[i] > 25 and db[i - 1] > -45:
                drops += 1
        peak_db = 20 * np.log10(np.max(np.abs(x)) + 1e-20)
        rms_db = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-20)
    else:
        runs = big_gaps = drops = 0
        peak_db = rms_db = -999

    print(f"== {os.path.basename(path)}  ({n/sr:.1f}s @ {sr:.0f} Hz)")
    print(f"   频段能量：0-4k {b_0_4k:6.1f} dB | 4-8k {b_4_8k:6.1f} dB | "
          f"8-16k {b_8_16k:6.1f} dB | 16k+ {b_16k:6.1f} dB")
    print(f"   高频(>7k)相对低频：{hi_db:+.1f} dB   "
          f"{'→ 宽频（正常麦克风）' if hi_db > -25 else '→ 窄带（免提/电话模式！）'}")
    print(f"   静音断点(>40ms)：{len(big_gaps)} 段  {big_gaps[:8]}")
    print(f"   电平突降(>25dB)：{drops} 次   峰值 {peak_db:.1f} dB   均值 {rms_db:.1f} dB")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = sorted(glob.glob(r"C:\AI\live-faceswap\outputs\diag\audio\mic_*.wav"))
    for p in args:
        try:
            analyze(p)
        except Exception as e:  # noqa: BLE001
            print(f"{p}: {e}")
