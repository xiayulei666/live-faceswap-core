#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把监听流录成 wav，并给出"原声链路体检"（2026-12-15）。

两件事：
  ① 录一段 wav —— paul 可以直接听（他要的是能听的东西，不是指标）。
  ② 分析这段 wav：咔哒（样本级跳变）、空洞（静音段）、电平、DC 偏移、
     实际采样率。抖动的本质是"断"和"咔"，这两个都能在波形上量出来。

用法：
    python record_monitor_wav.py [--port 13006] [--seconds 30] [--out 路径]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
import urllib.request
import wave

import numpy as np


def get_state(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=13006)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out", default=r"C:\AI\live-faceswap\outputs\diag\audio\原声_链路体检.wav")
    a = ap.parse_args()

    st = get_state(a.port)
    rate = int(st.get("rate") or 48000)
    print(f"监听服务：{st.get('device')}  声明速率 {rate} Hz  实测设备速率 {st.get('in_rate')} Hz")
    print(f"抖动缓冲：常驻 {st.get('backlog_ms')} ms  起播 {st.get('burst_ms')} ms  "
          f"采集最大空洞 {st.get('max_gap_ms')} ms")

    t0 = time.perf_counter()
    buf = bytearray()
    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/pcm", timeout=30) as resp:
        while time.perf_counter() - t0 < a.seconds:
            b = resp.read(4096)
            if not b:
                break
            buf += b
    dt = time.perf_counter() - t0
    x = np.frombuffer(bytes(buf), dtype="<i2").astype(np.float32) / 32768.0
    print(f"\n录到 {len(x)} 样本 = {len(x)/rate:.2f} 秒（墙钟 {dt:.2f} 秒，"
          f"速率 {len(x)/max(dt,1e-9):.0f} 样本/秒）")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with wave.open(a.out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"已写：{a.out}")

    # ---- 体检指标 ------------------------------------------------------- #
    print("\n==== 原声链路体检 ====")
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    db = 20 * np.log10(rms + 1e-12)
    print(f"  峰值        {peak:.4f}  ({20*math.log10(peak+1e-12):.1f} dBFS)")
    print(f"  有效值 RMS  {rms:.5f}  ({db:.1f} dBFS)")
    print(f"  DC 偏移     {float(np.mean(x)):.6f}")

    # 咔哒：相邻样本跳变超过阈值的次数（阈值取该信号动态范围的 8 倍）
    if x.size > 1:
        d = np.abs(np.diff(x))
        thr = max(0.05, 8 * float(np.std(x)))
        idx = np.where(d > thr)[0]
        print(f"  咔哒(跳变)  {len(idx)} 次  （阈值 {thr:.4f}）")
        if len(idx):
            print(f"     前 10 个位置(秒)：{[round(i/rate, 3) for i in idx[:10]]}")

    # 空洞：连续静音（|x| < 1e-4）超过 30 ms 的段落
    if x.size:
        sil = np.abs(x) < 1e-4
        # 只找"中间"的静音段（开头结尾不算）
        runs = []
        i = 0
        n = len(sil)
        while i < n:
            if sil[i]:
                j = i
                while j < n and sil[j]:
                    j += 1
                if (j - i) > rate * 0.03 and i > rate * 0.5 and j < n - rate * 0.5:
                    runs.append((i / rate, (j - i) / rate))
                i = j
            else:
                i += 1
        print(f"  中间空洞(>30ms 静音)  {len(runs)} 段")
        for s, d2 in runs[:10]:
            print(f"     {s:.2f}s 处 {d2*1000:.0f} ms")

    # 短时能量起伏：抖动在能量上会表现为"一段一段"的起伏
    if x.size > rate:
        win = rate // 10      # 100 ms
        m = x[:len(x) // win * win].reshape(-1, win)
        e = 20 * np.log10(np.sqrt(np.mean(m ** 2, axis=1)) + 1e-12)
        e = e[e > -80]
        if e.size > 4:
            print(f"  100ms 窗能量起伏 {e.max()-e.min():.1f} dB（越小越平）")


def math_log10(v: float) -> float:
    return math.log10(v) * 20


if __name__ == "__main__":
    main()
