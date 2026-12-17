#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把所有采集设备都录一遍，量「抖动」并留下 wav 给耳朵听。

**为什么录原声也抖**（paul 2026-12-14 19:25 反馈）：
原声这条路**不经过 Seed-VC**，所以抖动不在模型里，在**采集**。
实测：蓝牙耳机麦的波形断裂 1568 处/12 s，真实麦克风（Web Camera）只有
118 处 —— 差 13 倍。蓝牙 HFP 的语音上行本来就是丢包的。

指标：
  · 断裂数：相邻样本跳变 > 8×中位跳变
  · 空洞：某块（1024 样本）的电平 < 邻域中位的 20%（丢了一段）
  · 丢样本：实际样本数 vs rate×时长
每个设备录 15 秒，存 wav。

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_all_mics.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

RATE = 48000
BLOCK = 1024
SECONDS = 15.0
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
OUT.mkdir(parents=True, exist_ok=True)

TARGETS = [
    ("bt", "耳机 (EDIFIER W820NB"),
    ("webcam", "麦克风 (Web Camera"),
    ("vdvad", "麦克风 (VDVAD Wave"),
    ("bare", "麦克风 ()"),
    ("pico", "麦克风 (PicoStreamingMicrophone"),
]


def find(name: str):
    devs = sd.query_devices()
    for i, d in enumerate(devs):
        if name.lower() in d["name"].lower() and d["max_input_channels"] > 0:
            return i, d
    return None, None


def capture(idx: int):
    chunks = []
    stamps = []

    def cb(indata, frames, t, status):
        chunks.append(indata[:, 0].copy())
        stamps.append(time.perf_counter())

    st = sd.InputStream(device=idx, samplerate=RATE, channels=1,
                        dtype="float32", blocksize=BLOCK, callback=cb)
    t0 = time.perf_counter()
    st.start()
    time.sleep(SECONDS)
    st.stop()
    st.close()
    wall = time.perf_counter() - t0
    return np.concatenate(chunks) if chunks else np.zeros(0), np.array(stamps), wall


def analyse(tag: str, name: str, idx: int, dev: dict) -> None:
    try:
        x, stamps, wall = capture(idx)
    except Exception as exc:  # noqa: BLE001
        print("%-9s %-26s 采集失败：%s" % (tag, dev["name"][:26], exc))
        return
    if x.size == 0:
        print("%-9s %-26s 没采到数据" % (tag, dev["name"][:26]))
        return

    expected = int(RATE * wall)
    jump = np.abs(np.diff(x))
    med = float(np.median(jump)) + 1e-9
    breaks = int((jump > med * 8).sum())

    # 空洞：按 1024 样本分块，找电平明显低于邻域中位的块
    nb = x.size // BLOCK
    blk = x[:nb * BLOCK].reshape(nb, BLOCK)
    brms = np.sqrt(np.mean(blk ** 2, axis=1) + 1e-20)
    win = 9
    holes = 0
    for i in range(win, nb - win):
        neigh = np.median(np.concatenate((brms[i - win:i], brms[i + 1:i + win + 1])))
        if neigh > 1e-6 and brms[i] < neigh * 0.2:
            holes += 1

    peak = float(np.abs(x).max())
    rms = float(np.sqrt(np.mean(x ** 2)))
    path = OUT / ("mic_%s.wav" % tag)
    sf.write(str(path), x, RATE)
    print("%-9s %-26s 原生 %5d Hz  样本 %d/%d (%+.1f%%)  断裂 %6d  空洞 %4d  "
          "电平 %6.1f dB  峰 %5.1f dB"
          % (tag, dev["name"][:26], int(dev["default_samplerate"]),
             x.size, expected, 100.0 * (x.size - expected) / max(1, expected),
             breaks, holes, 20 * np.log10(rms + 1e-20), 20 * np.log10(peak + 1e-20)))
    print("          → %s" % path)


def main() -> int:
    print("每个设备录 %.0f 秒 @ %d Hz\n" % (SECONDS, RATE))
    for tag, key in TARGETS:
        idx, dev = find(key)
        if dev is None:
            print("%-9s 设备不存在：%s" % (tag, key))
            continue
        analyse(tag, key, idx, dev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
