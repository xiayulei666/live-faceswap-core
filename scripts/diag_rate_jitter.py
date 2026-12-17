#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""采样率是不是抖动的来源？

蓝牙耳机麦原生 **44100 Hz**，但链路按 **48000 Hz** 打开 → Windows 在重采样
（44.1k → 48k 的多相滤波，弱信号时容易出毛刺）。
WebCamera 也是原生 44100 Hz。

这个脚本对同一设备用不同采样率各录一遍，比断裂数：
  · 44100（原生）
  · 48000（现在的做法，重采样）

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_rate_jitter.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

BLOCK = 1024
SECONDS = 12.0
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")

CASES = [
    ("bt", "耳机 (EDIFIER W820NB", (44100, 48000)),
    ("webcam", "麦克风 (Web Camera", (44100, 48000)),
]


def find(name: str):
    devs = sd.query_devices()
    for i, d in enumerate(devs):
        if name.lower() in d["name"].lower() and d["max_input_channels"] > 0:
            return i, d
    return None, None


def capture(idx: int, rate: int):
    chunks = []

    def cb(indata, frames, t, status):
        chunks.append(indata[:, 0].copy())

    st = sd.InputStream(device=idx, samplerate=rate, channels=1,
                        dtype="float32", blocksize=BLOCK, callback=cb)
    t0 = time.perf_counter()
    st.start()
    time.sleep(SECONDS)
    st.stop()
    st.close()
    wall = time.perf_counter() - t0
    return np.concatenate(chunks) if chunks else np.zeros(0), wall


def metrics(x: np.ndarray, wall: float, rate: int):
    expected = int(rate * wall)
    jump = np.abs(np.diff(x))
    med = float(np.median(jump)) + 1e-9
    breaks = int((jump > med * 8).sum())
    nb = x.size // BLOCK
    blk = x[:nb * BLOCK].reshape(nb, BLOCK)
    brms = np.sqrt(np.mean(blk ** 2, axis=1) + 1e-20)
    holes = 0
    for i in range(9, nb - 9):
        neigh = np.median(np.concatenate((brms[i - 9:i], brms[i + 1:i + 10])))
        if neigh > 1e-6 and brms[i] < neigh * 0.2:
            holes += 1
    return breaks, holes, x.size, expected, 20 * np.log10(
        float(np.sqrt(np.mean(x ** 2))) + 1e-20)


def main() -> int:
    for tag, key, rates in CASES:
        idx, dev = find(key)
        if dev is None:
            print("%s 不存在" % key)
            continue
        print("%s（原生 %d Hz）" % (dev["name"], int(dev["default_samplerate"])))
        for rate in rates:
            try:
                x, wall = capture(idx, rate)
            except Exception as exc:  # noqa: BLE001
                print("   %5d Hz 采集失败：%s" % (rate, exc))
                continue
            if x.size == 0:
                print("   %5d Hz 没数据" % rate)
                continue
            b, h, got, exp, lvl = metrics(x, wall, rate)
            tagname = "native" if rate == int(dev["default_samplerate"]) else "resample"
            p = OUT / ("rate_%s_%d.wav" % (tag, rate))
            sf.write(str(p), x, rate)
            print("   %5d Hz (%-8s) 断裂 %6d  空洞 %4d  样本 %d/%d (%+.2f%%)  电平 %.1f dB"
                  % (rate, tagname, b, h, got, exp,
                     100.0 * (got - exp) / max(1, exp), lvl))
            print("        → %s" % p)
        print()


if __name__ == "__main__":
    raise SystemExit(main())
