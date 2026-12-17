#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""采集通路的抖动诊断：到底是**设备**抖，还是**通路**抖？

paul 反馈「监听原声（不变声的）都有严重的抖动」—— 原声这条路**根本不经过
Seed-VC**，所以抖动不在模型里。这一脚本对每个候选设备做同一件事：
录 12 秒，然后量三件事：

  1) 实际样本数 vs 期望样本数（rate × 时长）
     → 少了 = 采集侧真的丢样本（听起来就是断断续续）
  2) 每次回调的到达间隔（抖动多少）
     → 蓝牙 HFP 是 16 kHz、每 20 ms 送一包，到达间隔天然不均匀
  3) 波形里的**断裂数**（相邻样本跳变异常大 = 中间少了一段）
     → 直接对应耳朵听到的"咔哒/断续"

还打印设备的**原生采样率** —— 如果设备原生是 16 kHz 而我们按 48 kHz 开，
重采样本身也可能带来听感问题。

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_capture_jitter.py
"""
from __future__ import annotations

import sys
import time

import numpy as np

import sounddevice as sd

RATE = 48000
BLOCK = 1024
SECONDS = 12.0

DEVICES = [
    ("蓝牙耳机麦（现在用的）", "耳机 (EDIFIER W820NB"),
    ("真实麦克风 WebCamera", "麦克风 (Web Camera"),
    ("Voicemeeter B1（数字源）", "Voicemeeter Out B1"),
    ("麦克风阵列", "Microphone Array"),
]


def find(name: str):
    devs = sd.query_devices()
    for i, d in enumerate(devs):
        if name.lower() in d["name"].lower() and d["max_input_channels"] > 0:
            return i, d
    return None, None


def capture(idx: int, seconds: float = SECONDS):
    chunks = []
    stamps = []

    def cb(indata, frames, t, status):
        chunks.append(indata[:, 0].copy())
        stamps.append(time.perf_counter())

    st = sd.InputStream(device=idx, samplerate=RATE, channels=1,
                        dtype="float32", blocksize=BLOCK, callback=cb)
    t0 = time.perf_counter()
    st.start()
    time.sleep(seconds)
    st.stop()
    st.close()
    wall = time.perf_counter() - t0
    return np.concatenate(chunks) if chunks else np.zeros(0), np.array(stamps), wall


def analyse(name: str, idx: int, dev: dict) -> None:
    try:
        x, stamps, wall = capture(idx)
    except Exception as exc:  # noqa: BLE001
        print("%-22s 采集失败：%s" % (name, exc))
        return
    if x.size == 0:
        print("%-22s 没采到数据" % name)
        return

    expected = int(RATE * wall)
    got = x.size
    # 回调间隔
    if stamps.size > 2:
        dt = np.diff(stamps) * 1000.0
        late = float((dt > dt.mean() * 1.5).mean() * 100)
    else:
        dt = np.zeros(0)
        late = 0.0

    # 波形断裂：相邻样本跳变超过 8 倍中位绝对跳变就算断点
    jump = np.abs(np.diff(x))
    med = float(np.median(jump)) + 1e-9
    breaks = int((jump > med * 8).sum())
    peak = float(np.abs(x).max())
    rms = float(np.sqrt(np.mean(x ** 2)))

    print("%-22s 原生率 %6d Hz  实际 %d / 期望 %d 样本（%+.1f%%）  "
          "回调间隔 中位 %.1f ms / p95 %.1f ms / 最大 %.0f ms  迟到 %.0f%%  "
          "断裂 %d 处  电平 %.1f dB"
          % (name, int(dev["default_samplerate"]), got, expected,
             100.0 * (got - expected) / max(1, expected),
             float(np.median(dt)) if dt.size else 0.0,
             float(np.percentile(dt, 95)) if dt.size else 0.0,
             float(dt.max()) if dt.size else 0.0,
             late, breaks,
             20 * np.log10(rms + 1e-20)))


def main() -> int:
    devs = sd.query_devices()
    print("系统默认输入设备：")
    try:
        di = sd.default.device[0]
        print("  [%d] %s（默认率 %d Hz）"
              % (di, devs[di]["name"], devs[di]["default_samplerate"]))
    except Exception as exc:  # noqa: BLE001
        print("  读不到：%s" % exc)
    print()
    for label, key in DEVICES:
        idx, dev = find(key)
        if dev is None:
            print("%-22s 设备不存在" % label)
            continue
        analyse(label, idx, dev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
