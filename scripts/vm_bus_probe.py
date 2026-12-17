# -*- coding: utf-8 -*-
"""Voicemeeter 母线路由探针：往某个设备灌 1kHz 测试音，看哪条总线（A1/A2/A3/B1）会响。

用途（2026-12-14 排查 QQ 听不到变声）：
    变声输出选哪个虚拟条，决定了信号进哪条总线：
        "Voicemeeter Input" = 主虚拟条（VAIO）→ 信号受那一条上的 A1/B1 按钮控制
        "Voicemeeter In 1"  = 另一条虚拟条 → 信号走它自己的路由
    选错条子 → B1 上就是静音 → 聊天软件选了 B1 也听不到。
本脚本不碰变声链路、不碰正在进行的通话，纯灌测试音量母线。

用法：
    python vm_bus_probe.py                 # 测所有候选输入条
    python vm_bus_probe.py --devices "Voicemeeter Input,Voicemeeter In 1"
"""
from __future__ import annotations

import argparse
import threading
import time

import numpy as np
import sounddevice as sd

BUSES = ["Voicemeeter Out A1", "Voicemeeter Out A2", "Voicemeeter Out A3",
         "Voicemeeter Out B1", "Voicemeeter Out B2"]
CANDIDATES = ["Voicemeeter Input", "Voicemeeter In 1", "Voicemeeter In 2",
              "Voicemeeter VAIO3 Input", "Voicemeeter AUX Input"]


def find_device(sub: str, want_input: bool):
    devs = sd.query_devices()
    hostapis = sd.query_hostapis()
    hits = []
    for i, d in enumerate(devs):
        name = d["name"]
        if sub.lower() not in name.lower():
            continue
        if want_input and d["max_input_channels"] <= 0:
            continue
        if (not want_input) and d["max_output_channels"] <= 0:
            continue
        hits.append((i, d, hostapis[d["hostapi"]]["name"]))
    return hits


def record_bus(sub: str, seconds: float, rate: int = 44100) -> float:
    """录一段某个总线，算 RMS（dBFS）。打不开返回 -999。"""
    hits = [h for h in find_device(sub, want_input=True) if h[2] == "MME"]
    if not hits:
        hits = find_device(sub, want_input=True)
    if not hits:
        return None
    idx = hits[0][0]
    try:
        with sd.InputStream(device=idx, samplerate=rate, channels=2,
                            dtype="float32") as st:
            data, _ = st.read(int(seconds * rate))
            rms = float(np.sqrt((data ** 2).mean()))
            peak = float(np.abs(data).max())
            if rms <= 0:
                return -120.0
            return float(20 * np.log10(rms)), float(20 * np.log10(max(peak, 1e-9)))
    except Exception as e:  # noqa: BLE001
        return ("ERR:" + str(e)[:40])


def play_tone(sub: str, seconds: float, rate: int = 44100, freq: float = 1000.0) -> str:
    """往某个设备灌正弦波（返回状态串）。"""
    hits = [h for h in find_device(sub, want_input=False) if h[2] == "MME"]
    if not hits:
        hits = find_device(sub, want_input=False)
    if not hits:
        return "没有这个设备"
    idx, d, api = hits[0]
    n = int(seconds * rate)
    t = np.arange(n, dtype=np.float32) / rate
    tone = (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    try:
        with sd.OutputStream(device=idx, samplerate=rate, channels=2,
                             dtype="float32") as st:
            st.write(np.repeat(tone[:, None], 2, axis=1))
        return f"已灌入 {api}"
    except Exception as e:  # noqa: BLE001
        return f"灌入失败: {e}"


def probe(target: str, seconds: float = 3.0) -> None:
    print(f"\n===== 灌测试音到「{target}」 =====")
    msg = play_tone(target, seconds)
    print("  ", msg)
    time.sleep(0.4)
    # 在灌音的同时录各总线
    res = {}

    def rec(bus):
        res[bus] = record_bus(bus, seconds - 0.6)

    ths = []
    for bus in BUSES:
        t = threading.Thread(target=rec, args=(bus,))
        t.start()
        ths.append(t)
    # 边录边再灌一次（录和灌要重叠）
    play_tone(target, seconds)
    for t in ths:
        t.join()
    for bus in BUSES:
        v = res.get(bus)
        if v is None:
            print(f"    {bus:<22} 设备不存在")
        elif isinstance(v, str):
            print(f"    {bus:<22} {v}")
        else:
            print(f"    {bus:<22} RMS {v[0]:7.1f} dB   峰值 {v[1]:7.1f} dB"
                  + ("   ← 有信号" if v[0] > -60 else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", default="")
    ap.add_argument("--seconds", type=float, default=3.0)
    a = ap.parse_args()
    targets = [x.strip() for x in a.devices.split(",")] if a.devices else CANDIDATES
    print("Voicemeeter 母线路由探针（灌 1kHz 测试音，看哪条总线响）")
    for t in targets:
        probe(t, a.seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
