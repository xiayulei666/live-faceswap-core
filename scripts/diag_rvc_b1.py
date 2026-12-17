#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RVC 变声服务（14101）的端到端体检：注入人声 → 看 B1 母线上的输出。

为什么要有它：
  「变声服务跑起来了」不等于「声音真的变过」。
  本脚本做的是**闭环判定**：
    ① 把一段已知的人声 wav 从**音箱**放出去（麦克风能收到）
    ② 同时录下 B1 母线（Voicemeeter Out B1）上的声音
    ③ 比较两边的基频：变调后应当整体升高/降低约 pitch 个半音

用法：
    python diag_rvc_b1.py --play <源wav> --seconds 30 --out <录下的wav>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
import wave

import numpy as np


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def f0_median(x: np.ndarray, sr: int) -> tuple[float, int]:
    """有声帧的基频中位数（用 yin；静音段按 0 处理并剔除）。"""
    try:
        import librosa
    except Exception:  # noqa: BLE001
        return 0.0, 0
    if x.size < sr // 2:
        return 0.0, 0
    f0 = librosa.yin(x, fmin=60, fmax=400, sr=sr, center=False)
    rms = librosa.feature.rms(y=x, frame_length=2048, hop_length=512)[0]
    n = min(len(f0), len(rms))
    voiced = rms[:n] > (rms[:n].max() * 0.15 if rms.size else 0)
    f0v = f0[:n][voiced]
    if f0v.size == 0:
        return 0.0, 0
    return float(np.median(f0v)), int(f0v.size)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=13006, help="监听服务端口（录 B1 用）")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--play", default="", help="要从音箱放出去的源 wav")
    ap.add_argument("--out", default=r"C:\AI\live-faceswap\outputs\diag\audio\B1_RVC_实时.wav")
    a = ap.parse_args()

    import sounddevice as sd

    # ---- 准备播放 ----
    play = None
    out_rate = 44100
    if a.play:
        src, src_sr = read_wav(a.play)
        dev = sd.query_devices(kind="output")
        out_rate = int(dev["default_samplerate"])
        play = resample(src, src_sr, out_rate)
        print(f"注入源：{a.play}  {src_sr} Hz  {src.size/src_sr:.1f} 秒 "
              f"→ 播放设备 {dev['name']} @{out_rate} Hz")
    else:
        print("不注入声音（只录 B1）")

    stream = None
    if play is not None:
        state = {"i": 0}

        def cb(outdata, frames, time_info, status):  # noqa: ANN001
            i = state["i"]
            n = frames
            if i + n > play.size:
                n = max(0, play.size - i)
            outdata[:] = 0.0
            if n > 0:
                chunk = play[i:i + n]
                outdata[:n, 0] = chunk
                if outdata.shape[1] > 1:
                    outdata[:n, 1] = chunk
                state["i"] = i + n

        stream = sd.OutputStream(device=dev["index"], channels=2,
                                 samplerate=out_rate, dtype="float32", callback=cb)
        stream.start()

    # ---- 录 B1 ----
    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/state", timeout=5) as r:
        st = json.loads(r.read().decode("utf-8"))
    rate = int(st.get("rate") or 48000)
    print(f"监听：{st.get('device')}  声明 {rate} Hz")

    t0 = time.perf_counter()
    buf = bytearray()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/pcm", timeout=30) as resp:
            while time.perf_counter() - t0 < a.seconds:
                b = resp.read(4096)
                if not b:
                    break
                buf += b
    finally:
        if stream is not None:
            stream.stop()
            stream.close()

    x = np.frombuffer(bytes(buf), dtype="<i2").astype(np.float32) / 32768.0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with wave.open(a.out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"已录 {len(x)/rate:.2f} 秒 → {a.out}")

    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    print(f"  峰值 {peak:.4f}   RMS {20*math.log10(rms+1e-12):.1f} dBFS")

    f0b, nb = f0_median(x, rate)
    print(f"  B1 基频中位 {f0b:.1f} Hz（{nb} 个有声帧）")
    if play is not None:
        f0s, ns = f0_median(np.frombuffer(
            (np.clip(play, -1, 1) * 32767).astype("<i2").tobytes(), dtype="<i2"
        ).astype(np.float32) / 32768.0, out_rate)
        print(f"  源 基频中位 {f0s:.1f} Hz（{ns} 个有声帧）")
        if f0b > 0 and f0s > 0:
            semis = 12 * math.log2(f0b / f0s)
            print(f"  → 音高变化 {semis:+.1f} 个半音（×{f0b/f0s:.3f}）")


if __name__ == "__main__":
    main()
