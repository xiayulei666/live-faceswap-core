# -*- coding: utf-8 -*-
"""变声参考音频质量体检：时长 / 电平 / 削波 / 底噪 / 起始是否切在字中间。

参考音频是零样本变声的"老师"，它糊 → 输出必然糊。
只读，不开流。
"""
import json
import math
import os
import struct
import wave

import numpy as np

REG = r"C:\AI\ai-avatar-live\voices\voices.json"
PROJ = r"C:\AI\ai-avatar-live"


def read_wav(path):
    with wave.open(path, "rb") as w:
        nch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        s = np.array(struct.unpack("<%dh" % (len(raw) // 2), raw), dtype=np.float32) / 32768.0
    elif sw == 4:
        s = np.array(struct.unpack("<%di" % (len(raw) // 4), raw), dtype=np.float32) / 2147483648.0
    else:
        raise RuntimeError("sw=%d" % sw)
    if nch > 1:
        s = s.reshape(-1, nch).mean(axis=1)
    return s, sr


def metrics(s, sr):
    n = len(s)
    dur = n / sr
    peak = float(np.abs(s).max()) if n else 0.0
    rms = float(np.sqrt((s ** 2).mean())) if n else 0.0
    # 10ms 帧能量的直方图 → 底噪 & 静音占比
    fr = max(1, int(sr * 0.01))
    m = (n // fr) * fr
    frames = (s[:m].reshape(-1, fr) ** 2).mean(axis=1) if m else np.array([])
    frms = np.sqrt(frames) if len(frames) else np.array([0.0])
    active = frms[frms > 0.02]
    noise = frms[frms <= 0.02]
    noise_floor = float(noise.max()) if len(noise) else 0.0
    # 起始能量：前 100ms / 前 300ms
    head100 = float(np.sqrt((s[:int(sr * 0.1)] ** 2).mean())) if n > sr * 0.1 else 0.0
    # 直流
    dc = float(s.mean()) if n else 0.0
    # 过零率（判断是不是清音/噪声）
    zcr = float((np.diff(np.signbit(s)) != 0).mean()) if n > 1 else 0.0
    # 削顶
    clip = float((np.abs(s) > 0.99).mean()) * 100
    # 高频占比（>6kHz，粗略：一阶差分能量比）
    d = np.diff(s)
    hf = float((d ** 2).mean()) / max(float((s ** 2).mean()), 1e-9)
    return {
        "时长s": round(dur, 2),
        "采样率": sr,
        "峰值": round(peak, 4),
        "RMS": round(rms, 5),
        "底噪(静音帧max)": round(noise_floor, 5),
        "信噪估计dB": round(20 * math.log10((active.mean() if len(active) else 1e-6) / max(noise_floor, 1e-6)), 1),
        "静音帧占比%": round(100.0 * len(noise) / max(len(frms), 1), 1),
        "起始100msRMS": round(head100, 5),
        "直流": round(dc, 6),
        "过零率": round(zcr, 4),
        "削顶%": round(clip, 3),
        "高频差分比": round(hf, 4),
        "前3秒RMS": round(float(np.sqrt((s[:int(sr * 3)] ** 2).mean())) if n > sr * 3 else rms, 5),
    }


reg = json.loads(open(REG, encoding="utf-8").read())
voices = reg.get("voices") or {}
print("default =", reg.get("default"))
for name, spec in voices.items():
    rel = spec.get("reference") or spec.get("model") or ""
    p = os.path.join(PROJ, rel) if rel and not os.path.isabs(rel) else rel
    print("\n=== %s (%s) ===" % (name, spec.get("label")))
    print("   backend:", spec.get("backend"), "| file:", rel)
    if not p or not os.path.exists(p):
        print("   !! 文件不存在")
        continue
    s, sr = read_wav(p)
    m = metrics(s, sr)
    for k, v in m.items():
        print("   %-18s %s" % (k, v))
