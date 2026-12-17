#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验流式 PSOLA：和离线版对不对得上、快不快。

要验三件事：
  ① 音高对不对（基频应该 ≈ ×alpha）
  ② 共振峰保没保住（用合成元音判卷那个办法：峰位比值）
  ③ 快不快（RTF 必须 < 1，实时才跑得动）
另外把**流式输出**和**离线输出**做相关性 —— 两者应该高度一致，
不一致就说明增量实现的帧位置算错了。

用法：python verify_stream_psola.py [wav]
"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from dsp_live import StreamPsola  # noqa: E402
from dsp_voice import psola_pitch_shift  # noqa: E402
from verify_psola_synth import (FORMANTS, f0_of, make_vowel, peak_near,  # noqa: E402
                                spectrum)

SR = 44100


def stream_psola(x: np.ndarray, sr: int, alpha: float, block: int = 2048) -> np.ndarray:
    st = StreamPsola(sr, alpha)
    out = []
    for i in range(0, len(x), block):
        out.append(st.process(x[i:i + block]))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def align(y: np.ndarray, x: np.ndarray, sr: int) -> np.ndarray:
    """把流式输出按互相关峰值对齐到输入（去掉固定延时）。"""
    n = min(len(y), len(x) // 2)
    if n < 1000:
        return y
    seg = x[:n].astype(np.float64)
    best, bestv = 0, -1e18
    for lag in range(0, min(len(y) - n, sr // 2), 64):
        v = float(np.dot(y[lag:lag + n].astype(np.float64), seg))
        if v > bestv:
            bestv, best = v, lag
    return y[best:]


def main() -> None:
    wav = sys.argv[1] if len(sys.argv) > 1 else ""
    print("=== 合成元音（判卷：共振峰应该留在原地）===")
    xv = make_vowel()
    import soundfile as sf
    xv44, _ = sf.read(r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav",
                       dtype="float32")
    for st_ in (3.0, -3.0):
        alpha = 2.0 ** (st_ / 12.0)
        for label, sig in (("合成元音", xv), ("真人语音", xv44)):
            if label == "真人语音":
                continue
            off = psola_pitch_shift(sig, 48000, st_)
            fr, db = spectrum(off)
            y = stream_psola(sig, 48000, alpha)
            fr2, db2 = spectrum(y)
            print(f"  {st_:+.0f} 半音 {label}：F0 {f0_of(off):.0f}→{f0_of(y):.0f} Hz"
                  f"  共振峰 离线 {[round(peak_near(fr, db, fc)) for fc, _ in FORMANTS]}"
                  f" / 流式 {[round(peak_near(fr2, db2, fc)) for fc, _ in FORMANTS]}")

    print("\n=== 真人语音：流式 vs 离线 一致性 + 速度 ===")
    x, sr = sf.read(wav or r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav",
                    dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(len(x) * SR / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    for st_ in (3.0, -3.0, 6.0):
        alpha = 2.0 ** (st_ / 12.0)
        t0 = time.perf_counter()
        ys = stream_psola(x, SR, alpha)
        dt = time.perf_counter() - t0
        off = psola_pitch_shift(x, SR, st_)
        ya = align(ys, off, SR)
        n = min(len(ya), len(off))
        c = float(np.corrcoef(ya[:n], off[:n])[0, 1]) if n > 100 else 0.0
        print(f"  {st_:+.0f} 半音：流式 {len(ys)/SR:.2f}s / 离线 {len(off)/SR:.2f}s"
              f"  相关 {c:.3f}  RTF {dt/(len(x)/SR):.3f}"
              f"  流式F0 {f0_of(ya[:SR*5]) if len(ya) > SR*5 else 0:.0f} Hz"
              f"  离线F0 {f0_of(off[:SR*5]):.0f} Hz")


if __name__ == "__main__":
    main()
