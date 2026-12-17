#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断（v2，配对修正版）：F0Tracker 的读数口径怎么定，才能和验收口径一致。

v1 的 bug：门限配对时用 `rmss[k]` 去索引 `f0s[k]`，但 f0s 只收 f0>0 的帧
          （静音帧被 skip 掉），下标错位 → 门限选错了帧 → 结论不可信。

v2 的做法：f0 和 rms 用同一个列表严格对齐（都 append），不做任何错位。

要回答的问题：
  1. 验收口径 f0_median（center=True, frame2048, hop512, 能量门限）= 多少？
  2. 换成 center=False（流式唯一可用的）差多少？
  3. 逐窗（流式可行）怎么算，才能跟上面一致？
"""
from __future__ import annotations

import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\live-faceswap\scripts")
from make_dsp_audition import f0_median  # noqa: E402

SRC = r"C:\AI\live-faceswap\outputs\diag\audio\sample_ori.wav"
SR = 44100


def batch_stats(x: np.ndarray, frame: int, hop: int, center: bool,
                gate_pct: float | None) -> float:
    """整段 librosa.yin + （可选）能量门限 → 中位数。严格配对。"""
    import librosa
    f0 = librosa.yin(x.astype(np.float32), fmin=50, fmax=400, sr=SR,
                     frame_length=frame, hop_length=hop, center=center)
    n = 1 + (len(x) - frame) // hop
    f0 = f0[:n]
    if gate_pct is None:
        sel = f0[f0 > 0]
        return float(np.median(sel)) if sel.size else 0.0
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    thr = np.percentile(rms, gate_pct)
    loud = rms >= thr
    sel = f0[loud]
    sel = sel[sel > 0]
    return float(np.median(sel)) if sel.size else 0.0


def window_stats(x: np.ndarray, frame: int, hop: int, gate_pct: float | None) -> float:
    """逐窗（流式可行的做法）：每 hop 个采样取一窗，yin(center=False)，
    可选按窗 RMS 做门限。f0 与 rms 严格配对。"""
    import librosa
    f0s: list[float] = []
    rmss: list[float] = []
    n = 1 + (len(x) - frame) // hop
    for i in range(n):
        seg = x[i * hop:i * hop + frame]
        r = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        rmss.append(r)
        if r < 1e-4:
            continue
        v = librosa.yin(seg.astype(np.float32), fmin=50, fmax=400, sr=SR,
                        frame_length=frame, center=False)
        f = float(v[0]) if len(v) else 0.0
        f0s.append(f)
    keep = [k for k in range(len(f0s)) if f0s[k] > 0]
    if not keep:
        return 0.0
    if gate_pct is None:
        sel = [f0s[k] for k in keep]
    else:
        r_all = np.array(rmss)
        thr = np.percentile(r_all, gate_pct)
        sel = [f0s[k] for k in keep if rmss[k] >= thr] or [f0s[k] for k in keep]
    return float(np.median(sel))


def main() -> None:
    x, sr = sf.read(SRC, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)

    acc = f0_median(x, SR)
    print(f"【验收口径】f0_median = {acc:.1f} Hz")
    print()

    rows = []

    for frame, hop in ((2048, 512), (2048, 1024), (2048, 2048),
                       (1024, 512), (1024, 1024), (1024, 2048)):
        for center in (True, False):
            for gate in (None, 75):
                v = batch_stats(x, frame, hop, center, gate)
                rel = (v - acc) / acc * 100.0
                rows.append((abs(rel), f"整段 frame{frame}/hop{hop}/center={center}"
                                   f"/{'gate' + str(gate) if gate else 'nogate'}", v, rel))
    for frame, hop in ((2048, 2048), (2048, 1024), (1024, 2048), (2048, 512)):
        for gate in (None, 75, 60):
            v = window_stats(x, frame, hop, gate)
            rel = (v - acc) / acc * 100.0
            rows.append((abs(rel), f"逐窗 frame{frame}/hop{hop}/center=False"
                               f"/{'gate' + str(gate) if gate else 'nogate'}", v, rel))

    rows.sort()
    print(f"{'配置':<56}{'结果 Hz':>10}{'相对差':>10}")
    for _, name, v, rel in rows:
        print(f"{name:<56}{v:>10.1f}{rel:>9.2f}%")
    print()
    print(f"最佳：{rows[0][1]}  → {rows[0][2]:.1f} Hz（{rows[0][3]:+.2f}%）")


if __name__ == "__main__":
    main()
