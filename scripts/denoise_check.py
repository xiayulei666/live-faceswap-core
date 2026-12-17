#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证 SpectralDenoiser 对"判据分离度"的影响（2026-12-14）。

为什么需要这个脚本（实测结论）：
  变声链路的输入整备器靠"200~4000 Hz 语音带能量占比 > 0.5"判断人声。
  实测 paul 的蓝牙耳机麦：有声帧占比中位数只有 0.577，一半贴着门限
  → 真话被误杀 → 听感"格格腾腾"。
  而加高通会让安静帧占比也涨到 0.51，分离度反而崩掉。

  所以先降噪再判定。本脚本量化对比 denoise 开/关：
    · 判为"有人声"的块占比
    · 有声帧 / 安静帧的占比中位数与**分离度**
    · 降噪后的噪底（最安静的 20% 帧）

用法（要用带 torch/scipy 的解释器）：
  C:\\AI\\ai-avatar-live\\.venv-rvc\\Scripts\\python.exe scripts\\denoise_check.py <wav>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from seedvc_live import InputConditioner  # noqa: E402

SR = 44100


def to_mono_44k(path: str) -> np.ndarray:
    import soundfile as sf
    import torch
    import torchaudio

    x, sr = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return x.astype(np.float32)


def frame_stats(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每 20 ms 一帧：(电平 dB, 语音带能量占比)。"""
    sub = int(SR * 0.02)
    n = len(y) // sub
    if n < 1:
        return np.zeros(0), np.zeros(0)
    win = np.hanning(sub)[None, :]
    frames = y[:n * sub].reshape(n, sub).astype(np.float64) * win
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(sub, 1.0 / SR)
    total = spec.sum(axis=1) + 1e-20
    band = spec[:, (freqs >= 200) & (freqs <= 4000)].sum(axis=1)
    db = 10.0 * np.log10((frames ** 2).mean(axis=1) + 1e-20)
    return db, band / total


def report(tag: str, y: np.ndarray, voiced_blocks: int, blocks: int) -> None:
    db, ratio = frame_stats(y.astype(np.float64))
    loud = db > -45
    quiet = db < -45
    lmed = float(np.median(ratio[loud])) if loud.any() else 0.0
    qmed = float(np.median(ratio[quiet])) if quiet.any() else 0.0
    sep = lmed - qmed
    # 噪底：最安静的 20% 帧的电平中位数
    thr = float(np.percentile(db, 20))
    floor_db = float(np.median(db[db <= thr])) if (db <= thr).any() else -99.0
    print("%-22s 块%3d 判有人声%3d(%3.0f%%) | 有声占比%.3f 安静占比%.3f "
          "分离度%.3f | 噪底%.1f dB"
          % (tag, blocks, voiced_blocks, 100.0 * voiced_blocks / max(blocks, 1),
             lmed, qmed, sep, floor_db))


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else \
        r"C:\AI\live-faceswap\outputs\diag\audio\now2_mic.wav"
    x = to_mono_44k(path)
    block = int(0.18 * SR // (SR // 50) * (SR // 50))

    for denoise in (False, True):
        cond = InputConditioner(SR, hp_hz=0.0, voice_ratio_min=0.5,
                                 denoise=denoise)
        voiced_blocks = 0
        blocks = 0
        chunks = []
        for i in range(0, len(x) - block, block):
            out, voiced = cond.process(x[i:i + block])
            blocks += 1
            voiced_blocks += 1 if voiced else 0
            chunks.append(out)
        y = np.concatenate(chunks) if chunks else x
        report("denoise=%s" % ("ON" if denoise else "OFF"), y,
               voiced_blocks, blocks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
