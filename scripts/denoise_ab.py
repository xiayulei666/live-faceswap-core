#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""降噪前后 A/B：对任意录音产出「原样 / 降噪后」两个 wav + 量化报告。

用法（要用带 torch/scipy 的解释器）：
  C:\\AI\\ai-avatar-live\\.venv-rvc\\Scripts\\python.exe scripts\\denoise_ab.py <in.wav> <tag>

报告里三个数是给耳朵之前先看清楚的：
  1) 环境声底噪降了多少 dB —— 取全片最安静的 1 秒窗口（这段基本是纯环境声）
  2) 人声段掉了多少 dB       —— 取全片最响的 1 秒窗口
  3) 链路自己的「有人声」判定占比 —— 这个数直接决定会不会「格格腾腾」

用法示例：
  ... denoise_ab.py outputs\\diag\\audio\\now2_mic.wav real
产出：
  outputs\\diag\\audio\\ab_<tag>_orig.wav
  outputs\\diag\\audio\\ab_<tag>_denoised.wav
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from seedvc_live import SpectralDenoiser, InputConditioner  # noqa: E402

SR = 44100
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
BLOCK = int(0.18 * SR // (SR // 50) * (SR // 50))   # 与实时链路同块长


def read_mono44(path: str) -> np.ndarray:
    import soundfile as sf
    import torch
    import torchaudio

    x, sr = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return x.astype(np.float32)


def rms_db(x: np.ndarray) -> float:
    v = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))
    return 20.0 * np.log10(v + 1e-20)


def denoise_stream(x: np.ndarray, block: int = BLOCK, alpha: float = 3.5) -> np.ndarray:
    den = SpectralDenoiser(SR, alpha=alpha, gmin=0.01)
    chunks = []
    for i in range(0, len(x), block):
        chunks.append(den.process(x[i:i + block]))
    return np.concatenate(chunks) if chunks else x


def win_rms(x: np.ndarray, win: int) -> np.ndarray:
    n = max(1, len(x) // win)
    return np.array([rms_db(x[i * win:(i + 1) * win]) for i in range(n)])


def voiced_ratio(x: np.ndarray) -> float:
    """用链路自己的判据算「有人声」帧占比。

    这里 denoise=False：要量的是「**这段信号本身**被判成人声的比例」，
    降噪那一步已经在外面对比过了，不能在里面再降一次（否则原样那组
    会被偷偷降噪，两组就没法比了）。
    """
    cond = InputConditioner(SR, denoise=False)
    hits = 0
    total = 0
    for i in range(0, len(x), BLOCK):
        _, voiced = cond.process(x[i:i + BLOCK])
        total += 1
        hits += 1 if voiced else 0
    return hits / max(1, total)


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    src = Path(sys.argv[1])
    tag = sys.argv[2]
    x = read_mono44(str(src))
    y = denoise_stream(x)
    assert y.size == x.size, "长度变了：%d != %d" % (y.size, x.size)

    OUT.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    p1 = OUT / ("ab_%s_orig.wav" % tag)
    p2 = OUT / ("ab_%s_denoised.wav" % tag)
    sf.write(str(p1), x, SR)
    sf.write(str(p2), y, SR)

    win = SR
    for name, sig in (("原样", x), ("降噪后", y)):
        w = win_rms(sig, win)
        q = float(w.min())      # 最安静 1 秒 ≈ 环境声
        l = float(w.max())      # 最响 1 秒 ≈ 人声
        print("%-5s  环境声底 %7.1f dB   人声峰 %7.1f dB   人声/底噪差 %5.1f dB   "
              "判为有人声 %5.1f%%"
              % (name, q, l, l - q, voiced_ratio(sig) * 100))

    print()
    print("听：%s" % p1)
    print("听：%s" % p2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
