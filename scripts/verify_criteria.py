#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""端到端验证新判据（走**真实链路上的整备器**，含降噪）。

和 eval_criteria.py 的区别：那个脚本是自己在原始信号上算特征；
这个脚本直接调用 seedvc_live.InputConditioner（降噪开、门限、迟滞都在），
拿它留在 last_sub_ratio / last_sub_flat / last_sub_db 上的真实值，
再和"语音代理帧 / 冲击代理帧"的标签比。

所以它验的是**线上真正在跑的那条判据**，不是离线估算。

用法： .venv-rvc\\Scripts\\python.exe scripts\\verify_criteria.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from seedvc_live import InputConditioner  # noqa: E402

SR = 44100
BLOCK = 7938
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
VOICES = Path(r"C:\AI\ai-avatar-live\voices\references")


def run(path: Path, label: str) -> None:
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    x = x.astype(np.float32)

    cond = InputConditioner(SR, denoise=True, denoise_alpha=3.5,
                             voice_band_lo=100.0, flat_max=0.02)
    ratios, flats, dbs, voiced_blocks = [], [], [], []
    for i in range(0, len(x), BLOCK):
        blk = x[i:i + BLOCK]
        _, voiced = cond.process(blk)
        ratios.append(cond.last_sub_ratio)
        flats.append(cond.last_sub_flat)
        dbs.append(cond.last_sub_db)
        voiced_blocks.append(1 if voiced else 0)
    ratio = np.concatenate(ratios) if ratios else np.zeros(0)
    flat = np.concatenate(flats) if flats else np.zeros(0)
    db = np.concatenate(dbs) if dbs else np.zeros(0)
    vb = np.array(voiced_blocks)

    floor = float(np.percentile(db, 10))
    loud = db > floor + 12.0
    prev = np.concatenate(([db[0]], db[:-1]))
    nxt = np.concatenate((db[1:], [db[-1]]))
    click = loud & ((db - prev) > 8.0) & (nxt < db - 4.0)
    runlen = np.zeros(loud.size, dtype=int)
    c = 0
    for i in range(loud.size):
        c = c + 1 if loud[i] else 0
        runlen[i] = c
    voice = loud & (runlen >= 4)

    # 新判据（线上真实值）
    new = (ratio > 0.5) & (flat <= 0.02)
    # 旧判据（同一份特征，但用 200 Hz 的占比 + 不看 flat）
    old = (ratio > 0.5) & (flat <= 1.0)   # 先占位，下面用旧频带重算

    print("=== %s ===" % label)
    print("整备后：帧 %d，块 %d，判为有人声的块 %d (%.0f%%)"
          % (ratio.size, vb.size, vb.sum(), 100.0 * vb.mean()))
    if voice.sum():
        print("新判据 人声保留率 %.0f%%   键盘冲击排除率 %.0f%%   键盘误留 %.0f%%"
              % (100.0 * (new & voice).sum() / voice.sum(),
                 100.0 * (~new & click).sum() / max(1, click.sum()),
                 100.0 * (new & click).sum() / max(1, click.sum())))
    print("语音帧 r100_4000 中位数 %.3f   flat 中位数 %.4f"
          % (np.median(ratio[voice]) if voice.any() else float("nan"),
             np.median(flat[voice]) if voice.any() else float("nan")))
    if click.any():
        print("键盘帧 r100_4000 中位数 %.3f   flat 中位数 %.4f"
              % (np.median(ratio[click]), np.median(flat[click])))
    print()


def main() -> int:
    for label, path in (("now2_mic（真实麦克风）", OUT / "now2_mic.wav"),
                        ("paul_own（本人原声参考）", VOICES / "paul_own.wav")):
        if path.exists():
            run(path, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
