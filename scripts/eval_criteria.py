#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""候选判据评估：把「人声留住、键盘声挡掉」这件事量化。

用两个代理标签（真实录音里没有人工标注，用结构推）：
  语音代理 = 连续 4 帧（80 ms）都在响的帧
  冲击代理 = 能量突然抬起 8 dB 以上、下一帧就掉下去的帧（键盘 click 就是这样）

评估三件事：
  语音保留率  —— 越高越好（不掉词、不把长音切碎）
  冲击排除率  —— 越高越好（键盘声不进模型）
  冲击误留率  —— 越低越好

用法： .venv-rvc\\Scripts\\python.exe scripts\\eval_criteria.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
SUB = int(SR * 0.02)
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
VOICES = Path(r"C:\AI\ai-avatar-live\voices\references")


def frame_feats(x: np.ndarray):
    n = len(x) // SUB
    fr = x[:n * SUB].reshape(n, SUB)
    win = np.hanning(SUB)[None, :]
    spec = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(SUB, 1.0 / SR)
    total = spec.sum(axis=1) + 1e-20
    p = spec + 1e-20

    def band(lo, hi):
        return spec[:, (freqs >= lo) & (freqs <= hi)].sum(axis=1) / total

    flat = np.exp(np.mean(np.log(p), axis=1)) / np.mean(p, axis=1)
    db = 10.0 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)
    return {"db": db,
            "r200_4000": band(200, 4000),
            "r100_4000": band(100, 4000),
            "hf": band(4000, 16000),
            "flat": flat}


def analyse(x: np.ndarray, label: str) -> None:
    f = frame_feats(x)
    db = f["db"]
    floor = float(np.percentile(db, 10))
    loud = db > floor + 12.0
    prev = np.concatenate(([db[0]], db[:-1]))
    nxt = np.concatenate((db[1:], [db[-1]]))
    click = loud & ((db - prev) > 8.0) & (nxt < db - 4.0)

    run = np.zeros(loud.size, dtype=int)
    c = 0
    for i in range(loud.size):
        c = c + 1 if loud[i] else 0
        run[i] = c
    voice = loud & (run >= 4)

    print("=== %s ===" % label)
    print("语音代理帧 %d，冲击代理帧 %d" % (voice.sum(), click.sum()))
    for k in ("r200_4000", "r100_4000", "hf", "flat"):
        v = f[k]
        if voice.sum():
            print("  %-10s 语音 p50=%.4f p75=%.4f p90=%.4f p95=%.4f"
                  % (k, *np.percentile(v[voice], [50, 75, 90, 95])))
        if click.sum():
            print("  %-10s 冲击 p50=%.4f p75=%.4f p10=%.4f p05=%.4f"
                  % (k, *np.percentile(v[click], [50, 75, 10, 5])))
    print()

    # ---- 候选判据 ---- #
    # 现判据：r200_4000 > 0.5
    # 候选 1：r100_4000 > 0.5
    # 候选 2：r100_4000 > 0.5 且 flat <= 0.02
    # 候选 3：r100_4000 > 0.5 且 flat <= 0.02 且 hf <= 0.08
    cands = [
        ("现判据 r200>0.5", (f["r200_4000"] > 0.5)),
        ("候选1 r100>0.5", (f["r100_4000"] > 0.5)),
        ("候选2 r100>0.5 & flat<=0.02",
         (f["r100_4000"] > 0.5) & (f["flat"] <= 0.02)),
        ("候选3 r100>0.5 & flat<=0.02 & hf<=0.08",
         (f["r100_4000"] > 0.5) & (f["flat"] <= 0.02) & (f["hf"] <= 0.08)),
    ]
    print("%-42s %10s %10s %10s" % ("判据", "语音保留", "冲击排除", "冲击误留"))
    for name, m in cands:
        vr = float((m & voice).sum() / max(1, voice.sum()))
        ce = float((~m & click).sum() / max(1, click.sum()))
        cf = float((m & click).sum() / max(1, click.sum()))
        print("%-42s %9.0f%% %9.0f%% %9.0f%%" % (name, vr * 100, ce * 100, cf * 100))
    print()


def main() -> int:
    for label, path in (("now2_mic（真实麦克风）", OUT / "now2_mic.wav"),
                        ("paul_own（本人原声参考）", VOICES / "paul_own.wav")):
        if not path.exists():
            continue
        x, sr = sf.read(str(path), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR:
            import torch
            import torchaudio
            x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
        analyse(x.astype(np.float64), label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
