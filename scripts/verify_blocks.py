#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""**块级**判据评估 —— 这一层才对应耳朵听到的东西。

链路的判定是块级的：180 ms 的块里，只要有**一帧**判为人声，整块就算人声
（有输出）；否则整块算"没人声"（压低 18 dB 送进模型）。

所以要量的是：
  · 纯人声块被误判成"没人声"的比率 → 听起来是"吞字/被切碎"
  · 纯键盘块被误判成"有人声"的比率 → 听起来是"凭空冒出人声"

用法： .venv-rvc\\Scripts\\python.exe scripts\\verify_blocks.py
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
                             voice_band_lo=100.0, flat_max=0.02, decay_min=-6.0)
    R, F, D, DC = [], [], [], []
    for i in range(0, len(x), BLOCK):
        cond.process(x[i:i + BLOCK])
        R.append(cond.last_sub_ratio)
        F.append(cond.last_sub_flat)
        D.append(cond.last_sub_db)
        DC.append(cond.last_sub_decay)
    ratio = np.concatenate(R)
    flat = np.concatenate(F)
    db = np.concatenate(D)
    dec = np.concatenate(DC)

    nb = len(R)
    # 每块的标签（按帧聚合）
    floor = float(np.percentile(db, 10))
    loud = db > floor + 12.0
    prev = np.concatenate(([db[0]], db[:-1]))
    nxt = np.concatenate((db[1:], [db[-1]]))
    click_f = loud & ((db - prev) > 8.0) & (nxt < db - 4.0)

    blk_loud, blk_click, blk_sustained = [], [], []
    for b in range(nb):
        seg = slice(b * 9, (b + 1) * 9)
        blk_loud.append(bool(loud[seg].any()))
        blk_click.append(bool(click_f[seg].any()))
        run = 0
        best = 0
        for v in loud[seg]:
            run = run + 1 if v else 0
            best = max(best, run)
        blk_sustained.append(best >= 4)
    blk_loud = np.array(blk_loud)
    blk_click = np.array(blk_click)
    blk_sustained = np.array(blk_sustained)

    # 块级判定
    new_blk = []
    old_blk = []
    for b in range(nb):
        seg = slice(b * 9, (b + 1) * 9)
        r, fl, dc, d = ratio[seg], flat[seg], dec[seg], db[seg]
        new_blk.append(bool(((r > 0.5) & (fl <= 0.02) & (dc >= -6.0) & (d > -65)).any()))
        old_blk.append(bool(((r > 0.5) & (fl <= 0.02) & (d > -65)).any()))
    new_blk = np.array(new_blk)
    old_blk = np.array(old_blk)

    # 纯人声块：有持续语音（>=4 连续响帧）且不是纯冲击块
    pure_voice = blk_sustained & ~blk_click
    pure_click = blk_click & ~blk_sustained

    print("=== %s ===" % label)
    print("块 %d：纯人声 %d，纯冲击 %d" % (nb, pure_voice.sum(), pure_click.sum()))
    for name, m in (("旧判据(无decay)", old_blk), ("新判据(+decay)", new_blk)):
        if pure_voice.sum():
            keep = (m & pure_voice).sum() / pure_voice.sum()
        else:
            keep = float("nan")
        if pure_click.sum():
            fp = (m & pure_click).sum() / pure_click.sum()
        else:
            fp = float("nan")
        print("  %-18s 人声块保留 %5.0f%%   纯冲击块误判 %5.0f%%"
              % (name, keep * 100, fp * 100))
    print()


def main() -> int:
    p = OUT / "now2_mic.wav"
    if p.exists():
        run(p, "now2_mic（真实麦克风）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
