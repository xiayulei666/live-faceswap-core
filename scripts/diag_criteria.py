#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""判据诊断：为什么「啊~~~」被切碎、为什么键盘声被当成人声。

对每个 20 ms 子帧算一组候选特征，然后看它们能不能把
「语音帧」和「非语音帧（环境底噪 / 键盘 click）」分开。

关键怀疑（2026-12-14 paul 现场反馈）：
  1) 现判据用 200~4000 Hz 能量占比。浊音（啊/哦）的**基频在 200 Hz 以下**
     （男声 85~180 Hz，女声 165~255 Hz），大头能量被排除在外 → 占比贴着
     门限 0.5 → 整块被误杀 → 「一个长音变成 啊.啊.啊.啊」。
  2) 键盘 click 是**宽带脉冲**，能量分布和语音一样铺开 → 占比也高 →
     被判成人声 → 送进扩散模型 → 模型把键盘声"编"成人的声音。

所以要看的特征：
  · r200_4000  现判据（200~4000 Hz 占比）
  · r80_4000 / r100_4000 / r120_4000  把基频放回去
  · r80_3500   上限压低（键盘 click 的高频更多）
  · flat       谱平坦度（白噪/click 高，语音低）
  · zcr        零交叉率（键盘 click 高，语音低）
  · dur        连续性（语音成串，click 孤立）

用法： .venv-rvc\\Scripts\\python.exe scripts\\diag_criteria.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
SUB = int(SR * 0.02)
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
VOICES = Path(r"C:\AI\ai-avatar-live\voices\references")


def feats(x: np.ndarray):
    n = len(x) // SUB
    fr = x[:n * SUB].reshape(n, SUB)
    win = np.hanning(SUB)[None, :]
    spec = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(SUB, 1.0 / SR)
    total = spec.sum(axis=1) + 1e-20

    def band(lo, hi):
        return spec[:, (freqs >= lo) & (freqs <= hi)].sum(axis=1) / total

    # 谱平坦度：几何平均/算术平均（白噪≈1，有调制的语音远小于 1）
    p = spec + 1e-20
    flat = np.exp(np.mean(np.log(p), axis=1)) / np.mean(p, axis=1)
    zcr = np.mean(np.abs(np.diff(np.sign(fr), axis=1)) > 0, axis=1)
    db = 10.0 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)
    return {
        "r200_4000": band(200, 4000),
        "r80_4000": band(80, 4000),
        "r100_4000": band(100, 4000),
        "r120_4000": band(120, 4000),
        "r80_3500": band(80, 3500),
        "flat": flat,
        "zcr": zcr,
        "db": db,
    }


def describe(name: str, f: dict, groups: dict) -> None:
    print("--- %s ---" % name)
    keys = ["r200_4000", "r100_4000", "r80_4000", "r120_4000", "r80_3500", "flat", "zcr"]
    print("%-12s %10s %10s %10s %8s" % ("特征", "语音中位", "噪声中位", "分离度", "AUC"))
    for k in keys:
        v = f[k]
        sp = v[groups["speech"]] if groups["speech"].any() else np.array([np.nan])
        nz = v[groups["noise"]] if groups["noise"].any() else np.array([np.nan])
        if np.isnan(sp).all() or np.isnan(nz).all():
            continue
        sep = float(np.median(sp) - np.median(nz))
        # AUC：随机取一个语音帧和一个噪声帧，语音帧特征更大的概率
        auc = float((sp[:, None] > nz[None, :]).mean()) if len(nz) else np.nan
        print("%-12s %10.3f %10.3f %10.3f %8.3f" % (k, np.median(sp), np.median(nz), sep, auc))
    print()


def main() -> int:
    targets = []
    p = OUT / "now2_mic.wav"
    if p.exists():
        targets.append(("now2_mic（真实麦克风采集）", p))
    p2 = VOICES / "paul_own.wav"
    if p2.exists():
        targets.append(("paul_own（他本人原声）", p2))

    for name, path in targets:
        x, sr = sf.read(str(path), dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR:
            import torch
            import torchaudio
            x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
        f = feats(x.astype(np.float64))
        db = f["db"]
        # 分组：比噪底高 12 dB 的算「有内容」，否则算「安静/底噪」
        floor = float(np.percentile(db, 10))
        loud = db > floor + 12.0
        groups = {"speech": loud, "noise": ~loud}
        print("=" * 60)
        print("%s  时长 %.1f s  噪底 %.1f dB  响帧占比 %.1f%%"
              % (name, len(x) / SR, floor, loud.mean() * 100))
        print()
        describe(name, f, groups)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
