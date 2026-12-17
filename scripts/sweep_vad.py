#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""判据参数扫描（块级）—— 用真实录音一次扫出最优组合。

前面的教训：帧级指标好看不等于听着好，真正决定听感的是**块级**：
  · 说话块被判成"没人声" → 吞字/被切碎
  · 安静块被判成"有人声" → 凭空冒声（而且模型会把它编成人声）

所以这里按块算：
  块长 180 ms = 9 个 20 ms 子帧
  判定 = 块里至少 K 个子帧通过（K 是要扫的参数）

扫的三个维度：
  1) 特征域：原始信号 / 降噪后信号
  2) 电平门限：噪底中位数 + 余量（余量 4~20 dB）
  3) 连续性要求 K：1~4 帧

真实录音 = live1_mic.wav 前 180 秒（说话 5.6 s，其余 147 s 是房间底噪）

用法： .venv-rvc\\Scripts\\python.exe scripts\\sweep_vad.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from seedvc_live import SpectralDenoiser  # noqa: E402

SR = 44100
SUB = int(SR * 0.02)
BLOCK = 7938
NB = 9            # 180 ms 块里的 20 ms 子帧数
D = Path(r"C:\AI\live-faceswap\outputs\diag\audio")


def feats(x: np.ndarray):
    n = len(x) // SUB
    fr = x[:n * SUB].reshape(n, SUB)
    win = np.hanning(SUB)[None, :]
    spec = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(SUB, 1.0 / SR)
    total = spec.sum(axis=1) + 1e-20
    ratio = spec[:, (freqs >= 100) & (freqs <= 4000)].sum(axis=1) / total
    p = spec + 1e-20
    flat = np.exp(np.mean(np.log(p), axis=1)) / np.mean(p, axis=1)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)
    dec = np.zeros(n)
    dec[:-2] = 0.5 * (db[1:-1] + db[2:]) - db[:-2]
    return dict(ratio=ratio, flat=flat, db=db, dec=dec)


def main() -> int:
    x, sr = sf.read(str(D / "live1_mic.wav"), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    x = x.astype(np.float64)[:SR * 180]

    den = SpectralDenoiser(SR, alpha=3.5, gmin=0.01)
    xd = np.concatenate([den.process(x[i:i + BLOCK].astype(np.float32))
                         for i in range(0, len(x), BLOCK)]).astype(np.float64)

    domains = {"原始": feats(x), "降噪": feats(xd)}
    raw = domains["原始"]
    n = min(len(raw["db"]), len(domains["降噪"]["db"]))
    raw = {k: v[:n] for k, v in raw.items()}
    domains["降噪"] = {k: v[:n] for k, v in domains["降噪"].items()}

    floor = float(np.percentile(raw["db"], 10))
    speech_f = raw["db"] > floor + 12.0
    quiet_f = raw["db"] < floor + 4.0
    print("真实录音 180 s：说话帧 %d（%.1f s） 安静帧 %d（%.1f s）"
          % (speech_f.sum(), speech_f.sum() * 0.02,
             quiet_f.sum(), quiet_f.sum() * 0.02))

    # 块级标签
    nb = n // NB
    def block_labels(mask):
        return np.array([mask[i * NB:(i + 1) * NB].any() for i in range(nb)])
    blk_speech = block_labels(speech_f)
    blk_quiet = block_labels(quiet_f)
    blk_all_speech = block_labels(speech_f)
    print("块 %d：含人声 %d，纯安静 %d" % (nb, blk_all_speech.sum(), blk_quiet.sum()))
    print()

    print("%-8s %-6s %-5s %-8s %-9s %-10s %-10s"
          % ("域", "余量", "K", "flat上限", "门限dB", "安静块误判", "说话块保留"))
    best = []
    for dname, F in domains.items():
        db = F["db"]
        noise_med = float(np.median(db))
        for margin in (14, 20, 26):
            gate = max(noise_med + margin, -65.0)
            for flat_max in (0.005, 0.01, 0.02, 0.04, 99.0):
                frame_ok = ((db > gate) & (F["ratio"] > 0.5)
                            & (F["flat"] <= flat_max) & (F["dec"] >= -6.0))
                for K in (2, 3, 4):
                    blk = np.array([frame_ok[i * NB:(i + 1) * NB].sum() >= K
                                    for i in range(nb)])
                    fp = (blk & blk_quiet).sum() / max(1, blk_quiet.sum())
                    tp = (blk & blk_all_speech).sum() / max(1, blk_all_speech.sum())
                    best.append((fp, tp, dname, margin, K, gate, flat_max))
    best.sort(key=lambda t: (t[0], -t[1]))
    print("—— 按（安静块误判最小、说话块保留最大）排序，前 16 组 ——")
    for fp, tp, dname, margin, K, gate, fl in best[:16]:
        print("%-8s %-6d %-5d %-8.3f %-9.1f %9.1f%% %9.1f%%"
              % (dname, margin, K, fl, gate, fp * 100, tp * 100))
    print()
    print("—— 说话保留 >= 75% 的组合，按误判最小排序 ——")
    ok = [b for b in best if b[1] >= 0.75]
    for fp, tp, dname, margin, K, gate, fl in ok[:12]:
        print("%-8s %-6d %-5d %-8.3f %-9.1f %9.1f%% %9.1f%%"
              % (dname, margin, K, fl, gate, fp * 100, tp * 100))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
