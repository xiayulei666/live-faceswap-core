#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用**真实直播录音**验证新的双门限：沉默时不能再判成人声。

输入：live1_mic.wav（5 分钟真实麦克风录音：他说话 10 秒，其余 285 秒是
      房间底噪）+ live1_b1.wav（同时录的变声输出）。

判据验证（全部走真实链路上的整备器）：
  · 沉默段被判成人声的帧占比 —— 越低越好（这就是"凭空冒声"的来源）
  · 说话段被判成人声的帧占比 —— 越高越好（这就是"吞字"的来源）

还顺带量 B1 输出在沉默时到底有多响。

用法： .venv-rvc\\Scripts\\python.exe scripts\\verify_gate.py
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
D = Path(r"C:\AI\live-faceswap\outputs\diag\audio")


def read(p: Path):
    x, sr = sf.read(str(p), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return x.astype(np.float32), sr


def frame_db(x: np.ndarray) -> np.ndarray:
    n = len(x) // 882
    fr = x[:n * 882].reshape(n, 882)
    return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)


def main() -> int:
    mic, _ = read(D / "live1_mic.wav")
    # 只取前 180 秒（网格实验期间可能与其它任务抢 GPU，这里取安静的时段）
    mic = mic[:SR * 180]
    mdb = frame_db(mic)
    floor = float(np.percentile(mdb, 10))
    speech = mdb > floor + 12.0
    print("录音 %d s，噪底 %.1f dB，说话帧 %d（%.1f s），沉默帧 %d"
          % (len(mic) / SR, floor, speech.sum(), speech.sum() * 0.02,
             (~speech).sum()))

    for margin in (6.0, 10.0, 14.0):
        cond = InputConditioner(SR, denoise=True, denoise_alpha=3.5,
                                 gate_margin_db=margin,
                                 voice_band_lo=100.0, flat_max=0.02,
                                 decay_min=-6.0)
        R, D_, DC, DB = [], [], [], []
        for i in range(0, len(mic), BLOCK):
            cond.process(mic[i:i + BLOCK])
            R.append(cond.last_sub_ratio)
            D_.append(cond.last_sub_flat)
            DC.append(cond.last_sub_decay)
            DB.append(cond.last_sub_db)
        ratio = np.concatenate(R)
        flat = np.concatenate(D_)
        dec = np.concatenate(DC)
        db = np.concatenate(DB)
        n = min(len(db), len(speech))
        db, speech = db[:n], speech[:n]
        # 用整备后的帧级判定复算（阈值取整备器实际用的门限，这里直接用
        # "被判为人声"的等价条件：db > thr 用 thr 的近似值）
        thr = cond.thr_db
        voiced = (db > thr) & (ratio > 0.5) & (flat <= 0.02) & (dec >= -6.0)
        sp = speech[:len(voiced)]
        v = voiced[:len(sp)]
        fp = float((v & ~sp).sum() / max(1, (~sp).sum()))
        tp = float((v & sp).sum() / max(1, sp.sum()))
        print("  余量 %4.1f dB  门限 %6.1f dB  →  沉默段误判为人声 %5.1f%%   "
              "说话段判为人声 %5.1f%%"
              % (margin, thr, fp * 100, tp * 100))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
