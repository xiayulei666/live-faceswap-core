#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""**两种录音一起定参数** —— 上一轮的教训。

只用 live1_mic（他 3% 时间在说话）调出来的参数是偏的：
噪底取第 80 分位，在那盘录音里第 80 分位还是底噪；可正常说话时
（第 40% 时间在说话）第 80 分位就是**说话电平** → 门限高过信号 →
整条链路全静音（实测 final_new.wav 全是 -200 dB）。

所以两个指标必须同时看：
  · live1_mic（安静为主）：**安静块误判率**要低
  · paul_voice_raw（说话为主）：**说话块保留率**要高

用法： .venv-rvc\\Scripts\\python.exe scripts\\sweep_final.py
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
NB = 9
D = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
V = Path(r"C:\AI\ai-avatar-live\assets")


def load(path: Path, seconds: float = 180.0):
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    x = x.astype(np.float32)[:int(SR * seconds)]

    def db_series(y):
        n = len(y) // 882
        fr = y[:n * 882].reshape(n, 882)
        return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)

    raw_db = db_series(x)
    floor = float(np.percentile(raw_db, 10))
    speech_f = raw_db > floor + 12.0
    quiet_f = raw_db < floor + 4.0
    nb = len(x) // BLOCK

    def blk(mask):
        return np.array([bool(mask[i * NB:(i + 1) * NB].any()) for i in range(nb)])

    return x, blk(speech_f), blk(quiet_f), speech_f.mean()


def evaluate(x, sp_blk, qu_blk, pct, margin, K):
    cond = InputConditioner(SR, denoise=True, denoise_alpha=3.5,
                             gate_margin_db=margin, noise_percentile=pct,
                             voice_band_lo=100.0, flat_max=0.02,
                             decay_min=-6.0, min_voiced_frames=K)
    flags, thrs = [], []
    for i in range(0, len(x), BLOCK):
        _, voiced = cond.process(x[i:i + BLOCK])
        flags.append(1 if voiced else 0)
        thrs.append(cond.thr_db)
    vb = np.array(flags)
    n = min(len(vb), len(sp_blk), len(qu_blk))
    vb, sp_blk, qu_blk = vb[:n], sp_blk[:n], qu_blk[:n]
    fp = (vb & qu_blk).sum() / max(1, qu_blk.sum())
    tp = (vb & sp_blk).sum() / max(1, sp_blk.sum())
    return fp, tp, float(np.median(thrs))


def main() -> int:
    a = load(D / "live1_mic.wav")
    b = load(V / "paul_voice_raw.wav", 25.0)
    print("录音A（安静为主 live1_mic）：说话帧占 %.1f%%" % (a[3] * 100))
    print("录音B（说话为主 paul_voice_raw）：说话帧占 %.1f%%" % (b[3] * 100))
    print()
    print("%-6s %-6s %-4s | %-22s | %-22s"
          % ("分位", "余量", "K", "A 安静为主：误判/保留", "B 说话为主：误判/保留"))
    rows = []
    for pct in (15.0, 20.0, 25.0):
        for margin in (18.0, 20.0, 22.0):
            for K in (2, 3):
                fa, ta, _ = evaluate(a[0], a[1], a[2], pct, margin, K)
                fb, tb, _ = evaluate(b[0], b[1], b[2], pct, margin, K)
                print("%-6.0f %-6.0f %-4d | 误判 %5.1f%% 保留 %5.1f%% | 误判 %5.1f%% 保留 %5.1f%%"
                      % (pct, margin, K, fa * 100, ta * 100, fb * 100, tb * 100))
                rows.append((fa, ta, fb, tb, pct, margin, K))
    print()
    print("—— 综合排序：先看 B 的保留率（≥70%），再看 A 的误判（越小越好）——")
    ok = [r for r in rows if r[3] >= 0.70]
    for fa, ta, fb, tb, pct, margin, K in sorted(ok, key=lambda r: (r[0] + r[2]))[:10]:
        print("分位 %.0f  余量 %.0f  K=%d  →  A: 误判 %.1f%% 保留 %.1f%%  |  "
              "B: 误判 %.1f%% 保留 %.1f%%"
              % (pct, margin, K, fa * 100, ta * 100, fb * 100, tb * 100))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
