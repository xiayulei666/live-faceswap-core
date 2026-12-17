#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""最终产物的说话段结构对比：输入 vs 修复前 vs 修复后。

判据：20 ms 帧，电平 > -30 dB 记为"有声"，相邻有声帧间隔 ≤ 5 帧算同一段。
看的三件事：
  · 说话段数量（越多越碎）
  · 总时长 / 最长段（是不是被切短了）
  · 说话段内部被挖掉的洞（有多少帧是"段内的空洞"）

用法： .venv-rvc\\Scripts\\python.exe scripts\\cmp_final_artifacts.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

D = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
V = Path(r"C:\AI\ai-avatar-live\assets")


def segments(path: Path):
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = len(x) // 960
    fr = x[:n * 960].reshape(n, 960)
    db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)
    loud = db > -30.0
    idx = np.where(loud)[0]
    segs = []
    if idx.size:
        st = prev = idx[0]
        for i in idx[1:]:
            if i - prev > 5:
                segs.append((st, prev))
                st = i
            prev = i
        segs.append((st, prev))
    holes = 0
    for a, b in segs:
        holes += int((~loud[a:b + 1]).sum())
    return dict(n=len(segs), total=sum(b - a + 1 for a, b in segs) * 0.02,
                longest=max([b - a + 1 for a, b in segs] or [0]) * 0.02,
                holes=holes * 0.02, dur=len(x) / sr, peak=db.max())


def show(name: str, s: dict) -> None:
    print("%-14s 时长 %5.1f s  说话段 %3d 个  总 %5.1f s  最长 %4.1f s  "
          "段内空洞 %5.2f s  峰值 %5.1f dB"
          % (name, s["dur"], s["n"], s["total"], s["longest"], s["holes"], s["peak"]))


def main() -> int:
    show("输入原声", segments(V / "paul_voice_raw.wav"))
    for tag in ("final_old", "final_new"):
        p = D / (tag + ".wav")
        if p.exists():
            show(tag, segments(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
