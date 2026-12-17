#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_demo_video — 用合成人像生成一段带运动的输入视频（自造素材，不涉他人肖像）

运动 = 平移 + 旋转 + 缩放 + 亮度抖动，用来检验换脸在动态下的时序稳定性与帧率。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

src = cv2.imread(str(ROOT / "assets" / "target_portrait.jpg"))
h, w = src.shape[:2]
scale = 0.75
th, tw = int(h * scale), int(w * scale)
base = cv2.resize(src, (tw, th))
canvas = np.full((h, w, 3), 235, np.uint8)

fps = 30.0
frames = 150
path = OUT / "demo_input.mp4"
vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

for i in range(frames):
    t = i / fps
    ang = 6.0 * np.sin(2 * np.pi * 0.25 * t)
    dx = 18 * np.sin(2 * np.pi * 0.35 * t)
    dy = 10 * np.sin(2 * np.pi * 0.5 * t + 1.0)
    sc = 1.0 + 0.03 * np.sin(2 * np.pi * 0.2 * t)
    M = cv2.getRotationMatrix2D((tw / 2, th / 2), ang, sc)
    M[0, 2] += dx
    M[1, 2] += dy
    warped = cv2.warpAffine(base, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    frame = canvas.copy()
    x0 = (w - tw) // 2
    y0 = (h - th) // 2
    frame[y0 : y0 + th, x0 : x0 + tw] = warped
    # 轻微亮度抖动，模拟不同光照
    frame = np.clip(frame.astype(np.float32) * (1.0 + 0.04 * np.sin(2 * np.pi * 0.7 * t)), 0, 255)
    vw.write(frame.astype(np.uint8))

vw.release()
print(f"写入 {path}（{frames} 帧 @ {fps}fps，{w}x{h}）")
