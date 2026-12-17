#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ab_enhance — 人脸增强 A/B（产物级）

对照：无增强 vs GFPGAN 增强
指标：脸部锐度(Laplacian var)、身份余弦(ArcFace)、单帧耗时
产物：并排对比图
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import faceswap as fs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
SRC = ROOT / "assets" / "source_face_clear.png"


def lap(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def face_emb(sw, img):
    """返回 (身份向量, 对齐112的人脸裁剪)"""
    det = sw.detector
    det.setInputSize((img.shape[1], img.shape[0]))
    _, faces = det.detect(img)
    if faces is None:
        return None, None
    b = max(faces, key=lambda f: f[2] * f[3])
    crop, _ = fs.align_face(img, fs.yunet_landmarks(b), fs.TEMPLATE_ARC_112_V2, 112)
    e = sw.embed(crop).reshape(-1)
    return e / np.linalg.norm(e), crop


target = cv2.imread(str(ROOT / "assets" / "target_portrait.jpg"))

print("== A: 不带增强 ==")
sw_plain = fs.FaceSwapper(SRC, provider="cuda", enhance=False)
sw_plain.swap_frame(target)  # 预热
times = []
for _ in range(3):
    t0 = time.perf_counter()
    plain, _ = sw_plain.swap_frame(target)
    times.append((time.perf_counter() - t0) * 1000)
dt_plain = float(np.median(times))
e_plain, crop_plain = face_emb(sw_plain, plain)
e_src = sw_plain.source_emb.reshape(-1)
e_src /= np.linalg.norm(e_src)
print(f"  单帧 {dt_plain:.0f} ms，脸部锐度 {lap(crop_plain):.0f}，cos(换脸后,源)={float(np.dot(e_plain, e_src)):.3f}")

print("== B: 带 GFPGAN 增强 ==")
sw_enh = fs.FaceSwapper(SRC, provider="cuda", enhance=True)
sw_enh.swap_frame(target)  # 预热
times = []
for _ in range(3):
    t0 = time.perf_counter()
    enh, _ = sw_enh.swap_frame(target)
    times.append((time.perf_counter() - t0) * 1000)
dt_enh = float(np.median(times))
e_enh, crop_enh = face_emb(sw_enh, enh)
print(f"  单帧 {dt_enh:.0f} ms，脸部锐度 {lap(crop_enh):.0f}，cos(换脸后,源)={float(np.dot(e_enh, e_src)):.3f}")

# 脸部局部放大对比
det = sw_plain.detector
det.setInputSize((target.shape[1], target.shape[0]))
_, faces = det.detect(target)
b = max(faces, key=lambda f: f[2] * f[3])
x, y, w, h = [int(v) for v in b[:4]]
pad = int(w * 0.35)
x0, y0 = max(0, x - pad), max(0, y - pad)
x1, y1 = min(target.shape[1], x + w + pad), min(target.shape[0], y + h + pad)
crop_a = plain[y0:y1, x0:x1]
crop_b = enh[y0:y1, x0:x1]
panel = np.hstack([crop_a, crop_b])
cv2.imwrite(str(OUT / "ab_enhance_face.png"), panel)
cv2.imwrite(str(OUT / "ab_enhance_full.png"), np.hstack([target, plain, enh]))
print("  写了 ab_enhance_face.png（左 无增强 / 右 有增强）")
