#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""sharpness_probe — 量化"画面不好看"到底卡在哪一环

链路：源照片(多大) → 128 对齐裁剪 → 模型输出 → 贴回摄像头画面
判据：拉普拉斯方差（越大越锐）+ 各环节实际像素尺寸
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import faceswap as fs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def lap_var(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def face_box(det, img):
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None
    b = max(faces, key=lambda f: f[2] * f[3])
    return b


sw = fs.FaceSwapper(ROOT / "assets" / "source_face_paul.jpg", provider="cuda")
det = sw.detector

print("== 源照片 ==")
src = cv2.imread(str(ROOT / "assets" / "source_face_paul.jpg"))
sb = face_box(det, src)
print(f"  图片尺寸 {src.shape[1]}x{src.shape[0]}，人脸框 {np.round(sb[:4],1)}")
print(f"  → 人脸在原图里宽 {sb[2]:.0f}px")
crop112 = sw.source_crop112
print(f"  送进模型的 112 对齐裁剪：锐度(Laplacian var)={lap_var(crop112):.1f}")

print("\n== 模型输出（128 生成）==")
tgt = cv2.imread(str(ROOT / "assets" / "target_portrait.jpg"))
tb = face_box(det, tgt)
det.setInputSize((tgt.shape[1], tgt.shape[0]))
_, fs_ = det.detect(tgt)
best = max(fs_, key=lambda f: f[2] * f[3])
crop128, M = fs.align_face(tgt, fs.yunet_landmarks(best), fs.TEMPLATE_ARC_128, 128)
raw = sw.session.run(None, {"target": fs.to_inswapper_input(crop128), "source": sw.source_input})[0]
out128 = fs.from_inswapper_output(raw)
print(f"  目标 128 裁剪锐度={lap_var(crop128):.1f}  →  模型输出锐度={lap_var(out128):.1f}")
print(f"  模型输出分辨率固定 128×128（这是 inswapper 的设计上限）")

print("\n== 摄像头实拍链路 ==")
cap_path = OUT / "live_full.mp4"
if cap_path.exists():
    cap = cv2.VideoCapture(str(cap_path))
    ok, frame = cap.read()
    cap.release()
    if ok:
        cb = face_box(det, frame)
        if cb is not None:
            print(f"  摄像头帧 {frame.shape[1]}x{frame.shape[0]}，人脸框宽 {cb[2]:.0f}px")
            print(f"  → 贴回时把 128px 的生成结果放大到 {cb[2]:.0f}px，放大倍率 ≈ {cb[2]/128:.1f}×")
            print(f"  → 这就是'糊'的主因：模型只有 128px 细节")
            lm = fs.yunet_landmarks(cb)
            c128, _ = fs.align_face(frame, lm, fs.TEMPLATE_ARC_128, 128)
            print(f"  摄像头原始脸 128 裁剪锐度={lap_var(c128):.1f}（这就是镜头的真实清晰度上限）")

print("\n结论要点：")
print("  · 源照片分辨率不是瓶颈（模型本来就只吃 128×128，源图再清楚也不会多出细节）")
print("  · 瓶颈 = inswapper 只生成 128×128 + 没有后处理增强（人脸增强/超分）")
print("  · 换更高分辨率的源图 = 无效；换更高分辨率的换脸模型（256/512）或接增强模型 = 有效")
