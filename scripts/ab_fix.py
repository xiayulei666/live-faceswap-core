#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ab_fix — 修好遮罩/增强几何后，做静态 A/B：原图 | 无增强 | 有增强

判据（产物级）：
  · 身份余弦 cos(换后,源) vs cos(换后,原目标)
  · 脸部区域放大图（看有没有方块边/黑边/小脸嵌大脸）
  · 接缝检测：贴回区域边缘的梯度突变

用法：
  python scripts\\ab_fix.py --target assets\\target_portrait.jpg
  python scripts\\ab_fix.py --target outputs\\camera_frame.jpg
"""

from __future__ import annotations

import argparse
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


def face_zoom(img: np.ndarray, sw) -> np.ndarray:
    """取最大人脸附近裁一块放大，用来看接缝。"""
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        return img
    b = max(faces, key=lambda x: x[2] * x[3])
    x, y, fw, fh = [int(v) for v in b[:4]]
    m = int(max(fw, fh) * 0.9)
    cx, cy = x + fw // 2, y + fh // 2
    x1, y1 = max(0, cx - m), max(0, cy - m)
    x2, y2 = min(w, cx + m), min(h, cy + m)
    crop = img[y1:y2, x1:x2]
    side = max(crop.shape[:2])
    canvas = np.zeros((side, side, 3), np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[oy : oy + crop.shape[0], ox : ox + crop.shape[1]] = crop
    return cv2.resize(canvas, (420, 420), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="assets/target_portrait.jpg")
    ap.add_argument("--source", default="assets/source_face_clear.png")
    args = ap.parse_args()

    tp = Path(args.target)
    if not tp.is_absolute():
        tp = ROOT / tp
    img = cv2.imread(str(tp))
    if img is None:
        print(f"读不出目标 {tp}")
        return 2
    src = Path(args.source)
    if not src.is_absolute():
        src = ROOT / src

    print(f"目标={tp.name} 源脸={src.name}")

    plain = fs.FaceSwapper(src, provider="cuda", verbose=False, tone_match=False)
    toned = fs.FaceSwapper(src, provider="cuda", verbose=False, tone_match=True)
    enh = fs.FaceSwapper(src, provider="cuda", verbose=False, enhance=True, tone_match=True)

    res_p = plain.identity_check(img)
    res_t = toned.identity_check(img)
    res_e = enh.identity_check(img)
    out_p, _ = plain.swap_frame(img)
    out_t, _ = toned.swap_frame(img)
    out_e, _ = enh.swap_frame(img)

    def fmt(res, tag):
        if res is None:
            return f"{tag}: 产物里检不出人脸（换脸后 ArcFace 检测失败）"
        return f"{tag}: cos(源)={res['cos_source']} cos(原目标)={res['cos_target_orig']}"

    print(fmt(res_p, "不对齐肤色"))
    print(fmt(res_t, "对齐肤色  "))
    print(fmt(res_e, "对齐+增强 "))

    # 肤色差量化：在**人脸皮肤区**内比 LAB 中位数（整图中位数会被背景主导，没意义）
    def skin_median_lab(img):
        h, w = img.shape[:2]
        plain.detector.setInputSize((w, h))
        _, faces = plain.detector.detect(img)
        if faces is None or len(faces) == 0:
            return None
        b = max(faces, key=lambda f: f[2] * f[3])
        crop, _ = fs.align_face(img, fs.yunet_landmarks(b), fs.TEMPLATE_ARC_112_V2, 112)
        if crop is None:
            return None
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        return np.median(lab.reshape(-1, 3), axis=0)

    def tone_gap(a, b):
        ma, mb = skin_median_lab(a), skin_median_lab(b)
        if ma is None or mb is None:
            return float("nan")
        return float(np.linalg.norm(ma - mb))

    print(f"脸区肤色差 LAB距离（换后 vs 原图）：不对齐={tone_gap(out_p, img):.1f} "
          f"对齐后={tone_gap(out_t, img):.1f}")

    stem = Path(args.target).stem
    cv2.imwrite(str(OUT / f"abfix_full_{stem}.png"), np.hstack([img, out_p, out_t, out_e]))
    cv2.imwrite(
        str(OUT / f"abfix_zoom_{stem}.png"),
        np.hstack(
            [
                face_zoom(img, plain),
                face_zoom(out_p, plain),
                face_zoom(out_t, toned),
                face_zoom(out_e, enh),
            ]
        ),
    )
    print(f"写了 abfix_full_{stem}.png / abfix_zoom_{stem}.png")
    print("  面板顺序：原图 | 不对齐肤色 | 对齐肤色 | 对齐肤色+增强")
    return 0


if __name__ == "__main__":
    sys.exit(main())
