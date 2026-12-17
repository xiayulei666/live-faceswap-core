#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""diag_eye_fix — 眼睛保护（把目标原本的眼睛贴回去）能不能消掉眼周暗纹？

同一张原始帧，并排：
  原始帧眼部 | 换脸后眼部（不保护） | 换脸后眼部（保护） | 完整对比（不保护 | 保护）

用法：
  python scripts\\diag_eye_fix.py --frame outputs\\raw_cam.jpg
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


def eye_zoom(img, sw, size=400):
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        return np.zeros((size, size, 3), np.uint8)
    b = max(faces, key=lambda f: f[2] * f[3])
    x, y, fw, fh = [int(v) for v in b[:4]]
    ey1 = int(y + fh * 0.16)
    ey2 = int(y + fh * 0.60)
    crop = img[max(0, ey1):ey2, max(0, x):x + fw]
    if crop.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)


def face_zoom(img, sw, size=400):
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        return np.zeros((size, size, 3), np.uint8)
    b = max(faces, key=lambda f: f[2] * f[3])
    x, y, fw, fh = [int(v) for v in b[:4]]
    m = int(max(fw, fh) * 1.1)
    cx, cy = x + fw // 2, y + fh // 2
    crop = img[max(0, cy - m):cy + m, max(0, cx - m):cx + m]
    side = max(crop.shape[:2])
    canvas = np.zeros((side, side, 3), np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="outputs/raw_cam.jpg")
    ap.add_argument("--source", default="assets/source_face_dsc4785.jpg")
    args = ap.parse_args()
    fp = Path(args.frame)
    if not fp.is_absolute():
        fp = ROOT / fp
    raw = cv2.imread(str(fp))
    if raw is None:
        print(f"读不出 {fp}")
        return 2
    src = Path(args.source)
    if not src.is_absolute():
        src = ROOT / src

    off = fs.FaceSwapper(src, provider="cuda", verbose=False, enhance=True, preserve_eyes=False)
    on = fs.FaceSwapper(src, provider="cuda", verbose=False, enhance=True, preserve_eyes=True)

    out_off, _ = off.swap_frame(raw)
    out_on, _ = on.swap_frame(raw)
    cv2.imwrite(str(OUT / "eyefix_off.jpg"), out_off)
    cv2.imwrite(str(OUT / "eyefix_on.jpg"), out_on)

    row1 = np.hstack([eye_zoom(raw, off), eye_zoom(out_off, off), eye_zoom(out_on, on)])
    row2 = np.hstack([face_zoom(raw, off), face_zoom(out_off, off), face_zoom(out_on, on)])
    for i, lab in enumerate(["原始", "不保护眼睛", "保护眼睛"]):
        cv2.putText(row1, lab, (i * 400 + 8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imwrite(str(OUT / "eyefix_panel.png"), np.vstack([row1, row2]))
    print("写了 eyefix_panel.png（上：眼部放大 | 下：整脸；列 = 原始 | 不保护 | 保护）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
