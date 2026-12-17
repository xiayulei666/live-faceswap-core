#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""diag_crease — 脸上那道"折痕"是不是裁剪框的边界？

怀疑：换脸只替换了 128 裁剪框内的区域（源脸表情是静态的），
框外是目标原本的皮肤（会跟着表情动）→ 笑的时候两边错位 → 看起来像一道折痕。

做法：在有折痕的帧上画出
  · 红色 = 128 裁剪框（inswapper 的取景边界）
  · 绿色 = 512 裁剪框（GFPGAN 增强的取景边界）
然后人工比对折痕位置和哪个框重合。

用法：
  python scripts\\diag_crease.py --frame outputs\\crease_frame.jpg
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


def footprint(img, lm, template, size):
    h, w = img.shape[:2]
    crop, M = fs.align_face(img, lm, template, size)
    if crop is None:
        return None
    inv = cv2.invertAffineTransform(M)
    corners = np.array(
        [[0, 0], [size, 0], [size, size], [0, size]], np.float32
    )
    pts = cv2.transform(corners.reshape(-1, 1, 2), inv).reshape(-1, 2)
    return pts.astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="outputs/crease_frame.jpg")
    args = ap.parse_args()
    fp = Path(args.frame)
    if not fp.is_absolute():
        fp = ROOT / fp
    img = cv2.imread(str(fp))
    if img is None:
        print(f"读不出 {fp}")
        return 2

    sw = fs.FaceSwapper(ROOT / "assets" / "source_face_dsc4785.jpg", provider="cuda", verbose=False)
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        print("检不出脸")
        return 3
    b = max(faces, key=lambda f: f[2] * f[3])
    lm = fs.yunet_landmarks(b)

    p128 = footprint(img, lm, fs.TEMPLATE_ARC_128, 128)
    p512 = footprint(img, lm, fs.TEMPLATE_FFHQ_512, 512)

    vis = img.copy()
    if p128 is not None:
        cv2.polylines(vis, [p128], True, (0, 0, 255), 2)   # 128 取景边界
    if p512 is not None:
        cv2.polylines(vis, [p512], True, (0, 255, 0), 2)   # 512 取景边界
    # 画关键点，方便对照五官
    for i, (x, y) in enumerate(lm.astype(int)):
        cv2.circle(vis, (int(x), int(y)), 3, (255, 255, 0), -1)
        cv2.putText(vis, str(i), (int(x) + 4, int(y) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    cv2.imwrite(str(OUT / "crease_footprint.png"), vis)

    # 再画一张只放大人脸的
    x, y, fw, fh = [int(v) for v in b[:4]]
    m = int(max(fw, fh) * 1.2)
    cx, cy = x + fw // 2, y + fh // 2
    crop = vis[max(0, cy - m):cy + m, max(0, cx - m):cx + m]
    side = max(crop.shape[:2])
    canvas = np.zeros((side, side, 3), np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    cv2.imwrite(str(OUT / "crease_footprint_zoom.png"),
                cv2.resize(canvas, (520, 520), interpolation=cv2.INTER_CUBIC))

    print("红=128 裁剪边界(inswapper取景)  绿=512 裁剪边界(GFPGAN取景)  黄点=5关键点")
    print("写了 crease_footprint.png / crease_footprint_zoom.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
