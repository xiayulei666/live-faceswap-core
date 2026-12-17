#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""diag_smoothing — 喂给 inswapper 之前先平滑目标脸，能不能去掉法令纹？

背景：inswapper 会保留目标脸上的**结构与阴影线**（法令纹、抬头纹）。
换上一张年轻女性源脸后，这些深纹留着就特别违和。

思路：在**喂给 inswapper 的 128 裁剪**上做轻度皮肤平滑
（双边滤波：保边、去纹），换脸结果就会按"没有深纹"的结构生成。

⚠ 只影响 inswapper 的输入，不影响贴回的目标画面。

用法：
  python scripts\\diag_smoothing.py --frame outputs\\crease_frame.jpg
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


def smooth_skin(crop_bgr: np.ndarray, strength: float) -> np.ndarray:
    """双边滤波去纹。strength=0 → 原样；strength=1 → 中等。"""
    if strength <= 0:
        return crop_bgr
    sigma_color = 18 + 42 * strength
    sigma_space = 5 + 9 * strength
    return cv2.bilateralFilter(crop_bgr, 0, sigma_color, sigma_space)


def zoom(img, sw, size=420):
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        return np.zeros((size, size, 3), np.uint8)
    b = max(faces, key=lambda f: f[2] * f[3])
    x, y, fw, fh = [int(v) for v in b[:4]]
    m = int(max(fw, fh) * 1.2)
    cx, cy = x + fw // 2, y + fh // 2
    crop = img[max(0, cy - m):cy + m, max(0, cx - m):cx + m]
    side = max(crop.shape[:2])
    canvas = np.zeros((side, side, 3), np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="outputs/crease_frame.jpg")
    ap.add_argument("--source", default="assets/source_face_dsc4785.jpg")
    args = ap.parse_args()
    fp = Path(args.frame)
    if not fp.is_absolute():
        fp = ROOT / fp
    img = cv2.imread(str(fp))
    if img is None:
        print(f"读不出 {fp}")
        return 2
    src = Path(args.source)
    if not src.is_absolute():
        src = ROOT / src

    sw = fs.FaceSwapper(src, provider="cuda", verbose=False, enhance=False)
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    b = max(faces, key=lambda f: f[2] * f[3])
    lm = fs.yunet_landmarks(b)
    crop128, M = fs.align_face(img, lm, fs.TEMPLATE_ARC_128, 128)

    tiles = [zoom(img, sw)]
    for strength in [0.0, 0.4, 0.8, 1.3]:
        c = smooth_skin(crop128, strength)
        raw = sw.session.run(
            None, {"target": fs.to_inswapper_input(c), "source": sw.source_input}
        )[0]
        swapped = fs.from_inswapper_output(raw)
        swapped = fs.apply_tone_delta(swapped, fs.compute_tone_delta(swapped, crop128, fs.TEMPLATE_ARC_128))
        out = fs.paste_back(img.copy(), swapped, fs.create_box_mask(128, 0.3), M)
        t = zoom(out, sw)
        cv2.putText(t, f"smooth={strength}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(t)
        cv2.imwrite(str(OUT / f"smooth_{strength}.png"), out)
        print(f"strength={strength} 写好了")

    cv2.imwrite(str(OUT / "smooth_panel.png"), np.hstack(tiles))
    print("写了 smooth_panel.png（原图 | 0.0 | 0.4 | 0.8 | 1.3）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
