#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""diag_crease_src — 折痕是 inswapper 生成的，还是 GFPGAN 增强出来的？

同一张有折痕的帧，跑四种组合，脸部放大并排：
  A) 不用增强
  B) 用增强
  C) 不用增强 + 关掉肤色对齐
  D) 用增强 + 关掉肤色对齐

用法：
  python scripts\\diag_crease_src.py --frame outputs\\crease_frame.jpg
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


def zoom(img, sw):
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        return np.zeros((420, 420, 3), np.uint8)
    b = max(faces, key=lambda f: f[2] * f[3])
    x, y, fw, fh = [int(v) for v in b[:4]]
    m = int(max(fw, fh) * 1.2)
    cx, cy = x + fw // 2, y + fh // 2
    crop = img[max(0, cy - m):cy + m, max(0, cx - m):cx + m]
    side = max(crop.shape[:2])
    canvas = np.zeros((side, side, 3), np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return cv2.resize(canvas, (420, 420), interpolation=cv2.INTER_CUBIC)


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

    ref = fs.FaceSwapper(src, provider="cuda", verbose=False)
    combos = [
        ("A_无增强", dict(enhance=False)),
        ("B_有增强", dict(enhance=True)),
        ("C_无增强_不对齐肤色", dict(enhance=False, tone_match=False)),
        ("D_有增强_不对齐肤色", dict(enhance=True, tone_match=False)),
        ("E_有增强_不对齐源脸归一化", dict(enhance=True, source_tone_norm=False)),
    ]
    tiles = [zoom(img, ref)]
    for tag, kw in combos:
        sw = fs.FaceSwapper(src, provider="cuda", verbose=False, **kw)
        out, _ = sw.swap_frame(img)
        t = zoom(out, sw)
        cv2.putText(t, tag, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(t)
        cv2.imwrite(str(OUT / f"crease_{tag}.png"), out)
        print(f"{tag} 写好了")

    cv2.imwrite(str(OUT / "crease_panel.png"), np.hstack(tiles))
    print("写了 crease_panel.png（原图 | A | B | C | D | E）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
