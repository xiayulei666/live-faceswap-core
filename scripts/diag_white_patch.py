#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""diag_white_patch — 白块到底能不能被"源脸色调归一化"消掉？

在同一张坏帧上跑 4 个组合，脸部放大并排：
  A) 新源脸 + 肤色对齐                    （当前版本，白块复现）
  B) 新源脸 + 肤色对齐 + 源脸归一化       （本轮修复）
  C) B 再加 GFPGAN 增强
  D) 旧源脸 + 肤色对齐                    （已知干净，作为对照）

另外量化：产物脸区里"局部高光块"的强度 —— 取脸区内亮于周围 20 像素以上的
连通区域占比（白块就是这个）。

用法：
  python scripts\\diag_white_patch.py --target outputs\\bad_frame.jpg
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


def face_zoom(img, sw):
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        return np.zeros((360, 360, 3), np.uint8)
    b = max(faces, key=lambda f: f[2] * f[3])
    x, y, fw, fh = [int(v) for v in b[:4]]
    m = int(max(fw, fh) * 1.1)
    cx, cy = x + fw // 2, y + fh // 2
    crop = img[max(0, cy - m):cy + m, max(0, cx - m):cx + m]
    side = max(crop.shape[:2])
    canvas = np.zeros((side, side, 3), np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return cv2.resize(canvas, (360, 360), interpolation=cv2.INTER_CUBIC)


def highlight_map(img, sw):
    """脸区里"局部高光块"的空间分布（亮于局部中值的像素）。"""
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        return None
    b = max(faces, key=lambda f: f[2] * f[3])
    crop, _ = fs.align_face(img, fs.yunet_landmarks(b), fs.TEMPLATE_ARC_128, 128)
    if crop is None:
        return None
    L = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    bg = cv2.medianBlur(L.astype(np.uint8), 25).astype(np.float32)
    hot = (L - bg) > 18
    mask = fs.face_skin_mask(128, fs.TEMPLATE_ARC_128) > 0
    return hot & mask


def new_blotch_ratio(prod, orig, sw):
    """**新引入**的白块占比：产物有高光、原图没有高光的像素 / 脸区像素。

    这个指标才真正对应"换脸搬过来的白块"——
    原始脸自己就有的油光高光（paul 本来就有）不算在内。
    """
    hp = highlight_map(prod, sw)
    ho = highlight_map(orig, sw)
    if hp is None or ho is None:
        return float("nan")
    mask = fs.face_skin_mask(128, fs.TEMPLATE_ARC_128) > 0
    return float((hp & ~ho)[mask].mean() * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="outputs/bad_frame.jpg")
    ap.add_argument("--new-source", default="assets/source_face_dsc171.jpg", help="待测的新源脸")
    ap.add_argument("--old-source", default="assets/source_face_clear.png", help="对照源脸")
    args = ap.parse_args()

    tp = Path(args.target)
    if not tp.is_absolute():
        tp = ROOT / tp
    img = cv2.imread(str(tp))
    if img is None:
        print(f"读不出 {tp}")
        return 2

    new_src = Path(args.new_source)
    if not new_src.is_absolute():
        new_src = ROOT / new_src
    old_src = Path(args.old_source)
    if not old_src.is_absolute():
        old_src = ROOT / old_src

    combos = [
        ("A_新源_不归一化", new_src, dict(tone_match=True, source_tone_norm=False)),
        ("B_新源_归一化", new_src, dict(tone_match=True, source_tone_norm=True)),
        ("C_新源_归一化_增强", new_src, dict(tone_match=True, source_tone_norm=True, enhance=True)),
        ("D_旧源_不归一化", old_src, dict(tone_match=True, source_tone_norm=False)),
    ]

    ref_sw = fs.FaceSwapper(old_src, provider="cuda", verbose=False)
    zooms = [face_zoom(img, ref_sw)]
    print(f"原图新引入白块占比 = {new_blotch_ratio(img, img, ref_sw):.2f}%")
    for tag, src, kw in combos:
        sw = fs.FaceSwapper(src, provider="cuda", verbose=False, **kw)
        out, _ = sw.swap_frame(img)
        nb = new_blotch_ratio(out, img, sw)
        cos = sw.identity_check(img)
        print(f"{tag}: 新引入白块 = {nb:.2f}%   cos(源)={cos['cos_source'] if cos else None}")
        zooms.append(face_zoom(out, sw))
        cv2.imwrite(str(OUT / f"wp_{tag}.png"), out)

    cv2.imwrite(str(OUT / "whitepatch_panel.png"), np.hstack(zooms))
    print("写了 whitepatch_panel.png（原图 | A | B | C | D）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
