#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""diag_source_light — 源脸的**光照/高光**是不是被搬到了产物里？

怀疑：paul 给的新源脸是影棚高调修图（磨皮 + 高光），inswapper 把源脸的
高光（额头、鼻梁、下巴的高光块）和妆容一起搬到了目标脸上 → 产物上出现白块。

做法：同一张坏帧，分别用
  A) 新源脸 + 不对齐肤色
  B) 新源脸 + 对齐肤色
  C) 旧源脸 + 对齐肤色
再统计源脸/目标脸/产物脸在**脸区**的亮度分布（均值/最亮 1% 像素/过曝像素占比）。

用法：
  python scripts\\diag_source_light.py --target outputs\\bad_frame.jpg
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


def skin_stats(img, sw, label):
    """脸区的亮度分布 + 过曝像素占比。"""
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        print(f"  {label}: 检不出脸")
        return None
    b = max(faces, key=lambda f: f[2] * f[3])
    crop, _ = fs.align_face(img, fs.yunet_landmarks(b), fs.TEMPLATE_ARC_128, 128)
    if crop is None:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    mask = fs.face_skin_mask(128, fs.TEMPLATE_ARC_128) > 0
    skin = L[mask]
    blown = float((skin > 245).mean() * 100)
    p99 = float(np.percentile(skin, 99))
    print(
        f"  {label}: 皮肤 L 均值={skin.mean():.1f} 中位={np.median(skin):.1f} "
        f"P99={p99:.1f} 过曝(>245)占比={blown:.2f}%"
    )
    return {"mean": float(skin.mean()), "p99": p99, "blown": blown}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="outputs/bad_frame.jpg")
    args = ap.parse_args()

    tp = Path(args.target)
    if not tp.is_absolute():
        tp = ROOT / tp
    img = cv2.imread(str(tp))
    if img is None:
        print(f"读不出 {tp}")
        return 2
    print(f"目标帧: {tp.name} {img.shape[1]}x{img.shape[0]}")

    new_src = ROOT / "assets" / "source_face_dsc171.jpg"
    old_src = ROOT / "assets" / "source_face_clear.png"

    print("\n=== 源脸本身的亮度 ===")
    sw_new = fs.FaceSwapper(new_src, provider="cuda", verbose=False)
    skin_stats(cv2.imread(str(new_src)), sw_new, "新源脸 DSC000171")
    sw_old = fs.FaceSwapper(old_src, provider="cuda", verbose=False)
    skin_stats(cv2.imread(str(old_src)), sw_old, "旧源脸 source_face_clear")

    print("\n=== 目标脸（原始）===")
    skin_stats(img, sw_new, "目标原图")

    combos = [
        ("新源脸 + 不对齐肤色", new_src, False, False),
        ("新源脸 + 对齐肤色  ", new_src, True, False),
        ("旧源脸 + 对齐肤色  ", old_src, True, False),
        ("旧源脸 + 不对齐肤色", old_src, False, False),
    ]
    outs = []
    for tag, src, tone, enh in combos:
        sw = fs.FaceSwapper(src, provider="cuda", verbose=False, tone_match=tone, enhance=enh)
        out, _ = sw.swap_frame(img)
        outs.append(out)
        print(f"\n=== 产物：{tag} ===")
        skin_stats(out, sw, tag)
        cv2.imwrite(str(OUT / f"diaglight_{tag.strip().replace(' ', '_').replace('+', '')}.png"), out)

    # 拼图：原图 + 4 个组合的脸部放大
    zoom = []
    for tag_img in [img] + outs:
        h, w = tag_img.shape[:2]
        sw_new.detector.setInputSize((w, h))
        _, faces = sw_new.detector.detect(tag_img)
        b = max(faces, key=lambda f: f[2] * f[3])
        x, y, fw, fh = [int(v) for v in b[:4]]
        m = int(max(fw, fh) * 1.1)
        cx, cy = x + fw // 2, y + fh // 2
        crop = tag_img[max(0, cy - m):cy + m, max(0, cx - m):cx + m]
        side = max(crop.shape[:2])
        canvas = np.zeros((side, side, 3), np.uint8)
        oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
        canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        zoom.append(cv2.resize(canvas, (360, 360), interpolation=cv2.INTER_CUBIC))
    cv2.imwrite(str(OUT / "diaglight_panel.png"), np.hstack(zoom))
    print("\n写了 diaglight_panel.png（原图 | 新源不对齐 | 新源对齐 | 旧源对齐 | 旧源不对齐）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
