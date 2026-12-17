#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify_product — 对**最终产物**（录出来的 mp4）做验收，不重跑管线。

判据（都在产物上量）：
  1. 产物帧里检出的人脸，与源脸身份的 ArcFace 余弦 vs 与原目标身份的余弦
  2. 产物帧的脸部放大图（看方块边/黑边/接缝）
  3. 接缝能量：贴回区域边界上的一阶梯度是否异常高

用法：
  python scripts\\verify_product.py --video outputs\\live_fix.mp4 \
      --source assets\\source_face_clear.png --target-ref outputs\\cam_paul_frame_orig.jpg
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


def crop_face(img, sw, template, size):
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        return None, None
    b = max(faces, key=lambda f: f[2] * f[3])
    lm = fs.yunet_landmarks(b)
    return fs.align_face(img, lm, template, size)


def norm(e):
    e = e.reshape(-1).astype(np.float32)
    return e / (np.linalg.norm(e) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="outputs/live_fix.mp4")
    ap.add_argument("--source", default="assets/source_face_clear.png")
    ap.add_argument("--target-ref", default="outputs/cam_paul_frame_orig.jpg",
                    help="原目标（未换脸）的参考帧，用来算 cos(产物, 原目标)")
    ap.add_argument("--frame", type=int, default=40, help="抽第几帧")
    ap.add_argument("--image", default="", help="直接验收一张图（如 MJPEG 出口抓的帧），给了就忽略 --video")
    args = ap.parse_args()

    if args.image:
        ip = Path(args.image)
        if not ip.is_absolute():
            ip = ROOT / ip
        img = cv2.imread(str(ip))
        if img is None:
            print(f"读不出图: {ip}")
            return 3
        frames = [img]
        print(f"验收单张图 {ip.name} 尺寸 {img.shape[1]}x{img.shape[0]}")
    else:
        vp = Path(args.video)
        if not vp.is_absolute():
            vp = ROOT / vp
        cap = cv2.VideoCapture(str(vp))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if not frames:
            print(f"视频里没有帧: {vp}")
            return 3
    idx = min(args.frame, len(frames) - 1)
    prod = frames[idx]
    print(f"产物帧 {idx}/{len(frames)} 尺寸 {prod.shape[1]}x{prod.shape[0]}")

    sw = fs.FaceSwapper(Path(args.source) if Path(args.source).is_absolute() else ROOT / args.source,
                        provider="cuda", verbose=False)

    # 产物里的人脸
    c_prod, _ = crop_face(prod, sw, fs.TEMPLATE_ARC_112_V2, 112)
    if c_prod is None:
        print("产物帧里检不出人脸")
        return 3
    e_prod = norm(sw.embed(c_prod))

    # 原目标身份（参考帧，未换脸）
    tp = Path(args.target_ref)
    if not tp.is_absolute():
        tp = ROOT / tp
    e_tgt = None
    if tp.exists():
        t_img = cv2.imread(str(tp))
        if t_img is not None:
            c_t, _ = crop_face(t_img, sw, fs.TEMPLATE_ARC_112_V2, 112)
            if c_t is not None:
                e_tgt = norm(sw.embed(c_t))

    e_src = norm(sw.source_emb)
    cos_src = float(np.dot(e_prod, e_src))
    cos_tgt = float(np.dot(e_prod, e_tgt)) if e_tgt is not None else None

    print(f"cos(产物脸, 源身份) = {cos_src:.4f}")
    if cos_tgt is not None:
        print(f"cos(产物脸, 原目标) = {cos_tgt:.4f}")
        print("→ 身份迁移" + ("成立 ✓" if cos_src > cos_tgt else "不成立 ✗"))

    # 脸部放大图
    h, w = prod.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(prod)
    if faces is None or len(faces) == 0:
        print("产物帧里检不出人脸")
        return 3
    b = max(faces, key=lambda f: f[2] * f[3])
    x, y, fw, fh = [int(v) for v in b[:4]]
    m = int(max(fw, fh) * 1.1)
    cx, cy = x + fw // 2, y + fh // 2
    crop = prod[max(0, cy - m):cy + m, max(0, cx - m):cx + m]
    side = max(crop.shape[:2])
    canvas = np.zeros((side, side, 3), np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    zoom = cv2.resize(canvas, (480, 480), interpolation=cv2.INTER_CUBIC)
    zoom_name = "verify_zoom_" + (Path(args.image).stem if args.image else Path(args.video).stem) + ".png"
    cv2.imwrite(str(OUT / zoom_name), zoom)

    # 接缝能量：量**真实贴回范围**（ffhq_512 取景的外接矩形）边界上的梯度
    # 注意：不能用 YuNet 的检测框当贴回边界，检测框 ≠ 贴回范围，量不到接缝。
    gray = cv2.cvtColor(prod, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)

    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(prod)
    b = max(faces, key=lambda f: f[2] * f[3])
    lm = fs.yunet_landmarks(b)
    fp = sw.paste_footprint(prod, lm)
    if fp is None:
        print("算不出贴回范围")
        return 3
    fx1, fy1, fx2, fy2 = fp
    band = max(2, int(0.03 * max(fx2 - fx1, fy2 - fy1)))
    inner = gmag[fy1 + band : fy2 - band, fx1 + band : fx2 - band]
    ring = np.zeros(gmag.shape, dtype=bool)
    ring[max(0, fy1 - band) : fy2 + band, max(0, fx1 - band) : fx2 + band] = True
    ring[fy1 + band : fy2 - band, fx1 + band : fx2 - band] = False
    seam_ratio = float(gmag[ring].mean() / (inner.mean() + 1e-6))
    print(f"贴回范围 {fx2-fx1}x{fy2-fy1} @({fx1},{fy1})")
    print(f"贴回边缘梯度 / 贴回内部梯度 = {seam_ratio:.2f}（贴回范围外缘的对比度参考）")

    # 供人工判读：把贴回范围的边框画在图上
    marked = prod.copy()
    cv2.rectangle(marked, (fx1, fy1), (fx2, fy2), (0, 0, 255), 2)
    stem = Path(args.image).stem if args.image else Path(args.video).stem
    cv2.imwrite(str(OUT / f"verify_footprint_{stem}.png"), marked)

    print(f"写了 {OUT / f'verify_zoom_{stem}.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
