#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""diag_eye_artifact — 眼睛周围的暗色条纹是谁造成的？

两个候选：
  1. inswapper 在眼部区域生成失败（目标低头/半闭眼时常见）
  2. 源脸眼妆太重（长睫毛/眼影）被搬过来诱发

做法：同一张原始帧，换不同源脸，各跑一遍，把**眼部区域**放大并排：
  · 换脸后的 128 裁剪
  · 最终产物（含 GFPGAN 增强）
  · 目标原始 128 裁剪（对照）

用法：
  python scripts\\diag_eye_artifact.py --frame outputs\\raw_cam.jpg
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

SOURCES = [
    "assets/source_face_front.jpg",     # 第六张 · 证件照风格、无美颜高光
    "assets/source_face_dsc4785.jpg",   # 第五张 · 浓眼妆影棚
    "assets/source_face_clear.png",     # 第二张 · AI 人像
    "assets/source_face_dsc4770.jpg",   # 第四张 · 浓眼妆影棚
]


def eye_zoom(img, sw, size=360):
    """裁出眼部区域放大。"""
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None or len(faces) == 0:
        return np.zeros((size, size, 3), np.uint8)
    b = max(faces, key=lambda f: f[2] * f[3])
    x, y, fw, fh = [int(v) for v in b[:4]]
    # 眼睛大约在检测框的 25%~50% 高度
    ey1 = int(y + fh * 0.20)
    ey2 = int(y + fh * 0.58)
    crop = img[max(0, ey1):ey2, max(0, x):x + fw]
    if crop.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="outputs/raw_cam.jpg")
    args = ap.parse_args()
    fp = Path(args.frame)
    if not fp.is_absolute():
        fp = ROOT / fp
    raw = cv2.imread(str(fp))
    if raw is None:
        print(f"读不出 {fp}")
        return 2

    ref = fs.FaceSwapper(ROOT / SOURCES[1], provider="cuda", verbose=False)
    rows = []
    for rel in SOURCES:
        src = ROOT / rel
        sw = fs.FaceSwapper(src, provider="cuda", verbose=False, enhance=True)
        h, w = raw.shape[:2]
        sw.detector.setInputSize((w, h))
        _, faces = sw.detector.detect(raw)
        b = max(faces, key=lambda f: f[2] * f[3])
        lm = fs.yunet_landmarks(b)
        crop128, M = fs.align_face(raw, lm, fs.TEMPLATE_ARC_128, 128)
        out = sw.session.run(
            None, {"target": fs.to_inswapper_input(crop128), "source": sw.source_input}
        )[0]
        swapped = fs.from_inswapper_output(out)
        final, _ = sw.swap_frame(raw)
        row = np.hstack(
            [
                cv2.resize(crop128, (360, 360), interpolation=cv2.INTER_CUBIC),
                cv2.resize(swapped, (360, 360), interpolation=cv2.INTER_CUBIC),
                eye_zoom(final, sw),
            ]
        )
        cv2.putText(row, Path(rel).stem, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        rows.append(row)
        print(f"{Path(rel).stem}: 跑完")

    cv2.imwrite(str(OUT / "eye_artifact_panel.png"), np.vstack(rows))
    print("写了 eye_artifact_panel.png（每行：目标128 | 换脸128 | 最终产物眼部放大）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
