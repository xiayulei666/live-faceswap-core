#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ab_region —— A/B：region mask 开 vs 关（只换脸 + 增强，其余参数相同）。

针对的问题：GFPGAN 把白衬衫领子/脖子抹掉 → 脸和衣服前后关系乱。

输出：
  outputs/ab_region_full.png    两张整图并排
  outputs/ab_region_zoom.png    同一裁剪区域（下巴/领口）并排放大

用法：
  python scripts\\ab_region.py --target outputs\\raw_cam.jpg
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import faceswap as fs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    return out


def hstack(items):
    h = min(i.shape[0] for i in items)
    rs = []
    for im in items:
        s = h / im.shape[0]
        rs.append(cv2.resize(im, (max(1, int(im.shape[1] * s)), h)))
    canvas = np.full((h, sum(r.shape[1] for r in rs), 3), (18, 18, 18), np.uint8)
    x = 0
    for r in rs:
        canvas[:, x:x + r.shape[1]] = r
        x += r.shape[1]
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="outputs/raw_cam.jpg")
    ap.add_argument("--source", default="assets/source_face_front.jpg")
    args = ap.parse_args()

    img = cv2.imread(str(ROOT / args.target))
    if img is None:
        print("读不出目标图")
        return 2

    sw = fs.FaceSwapper(ROOT / args.source, provider="cuda", enhance=True,
                        tone_match=True, source_tone_norm=True,
                        enhance_blend=0.7, mask_blur=0.3, region_mask=True)
    if sw.parser is None:
        print("人脸解析模型没加载成功，无法做 A/B")
        return 3

    def run(use_region: bool):
        sw.use_region_mask = use_region
        t0 = time.perf_counter()
        out, n = sw.swap_frame(img)
        ms = (time.perf_counter() - t0) * 1000
        print(f"region_mask={'ON ' if use_region else 'OFF'} → 命中 {n} 张脸，{ms:.0f} ms/帧")
        return out

    off = run(False)
    on = run(True)

    p1 = OUT / "ab_region_full.png"
    cv2.imwrite(str(p1), hstack([label(off, "region mask OFF (current)"), label(on, "region mask ON (new)")]))
    print(f"wrote {p1}")

    # 下巴/领口区域的统一裁剪（用检测框往下扩，框住脸+脖子+领口）
    h, w = img.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(img)
    if faces is None:
        print("检不出人脸")
        return 3
    b = max(faces, key=lambda f: f[2] * f[3])
    x, y, fw, fh = [int(v) for v in b[:4]]
    pad_x = int(fw * 0.45)
    rx1, rx2 = max(0, x - pad_x), min(w, x + fw + pad_x)
    ry1 = max(0, y - int(fh * 0.25))
    ry2 = min(h, y + int(fh * 1.45))
    zooms = []
    for im, t in ((off, "OFF"), (on, "ON")):
        c = im[ry1:ry2, rx1:rx2]
        c = cv2.resize(c, (520, int(520 * c.shape[0] / c.shape[1])), interpolation=cv2.INTER_CUBIC)
        zooms.append(label(c, f"collar area — region mask {t}"))
    p2 = OUT / "ab_region_zoom.png"
    cv2.imwrite(str(p2), hstack(zooms))
    print(f"wrote {p2}")

    # 量化：领口区域里「近白像素」的保留度（原图 vs 产物）
    region = (slice(ry1, ry2), slice(rx1, rx2))
    for name, im in (("原图", img), ("OFF", off), ("ON", on)):
        c = im[region]
        white = float(((c > 200).all(axis=2)).mean())
        print(f"{name}: 领口区近白像素占比 = {white*100:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
