#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""diag_crease_live — 抓一张**原始摄像头帧**（不换脸），再跑换脸，
两者并排放大对比：判断脸上那道纹到底是目标本来就有的，还是换出来的。

同时导出中间产物（128 裁剪 / 换脸结果 / 512 增强结果），定位纹路出现在哪一步。

用法：
  python scripts\\diag_crease_live.py --source assets\\source_face_dsc4785.jpg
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


def grab_raw(seconds=3.0, width=1280, height=720):
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    time.sleep(1.2)
    best = None
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, f = cap.read()
        if not ok:
            continue
        best = f
    cap.release()
    return best


def zoom(img, sw, size=460):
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
    ap.add_argument("--source", default="assets/source_face_dsc4785.jpg")
    args = ap.parse_args()
    src = Path(args.source)
    if not src.is_absolute():
        src = ROOT / src

    raw = grab_raw()
    if raw is None:
        print("抓不到原始帧")
        return 3
    cv2.imwrite(str(OUT / "raw_cam.jpg"), raw)
    print(f"抓到原始帧 {raw.shape[1]}x{raw.shape[0]} → outputs/raw_cam.jpg")

    sw = fs.FaceSwapper(src, provider="cuda", verbose=False, enhance=True)
    h, w = raw.shape[:2]
    sw.detector.setInputSize((w, h))
    _, faces = sw.detector.detect(raw)
    if faces is None or len(faces) == 0:
        print("原始帧里检不出脸")
        return 3
    b = max(faces, key=lambda f: f[2] * f[3])
    lm = fs.yunet_landmarks(b)

    crop128, M = fs.align_face(raw, lm, fs.TEMPLATE_ARC_128, 128)
    out = sw.session.run(
        None, {"target": fs.to_inswapper_input(crop128), "source": sw.source_input}
    )[0]
    swapped = fs.from_inswapper_output(out)
    cv2.imwrite(str(OUT / "crease_step1_crop128.png"),
                cv2.resize(crop128, (320, 320), interpolation=cv2.INTER_CUBIC))
    cv2.imwrite(str(OUT / "crease_step2_swapped.png"),
                cv2.resize(swapped, (320, 320), interpolation=cv2.INTER_CUBIC))

    swapped_t = fs.apply_tone_delta(
        swapped, fs.compute_tone_delta(swapped, crop128, fs.TEMPLATE_ARC_128)
    )
    crop512, M512 = fs.align_face(raw, lm, fs.TEMPLATE_FFHQ_512, 512)
    enhanced = sw.enhancer.enhance(crop512)
    cv2.imwrite(str(OUT / "crease_step3_enh512.png"),
                cv2.resize(enhanced, (320, 320), interpolation=cv2.INTER_CUBIC))

    final, _ = sw.swap_frame(raw)
    cv2.imwrite(str(OUT / "crease_live_swapped.jpg"), final)

    tiles = [
        zoom(raw, sw),
        zoom(final, sw),
        cv2.resize(crop128, (460, 460), interpolation=cv2.INTER_CUBIC),
        cv2.resize(swapped, (460, 460), interpolation=cv2.INTER_CUBIC),
        cv2.resize(enhanced, (460, 460), interpolation=cv2.INTER_CUBIC),
    ]
    cv2.imwrite(str(OUT / "crease_live_panel.png"), np.hstack(tiles))
    print("写了 crease_live_panel.png（原始 | 换脸结果 | 128裁剪 | 换脸128 | 增强512）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
