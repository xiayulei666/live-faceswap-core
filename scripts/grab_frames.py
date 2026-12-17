#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""grab_frames — 从录像里均匀抽 N 帧，拼成一张对比图。

用法：
  python scripts\\grab_frames.py --video outputs\\live_fix.mp4 --n 4 --out outputs\\strip.png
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

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="outputs/live_fix.mp4")
    ap.add_argument("--out", default="outputs/strip.png")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--crop", default="face", choices=["face", "full"])
    args = ap.parse_args()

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

    picks = np.linspace(0, len(frames) - 1, args.n).astype(int)
    tiles = []
    det = cv2.FaceDetectorYN.create(
        str(ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.6, 0.3, 5000
    )
    for i in picks:
        f = frames[i]
        if args.crop == "face":
            h, w = f.shape[:2]
            det.setInputSize((w, h))
            _, faces = det.detect(f)
            if faces is not None and len(faces):
                b = max(faces, key=lambda x: x[2] * x[3])
                x, y, fw, fh = [int(v) for v in b[:4]]
                m = int(max(fw, fh) * 1.15)
                cx, cy = x + fw // 2, y + fh // 2
                x1, y1 = max(0, cx - m), max(0, cy - m)
                x2, y2 = min(w, cx + m), min(h, cy + m)
                crop = f[y1:y2, x1:x2]
                side = max(crop.shape[:2])
                canvas = np.zeros((side, side, 3), np.uint8)
                oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
                canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
                f = cv2.resize(canvas, (400, 400), interpolation=cv2.INTER_CUBIC)
            else:
                f = cv2.resize(f, (400, 400))
        else:
            f = cv2.resize(f, (480, 270))
        cv2.putText(f, str(i), (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(f)

    hmax = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles]
    strip = np.hstack(tiles)
    op = Path(args.out)
    if not op.is_absolute():
        op = ROOT / op
    op.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(op), strip)
    print(f"抽帧 {list(picks)} → {op}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
