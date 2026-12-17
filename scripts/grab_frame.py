#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""grab_frame — 从录像里抽一张有人脸的帧，存成 PNG。

用法：
  python scripts\\grab_frame.py --video outputs\\live_preview.mp4 --out outputs\\grab.png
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
    ap.add_argument("--video", default="outputs/live_preview.mp4")
    ap.add_argument("--out", default="outputs/grab.png")
    ap.add_argument("--min-face", type=int, default=60, help="人脸框最小边")
    args = ap.parse_args()

    vp = Path(args.video)
    if not vp.is_absolute():
        vp = ROOT / vp
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        print(f"打不开 {vp}")
        return 2

    det = cv2.FaceDetectorYN.create(str(ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.6, 0.3, 5000)
    best = None
    idx = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        det.setInputSize((f.shape[1], f.shape[0]))
        _, faces = det.detect(f)
        if faces is not None:
            for b in faces:
                if b[2] >= args.min_face and b[3] >= args.min_face:
                    if best is None or b[2] * b[3] > best[1]:
                        best = (idx, b[2] * b[3], f)
        idx += 1
    cap.release()
    if best is None:
        print("整段录像没抽到够大的人脸")
        return 3
    op = Path(args.out)
    if not op.is_absolute():
        op = ROOT / op
    op.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(op), best[2])
    print(f"帧 {best[0]} → {op}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
