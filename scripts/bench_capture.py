#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""bench_capture — 量摄像头的**原始出帧率**（不做任何处理）。

这是整条链路的物理天花板：采集不够快，后面接什么都是空谈。
顺带量一下「加一层 cv2.imshow 预览」要扣多少。

用法：
  python scripts\\bench_capture.py --width 1280 --height 720 --backend msmf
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--backend", default="msmf")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--preview", action="store_true", help="额外量一次带预览窗口的")
    args = ap.parse_args()

    api = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}.get(args.backend, cv2.CAP_ANY)
    cap = cv2.VideoCapture(0, api)
    if not cap.isOpened():
        print("打不开摄像头")
        return 2
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    time.sleep(1.0)
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    for use_preview in ([False, True] if args.preview else [False]):
        n = 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < args.seconds:
            ok, frame = cap.read()
            if not ok:
                continue
            n += 1
            if use_preview:
                cv2.imshow("bench", frame)
                cv2.waitKey(1)
        el = time.perf_counter() - t0
        tag = "带预览窗口" if use_preview else "纯采集"
        print(f"{tag}: {n} 帧 / {el:.1f}s = {n/el:.1f} FPS（实际分辨率 {got}）")
    if args.preview:
        cv2.destroyAllWindows()
    cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
