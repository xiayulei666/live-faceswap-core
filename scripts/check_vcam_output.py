"""验证「虚拟摄像头设备」里流出来的到底是不是换脸后的画面。

做法：
  1. 从虚拟摄像头设备（本机 'OBS Virtual Camera'）读一帧
  2. 从管线的 MJPEG 出口读一帧（同一时刻的内容）
  3. 两张图做差：越接近说明设备里流的就是管线输出
  4. 两张图都存到 outputs/，人工也能看一眼

用法：
  python scripts\\check_vcam_output.py --device "OBS Virtual Camera"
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

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def grab_device(name: str, tries: int = 20) -> np.ndarray | None:
    cap = cv2.VideoCapture(name, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        print(f"[check] 打开设备 {name} 失败")
        return None
    frame = None
    for _ in range(tries):
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            break
        time.sleep(0.2)
    cap.release()
    return frame


def grab_stream(url: str, tries: int = 20) -> np.ndarray | None:
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        cap.release()
        print(f"[check] 打开流 {url} 失败")
        return None
    frame = None
    for _ in range(tries):
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            break
        time.sleep(0.2)
    cap.release()
    return frame


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="OBS Virtual Camera")
    ap.add_argument("--stream", default="http://127.0.0.1:13005/stream")
    args = ap.parse_args()

    dev = grab_device(args.device)
    strm = grab_stream(args.stream)
    if dev is None or strm is None:
        print("[check] 没读到画面")
        return 3

    print(f"[check] 设备帧 {dev.shape[1]}x{dev.shape[0]}   流帧 {strm.shape[1]}x{strm.shape[0]}")
    cv2.imwrite(str(OUT / "vcam_device_frame.jpg"), dev)
    cv2.imwrite(str(OUT / "vcam_stream_frame.jpg"), strm)

    if dev.shape != strm.shape:
        strm_r = cv2.resize(strm, (dev.shape[1], dev.shape[0]))
    else:
        strm_r = strm
    diff = float(np.mean(np.abs(dev.astype(np.float32) - strm_r.astype(np.float32))))
    print(f"[check] 设备帧 vs 流帧 平均像素差 = {diff:.2f}（越小说明设备里就是管线这一路画面）")
    print(f"[check] 写了 {OUT / 'vcam_device_frame.jpg'} 与 {OUT / 'vcam_stream_frame.jpg'}")
    return 0 if diff < 25 else 1


if __name__ == "__main__":
    sys.exit(main())
