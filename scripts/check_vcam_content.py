"""决定性验证：虚拟摄像头设备里流出来的，是不是我们推进去的那一帧。

做法（纯色信号法）：
  1. 打开虚拟摄像头，往里推纯绿色画面（带一个白色方块做方位标记）
  2. 同时用 DirectShow 把这个设备读回来
  3. 看读回来的图是不是绿的、白块在不在

注意：设备通常只能被一个客户端独占，所以**跑这个脚本前要先关掉推流进程**
（WebUI 里点「关闭虚拟摄像头」，或 stop_webui.bat）。

用法：
  python scripts\\check_vcam_content.py --device "OBS Virtual Camera"
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime  # noqa: E402

runtime.bootstrap()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="OBS Virtual Camera")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--index", type=int, default=-1, help="DirectShow 设备索引（-1=自动找）")
    args = ap.parse_args()

    try:
        import pyvirtualcam
    except ImportError:
        print("[check] 没装 pyvirtualcam")
        return 3

    # 1) 推纯绿 + 白块
    try:
        cam = pyvirtualcam.Camera(width=args.width, height=args.height, fps=30, print_fps=False)
    except Exception as e:  # noqa: BLE001
        print(f"[check] 打不开虚拟摄像头（可能推流进程还开着）：{type(e).__name__}: {e}")
        return 3

    print(f"[check] 已打开: {cam.device}")

    frame = np.zeros((args.height, args.width, 3), np.uint8)
    frame[:, :] = (0, 255, 0)          # 纯绿 (RGB)
    frame[100:300, 100:400] = (255, 255, 255)  # 白色方块

    stop = threading.Event()

    def pusher():
        while not stop.is_set():
            try:
                cam.send(frame)
                cam.sleep_until_next_frame()
            except Exception:  # noqa: BLE001
                break

    th = threading.Thread(target=pusher, daemon=True)
    th.start()
    time.sleep(1.5)

    # 2) 找设备索引并读回
    idx = args.index
    if idx < 0:
        for i in range(10):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            ok = cap.isOpened()
            cap.release()
            if ok:
                idx = i
                break
    print(f"[check] 用 DirectShow 索引 {idx} 读回设备")

    got = None
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if cap.isOpened():
        for _ in range(20):
            ok, f = cap.read()
            if ok and f is not None:
                got = f
                break
            time.sleep(0.15)
    cap.release()
    stop.set()

    if got is None:
        print("[check] 读不到设备画面")
        return 3

    cv2.imwrite(str(OUT / "vcam_content_check.jpg"), got)
    b, g, r = [float(got[:, :, i].mean()) for i in range(3)]
    print(f"[check] 读回画面 {got.shape[1]}x{got.shape[0]}  平均 BGR = ({b:.1f}, {g:.1f}, {r:.1f})")
    green_ok = g > 60 and g > b + 40 and g > r + 40
    print(f"[check] 是不是我们推的绿色画面：{'是 ✓' if green_ok else '不是 ✗'}")
    print(f"[check] 写了 {OUT / 'vcam_content_check.jpg'}")
    try:
        cam.close()
    except Exception:  # noqa: BLE001
        pass
    return 0 if green_ok else 1


if __name__ == "__main__":
    sys.exit(main())
