"""同时抓「管线出口」和「虚拟摄像头读回」两帧，比对脸部区域是不是同一张脸。

为什么要同时抓：
  之前分别看过 13005（管线）和 dshow（设备）的单帧，**不是同一时刻**，
  人会动 → 无法判断「设备里到底是换脸后的脸还是原脸」。
  这个脚本在同一秒内抓两路，并只比对脸部区域（中心方框）的像素差。

用法：
    python scripts\\compare_pipe_vs_device.py --out outputs\\diag
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FFMPEG = r"C:\AI\ffmpeg-8.1.1-full_build\bin\ffmpeg.exe"


def grab(cmd: list[str], out: str) -> np.ndarray | None:
    r = subprocess.run(cmd, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    p = Path(out)
    if not p.exists() or p.stat().st_size < 1000:
        return None
    try:
        import cv2
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    except Exception:
        return None
    p.unlink(missing_ok=True)
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "diag"))
    ap.add_argument("--port", type=int, default=13005)
    ap.add_argument("--device", default="OBS Virtual Camera")
    args = ap.parse_args()

    outd = Path(args.out)
    outd.mkdir(parents=True, exist_ok=True)
    pipe_png = str(outd / "cmp_pipe.png")
    dev_png = str(outd / "cmp_dev.png")

    # 两路尽量同时启动
    t0 = time.time()
    p1 = subprocess.Popen(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", f"http://127.0.0.1:{args.port}/stream",
         "-frames:v", "1", "-update", "1", "-y", pipe_png],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    p2 = subprocess.Popen(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "dshow", "-i", f"video={args.device}",
         "-frames:v", "1", "-update", "1", "-y", dev_png],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    p1.wait(timeout=30)
    p2.wait(timeout=30)
    dt = time.time() - t0

    pipe = grab(["-"], pipe_png) if False else None
    import cv2
    pipe = cv2.imread(pipe_png, cv2.IMREAD_COLOR) if Path(pipe_png).exists() else None
    dev = cv2.imread(dev_png, cv2.IMREAD_COLOR) if Path(dev_png).exists() else None

    if pipe is None or dev is None:
        print(f"抓帧失败: pipe={'ok' if pipe is not None else 'FAIL'} dev={'ok' if dev is not None else 'FAIL'}")
        return 2
    if pipe.shape != dev.shape:
        dev = cv2.resize(dev, (pipe.shape[1], pipe.shape[0]))

    h, w = pipe.shape[:2]
    # 脸部一般在中上部；取几个方框做判别
    boxes = {
        "中上(脸)": (int(h * 0.10), int(h * 0.45), int(w * 0.30), int(w * 0.70)),
        "中下(胸)": (int(h * 0.60), int(h * 0.90), int(w * 0.30), int(w * 0.70)),
        "全画面": (0, h, 0, w),
    }
    print(f"两路抓帧间隔 {dt:.2f}s，管线 {pipe.shape[1]}x{pipe.shape[0]}，设备 {dev.shape[1]}x{dev.shape[0]}")
    for name, (y1, y2, x1, x2) in boxes.items():
        a = pipe[y1:y2, x1:x2].astype(np.float32)
        b = dev[y1:y2, x1:x2].astype(np.float32)
        diff = np.abs(a - b)
        print(f"  {name:<10} 平均绝对差 {diff.mean():6.2f}   管线亮度 {a.mean():6.2f}  设备亮度 {b.mean():6.2f}")

    # 存两张并排图，方便肉眼
    cv2.imwrite(str(outd / "cmp_pair.png"), np.hstack([pipe, dev]))
    print(f"并排图: {outd / 'cmp_pair.png'}（左=管线出口，右=设备读回）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
