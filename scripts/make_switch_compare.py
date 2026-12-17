"""把「换脸 vs 直通」的两帧做一张对比图（脸区放大），用来肉眼看。

输入（verify_loopback_switch.py 存的）：
    outputs\\loopback_switch_swap.jpg        设备回路那一路：换脸中
    outputs\\loopback_switch_passthrough.jpg 设备回路那一路：直通原画面
输出：
    outputs\\loopback_switch_compare.png
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

MODEL = ROOT / "models" / "face_detection_yunet_2023mar.onnx"


def face_box(img):
    net = cv2.FaceDetectorYN.create(str(MODEL), "", (img.shape[1], img.shape[0]), 0.6, 0.3, 5000)
    _, faces = net.detect(img)
    if faces is None or len(faces) == 0:
        h, w = img.shape[:2]
        return (w // 2 - 120, h // 2 - 120, w // 2 + 120, h // 2 + 120)
    x, y, w, h = faces[0][:4]
    return (int(x), int(y), int(w), int(h))


def main() -> int:
    a = cv2.imread(str(OUT / "loopback_switch_swap.jpg"))
    b = cv2.imread(str(OUT / "loopback_switch_passthrough.jpg"))
    if a is None or b is None:
        print("缺图，先跑 verify_loopback_switch.py")
        return 2
    x, y, w, h = face_box(a)
    pad = int(max(w, h) * 0.45)
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(a.shape[1], x + w + pad)
    y1 = min(a.shape[0], y + h + pad)
    ca = a[y0:y1, x0:x1]
    cb = b[y0:y1, x0:x1]
    if ca.shape[0] == 0 or ca.shape[0] != cb.shape[0]:
        ca, cb = a, b
    scale = 480.0 / max(ca.shape[0], 1)
    ca = cv2.resize(ca, (int(ca.shape[1] * scale), int(ca.shape[0] * scale)))
    cb = cv2.resize(cb, (int(cb.shape[1] * scale), int(cb.shape[0] * scale)))
    strip = np.hstack([ca, np.full((ca.shape[0], 6, 3), 255, np.uint8), cb])
    cv2.putText(strip, "swap", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(strip, "passthrough", (ca.shape[1] + 24, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
    dst = OUT / "loopback_switch_compare.png"
    cv2.imwrite(str(dst), strip)
    print(f"[compare] 已存 {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
